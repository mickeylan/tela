#include "models/moss_image/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/ideogram4/vae.h"
#include "models/moss_image/checkpoint.h"
#include "models/moss_image/config.h"
#include "models/moss_image/dit.h"
#include "models/moss_image/device.h"
#include "models/moss_image/kernels/moss_kernels.h"
#include "models/moss_image/math.h"
#include "models/moss_image/options.h"
#include "models/moss_image/text.h"
#include "models/common/tokenizer_io.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::moss_image {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

class MossPipeline final : public engine::Pipeline {
 public:
  MossPipeline() = default;
  ~MossPipeline() noexcept override { release_vram_impl(); }

  engine::ModelSpec spec() const override { return model_spec(); }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "moss_image";
    m.model = ckpt_path_.empty() ? "moss_image" : parse::utf8_from_path(ckpt_path_.filename());
    m.quant = "int8";
    return m;
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;
    validate(base);
    const Options opts = parse(base);
    if (base.checkpoint.empty()) throw parse::ValidationError("moss_image: checkpoint path is empty", "checkpoint");
    const fs::path ckpt_path = base.checkpoint;
    std::error_code ec;
    if (!fs::is_regular_file(ckpt_path, ec) || ec)
      throw parse::ValidationError("moss_image: checkpoint file not found: " + parse::utf8_from_path(ckpt_path),
                                   "checkpoint");
    const fs::path te_path = resolve_text_encoder_path(base);
    if (te_path.empty())
      throw parse::ValidationError("moss_image: text encoder not found (pass --text-encoder <path>)", "text-encoder");
    if (!fs::is_regular_file(te_path, ec) || ec)
      throw parse::ValidationError("moss_image: text encoder file not found: " + parse::utf8_from_path(te_path),
                                   "text-encoder");
    const fs::path tok_path = resolve_tokenizer_path(base);
    if (tok_path.empty())
      throw parse::ValidationError("moss_image: tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
    if (!fs::is_directory(tok_path, ec) || ec ||
        (!fs::is_regular_file(tok_path / "tokenizer.json", ec) &&
         !(fs::is_regular_file(tok_path / "vocab.json", ec) && fs::is_regular_file(tok_path / "merges.txt", ec))))
      throw parse::ValidationError("moss_image: tokenizer directory invalid: " + parse::utf8_from_path(tok_path),
                                   "tokenizer");
    const fs::path vae_path = resolve_vae_path(base, opts);
    if (vae_path.empty()) throw parse::ValidationError("moss_image: VAE not found (pass --vae <path>)", "vae");
    if (!fs::is_regular_file(vae_path, ec) || ec)
      throw parse::ValidationError("moss_image: VAE file not found: " + parse::utf8_from_path(vae_path), "vae");

    auto dit_st = std::make_shared<const Safetensors>(ckpt_path);
    validate_dit(*dit_st);
    auto te_st = std::make_shared<const Safetensors>(te_path);
    validate_text_encoder(*te_st);
    auto vae_st = std::make_shared<const Safetensors>(vae_path);
    validate_vae(*vae_st);

    gpu::DeviceGuard dg(base.device);
    dit_.reset();
    auto dit = std::make_unique<Dit>();
    dit->load(*dit_st, stream);
    gpu::sync_setup(stream);
    dit_ = std::move(dit);

    configured_ = true;
    device_ = base.device;
    cc_ = profile.facts.cc;
    budget_ = base.vram_budget_bytes;
    opts_ = opts;
    ckpt_path_ = ckpt_path;
    te_path_ = te_path;
    tok_path_ = tok_path;
    vae_path_ = vae_path;
    dit_st_ = std::move(dit_st);
    te_st_ = std::move(te_st);
    vae_st_ = std::move(vae_st);
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!configured_) throw std::runtime_error("moss_image: pipeline is not configured");
    if (in.guide || in.guide_count != 0 || in.sheet || in.sheet_count != 0)
      throw parse::ValidationError("moss_image: reference images and guides are not supported", "ref");
    const std::string prompt = in.prompt ? in.prompt : "";
    if (prompt.empty()) throw parse::ValidationError("moss_image: prompt is required", "prompt");
    const int width = in.width > 0 ? in.width : 768;
    const int height = in.height > 0 ? in.height : 768;
    if (width < 128 || height < 128 || width > 4096 || height > 4096) {
      throw parse::ValidationError("moss_image: width and height must be in [128, 4096]", "width");
    }
    if (in.frames > 1) throw parse::ValidationError("moss_image: outputs a single still image", "frames");
    const double cfg = in.cfg_scale > 0.f ? static_cast<double>(in.cfg_scale) : opts_.cfg;
    if (!(std::isfinite(cfg) && cfg > 0.0)) throw parse::ValidationError("moss_image: --cfg must be positive", "cfg");
    const std::string neg_prompt = in.prompt_neg ? in.prompt_neg : "";

    const int gen_w = ((width + k_patch - 1) / k_patch) * k_patch;
    const int gen_h = ((height + k_patch - 1) / k_patch) * k_patch;
    const int grid_w = gen_w / k_patch;
    const int grid_h = gen_h / k_patch;
    const std::size_t latent_elems =
        std::size_t(grid_h) * std::size_t(grid_w) * std::size_t(k_latent_channels);

    engine::ProgressMeta pm{};
    pm.gpu_name = nullptr;
    pm.quant = "INT8";
    pm.cc = cc_;
    pm.resident_blocks = k_dit_layers;
    pm.total_blocks = k_dit_layers;

    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, opts_.steps, 0, k_dit_layers, width, height, 1, pm);

    engine::RenderResult res;
    res.width = width;
    res.height = height;
    res.frame_count = 1;
    res.fps = 0.f;

    gpu::DeviceGuard dg(device_);
    if (!dit_) {
      auto dit = std::make_unique<Dit>();
      dit->load(*dit_st_, stream);
      dit_ = std::move(dit);
    }

    const auto t_enc0 = Clock::now();
    const auto completed = gpu::Event::create();
    const seppia::text::Tokenizer tok = tokenizer_io::load(tok_path_);
    const std::vector<std::int32_t> pos_ids = tok.encode(format_moss_prompt(prompt), true);
    const std::vector<std::int32_t> neg_ids = tok.encode(format_moss_prompt(neg_prompt), true);
    if (pos_ids.empty() || neg_ids.empty()) throw std::runtime_error("moss_image: tokenizer returned no tokens");
    const int n_pos = static_cast<int>(pos_ids.size());
    const int n_neg = static_cast<int>(neg_ids.size());

    DevBuffer pos_ctx;
    DevBuffer neg_ctx;
    pos_ctx.allocate(static_cast<std::size_t>(n_pos) * k_dit_text_width * sizeof(__nv_bfloat16), "pos context");
    neg_ctx.allocate(static_cast<std::size_t>(n_neg) * k_dit_text_width * sizeof(__nv_bfloat16), "neg context");
    {
      TextEncoder enc(te_st_);
      enc.encode(pos_ids, pos_ctx.data<__nv_bfloat16>(), stream);
      enc.encode(neg_ids, neg_ctx.data<__nv_bfloat16>(), stream);
      completed.record(stream);
      gpu::sync_stage(completed);
      enc.release_vram();
    }

    PreparedContext pos_prep;
    PreparedContext neg_prep;
    dit_->prepare(pos_ctx.data<__nv_bfloat16>(), n_pos, grid_h, grid_w, pos_prep, stream);
    dit_->prepare(neg_ctx.data<__nv_bfloat16>(), n_neg, grid_h, grid_w, neg_prep, stream);
    completed.record(stream);
    gpu::sync_stage(completed);
    pos_ctx.reset();
    neg_ctx.reset();
    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, opts_.steps, 0, k_dit_layers, width, height, 1, pm);

    DevBuffer latent_f32;
    DevBuffer cond_vel;
    DevBuffer uncond_vel;
    latent_f32.allocate(latent_elems * sizeof(float), "moss latent");
    cond_vel.allocate(latent_elems * sizeof(float), "moss cond velocity");
    uncond_vel.allocate(latent_elems * sizeof(float), "moss uncond velocity");
    kern::fill_normal_f32(latent_f32.data<float>(), latent_elems, in.seed, stream);

    const std::vector<double> sigmas = moss_schedule(opts_.steps);
    if (sigmas.size() < 2) throw std::runtime_error("moss_image: invalid sigma schedule");
    const int total_steps = static_cast<int>(sigmas.size()) - 1;

    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, total_steps, 0, k_dit_layers, width, height, 1, pm);
    const auto t_sample0 = Clock::now();
    res.step_ms.reserve(static_cast<std::size_t>(total_steps));
    for (int i = 0; i < total_steps; ++i) {
      const auto t_step0 = Clock::now();
      const double s = sigmas[static_cast<std::size_t>(i)];
      const double next_s = sigmas[static_cast<std::size_t>(i + 1)];
      dit_->predict(latent_f32.data<float>(), s, pos_prep, -1, cond_vel.data<float>(), stream);
      dit_->predict(latent_f32.data<float>(), s, neg_prep, k_skip_layer, uncond_vel.data<float>(), stream);
      kern::euler_update_f32(latent_f32.data<float>(), cond_vel.data<float>(), uncond_vel.data<float>(),
                             static_cast<float>(next_s - s), static_cast<float>(cfg), latent_elems, stream);
      check_cuda(cudaGetLastError(), "moss sample");
      completed.record(stream);
      gpu::sync_stage(completed);
      const double step_ms = elapsed_ms(t_step0);
      res.step_ms.push_back(step_ms);
      pm.stage_ms = step_ms;
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, i, total_steps, k_dit_layers, k_dit_layers, width, height, 1, pm);
    }
    res.sample_ms = elapsed_ms(t_sample0);
    pm.dit_ms = res.sample_ms;

    pos_prep = PreparedContext{};
    neg_prep = PreparedContext{};
    dit_.reset();

    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, total_steps, total_steps, 0, k_dit_layers, width, height, 1,
                  pm);
    const auto t_dec0 = Clock::now();
    DevBuffer bn_mean;
    DevBuffer bn_var;
    bn_mean.allocate(k_vae_latent_channels * sizeof(float), "vae bn mean");
    bn_var.allocate(k_vae_latent_channels * sizeof(float), "vae bn var");
    upload_tensor(*vae_st_, "bn.running_mean", bn_mean.raw(), stream);
    upload_tensor(*vae_st_, "bn.running_var", bn_var.raw(), stream);
    const std::size_t unpatch_elems = std::size_t(2 * grid_h) * std::size_t(2 * grid_w) * k_vae_channels;
    DevBuffer unpatch;
    unpatch.allocate(unpatch_elems * sizeof(float), "vae unpatch");
    kern::vae_unpatchify(latent_f32.data<float>(), bn_mean.data<float>(), bn_var.data<float>(),
                         unpatch.data<float>(), grid_h, grid_w, stream);

    flux2_vae::AutoEncoder vae;
    vae.set_device(device_);
    vae.load_decoder(*vae_st_, stream);
    std::vector<std::uint8_t> gen_rgb =
        vae.decode_device(unpatch.data<float>(), 2 * grid_h, 2 * grid_w, budget_, stream);
    vae.release_vram();
    if (gen_rgb.size() != static_cast<std::size_t>(gen_w) * std::size_t(gen_h) * 3u) {
      throw std::runtime_error("moss_image: VAE decoder returned an unexpected frame size");
    }
    if (gen_w == width && gen_h == height) {
      res.frames = std::move(gen_rgb);
    } else {
      const int x0 = (gen_w - width) / 2;
      const int y0 = (gen_h - height) / 2;
      res.frames.resize(static_cast<std::size_t>(width) * std::size_t(height) * 3u);
      for (int y = 0; y < height; ++y) {
        const std::uint8_t* src = gen_rgb.data() + (static_cast<std::size_t>(y0 + y) * gen_w + x0) * 3u;
        std::uint8_t* dst = res.frames.data() + static_cast<std::size_t>(y) * width * 3u;
        std::memcpy(dst, src, static_cast<std::size_t>(width) * 3u);
      }
    }
    res.decode_ms = elapsed_ms(t_dec0);
    pm.decode_ms = res.decode_ms;
    pm.stage_ms = res.decode_ms;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, total_steps, total_steps, 0, k_dit_layers, width, height, 1, pm);
    emit_progress(fn, ctx, TELA_STAGE_DONE, total_steps, total_steps, 0, k_dit_layers, width, height, 1, pm);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    if (!configured_) return;
    gpu::DeviceGuard dg(device_);
    gpu::drain_teardown(stream);
    dit_.reset();
  }

  void release_vram(cudaStream_t stream) noexcept override {
    (void)stream;
    release_vram_impl();
  }

 private:
  void release_vram_impl() noexcept {
    if (device_ >= 0) {
      gpu::NothrowDeviceGuard dg(device_);
      dit_.reset();
    } else {
      dit_.reset();
    }
  }

  int device_ = 0;
  int cc_ = 0;
  bool configured_ = false;
  std::size_t budget_ = 0;
  Options opts_{};
  fs::path ckpt_path_;
  fs::path te_path_;
  fs::path tok_path_;
  fs::path vae_path_;
  std::shared_ptr<const Safetensors> dit_st_;
  std::shared_ptr<const Safetensors> te_st_;
  std::shared_ptr<const Safetensors> vae_st_;
  std::unique_ptr<Dit> dit_;
};

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<MossPipeline>(); }

}  // namespace

engine::Family family() {
  engine::Family f{};
  f.name = "moss_image";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = &create_pipeline;
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}  // namespace tela::models::moss_image
