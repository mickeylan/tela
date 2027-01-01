#include "models/krea2/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/krea2/checkpoint.h"
#include "models/krea2/config.h"
#include "models/krea2/dit.h"
#include "models/krea2/kernels/krea2_kernels.h"
#include "models/krea2/math.h"
#include "models/krea2/options.h"
#include "models/krea2/text.h"
#include "models/krea2/vae.h"
#include "models/common/tokenizer_io.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::krea2 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

std::string format_prompt(std::string_view prompt) {
  std::string out =
      "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
      "relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
  out.append(prompt);
  out.append("<|im_end|>\n<|im_start|>assistant\n");
  return out;
}

int compute_token_cut(const std::vector<std::int32_t>& ids) {
  int seen = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] != 151644) continue;
    if (++seen == 2) {
      const int cut = static_cast<int>(i) + 3;
      if (cut < static_cast<int>(ids.size()) && ids[cut - 3] == 151644 && ids[cut - 2] == 872 &&
          ids[cut - 1] == 198)
        return cut;
      return -1;
    }
  }
  return -1;
}

class Krea2Pipeline final : public engine::Pipeline {
 public:
  Krea2Pipeline() = default;
  ~Krea2Pipeline() noexcept override { release_vram_impl(); }

  engine::ModelSpec spec() const override { return model_spec(); }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "krea2";
    m.model = ckpt_path_.empty() ? "krea2" : parse::utf8_from_path(ckpt_path_.filename());
    m.quant = "int8";
    return m;
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)stream;
    (void)fn;
    (void)ctx;
    validate(base);
    const Options opts = parse(base);
    const fs::path ckpt_path = base.checkpoint;
    if (ckpt_path.empty()) throw parse::ValidationError("krea2: checkpoint path is empty", "checkpoint");
    std::error_code ec;
    if (!fs::is_regular_file(ckpt_path, ec) || ec)
      throw parse::ValidationError("krea2: checkpoint file not found: " + parse::utf8_from_path(ckpt_path),
                                   "checkpoint");
    const fs::path te_path = resolve_text_encoder_path(base);
    if (te_path.empty())
      throw parse::ValidationError("krea2: text encoder not found (pass --text-encoder <path>)", "text-encoder");
    if (!fs::is_regular_file(te_path, ec) || ec)
      throw parse::ValidationError("krea2: text encoder file not found: " + parse::utf8_from_path(te_path),
                                   "text-encoder");
    const fs::path tok_path = resolve_tokenizer_path(base);
    if (tok_path.empty())
      throw parse::ValidationError("krea2: tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
    if (!fs::is_directory(tok_path, ec) || ec ||
        (!fs::is_regular_file(tok_path / "tokenizer.json", ec) &&
         !(fs::is_regular_file(tok_path / "vocab.json", ec) && fs::is_regular_file(tok_path / "merges.txt", ec))))
      throw parse::ValidationError("krea2: tokenizer directory invalid: " + parse::utf8_from_path(tok_path),
                                   "tokenizer");
    const fs::path vae_path = resolve_vae_path(base, opts);
    if (vae_path.empty()) throw parse::ValidationError("krea2: VAE not found (pass --vae <path>)", "vae");
    if (!fs::is_regular_file(vae_path, ec) || ec)
      throw parse::ValidationError("krea2: VAE file not found: " + parse::utf8_from_path(vae_path), "vae");

    auto dit_st = std::make_shared<const Safetensors>(ckpt_path);
    validate_dit(*dit_st);
    auto te_st = std::make_shared<const Safetensors>(te_path);
    validate_text_encoder(*te_st);
    auto vae_st = std::make_shared<const Safetensors>(vae_path);
    validate_vae(*vae_st);

    gpu::DeviceGuard dg(base.device);
    dit_.reset();
    auto dit = std::make_unique<Dit>();
    dit->load(dit_st);
    dit_ = std::move(dit);

    configured_ = true;
    device_ = base.device;
    cc_ = profile.facts.cc;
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
    if (!configured_) throw std::runtime_error("krea2: pipeline is not configured");
    if (in.guide || in.guide_count != 0 || in.sheet || in.sheet_count != 0)
      throw parse::ValidationError("krea2: reference images and guides are not supported", "ref");
    if (in.cfg_scale > 1.0f)
      throw parse::ValidationError("krea2: model is CFG-free (--cfg > 1 is not supported)", "cfg");
    if (in.prompt_neg && *in.prompt_neg)
      throw parse::ValidationError("krea2: model is CFG-free (--prompt-neg is not supported)", "prompt-neg");
    const std::string prompt = in.prompt ? in.prompt : "";
    if (prompt.empty()) throw parse::ValidationError("krea2: prompt is required", "prompt");
    const int width = in.width > 0 ? in.width : 512;
    const int height = in.height > 0 ? in.height : 512;
    if (width < 64 || height < 64 || width > 4096 || height > 4096) {
      throw parse::ValidationError("krea2: width and height must be in [64, 4096]", "width");
    }
    if (in.frames > 1) throw parse::ValidationError("krea2: outputs a single still image", "frames");

    gpu::DeviceGuard dg(device_);
    if (!dit_) {
      auto dit = std::make_unique<Dit>();
      dit->load(dit_st_);
      dit_ = std::move(dit);
    }

    const int gen_w = ((width + k_spatial_multiple - 1) / k_spatial_multiple) * k_spatial_multiple;
    const int gen_h = ((height + k_spatial_multiple - 1) / k_spatial_multiple) * k_spatial_multiple;
    const int grid_w = gen_w / k_spatial_multiple;
    const int grid_h = gen_h / k_spatial_multiple;
    const int steps = opts_.steps;
    const std::size_t latent_elems = std::size_t(grid_h) * std::size_t(grid_w) * 64u;

    engine::ProgressMeta pm{};
    pm.gpu_name = nullptr;
    pm.quant = "INT8";
    pm.cc = cc_;
    pm.resident_blocks = k_dit_layers;
    pm.total_blocks = k_dit_layers;

    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, steps, 0, k_dit_layers, width, height, 1, pm);

    engine::RenderResult res;
    res.width = width;
    res.height = height;
    res.frame_count = 1;
    res.fps = 0.f;

    const auto t_enc0 = Clock::now();
    std::vector<__nv_bfloat16> taps_host;
    int text_rows = 0;
    {
      const std::string formatted = format_prompt(prompt);
      const seppia::text::Tokenizer tok = tokenizer_io::load(tok_path_);
      const std::vector<std::int32_t> ids = tok.encode(formatted, true);
      const int cut = compute_token_cut(ids);
      if (cut <= 0 || cut >= static_cast<int>(ids.size())) {
        throw std::runtime_error("krea2: prompt formatting did not produce the expected chat template tokens");
      }
      text_rows = static_cast<int>(ids.size()) - cut;
      auto enc = std::make_unique<TextEncoder>(te_st_, stream);
      taps_host = enc->encode(ids, cut, stream);
      if (taps_host.size() != std::size_t(text_rows) * k_text_layers * k_text_width) {
        throw std::runtime_error("krea2: text encoder returned an unexpected tensor shape");
      }
    }
    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, steps, 0, k_dit_layers, width, height, 1, pm);

    const std::vector<float> sigmas = exponential_sigmas(steps, opts_.shift);
    if (sigmas.size() != static_cast<std::size_t>(steps) + 1u) {
      throw std::runtime_error("krea2: invalid sigma schedule");
    }

    const std::size_t taps_bytes = taps_host.size() * sizeof(__nv_bfloat16);
    const std::size_t latent_bytes = latent_elems * sizeof(__nv_bfloat16);
    const Slot slots[] = {{taps_bytes, 0, 2}, {latent_elems * sizeof(float), 0, 1}, {latent_bytes, 2, 2}};
    const Placement layout = arena::pack_slots(slots);
    Arena latent_storage;
    Arena sample_scratch;
    latent_storage.resize(latent_bytes);
    sample_scratch.resize(layout.peak);
    auto* const taps_dev = reinterpret_cast<__nv_bfloat16*>(sample_scratch.at(layout.offsets[0]));
    auto* const noise_f = reinterpret_cast<float*>(sample_scratch.at(layout.offsets[1]));
    auto* const vel_dev = reinterpret_cast<__nv_bfloat16*>(sample_scratch.at(layout.offsets[2]));
    auto* const latent_dev = reinterpret_cast<__nv_bfloat16*>(latent_storage.at(0));
    const auto completed = gpu::Event::create();
    {
      PinnedUploader uploader{"krea2_pipeline"};
      uploader.upload(taps_dev, taps_host.data(), taps_bytes, stream);
      kern::fill_normal_f32(noise_f, latent_elems, in.seed, stream);
      kern::f32_to_bf16(noise_f, latent_dev, latent_elems, stream);
      completed.record(stream);
      gpu::sync_stage(completed);
    }

    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, steps, 0, k_dit_layers, width, height, 1, pm);
    const auto t_sample0 = Clock::now();
    res.step_ms.reserve(static_cast<std::size_t>(steps));
    for (int i = 0; i < steps; ++i) {
      const auto t_step0 = Clock::now();
      dit_->forward(taps_dev, text_rows, latent_dev, grid_h, grid_w,
                    sigmas[static_cast<std::size_t>(i)], vel_dev, stream);
      CUDA_CHECK(cudaGetLastError());
      kern::euler_update_bf16(latent_dev, vel_dev,
                              sigmas[static_cast<std::size_t>(i) + 1u] - sigmas[static_cast<std::size_t>(i)],
                              latent_elems, stream);
      CUDA_CHECK(cudaGetLastError());
      completed.record(stream);
      gpu::sync_stage(completed);
      const double step_ms = elapsed_ms(t_step0);
      res.step_ms.push_back(step_ms);
      pm.stage_ms = step_ms;
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, i, steps, k_dit_layers, k_dit_layers, width, height, 1, pm);
    }
    res.sample_ms = elapsed_ms(t_sample0);
    pm.dit_ms = res.sample_ms;

    // Sampling is complete; release DiT activations and cached weights before the VAE decoder allocates.
    dit_.reset();
    sample_scratch.release();

    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, steps, steps, 0, k_dit_layers, width, height, 1, pm);
    const auto t_dec0 = Clock::now();
    VaeDecoder vae(vae_st_, stream);
    std::vector<std::uint8_t> gen_rgb = vae.decode(latent_dev, grid_h, grid_w, stream);
    if (gen_rgb.size() != static_cast<std::size_t>(gen_w) * std::size_t(gen_h) * 3u) {
      throw std::runtime_error("krea2: VAE decoder returned an unexpected frame size");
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
    emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, steps, steps, 0, k_dit_layers, width, height, 1, pm);
    emit_progress(fn, ctx, TELA_STAGE_DONE, steps, steps, 0, k_dit_layers, width, height, 1, pm);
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

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<Krea2Pipeline>(); }

}

engine::Family family() {
  engine::Family f{};
  f.name = "krea2";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = &create_pipeline;
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}
