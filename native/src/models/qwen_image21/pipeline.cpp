#include "models/qwen_image21/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "models/qwen_image21/checkpoint.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/device.h"
#include "models/qwen_image21/dit.h"
#include "models/qwen_image21/kernels/qwen_image21_kernels.h"
#include "models/qwen_image21/math.h"
#include "models/qwen_image21/options.h"
#include "models/qwen_image21/vae.h"
#include "models/common/tokenizer_io.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

struct EditRefImage {
  int w = 0;
  int h = 0;
  std::vector<float> rgb;
  text_encoder::Grid grid{};
};

struct EditTextPlan {
  std::vector<std::int32_t> ids;
  std::vector<float> positions;
  std::vector<text_encoder::Picture> pictures;
  std::vector<text_encoder::Grid> grids;
  std::vector<std::pair<int, int>> spans;
  std::vector<int> slots;
  std::vector<std::uint8_t> keep;
  int context_rows = 0;
};

std::vector<tela_picture> collect_image_refs(const tela_inputs& in) {
  if (in.sheet_count < 0) throw std::runtime_error("qwen_image21: negative sheet_count");
  if (in.sheet_count > 0) {
    if (!in.sheets) throw std::runtime_error("qwen_image21: sheets pointer is null");
    return {in.sheets, in.sheets + in.sheet_count};
  }
  if (in.sheet && in.sheet_width > 0 && in.sheet_height > 0) {
    tela_picture one{};
    one.rgb = in.sheet;
    one.width = in.sheet_width;
    one.height = in.sheet_height;
    return {one};
  }
  return {};
}

std::vector<EditRefImage> prepare_ref_images(std::span<const tela_picture> refs, int resolution) {
  std::vector<EditRefImage> out;
  out.reserve(refs.size());
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const tela_picture& pic = refs[i];
    if (!pic.rgb || pic.width <= 0 || pic.height <= 0) {
      throw parse::ValidationError("qwen_image21: reference image " + std::to_string(i + 1) + " is invalid", "ref");
    }
    int rw = 0, rh = 0;
    if (resolution > 0) {
      const double ratio = static_cast<double>(pic.width) / static_cast<double>(pic.height);
      rw = static_cast<int>(std::nearbyint(std::sqrt(static_cast<double>(resolution) * resolution * ratio) / 32.0)) * 32;
      rh = static_cast<int>(std::nearbyint(std::sqrt(static_cast<double>(resolution) * resolution / ratio) / 32.0)) * 32;
    } else {
      rw = static_cast<int>(std::nearbyint(static_cast<double>(pic.width) / 32.0)) * 32;
      rh = static_cast<int>(std::nearbyint(static_cast<double>(pic.height) / 32.0)) * 32;
    }
    rw = std::max(32, rw);
    rh = std::max(32, rh);
    std::vector<float> src(static_cast<std::size_t>(pic.width) * pic.height * 3u);
    const std::size_t n = static_cast<std::size_t>(pic.width) * pic.height * 3u;
    for (std::size_t p = 0; p < n; ++p) src[p] = static_cast<float>(pic.rgb[p]) / 255.0f;
    EditRefImage dst;
    dst.w = rw;
    dst.h = rh;
    if (rw == pic.width && rh == pic.height) {
      dst.rgb = std::move(src);
    } else {
      resize_lanczos_rgb_f32(src.data(), pic.height, pic.width, rh, rw, dst.rgb);
    }
    int hb = 0, wb = 0;
    smart_resize_qwen(dst.h, dst.w, hb, wb);
    if (hb <= 0 || wb <= 0 || (hb % 16) != 0 || (wb % 16) != 0) {
      throw std::runtime_error("qwen_image21: invalid reference vision grid");
    }
    dst.grid = {hb / 16, wb / 16};
    out.push_back(std::move(dst));
  }
  return out;
}

EditTextPlan build_edit_text_plan(const seppia::text::Tokenizer& tok, const std::string& prompt,
                                  std::span<const EditRefImage> refs) {
  const int n_refs = static_cast<int>(refs.size());
  const std::string full = format_edit_prompt(prompt, n_refs);
  const std::vector<std::int32_t> raw = tok.encode(full, true);
  EditTextPlan plan;
  plan.ids.reserve(raw.size());
  int next_image = 0;
  for (std::int32_t id : raw) {
    if (id == k_image_pad_id && next_image < n_refs) {
      const EditRefImage& ref = refs[static_cast<std::size_t>(next_image)];
      const int gh = ref.grid.h, gw = ref.grid.w;
      if (gh <= 0 || gw <= 0 || (gh & 1) || (gw & 1)) {
        throw std::runtime_error("qwen_image21: reference grid is not mergeable");
      }
      const int count = (gh / 2) * (gw / 2);
      const int start = static_cast<int>(plan.ids.size());
      plan.ids.insert(plan.ids.end(), static_cast<std::size_t>(count), 0);
      plan.grids.push_back(ref.grid);
      plan.spans.emplace_back(start, count);
      text_encoder::Picture pic{};
      pic.rgb_f32 = ref.rgb.data();
      pic.h = ref.h;
      pic.w = ref.w;
      plan.pictures.push_back(pic);
      ++next_image;
    } else {
      plan.ids.push_back(id);
    }
  }
  const int rows = static_cast<int>(plan.ids.size());
  text_encoder::Tokens layout;
  layout.ids = plan.ids;
  layout.grids = plan.grids;
  text_encoder::fill_positions(layout, plan.spans, 0, 0, 2);
  plan.positions = std::move(layout.positions);

  plan.keep.assign(static_cast<std::size_t>(rows), 1);
  std::vector<int> im_starts;
  for (int r = 0; r < rows; ++r) {
    if (plan.ids[static_cast<std::size_t>(r)] == k_im_start_id) im_starts.push_back(r);
  }
  const int cut = im_starts.size() > 1 ? im_starts[1] : 0;
  for (int r = 0; r < cut; ++r) plan.keep[static_cast<std::size_t>(r)] = 0;
  for (const auto& span : plan.spans) {
    for (int r = span.first; r < span.first + span.second; ++r) plan.keep[static_cast<std::size_t>(r)] = 0;
    int slot = 0;
    for (int r = 0; r < span.first; ++r) slot += plan.keep[static_cast<std::size_t>(r)];
    plan.slots.push_back(slot);
  }
  int context_rows = 0;
  for (std::uint8_t k : plan.keep) context_rows += k ? 1 : 0;
  plan.context_rows = context_rows;
  if (context_rows <= 0) throw std::runtime_error("qwen_image21: edit prompt produced no context rows");
  return plan;
}

class QwenImage21Pipeline final : public engine::Pipeline {
 public:
  QwenImage21Pipeline() = default;
  ~QwenImage21Pipeline() noexcept override = default;

  engine::ModelSpec spec() const override { return model_spec(); }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "qwen_image21";
    m.model = ckpt_path_.empty() ? "qwen_image21" : parse::utf8_from_path(ckpt_path_.filename());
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
    if (base.checkpoint.empty())
      throw parse::ValidationError("qwen_image21: checkpoint path is empty", "checkpoint");
    const fs::path ckpt_path = base.checkpoint;
    std::error_code ec;
    if (!fs::is_regular_file(ckpt_path, ec) || ec)
      throw parse::ValidationError("qwen_image21: checkpoint file not found: " + parse::utf8_from_path(ckpt_path),
                                   "checkpoint");
    const fs::path te_path = resolve_text_encoder_path(base);
    if (te_path.empty())
      throw parse::ValidationError("qwen_image21: text encoder not found (pass --text-encoder <path>)",
                                   "text-encoder");
    if (!fs::is_regular_file(te_path, ec) || ec)
      throw parse::ValidationError("qwen_image21: text encoder file not found: " + parse::utf8_from_path(te_path),
                                   "text-encoder");
    const fs::path tok_path = resolve_tokenizer_path(base);
    if (tok_path.empty())
      throw parse::ValidationError("qwen_image21: tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
    if (!fs::is_directory(tok_path, ec) || ec ||
        (!fs::is_regular_file(tok_path / "tokenizer.json", ec) &&
         !(fs::is_regular_file(tok_path / "vocab.json", ec) && fs::is_regular_file(tok_path / "merges.txt", ec))))
      throw parse::ValidationError("qwen_image21: tokenizer directory invalid: " + parse::utf8_from_path(tok_path),
                                   "tokenizer");
    const fs::path vae_path = resolve_vae_path(base, opts);
    if (vae_path.empty()) throw parse::ValidationError("qwen_image21: VAE not found (pass --vae <path>)", "vae");
    if (!fs::is_regular_file(vae_path, ec) || ec)
      throw parse::ValidationError("qwen_image21: VAE file not found: " + parse::utf8_from_path(vae_path), "vae");

    // Validate schemas only. Loading DiT + text encoder together would exceed
    // the VRAM budget on 12 GB cards; each phase loads and frees its own weights.
    {
      Safetensors dit_st(ckpt_path);
      validate_dit(dit_st);
    }
    {
      Safetensors te_st(te_path);
      const text_encoder::Config te_cfg = text_encoder::Config::load(te_st);
      if (te_cfg.hidden != k_text_hidden || te_cfg.layers != k_text_layers || te_cfg.vocab != k_text_vocab) {
        throw parse::ValidationError("qwen_image21: text encoder is not Qwen3-VL-8B for Qwen-Image 2.1",
                                     "text-encoder");
      }
    }
    {
      Safetensors vae_st(vae_path);
      validate_vae(vae_st);
    }

    configured_ = true;
    device_ = base.device;
    cc_ = profile.facts.cc;
    budget_ = base.vram_budget_bytes;
    opts_ = opts;
    ckpt_path_ = ckpt_path;
    te_path_ = te_path;
    tok_path_ = tok_path;
    vae_path_ = vae_path;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!configured_) throw std::runtime_error("qwen_image21: pipeline is not configured");
    const std::string prompt = in.prompt ? in.prompt : "";
    if (prompt.empty()) throw parse::ValidationError("qwen_image21: prompt is required", "prompt");
    if (in.frames > 1) throw parse::ValidationError("qwen_image21: outputs a single still image", "frames");
    if ((in.width > 0) != (in.height > 0)) {
      throw parse::ValidationError("qwen_image21: --width and --height must be provided together", "width");
    }
    const std::vector<tela_picture> refs = collect_image_refs(in);
    const double cfg = in.cfg_scale > 0.f ? static_cast<double>(in.cfg_scale) : opts_.cfg;
    if (!(std::isfinite(cfg) && cfg > 0.0)) {
      throw parse::ValidationError("qwen_image21: --cfg must be positive", "cfg");
    }
    const bool use_cfg = cfg > 1.0 + 1e-6;
    if (!refs.empty()) {
      if (in.guide && in.guide_frames > 0) {
        throw parse::ValidationError("qwen_image21: edit supports image references only (no video guide)", "guide");
      }
      return render_edit(in, refs, prompt, cfg, use_cfg, stream, fn, ctx);
    }
    const int width = in.width > 0 ? in.width : 1024;
    const int height = in.height > 0 ? in.height : 1024;
    if (width < 16 || height < 16 || width > 4096 || height > 4096) {
      throw parse::ValidationError("qwen_image21: width and height must be in [16, 4096]", "width");
    }

    // DiT image tokens are 16-pixel latent cells (VAE scale 16).
    const int gen_w = ((width + k_spatial_multiple - 1) / k_spatial_multiple) * k_spatial_multiple;
    const int gen_h = ((height + k_spatial_multiple - 1) / k_spatial_multiple) * k_spatial_multiple;
    const int grid_w = gen_w / k_spatial_patch;
    const int grid_h = gen_h / k_spatial_patch;
    if (grid_w <= 0 || grid_h <= 0) throw std::runtime_error("qwen_image21: invalid latent grid");
    const std::size_t latent_elems =
        std::size_t(k_latent_channels) * std::size_t(grid_h) * std::size_t(grid_w);
    const int steps = opts_.steps;

    engine::ProgressMeta pm{};
    pm.gpu_name = nullptr;
    pm.quant = "INT8";
    pm.cc = cc_;
    pm.resident_blocks = k_dit_layers;
    pm.total_blocks = k_dit_layers;
    pm.vram_budget = budget_;

    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, steps, 0, k_dit_layers, width, height, 1, pm);

    engine::RenderResult res;
    res.width = width;
    res.height = height;
    res.frame_count = 1;
    res.fps = 0.f;

    const auto t_enc0 = Clock::now();
    gpu::DeviceGuard dg(device_);

    // 1) Encode prompt(s) with Qwen3-VL, then free its weights before loading DiT.
    const seppia::text::Tokenizer tok = tokenizer_io::load(tok_path_);
    const std::vector<std::int32_t> pos_ids = tok.encode(format_prompt(prompt), true);
    const int pos_cut = find_assistant_cut(pos_ids);
    if (pos_cut <= 0 || pos_cut >= static_cast<int>(pos_ids.size())) {
      throw std::runtime_error("qwen_image21: prompt formatting did not produce the expected chat template tokens");
    }
    std::vector<std::int32_t> neg_ids;
    int neg_cut = -1;
    if (use_cfg) {
      const std::string neg_prompt = in.prompt_neg ? in.prompt_neg : "";
      neg_ids = tok.encode(format_prompt(neg_prompt), true);
      neg_cut = find_assistant_cut(neg_ids);
      if (neg_cut <= 0 || neg_cut >= static_cast<int>(neg_ids.size())) {
        throw std::runtime_error("qwen_image21: negative prompt formatting did not produce chat template tokens");
      }
    }
    const int n_pos = static_cast<int>(pos_ids.size()) - pos_cut;
    const int n_neg = use_cfg ? static_cast<int>(neg_ids.size()) - neg_cut : 0;

    std::vector<__nv_bfloat16> pos_ctx;
    std::vector<__nv_bfloat16> neg_ctx;
    {
      text_encoder::OpenOptions topts{};
      topts.precision = text_encoder::WeightPrecision::int8;
      topts.allow_pin = false;
      topts.load_vision = false;
      topts.bf16_residual = true;
      if (budget_ > 0) topts.vram_budget_bytes = budget_;
      auto enc = text_encoder::open(te_path_, tok_path_, topts);
      auto encode_one = [&](const std::vector<std::int32_t>& ids, int cut) {
        text_encoder::TokenBatch batch{};
        batch.ids = ids;
        batch.apply_final_norm = false;
        const std::vector<__nv_bfloat16> full = text_encoder::encode(*enc, batch, stream);
        if (full.size() != ids.size() * k_text_hidden) {
          throw std::runtime_error("qwen_image21: text encoder returned an unexpected tensor shape");
        }
        std::vector<__nv_bfloat16> out(full.size() - static_cast<std::size_t>(cut) * k_text_hidden);
        std::memcpy(out.data(), full.data() + static_cast<std::size_t>(cut) * k_text_hidden,
                    out.size() * sizeof(__nv_bfloat16));
        return out;
      };
      pos_ctx = encode_one(pos_ids, pos_cut);
      if (use_cfg) neg_ctx = encode_one(neg_ids, neg_cut);
      check_cuda(cudaStreamSynchronize(stream), "text encode sync");
      text_encoder::release_scratch(*enc);
      text_encoder::release_vram(*enc);
      enc.reset();
      check_cuda(cudaStreamSynchronize(stream), "text release sync");
    }

    // 2) Load DiT, prepare text/rope contexts, sample, then release DiT before VAE.
    DevBuffer vae_latent;
    {
      Safetensors dit_st(ckpt_path_);
      auto dit = std::make_unique<Dit>();
      dit->load(dit_st, stream);
      check_cuda(cudaStreamSynchronize(stream), "DiT load sync");

      DevBuffer pos_dev;
      DevBuffer neg_dev;
      pos_dev.allocate(pos_ctx.size() * sizeof(__nv_bfloat16), "positive context");
      check_cuda(cudaMemcpyAsync(pos_dev.data<__nv_bfloat16>(), pos_ctx.data(),
                                 pos_ctx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream),
                 "positive context upload");
      if (use_cfg) {
        neg_dev.allocate(neg_ctx.size() * sizeof(__nv_bfloat16), "negative context");
        check_cuda(cudaMemcpyAsync(neg_dev.data<__nv_bfloat16>(), neg_ctx.data(),
                                   neg_ctx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream),
                   "negative context upload");
      }
      PreparedContext pos_prep;
      PreparedContext neg_prep;
      dit->prepare(pos_dev.data<__nv_bfloat16>(), n_pos, grid_h, grid_w, pos_prep, stream);
      if (use_cfg) dit->prepare(neg_dev.data<__nv_bfloat16>(), n_neg, grid_h, grid_w, neg_prep, stream);
      check_cuda(cudaStreamSynchronize(stream), "DiT prepare sync");

      res.encode_ms = elapsed_ms(t_enc0);
      pm.encode_ms = res.encode_ms;
      emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, steps, 0, k_dit_layers, width, height, 1, pm);
      emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, steps, 0, k_dit_layers, width, height, 1, pm);

      const std::vector<float> sigmas = simple_flux_sigmas(steps, opts_.shift);
      if (sigmas.size() != static_cast<std::size_t>(steps) + 1u) {
        throw std::runtime_error("qwen_image21: invalid sigma schedule");
      }
      DevBuffer latent_f32;
      DevBuffer cond_vel;
      DevBuffer uncond_vel;
      latent_f32.allocate(latent_elems * sizeof(float), "qwen latent");
      cond_vel.allocate(latent_elems * sizeof(float), "qwen cond velocity");
      if (use_cfg) uncond_vel.allocate(latent_elems * sizeof(float), "qwen uncond velocity");
      kern::fill_normal_f32(latent_f32.data<float>(), latent_elems, in.seed, stream);

      const auto t_sample0 = Clock::now();
      res.step_ms.reserve(static_cast<std::size_t>(steps));
      for (int i = 0; i < steps; ++i) {
        const auto t_step0 = Clock::now();
        const float sigma = sigmas[static_cast<std::size_t>(i)];
        const float next_sigma = sigmas[static_cast<std::size_t>(i) + 1u];
        dit->predict(latent_f32.data<float>(), static_cast<double>(sigma), pos_prep, -1, cond_vel.data<float>(),
                     stream);
        if (use_cfg) {
          dit->predict(latent_f32.data<float>(), static_cast<double>(sigma), neg_prep, -1,
                       uncond_vel.data<float>(), stream);
          kern::euler_update_cfg_f32(latent_f32.data<float>(), cond_vel.data<float>(), uncond_vel.data<float>(),
                                     sigma, next_sigma, static_cast<float>(cfg), latent_elems, stream);
        } else {
          kern::euler_update_f32(latent_f32.data<float>(), cond_vel.data<float>(), sigma, next_sigma, latent_elems,
                                 stream);
        }
        check_cuda(cudaGetLastError(), "qwen sample");
        check_cuda(cudaStreamSynchronize(stream), "qwen sample sync");
        const double step_ms = elapsed_ms(t_step0);
        res.step_ms.push_back(step_ms);
        pm.stage_ms = step_ms;
        emit_progress(fn, ctx, TELA_STAGE_STEP_X0, i, steps, k_dit_layers, k_dit_layers, width, height, 1, pm);
      }
      res.sample_ms = elapsed_ms(t_sample0);
      pm.dit_ms = res.sample_ms;

      // Copy normalized latent to host, apply VAE mean/std per channel, and
      // upload the denormalized latent device buffer for the next phase.
      std::vector<float> norm_host(latent_elems);
      check_cuda(cudaMemcpyAsync(norm_host.data(), latent_f32.data<float>(), latent_elems * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream),
                 "latent download");
      check_cuda(cudaStreamSynchronize(stream), "latent download sync");
      const std::size_t hw = std::size_t(grid_h) * std::size_t(grid_w);
      std::vector<float> denorm_host(latent_elems);
      for (std::size_t c = 0; c < std::size_t(k_latent_channels); ++c) {
        const float mean = k_latent_mean[c];
        const float std = k_latent_std[c];
        const float* src = norm_host.data() + c * hw;
        float* dst = denorm_host.data() + c * hw;
        for (std::size_t p = 0; p < hw; ++p) dst[p] = src[p] * std + mean;
      }
      vae_latent.allocate(latent_elems * sizeof(float), "vae latent");
      check_cuda(cudaMemcpyAsync(vae_latent.data<float>(), denorm_host.data(), latent_elems * sizeof(float),
                                 cudaMemcpyHostToDevice, stream),
                 "vae latent upload");
      check_cuda(cudaStreamSynchronize(stream), "vae latent upload sync");

      pos_prep.reset();
      neg_prep.reset();
      pos_dev.reset();
      neg_dev.reset();
      latent_f32.reset();
      cond_vel.reset();
      uncond_vel.reset();
      dit.reset();
      check_cuda(cudaStreamSynchronize(stream), "pre-vae sync");
    }

    // 3) Decode with the BF16 Wan2.2-style VAE, then free it.
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, steps, steps, 0, k_dit_layers, width, height, 1, pm);
    const auto t_dec0 = Clock::now();
    std::vector<float> rgba;
    {
      Safetensors vae_st(vae_path_);
      VaeDecoder vae;
      vae.load(vae_st, stream);
      check_cuda(cudaStreamSynchronize(stream), "VAE load sync");
      vae.decode_rgba_f32(vae_latent.data<float>(), grid_h, grid_w, rgba, stream);
      check_cuda(cudaStreamSynchronize(stream), "VAE decode sync");
    }
    const int out_w = grid_w * k_spatial_patch;
    const int out_h = grid_h * k_spatial_patch;
    const std::size_t out_pixels = std::size_t(out_h) * std::size_t(out_w);
    if (rgba.size() != out_pixels * 4u) {
      throw std::runtime_error("qwen_image21: VAE decoder returned an unexpected frame size");
    }
    std::vector<std::uint8_t> gen_rgb(out_pixels * 3u);
    for (std::size_t p = 0; p < out_pixels; ++p) {
      for (int c = 0; c < 3; ++c) {
        const double v = static_cast<double>(rgba[static_cast<std::size_t>(c) * out_pixels + p]) * 255.0;
        const long q = std::lround(v);
        gen_rgb[p * 3u + static_cast<std::size_t>(c)] =
            static_cast<std::uint8_t>(std::clamp<long>(q, 0, 255));
      }
    }
    if (out_w == width && out_h == height) {
      res.frames = std::move(gen_rgb);
    } else {
      const int x0 = (out_w - width) / 2;
      const int y0 = (out_h - height) / 2;
      res.frames.resize(static_cast<std::size_t>(width) * std::size_t(height) * 3u);
      for (int y = 0; y < height; ++y) {
        const std::uint8_t* src = gen_rgb.data() + (static_cast<std::size_t>(y0 + y) * out_w + x0) * 3u;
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
    if (stream) (void)cudaStreamSynchronize(stream);
  }

  void release_vram(cudaStream_t stream) noexcept override { (void)stream; }

 private:
  engine::RenderResult render_edit(const tela_inputs& in, const std::vector<tela_picture>& refs,
                                   const std::string& prompt, double cfg, bool use_cfg, cudaStream_t stream,
                                   tela_progress_fn fn, void* ctx) {
    std::vector<EditRefImage> resized = prepare_ref_images(refs, opts_.resolution);
    if (resized.empty()) throw std::runtime_error("qwen_image21: edit requires at least one reference image");
    const bool explicit_size = in.width > 0 && in.height > 0;
    const int width = explicit_size ? in.width : resized[0].w;
    const int height = explicit_size ? in.height : resized[0].h;
    if (width < 16 || height < 16 || width > 4096 || height > 4096) {
      throw parse::ValidationError("qwen_image21: target width and height must be in [16, 4096]", "width");
    }
    const int gen_w = ((width + k_spatial_patch - 1) / k_spatial_patch) * k_spatial_patch;
    const int gen_h = ((height + k_spatial_patch - 1) / k_spatial_patch) * k_spatial_patch;
    const int grid_w = gen_w / k_spatial_patch;
    const int grid_h = gen_h / k_spatial_patch;
    const std::size_t latent_elems = std::size_t(k_latent_channels) * grid_h * grid_w;
    const int steps = opts_.steps;

    engine::ProgressMeta pm{};
    pm.gpu_name = nullptr;
    pm.quant = "INT8";
    pm.cc = cc_;
    pm.resident_blocks = k_dit_layers;
    pm.total_blocks = k_dit_layers;
    pm.vram_budget = budget_;

    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, steps, 0, k_dit_layers, width, height, 1, pm);

    engine::RenderResult res;
    res.width = width;
    res.height = height;
    res.frame_count = 1;
    res.fps = 0.f;

    const auto t_enc0 = Clock::now();
    gpu::DeviceGuard dg(device_);

    // 1) Encode each resized reference through the VAE encoder, then normalize
    // each channel in float32 exactly like the Comfy edit conditioning path.
    std::vector<RefLatent> ref_latents;
    ref_latents.reserve(resized.size());
    {
      Safetensors vae_st(vae_path_);
      VaeEncoder vae;
      vae.load(vae_st, stream);
      check_cuda(cudaStreamSynchronize(stream), "VAE encoder load sync");
      for (const EditRefImage& ref : resized) {
        std::vector<float> mu;
        vae.encode_mu_f32(ref.rgb.data(), ref.h, ref.w, mu, stream);
        const int lh = ref.h / k_spatial_patch;
        const int lw = ref.w / k_spatial_patch;
        const std::size_t hw = std::size_t(lh) * lw;
        if (mu.size() != std::size_t(k_latent_channels) * hw) {
          throw std::runtime_error("qwen_image21: VAE encoder returned an unexpected reference size");
        }
        RefLatent latent;
        latent.h = lh;
        latent.w = lw;
        latent.normalized_chw.resize(mu.size());
        for (std::size_t c = 0; c < std::size_t(k_latent_channels); ++c) {
          const float mean = k_latent_mean[c];
          const float std = k_latent_std[c];
          const float* src = mu.data() + c * hw;
          float* dst = latent.normalized_chw.data() + c * hw;
          for (std::size_t p = 0; p < hw; ++p) dst[p] = (src[p] - mean) / std;
        }
        ref_latents.push_back(std::move(latent));
      }
      check_cuda(cudaStreamSynchronize(stream), "VAE encoder sync");
    }

    // 2) Tokenize/edit-plan both prompts and run the Qwen3-VL text encoder with
    // the reference images as float-picture vision inputs, then free it.
    const seppia::text::Tokenizer tok = tokenizer_io::load(tok_path_);
    const EditTextPlan pos_plan = build_edit_text_plan(tok, prompt, resized);
    std::vector<__nv_bfloat16> pos_ctx;
    std::vector<__nv_bfloat16> neg_ctx;
    int n_pos = 0;
    int n_neg = 0;
    EditTextPlan neg_plan;
    if (use_cfg) {
      const std::string neg_prompt = in.prompt_neg ? in.prompt_neg : "";
      neg_plan = build_edit_text_plan(tok, neg_prompt, resized);
    }
    {
      text_encoder::OpenOptions topts{};
      topts.precision = text_encoder::WeightPrecision::int8;
      topts.allow_pin = false;
      topts.load_vision = !pos_plan.pictures.empty() || (use_cfg && !neg_plan.pictures.empty());
      topts.bf16_residual = true;
      if (budget_ > 0) topts.vram_budget_bytes = budget_;
      auto enc = text_encoder::open(te_path_, tok_path_, topts);
      auto encode_plan = [&](const EditTextPlan& plan) {
        text_encoder::TokenBatch batch{};
        batch.ids = plan.ids;
        batch.positions = plan.positions;
        batch.pictures = plan.pictures;
        batch.grids = plan.grids;
        std::vector<std::pair<int, int>> vision_bounds;
        vision_bounds.reserve(plan.spans.size());
        for (const auto& [start, count] : plan.spans) vision_bounds.emplace_back(start, start + count);
        batch.vision_spans = vision_bounds;
        batch.apply_final_norm = false;
        const std::vector<__nv_bfloat16> full = text_encoder::encode(*enc, batch, stream);
        if (full.size() != plan.ids.size() * k_text_hidden) {
          throw std::runtime_error("qwen_image21: edit text encoder returned an unexpected tensor shape");
        }
        std::vector<__nv_bfloat16> out(static_cast<std::size_t>(plan.context_rows) * k_text_hidden);
        std::size_t dst_row = 0;
        for (std::size_t r = 0; r < plan.ids.size(); ++r) {
          if (!plan.keep[r]) continue;
          std::memcpy(out.data() + dst_row * k_text_hidden, full.data() + r * k_text_hidden,
                      std::size_t(k_text_hidden) * sizeof(__nv_bfloat16));
          ++dst_row;
        }
        return out;
      };
      pos_ctx = encode_plan(pos_plan);
      n_pos = pos_plan.context_rows;
      if (use_cfg) {
        neg_ctx = encode_plan(neg_plan);
        n_neg = neg_plan.context_rows;
      }
      check_cuda(cudaStreamSynchronize(stream), "edit text encode sync");
      text_encoder::release_scratch(*enc);
      text_encoder::release_vram(*enc);
      enc.reset();
      check_cuda(cudaStreamSynchronize(stream), "edit text release sync");
    }

    // 3) Load DiT, prepare edit contexts/segments, sample, then release DiT before VAE.
    DevBuffer vae_latent;
    {
      Safetensors dit_st(ckpt_path_);
      auto dit = std::make_unique<Dit>();
      dit->load(dit_st, stream);
      check_cuda(cudaStreamSynchronize(stream), "DiT load sync");

      DevBuffer pos_dev;
      DevBuffer neg_dev;
      pos_dev.allocate(pos_ctx.size() * sizeof(__nv_bfloat16), "positive context");
      check_cuda(cudaMemcpyAsync(pos_dev.data<__nv_bfloat16>(), pos_ctx.data(),
                                 pos_ctx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream),
                 "positive context upload");
      if (use_cfg) {
        neg_dev.allocate(neg_ctx.size() * sizeof(__nv_bfloat16), "negative context");
        check_cuda(cudaMemcpyAsync(neg_dev.data<__nv_bfloat16>(), neg_ctx.data(),
                                   neg_ctx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream),
                   "negative context upload");
      }
      PreparedContext pos_prep;
      PreparedContext neg_prep;
      dit->prepare_edit(pos_dev.data<__nv_bfloat16>(), n_pos, ref_latents, pos_plan.slots, grid_h, grid_w, pos_prep,
                        stream);
      if (use_cfg) {
        dit->prepare_edit(neg_dev.data<__nv_bfloat16>(), n_neg, ref_latents, neg_plan.slots, grid_h, grid_w,
                          neg_prep, stream);
      }
      check_cuda(cudaStreamSynchronize(stream), "DiT edit prepare sync");

      res.encode_ms = elapsed_ms(t_enc0);
      pm.encode_ms = res.encode_ms;
      emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, steps, 0, k_dit_layers, width, height, 1, pm);
      emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, steps, 0, k_dit_layers, width, height, 1, pm);

      const std::vector<float> sigmas = simple_flux_sigmas(steps, opts_.shift);
      if (sigmas.size() != static_cast<std::size_t>(steps) + 1u) {
        throw std::runtime_error("qwen_image21: invalid sigma schedule");
      }
      DevBuffer latent_f32;
      DevBuffer cond_vel;
      DevBuffer uncond_vel;
      latent_f32.allocate(latent_elems * sizeof(float), "qwen latent");
      cond_vel.allocate(latent_elems * sizeof(float), "qwen cond velocity");
      if (use_cfg) uncond_vel.allocate(latent_elems * sizeof(float), "qwen uncond velocity");
      kern::fill_normal_f32(latent_f32.data<float>(), latent_elems, in.seed, stream);

      const auto t_sample0 = Clock::now();
      res.step_ms.reserve(static_cast<std::size_t>(steps));
      for (int i = 0; i < steps; ++i) {
        const auto t_step0 = Clock::now();
        const float sigma = sigmas[static_cast<std::size_t>(i)];
        const float next_sigma = sigmas[static_cast<std::size_t>(i) + 1u];
        dit->predict(latent_f32.data<float>(), static_cast<double>(sigma), pos_prep, -1, cond_vel.data<float>(),
                     stream);
        if (use_cfg) {
          dit->predict(latent_f32.data<float>(), static_cast<double>(sigma), neg_prep, -1,
                       uncond_vel.data<float>(), stream);
          kern::euler_update_cfg_f32(latent_f32.data<float>(), cond_vel.data<float>(), uncond_vel.data<float>(),
                                     sigma, next_sigma, static_cast<float>(cfg), latent_elems, stream);
        } else {
          kern::euler_update_f32(latent_f32.data<float>(), cond_vel.data<float>(), sigma, next_sigma, latent_elems,
                                 stream);
        }
        check_cuda(cudaGetLastError(), "qwen edit sample");
        check_cuda(cudaStreamSynchronize(stream), "qwen edit sample sync");
        const double step_ms = elapsed_ms(t_step0);
        res.step_ms.push_back(step_ms);
        pm.stage_ms = step_ms;
        emit_progress(fn, ctx, TELA_STAGE_STEP_X0, i, steps, k_dit_layers, k_dit_layers, width, height, 1, pm);
      }
      res.sample_ms = elapsed_ms(t_sample0);
      pm.dit_ms = res.sample_ms;

      std::vector<float> norm_host(latent_elems);
      check_cuda(cudaMemcpyAsync(norm_host.data(), latent_f32.data<float>(), latent_elems * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream),
                 "edit latent download");
      check_cuda(cudaStreamSynchronize(stream), "edit latent download sync");
      const std::size_t hw = std::size_t(grid_h) * std::size_t(grid_w);
      std::vector<float> denorm_host(latent_elems);
      for (std::size_t c = 0; c < std::size_t(k_latent_channels); ++c) {
        const float mean = k_latent_mean[c];
        const float std = k_latent_std[c];
        const float* src = norm_host.data() + c * hw;
        float* dst = denorm_host.data() + c * hw;
        for (std::size_t p = 0; p < hw; ++p) dst[p] = src[p] * std + mean;
      }
      vae_latent.allocate(latent_elems * sizeof(float), "vae latent");
      check_cuda(cudaMemcpyAsync(vae_latent.data<float>(), denorm_host.data(), latent_elems * sizeof(float),
                                 cudaMemcpyHostToDevice, stream),
                 "edit vae latent upload");
      check_cuda(cudaStreamSynchronize(stream), "edit vae latent upload sync");

      pos_prep.reset();
      neg_prep.reset();
      pos_dev.reset();
      neg_dev.reset();
      latent_f32.reset();
      cond_vel.reset();
      uncond_vel.reset();
      dit.reset();
      check_cuda(cudaStreamSynchronize(stream), "edit pre-vae sync");
    }

    // 4) Decode the edited latent, then crop/convert to RGB.
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, steps, steps, 0, k_dit_layers, width, height, 1, pm);
    const auto t_dec0 = Clock::now();
    std::vector<float> rgba;
    {
      Safetensors vae_st(vae_path_);
      VaeDecoder vae;
      vae.load(vae_st, stream);
      check_cuda(cudaStreamSynchronize(stream), "VAE load sync");
      vae.decode_rgba_f32(vae_latent.data<float>(), grid_h, grid_w, rgba, stream);
      check_cuda(cudaStreamSynchronize(stream), "VAE decode sync");
    }
    const int out_w = grid_w * k_spatial_patch;
    const int out_h = grid_h * k_spatial_patch;
    const std::size_t out_pixels = std::size_t(out_h) * std::size_t(out_w);
    if (rgba.size() != out_pixels * 4u) {
      throw std::runtime_error("qwen_image21: VAE decoder returned an unexpected frame size");
    }
    std::vector<std::uint8_t> gen_rgb(out_pixels * 3u);
    for (std::size_t p = 0; p < out_pixels; ++p) {
      for (int c = 0; c < 3; ++c) {
        const double v = static_cast<double>(rgba[static_cast<std::size_t>(c) * out_pixels + p]) * 255.0;
        const long q = std::lround(v);
        gen_rgb[p * 3u + static_cast<std::size_t>(c)] =
            static_cast<std::uint8_t>(std::clamp<long>(q, 0, 255));
      }
    }
    if (out_w == width && out_h == height) {
      res.frames = std::move(gen_rgb);
    } else {
      const int x0 = (out_w - width) / 2;
      const int y0 = (out_h - height) / 2;
      res.frames.resize(static_cast<std::size_t>(width) * std::size_t(height) * 3u);
      for (int y = 0; y < height; ++y) {
        const std::uint8_t* src = gen_rgb.data() + (static_cast<std::size_t>(y0 + y) * out_w + x0) * 3u;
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

  int device_ = 0;
  int cc_ = 0;
  bool configured_ = false;
  std::size_t budget_ = 0;
  Options opts_{};
  fs::path ckpt_path_;
  fs::path te_path_;
  fs::path tok_path_;
  fs::path vae_path_;
};

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<QwenImage21Pipeline>(); }

}  // namespace

engine::Family family() {
  engine::Family f{};
  f.name = "qwen_image21";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = &create_pipeline;
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}  // namespace tela::models::qwen_image21
