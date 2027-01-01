#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/dit.h"
#include "models/qwen_image21/math.h"
#include "models/qwen_image21/vae.h"
#include "models/common/tokenizer_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace tela;

namespace {
#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)
const char* env_or(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v && *v ? v : fallback;
}
std::vector<std::int64_t> read_i64(Safetensors& st, const char* name) {
  const TensorView& tv = st.at(name);
  CHECK(tv.dtype == Dtype::i64);
  const ByteSource bs = st.slice(tv);
  const std::int64_t* p = reinterpret_cast<const std::int64_t*>(bs.ptr());
  return std::vector<std::int64_t>(p, p + tv.bytes / sizeof(std::int64_t));
}
std::vector<std::uint8_t> read_u8(Safetensors& st, const char* name) {
  const TensorView& tv = st.at(name);
  const ByteSource bs = st.slice(tv);
  const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(bs.ptr());
  return std::vector<std::uint8_t>(p, p + tv.bytes);
}
double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    num += (x - y) * (x - y);
    den += y * y;
  }
  return std::sqrt(num / (den + 1e-30));
}
double rel_l2_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = __bfloat162float(a[i]);
    const double y = __bfloat162float(b[i]);
    num += (x - y) * (x - y);
    den += y * y;
  }
  return std::sqrt(num / (den + 1e-30));
}

struct EditPlan {
  std::vector<std::int32_t> raw;
  std::vector<std::int32_t> ids;
  std::vector<std::pair<int, int>> spans;
  std::vector<float> positions;
  std::vector<std::uint8_t> keep;
  std::vector<int> slots;
  int cut = 0;
};

EditPlan build_plan(const seppia::text::Tokenizer& tok, const std::string& prompt, int grid_h, int grid_w) {
  EditPlan p;
  const std::string full = models::qwen_image21::format_edit_prompt(prompt, 1);
  p.raw = tok.encode(full, true);
  const int count = (grid_h / 2) * (grid_w / 2);
  CHECK(count > 0);
  for (std::int32_t id : p.raw) {
    if (id == models::qwen_image21::k_image_pad_id && p.spans.empty()) {
      const int start = static_cast<int>(p.ids.size());
      p.ids.insert(p.ids.end(), static_cast<std::size_t>(count), 0);
      p.spans.emplace_back(start, count);
    } else {
      p.ids.push_back(id);
    }
  }
  text_encoder::Tokens layout;
  layout.ids = p.ids;
  layout.grids.push_back(text_encoder::Grid{grid_h, grid_w});
  text_encoder::fill_positions(layout, p.spans, 0, 0, 2);
  p.positions = std::move(layout.positions);
  p.keep.assign(p.ids.size(), 1);
  std::vector<int> starts;
  for (int r = 0; r < static_cast<int>(p.ids.size()); ++r) {
    if (p.ids[static_cast<std::size_t>(r)] == models::qwen_image21::k_im_start_id) starts.push_back(r);
  }
  p.cut = starts.size() > 1 ? starts[1] : 0;
  for (int r = 0; r < p.cut; ++r) p.keep[static_cast<std::size_t>(r)] = 0;
  for (const auto& span : p.spans) {
    for (int r = span.first; r < span.first + span.second; ++r) p.keep[static_cast<std::size_t>(r)] = 0;
    int slot = 0;
    for (int r = 0; r < span.first; ++r) slot += p.keep[static_cast<std::size_t>(r)];
    p.slots.push_back(slot);
  }
  return p;
}

void check_plan(const EditPlan& got, Safetensors& ref, const char* prefix) {
  auto key = [&](const char* k) { return std::string(prefix) + "." + k; };
  const auto raw = read_i64(ref, key("raw_ids").c_str());
  const auto ids = read_i64(ref, key("ids").c_str());
  const auto keep = read_u8(ref, key("keep").c_str());
  const auto cut = read_i64(ref, key("cut").c_str());
  const auto slots = read_i64(ref, key("slots").c_str());
  const auto span_start = read_i64(ref, key("span_start").c_str());
  const auto span_size = read_i64(ref, key("span_size").c_str());
  CHECK(got.raw.size() == raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) CHECK(got.raw[i] == static_cast<std::int32_t>(raw[i]));
  CHECK(got.ids.size() == ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) CHECK(got.ids[i] == static_cast<std::int32_t>(ids[i]));
  CHECK(got.keep == keep);
  CHECK(got.cut == static_cast<int>(cut[0]));
  CHECK(got.spans.size() == 1 && got.spans[0].first == span_start[0] &&
        got.spans[0].second == span_size[0]);
  CHECK(got.slots.size() == slots.size());
  for (std::size_t i = 0; i < slots.size(); ++i) CHECK(got.slots[i] == static_cast<int>(slots[i]));
  const auto want_pos = check::read<float>(ref, key("positions").c_str());
  CHECK(want_pos.size() == got.positions.size());
  double max_pos_diff = 0.0;
  for (std::size_t i = 0; i < want_pos.size(); ++i)
    max_pos_diff = std::max(max_pos_diff, std::fabs(double(want_pos[i]) - double(got.positions[i])));
  std::printf("qwen_image21_edit %s plan: ids=%zu cut=%d span=%d+%d slot=%d kept=%d pos_max_abs=%.6g\n",
              prefix, got.ids.size(), got.cut, got.spans[0].first, got.spans[0].second, got.slots[0],
              static_cast<int>(std::count(got.keep.begin(), got.keep.end(), std::uint8_t(1))), max_pos_diff);
  CHECK(max_pos_diff <= 1e-5);
}
}  // namespace

int main() {
  return check::run("qwen_image21_edit", [] {
    const std::filesystem::path assets = env_or("TELA_QWEN_IMAGE21_ASSETS", "");
    const std::filesystem::path edit_ref_path = env_or("TELA_QWEN_IMAGE21_EDIT_REF", "");
    if (assets.empty() || edit_ref_path.empty()) {
      std::printf("qwen_image21_edit: skip (set TELA_QWEN_IMAGE21_ASSETS and TELA_QWEN_IMAGE21_EDIT_REF)\n");
      return;
    }
    const char* tok_dir = env_or("TELA_QWEN_IMAGE21_TOKENIZER", "");
    CHECK(tok_dir[0] != '\0');
    Safetensors ref{edit_ref_path};
    const auto grid = read_i64(ref, "pos.grid");
    CHECK(grid.size() == 3 && grid[0] == 1);
    const int grid_h = static_cast<int>(grid[1]);
    const int grid_w = static_cast<int>(grid[2]);
    const auto hwc_shape = ref.at("ref_resized_hwc").shape;
    CHECK(hwc_shape.size() == 3 && hwc_shape[2] == 3);
    const int h = static_cast<int>(hwc_shape[0]);
    const int w = static_cast<int>(hwc_shape[1]);
    const auto pixels = check::read<float>(ref, "ref_resized_hwc");
    CHECK(pixels.size() == std::size_t(h) * w * 3);

    const std::string prompt =
        "Turn the picture into a soft watercolor painting. Keep the blue mug on the wooden windowsill.";
    const seppia::text::Tokenizer tok = tokenizer_io::load(tok_dir);
    const EditPlan pos_plan = build_plan(tok, prompt, grid_h, grid_w);
    const EditPlan neg_plan = build_plan(tok, "", grid_h, grid_w);
    check_plan(pos_plan, ref, "pos");
    check_plan(neg_plan, ref, "neg");

    const std::filesystem::path vae_path = assets / "vae/qwen-image2.1/qwen_image_2.1_vae_bf16.safetensors";
    {
      Safetensors vae_st{vae_path};
      models::qwen_image21::VaeEncoder vae;
      vae.load(vae_st, nullptr);
      std::vector<float> got_mu;
      vae.encode_mu_f32(pixels.data(), h, w, got_mu, nullptr);
      const auto want_mu = check::read<float>(ref, "ref_mu");
      CHECK(got_mu.size() == want_mu.size());
      double max_abs = 0.0;
      for (std::size_t i = 0; i < got_mu.size(); ++i)
        max_abs = std::max(max_abs, std::fabs(double(got_mu[i]) - double(want_mu[i])));
      const double err = rel_l2(got_mu, want_mu);
      std::printf("qwen_image21_edit vae encoder mu rel_l2=%.6f max_abs=%.6f\n", err, max_abs);
      CHECK(err < 0.01);

      CHECK(h > 16 || w > 16);
      std::vector<float> smaller_mu;
      vae.encode_mu_f32(pixels.data(), 16, 16, smaller_mu, nullptr);
      CHECK(smaller_mu.size() == models::qwen_image21::k_latent_channels);
      CHECK(std::all_of(smaller_mu.begin(), smaller_mu.end(), [](float value) { return std::isfinite(value); }));
    }

    const std::filesystem::path te_path =
        assets / "text_encoders/qwen-image2.1/qwen3vl_8b_int8_convrot.safetensors";
    text_encoder::OpenOptions opts{};
    opts.precision = text_encoder::WeightPrecision::int8;
    opts.allow_pin = false;
    opts.load_vision = true;
    opts.bf16_residual = true;
    auto enc = text_encoder::open(te_path, tok_dir, opts);
    text_encoder::Picture pic{};
    pic.rgb_f32 = pixels.data();
    pic.h = h;
    pic.w = w;
    text_encoder::Grid g{grid_h, grid_w};
    auto run = [&](const EditPlan& plan, const char* label) {
      text_encoder::TokenBatch batch{};
      batch.ids = plan.ids;
      batch.positions = plan.positions;
      batch.pictures = std::span<const text_encoder::Picture>(&pic, 1);
      batch.grids = std::span<const text_encoder::Grid>(&g, 1);
      std::vector<std::pair<int, int>> spans;
      for (const auto& [start, count] : plan.spans) spans.emplace_back(start, start + count);
      batch.vision_spans = spans;
      batch.apply_final_norm = false;
      const std::vector<__nv_bfloat16> full = text_encoder::encode(*enc, batch, nullptr);
      CHECK(full.size() == plan.ids.size() * 4096);
      std::vector<__nv_bfloat16> got;
      for (std::size_t r = 0; r < plan.ids.size(); ++r) {
        if (!plan.keep[r]) continue;
        got.insert(got.end(), full.begin() + r * 4096, full.begin() + (r + 1) * 4096);
      }
      const auto want = check::read<__nv_bfloat16>(ref, std::string("edit_context.") + label);
      CHECK(got.size() == want.size());
      const double err = rel_l2_bf16(got, want);
      double got_rms = 0.0, want_rms = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = __bfloat162float(got[i]), b = __bfloat162float(want[i]);
        got_rms += a * a;
        want_rms += b * b;
      }
      got_rms = std::sqrt(got_rms / std::max<std::size_t>(1, got.size()));
      want_rms = std::sqrt(want_rms / std::max<std::size_t>(1, want.size()));
      std::printf("qwen_image21_edit context %s: rows=%zu rel_l2=%.6f got_rms=%.4f want_rms=%.4f\n",
                  label, got.size() / 4096, err, got_rms, want_rms);
      CHECK(err < 0.15);
    };
    run(pos_plan, "positive");
    run(neg_plan, "negative");
    text_encoder::release_scratch(*enc);
    text_encoder::release_vram(*enc);
    enc.reset();

    const std::filesystem::path dit_ref_path =
        env_or("TELA_QWEN_IMAGE21_EDIT_DIT_REF",
               (edit_ref_path.parent_path() / "edit-dit-256.safetensors").string().c_str());
    if (std::filesystem::is_regular_file(dit_ref_path)) {
      Safetensors dit_ref{dit_ref_path};
      const auto ref_mu = check::read<float>(ref, "ref_mu");
      const auto ref_latent_shape = ref.at("ref_latent_bf16").shape;
      CHECK(ref_latent_shape.size() == 3 && ref_latent_shape[0] == models::qwen_image21::k_latent_channels);
      const int lh = static_cast<int>(ref_latent_shape[1]);
      const int lw = static_cast<int>(ref_latent_shape[2]);
      CHECK(ref_mu.size() == std::size_t(models::qwen_image21::k_latent_channels) * lh * lw);
      const auto ref_latent_want = check::read<__nv_bfloat16>(ref, "ref_latent_bf16");
      std::vector<float> normalized(ref_mu.size());
      const std::size_t hw = std::size_t(lh) * lw;
      for (std::size_t c = 0; c < std::size_t(models::qwen_image21::k_latent_channels); ++c) {
        const float mean = models::qwen_image21::k_latent_mean[c];
        const float std = models::qwen_image21::k_latent_std[c];
        for (std::size_t p = 0; p < hw; ++p) {
          normalized[c * hw + p] =
              models::qwen_image21::bf16_round_value((ref_mu[c * hw + p] - mean) / std);
        }
      }
      double latent_diff = 0.0;
      for (std::size_t i = 0; i < normalized.size(); ++i)
        latent_diff = std::max(latent_diff, std::fabs(double(normalized[i]) -
                                                      double(__bfloat162float(ref_latent_want[i]))));
      std::printf("qwen_image21_edit normalized ref latent max_abs=%.6g\n", latent_diff);
      CHECK(latent_diff <= 1e-6);

      const auto noise = check::read<float>(dit_ref, "noise");
      const auto image_slots_ref = read_i64(dit_ref, "image_slots");
      CHECK(!image_slots_ref.empty());
      const std::size_t latent_elems = std::size_t(models::qwen_image21::k_latent_channels) * grid_h * grid_w;
      CHECK(noise.size() == latent_elems);

      auto dit_ckpt = std::make_shared<Safetensors>(
          assets / "diffusion_models/qwen-image2.1/qwen_image_2.1_int8_convrot.safetensors");
      models::qwen_image21::Dit dit;
      dit.load(*dit_ckpt, nullptr);
      float* x_d = nullptr;
      float* vel_d = nullptr;
      CHECK(cudaMalloc(&x_d, latent_elems * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&vel_d, latent_elems * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemcpy(x_d, noise.data(), latent_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

      const std::vector<int> slots = {static_cast<int>(image_slots_ref[0])};
      const models::qwen_image21::RefLatent ref_latent{lh, lw, normalized};
      auto run_dit = [&](const char* label) {
        const std::string ctx_key = std::string("edit_context.") + label;
        const auto context = check::read<__nv_bfloat16>(ref, ctx_key.c_str());
        CHECK(context.size() % models::qwen_image21::k_context_dim == 0);
        const int n_text = static_cast<int>(context.size() / models::qwen_image21::k_context_dim);
        __nv_bfloat16* ctx_d = nullptr;
        CHECK(cudaMalloc(&ctx_d, context.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
        CHECK(cudaMemcpy(ctx_d, context.data(), context.size() * sizeof(__nv_bfloat16),
                         cudaMemcpyHostToDevice) == cudaSuccess);
        models::qwen_image21::PreparedContext prep;
        dit.prepare_edit(ctx_d, n_text, std::span<const models::qwen_image21::RefLatent>(&ref_latent, 1),
                         slots, grid_h, grid_w, prep, nullptr);
        CHECK(prep.n_text == n_text + lh * lw);
        CHECK(prep.image_tokens == grid_h * grid_w);
        CHECK(prep.tokens == n_text + lh * lw + grid_h * grid_w);
        dit.predict(x_d, 1.0, prep, -1, vel_d, nullptr);
        CHECK(cudaGetLastError() == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> got(latent_elems);
        CHECK(cudaMemcpy(got.data(), vel_d, latent_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaFree(ctx_d) == cudaSuccess);
        const std::string vel_key = std::string(label) + ".velocity_bf16";
        const auto want_b = check::read<__nv_bfloat16>(dit_ref, vel_key.c_str());
        CHECK(want_b.size() == latent_elems);
        std::vector<float> want(latent_elems);
        for (std::size_t i = 0; i < latent_elems; ++i) want[i] = __bfloat162float(want_b[i]);
        const double err = rel_l2(got, want);
        double rms = 0.0;
        for (float v : got) rms += double(v) * v;
        rms = std::sqrt(rms / static_cast<double>(latent_elems));
        std::printf("qwen_image21_edit dit %s: tokens=%d rel_l2=%.6f got_rms=%.6f\n", label, prep.tokens, err,
                    rms);
        CHECK(err < 0.05);
      };
      run_dit("positive");
      run_dit("negative");
      CHECK(cudaFree(x_d) == cudaSuccess);
      CHECK(cudaFree(vel_d) == cudaSuccess);
    } else {
      std::printf("qwen_image21_edit: no edit DiT reference at %s\n",
                  std::filesystem::path(dit_ref_path).string().c_str());
    }
    std::printf("qwen_image21_edit ok\n");
  });
}
