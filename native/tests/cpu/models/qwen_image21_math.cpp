#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/math.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace tela;

namespace {
#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)

float bf16_to_float(const __nv_bfloat16& v) { return __bfloat162float(v); }

std::vector<float> euler_step(const float* x, const float* velocity, std::size_t count, float sigma, float next_sigma) {
  if (!x || !velocity) throw std::invalid_argument("euler_step: null buffer");
  std::vector<float> out(count);
  if (sigma == 0.0f) {
    std::copy(x, x + count, out.begin());
    return out;
  }
  const float dt = next_sigma - sigma;
  for (std::size_t i = 0; i < count; ++i) {
    const float denoised = x[i] - velocity[i] * sigma;
    const float d = (x[i] - denoised) / sigma;
    out[i] = x[i] + d * dt;
  }
  return out;
}
}

int main() {
  return check::run("qwen_image21_math", [] {
    using namespace models::qwen_image21;
    CHECK(format_prompt("hello") ==
          "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
          "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
    CHECK(format_prompt("") ==
          "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
          "<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n");
    const std::string raw = "<|im_start|>user\nraw<|im_end|>\n";
    CHECK(format_prompt(raw) == raw);
    CHECK(find_assistant_cut({151644, 1, 2, 151644, 3}) == 3);
    CHECK(find_assistant_cut({151644, 1}) == -1);

    const std::vector<float> sig = simple_flux_sigmas(4, k_default_shift);
    const float want_sig[5] = {1.0f, 0.8567571043968201f, 0.6659669280052185f, 0.39924493432044983f, 0.0f};
    CHECK(sig.size() == 5);
    for (int i = 0; i < 5; ++i) CHECK(sig[static_cast<std::size_t>(i)] == want_sig[i]);
    const float tb = flux_sigma_to_timestep(sig[1]);
    CHECK(tb == 0.85546875f);

    const char* ref_path = std::getenv("TELA_QWEN_IMAGE21_MATH_REF");
    if (ref_path && *ref_path) {
      Safetensors ref{ref_path};
      const auto ref_sig = read_as<float>(ref, "sigmas4");
      CHECK(ref_sig.size() == sig.size());
      for (std::size_t i = 0; i < sig.size(); ++i) CHECK(sig[i] == ref_sig[i]);
      const auto ref_t = check::read<__nv_bfloat16>(ref, "timestep_value");
      CHECK(ref_t.size() == 1);
      CHECK(tb == bf16_to_float(ref_t[0]));
      const auto ref_emb = check::read<__nv_bfloat16>(ref, "timestep_embedding");
      const std::vector<float> emb = flux_timestep_embedding(tb, k_timestep_dim);
      CHECK(ref_emb.size() == emb.size());
      double num = 0.0, den = 0.0, max_abs = 0.0;
      int mismatches = 0;
      for (std::size_t i = 0; i < emb.size(); ++i) {
        const float want = bf16_to_float(ref_emb[i]);
        const float got = bf16_round_value(emb[i]);
        const double diff = static_cast<double>(got) - static_cast<double>(want);
        num += diff * diff;
        den += static_cast<double>(want) * static_cast<double>(want);
        max_abs = std::max(max_abs, std::abs(diff));
        if (got != want) ++mismatches;
      }
      std::printf("qwen_image21_math timestep embedding: rel_l2=%.8f max_abs=%.8f bf16_mismatches=%d\n",
                  std::sqrt(num / (den + 1e-30)), max_abs, mismatches);

      const auto ref_cos = read_as<float>(ref, "rope_cos");
      const auto ref_sin = read_as<float>(ref, "rope_sin");
      std::vector<float> cos_out, sin_out;
      build_t2i_rope(51, 16, 16, cos_out, sin_out);
      CHECK(cos_out.size() == ref_cos.size());
      CHECK(sin_out.size() == ref_sin.size());
      double cnum = 0.0, cden = 0.0, cabs = 0.0, snum = 0.0, sden = 0.0, sabs = 0.0;
      for (std::size_t i = 0; i < cos_out.size(); ++i) {
        const double dc = static_cast<double>(cos_out[i]) - ref_cos[i];
        const double ds = static_cast<double>(sin_out[i]) - ref_sin[i];
        cnum += dc * dc;
        cden += static_cast<double>(ref_cos[i]) * ref_cos[i];
        cabs = std::max(cabs, std::abs(dc));
        snum += ds * ds;
        sden += static_cast<double>(ref_sin[i]) * ref_sin[i];
        sabs = std::max(sabs, std::abs(ds));
      }
      std::printf("qwen_image21_math rope: cos rel_l2=%.3e max_abs=%.3e sin rel_l2=%.3e max_abs=%.3e\n",
                  std::sqrt(cnum / (cden + 1e-30)), cabs, std::sqrt(snum / (sden + 1e-30)), sabs);
      CHECK(cabs < 1e-4 && sabs < 1e-4);
    } else {
      std::printf("qwen_image21_math: reference tables skipped (set TELA_QWEN_IMAGE21_MATH_REF)\n");
    }

    std::vector<float> norm(k_latent_channels), denorm(k_latent_channels);
    for (int c = 0; c < k_latent_channels; ++c) {
      norm[static_cast<std::size_t>(c)] = 0.25f + 0.01f * static_cast<float>(c);
      denorm[static_cast<std::size_t>(c)] =
          norm[static_cast<std::size_t>(c)] * k_latent_std[c] + k_latent_mean[c];
    }
    const auto rt = normalize_latent(denorm.data(), k_latent_channels);
    for (int c = 0; c < k_latent_channels; ++c)
      CHECK(std::fabs(rt[static_cast<std::size_t>(c)] - norm[static_cast<std::size_t>(c)]) < 1e-5f);
    const float x[3] = {1.0f, 2.0f, 3.0f};
    const float v[3] = {0.5f, -1.0f, 0.25f};
    const auto y = euler_step(x, v, 3, 0.75f, 0.5f);
    const float dt = 0.5f - 0.75f;
    for (int i = 0; i < 3; ++i) {
      const float denoised = x[i] - v[i] * 0.75f;
      const float d = (x[i] - denoised) / 0.75f;
      CHECK(std::fabs(y[static_cast<std::size_t>(i)] - (x[i] + d * dt)) < 1e-6f);
    }
  });
}
