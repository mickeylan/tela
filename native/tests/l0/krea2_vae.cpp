#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/krea2/vae.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <vector>

using namespace tela;

namespace {

#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)

const char* env_or(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v && *v ? v : fallback;
}

}

int main() {
  return check::run("krea2_vae", [] {
    const std::filesystem::path assets = env_or("TELA_KREA2_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_KREA2_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("krea2_vae: skip (set TELA_KREA2_ASSETS and TELA_KREA2_STAGES)\n");
      return;
    }
    auto checkpoint = std::make_shared<Safetensors>(assets / "vae/krea2/krea2RealVae_v10.safetensors");
    tela::models::krea2::VaeDecoder dec(checkpoint, nullptr);
    Safetensors stages{stages_path};
    const auto chw = read_as<float>(stages, "vae_input");
    const auto ref_chw = read_as<float>(stages, "vae_rgb");
    const int lat = 64, out = 512;
    CHECK(chw.size() == std::size_t(16) * lat * lat);
    CHECK(ref_chw.size() == std::size_t(3) * out * out);

    std::vector<float> nhwc(std::size_t(lat) * lat * 16);
    for (int c = 0; c < 16; ++c)
      for (int y = 0; y < lat; ++y)
        for (int x = 0; x < lat; ++x)
          nhwc[(std::size_t(y) * lat + x) * 16 + c] = chw[(std::size_t(c) * lat + y) * lat + x];

    std::vector<float> got;
    const auto rgb = dec.decode_nhwc(nhwc.data(), lat, lat, nullptr, &got);
    CHECK(got.size() == std::size_t(out) * out * 3);
    CHECK(rgb.size() == got.size());

    double num = 0.0, den = 0.0, maxd = 0.0;
    long long mismatch = 0, max_byte = 0;
    for (int y = 0; y < out; ++y) {
      for (int x = 0; x < out; ++x) {
        for (int c = 0; c < 3; ++c) {
          const std::size_t i = (std::size_t(y) * out + x) * 3 + c;
          const double r = ref_chw[(std::size_t(c) * out + y) * out + x];
          const double g = got[i];
          const double d = g - r;
          num += d * d;
          den += r * r;
          maxd = std::max(maxd, std::abs(d));
          const int rb = static_cast<int>(std::nearbyint((std::min(1.0, std::max(-1.0, r)) + 1.0) * 127.5));
          const int gb = static_cast<int>(rgb[i]);
          const int bd = std::abs(rb - gb);
          if (bd != 0) ++mismatch;
          if (bd > max_byte) max_byte = bd;
        }
      }
    }
    const double rel = std::sqrt(num / (den + 1e-30));
    std::printf("krea2_vae rel_l2=%.6f max_abs=%.6f byte_mismatch=%lld max_byte_diff=%lld\n", rel, maxd, mismatch,
                max_byte);
    CHECK(rel < 0.02);
  });
}
