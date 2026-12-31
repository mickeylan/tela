#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/ideogram4/vae.h"
#include "models/moss_image/kernels/moss_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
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
  return check::run("moss_vae", [] {
    const std::filesystem::path assets = env_or("TELA_MOSS_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_MOSS_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("moss_vae: skip (set TELA_MOSS_ASSETS and TELA_MOSS_STAGES)\n");
      return;
    }
    auto vae_st = std::make_shared<Safetensors>(assets / "vae/moss/flux2-vae.safetensors");
    Safetensors stages{stages_path};
    const auto latent = read_as<float>(stages, "step.30.latent");
    const auto ref_input = read_as<float>(stages, "vae_input");
    const auto ref_rgb = read_as<float>(stages, "vae_rgb");
    const auto bn_mean = read_as<float>(*vae_st, "bn.running_mean");
    const auto bn_var = read_as<float>(*vae_st, "bn.running_var");
    constexpr int grid = 48;
    constexpr int lat2 = 96;
    constexpr int out = 768;
    CHECK(latent.size() == std::size_t(128) * grid * grid);
    CHECK(ref_input.size() == std::size_t(32) * lat2 * lat2);
    CHECK(ref_rgb.size() == std::size_t(3) * out * out);
    CHECK(bn_mean.size() == 128 && bn_var.size() == 128);

    float* latent_d = nullptr;
    float* mean_d = nullptr;
    float* var_d = nullptr;
    float* unpatch_d = nullptr;
    CHECK(cudaMalloc(&latent_d, latent.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&mean_d, bn_mean.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&var_d, bn_var.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&unpatch_d, ref_input.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(latent_d, latent.data(), latent.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(mean_d, bn_mean.data(), bn_mean.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(var_d, bn_var.data(), bn_var.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    models::moss_image::kern::vae_unpatchify(latent_d, mean_d, var_d, unpatch_d, grid, grid, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got_input(ref_input.size());
    CHECK(cudaMemcpy(got_input.data(), unpatch_d, got_input.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    double num = 0.0, den = 0.0, maxd = 0.0;
    for (std::size_t i = 0; i < got_input.size(); ++i) {
      const double d = static_cast<double>(got_input[i]) - static_cast<double>(ref_input[i]);
      num += d * d;
      den += static_cast<double>(ref_input[i]) * ref_input[i];
      maxd = std::max(maxd, std::abs(d));
    }
    const double unpatch_err = std::sqrt(num / (den + 1e-30));
    std::printf("moss_vae unpatchify rel_l2=%.7f max_abs=%.7f\n", unpatch_err, maxd);
    CHECK(unpatch_err < 1e-4);

    cudaFree(latent_d);
    cudaFree(mean_d);
    cudaFree(var_d);

    float* input_d = nullptr;
    CHECK(cudaMalloc(&input_d, ref_input.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(input_d, ref_input.data(), ref_input.size() * sizeof(float), cudaMemcpyHostToDevice) ==
          cudaSuccess);
    flux2_vae::AutoEncoder vae;
    vae.set_device(0);
    vae.load_decoder(*vae_st, nullptr);
    const std::vector<std::uint8_t> rgb = vae.decode_device(input_d, lat2, lat2, 0, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(rgb.size() == std::size_t(3) * out * out);
    cudaFree(input_d);
    cudaFree(unpatch_d);

    double dnum = 0.0, dden = 0.0, dmax = 0.0;
    long long mismatch = 0, max_byte = 0;
    for (int y = 0; y < out; ++y) {
      for (int x = 0; x < out; ++x) {
        for (int c = 0; c < 3; ++c) {
          const std::size_t ci = (static_cast<std::size_t>(c) * out + y) * out + x;
          const std::size_t gi = (static_cast<std::size_t>(y) * out + x) * 3 + c;
          const double r = static_cast<double>(ref_rgb[ci]);
          const double g = static_cast<double>(rgb[gi]) / 127.5 - 1.0;
          const double d = g - r;
          dnum += d * d;
          dden += r * r;
          dmax = std::max(dmax, std::abs(d));
          const int rb = static_cast<int>(std::nearbyint((std::min(1.0, std::max(-1.0, r)) + 1.0) * 127.5));
          const int bd = std::abs(rb - static_cast<int>(rgb[gi]));
          if (bd != 0) ++mismatch;
          if (bd > max_byte) max_byte = bd;
        }
      }
    }
    const double rel = std::sqrt(dnum / (dden + 1e-30));
    std::printf("moss_vae decode rel_l2=%.6f max_abs=%.6f byte_mismatch=%lld max_byte_diff=%lld\n", rel, dmax,
                mismatch, max_byte);
    CHECK(rel < 0.05);
  });
}
