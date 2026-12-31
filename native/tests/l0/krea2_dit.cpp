#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/krea2/dit.h"
#include "models/krea2/kernels/krea2_kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

using namespace tela;

namespace {

#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)

const char* env_or(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v && *v ? v : fallback;
}

double rel_l2(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = __bfloat162float(a[i]);
    const double y = __bfloat162float(b[i]);
    num += (x - y) * (x - y);
    den += y * y;
  }
  return std::sqrt(num / (den + 1e-30));
}

}

int main() {
  return check::run("krea2_dit", [] {
    const std::filesystem::path assets = env_or("TELA_KREA2_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_KREA2_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("krea2_dit: skip (set TELA_KREA2_ASSETS and TELA_KREA2_STAGES)\n");
      return;
    }
    auto checkpoint = std::make_shared<Safetensors>(
        assets / "diffusion_models/krea2/Krea2-kreamania_v3_int8.safetensors");
    tela::models::krea2::Dit dit;
    dit.load(checkpoint);

    Safetensors stages{stages_path};
    const auto text = check::read<__nv_bfloat16>(stages, "encoder.positive");
    const auto noise = check::read<__nv_bfloat16>(stages, "noise");
    const auto expected = check::read<__nv_bfloat16>(stages, "step.01.conditional");
    const TensorView& sig_tv = stages.at("sigmas");
    CHECK(sig_tv.dtype == Dtype::f64);
    std::vector<double> sigv(sig_tv.bytes / sizeof(double));
    {
      const ByteSource bs = stages.slice(sig_tv);
      std::memcpy(sigv.data(), bs.ptr(), bs.bytes);
    }
    const int text_rows = 48;
    const int grid = 32;
    const int steps = 8;
    CHECK(text.size() == std::size_t(text_rows) * 12 * 2560);
    CHECK(noise.size() == std::size_t(grid) * grid * 64);
    CHECK(expected.size() == noise.size());
    CHECK(sigv.size() == std::size_t(steps) + 1u);

    __nv_bfloat16* text_d = nullptr;
    __nv_bfloat16* noise_d = nullptr;
    __nv_bfloat16* vel_d = nullptr;
    CHECK(cudaMalloc(&text_d, text.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&noise_d, noise.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&vel_d, expected.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMemcpy(text_d, text.data(), text.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(noise_d, noise.data(), noise.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
          cudaSuccess);

    std::vector<__nv_bfloat16> got(expected.size());
    std::vector<__nv_bfloat16> latent(got.size());
    double step1_err = 0.0;
    for (int i = 0; i < steps; ++i) {
      dit.forward(text_d, text_rows, noise_d, grid, grid, static_cast<float>(sigv[static_cast<std::size_t>(i)]),
                  vel_d, nullptr);
      CHECK(cudaGetLastError() == cudaSuccess);
      CHECK(cudaDeviceSynchronize() == cudaSuccess);
      CHECK(cudaMemcpy(got.data(), vel_d, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
      const auto want_cond = check::read<__nv_bfloat16>(stages, std::format("step.{:02d}.conditional", i + 1));
      const double cond_err = rel_l2(got, want_cond);
      std::printf("krea2_dit step%d conditional relative L2: %.6f\n", i + 1, cond_err);
      if (i == 0) step1_err = cond_err;
      CHECK(cond_err < (i == 0 ? 0.16 : 0.30));

      const float dt = static_cast<float>(sigv[static_cast<std::size_t>(i) + 1u] -
                                          sigv[static_cast<std::size_t>(i)]);
      tela::models::krea2::kern::euler_update_bf16(noise_d, vel_d, dt, noise.size(), nullptr);
      CHECK(cudaDeviceSynchronize() == cudaSuccess);
      CHECK(cudaMemcpy(latent.data(), noise_d, noise.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
      const auto want_latent = check::read<__nv_bfloat16>(stages, std::format("step.{:02d}.latent", i + 1));
      const double latent_err = rel_l2(latent, want_latent);
      std::printf("krea2_dit step%d latent relative L2: %.6f\n", i + 1, latent_err);
      CHECK(latent_err < 0.30);
    }
    cudaFree(text_d);
    cudaFree(noise_d);
    cudaFree(vel_d);

    std::printf("krea2_dit ok (step1 conditional relative L2: %.6f)\n", step1_err);
  });
}
