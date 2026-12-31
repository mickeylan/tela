#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/dit.h"
#include "models/qwen_image21/kernels/qwen_image21_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    num += (x - y) * (x - y);
    den += y * y;
  }
  return std::sqrt(num / (den + 1e-30));
}
std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16>& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
  return out;
}
}

int main() {
  return check::run("qwen_image21_dit", [] {
    const std::filesystem::path assets = env_or("TELA_QWEN_IMAGE21_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_QWEN_IMAGE21_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("qwen_image21_dit: skip\n");
      return;
    }
    auto ckpt = std::make_shared<Safetensors>(
        assets / "diffusion_models/qwen-image2.1/qwen_image_2.1_int8_convrot.safetensors");
    Safetensors stages{stages_path};
    const auto text = check::read<__nv_bfloat16>(stages, "encoder.positive");
    const auto noise = read_as<float>(stages, "noise");
    const auto sigmas = read_as<float>(stages, "sigmas");
    const auto want_v1_b = check::read<__nv_bfloat16>(stages, "step.01.velocity");
    std::vector<float> want_v1 = bf16_to_f32(want_v1_b);
    constexpr int n_text = 51;
    constexpr int grid = 16;
    constexpr std::size_t latent_elems = std::size_t(64) * grid * grid;
    CHECK(text.size() == std::size_t(n_text) * 4096);
    CHECK(noise.size() == latent_elems);
    CHECK(want_v1.size() == latent_elems);
    CHECK(sigmas.size() == 5);

    models::qwen_image21::Dit dit;
    dit.load(*ckpt, nullptr);

    __nv_bfloat16* text_d = nullptr;
    float* x_d = nullptr;
    float* vel_d = nullptr;
    CHECK(cudaMalloc(&text_d, text.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&x_d, latent_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&vel_d, latent_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(text_d, text.data(), text.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(x_d, noise.data(), latent_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    models::qwen_image21::PreparedContext prep;
    dit.prepare(text_d, n_text, grid, grid, prep, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> got(latent_elems);
    dit.predict(x_d, sigmas[0], prep, -1, vel_d, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaMemcpy(got.data(), vel_d, latent_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const double v1_err = rel_l2(got, want_v1);
    std::printf("qwen_image21_dit step1 velocity rel_l2=%.6f\n", v1_err);
    CHECK(v1_err < 0.20);

    for (int step = 0; step < 4; ++step) {
      dit.predict(x_d, sigmas[static_cast<std::size_t>(step)], prep, -1, vel_d, nullptr);
      models::qwen_image21::kern::euler_update_f32(x_d, vel_d, sigmas[static_cast<std::size_t>(step)],
                                                   sigmas[static_cast<std::size_t>(step + 1)], latent_elems, nullptr);
      CHECK(cudaGetLastError() == cudaSuccess);
      CHECK(cudaDeviceSynchronize() == cudaSuccess);
      char key[64];
      std::snprintf(key, sizeof(key), "step.%02d.latent", step + 1);
      const auto want_latent = read_as<float>(stages, key);
      CHECK(want_latent.size() == latent_elems);
      CHECK(cudaMemcpy(got.data(), x_d, latent_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      const double err = rel_l2(got, want_latent);
      std::printf("qwen_image21_dit step%d latent rel_l2=%.6f\n", step + 1, err);
    }
  });
}
