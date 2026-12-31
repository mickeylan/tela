#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/moss_image/config.h"
#include "models/moss_image/dit.h"
#include "models/moss_image/kernels/moss_kernels.h"
#include "models/moss_image/math.h"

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
    const double x = a[i];
    const double y = b[i];
    num += (x - y) * (x - y);
    den += y * y;
  }
  return std::sqrt(num / (den + 1e-30));
}

}

int main() {
  return check::run("moss_dit", [] {
    const std::filesystem::path assets = env_or("TELA_MOSS_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_MOSS_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("moss_dit: skip (set TELA_MOSS_ASSETS and TELA_MOSS_STAGES)\n");
      return;
    }
    auto ckpt = std::make_shared<Safetensors>(
        assets / "diffusion_models/moss/moss_image_sft_int8_convrot.safetensors");
    models::moss_image::Dit dit;
    dit.load(*ckpt, nullptr);

    Safetensors stages{stages_path};
    const auto text = check::read<__nv_bfloat16>(stages, "encoder.positive");
    const auto neg_text = check::read<__nv_bfloat16>(stages, "encoder.negative");
    const auto noise = read_as<float>(stages, "noise");
    const auto want_cond = read_as<float>(stages, "step.01.conditional");
    const auto want_neg = read_as<float>(stages, "step.01.negative");
    const TensorView& sig_tv = stages.at("sigmas");
    CHECK(sig_tv.dtype == Dtype::f64);
    const ByteSource sig_bs = stages.slice(sig_tv);
    std::vector<double> sigmas(sig_bs.bytes / sizeof(double));
    std::memcpy(sigmas.data(), sig_bs.ptr(), sig_bs.bytes);
    constexpr int n_text = 33;
    constexpr int n_neg_text = 10;
    constexpr int grid = 48;
    constexpr std::size_t latent_elems = std::size_t(128) * grid * grid;
    CHECK(text.size() == std::size_t(n_text) * 4096);
    CHECK(neg_text.size() == std::size_t(n_neg_text) * 4096);
    CHECK(noise.size() == latent_elems);
    CHECK(want_cond.size() == latent_elems);
    CHECK(want_neg.size() == latent_elems);
    CHECK(sigmas.size() == 31);

    __nv_bfloat16* text_d = nullptr;
    __nv_bfloat16* neg_text_d = nullptr;
    float* noise_d = nullptr;
    float* vel_d = nullptr;
    CHECK(cudaMalloc(&text_d, text.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&neg_text_d, neg_text.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&noise_d, noise.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&vel_d, want_cond.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(text_d, text.data(), text.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(neg_text_d, neg_text.data(), neg_text.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(noise_d, noise.data(), noise.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    models::moss_image::PreparedContext prep;
    models::moss_image::PreparedContext neg_prep;
    dit.prepare(text_d, n_text, grid, grid, prep, nullptr);
    dit.prepare(neg_text_d, n_neg_text, grid, grid, neg_prep, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> got(latent_elems);
    dit.predict(noise_d, sigmas[0], prep, -1, vel_d, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaMemcpy(got.data(), vel_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const double cond_err = rel_l2(got, want_cond);
    std::printf("moss_dit step1 conditional relative L2: %.6f\n", cond_err);
    CHECK(cond_err < 0.20);

    dit.predict(noise_d, sigmas[0], neg_prep, models::moss_image::k_skip_layer, vel_d, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaMemcpy(got.data(), vel_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const double neg_err = rel_l2(got, want_neg);
    std::printf("moss_dit step1 negative relative L2: %.6f\n", neg_err);
    CHECK(neg_err < 0.20);

    const std::vector<double> schedule = models::moss_image::moss_schedule(30);
    CHECK(schedule.size() == sigmas.size());
    for (std::size_t i = 0; i < schedule.size(); ++i) CHECK(std::fabs(schedule[i] - sigmas[i]) < 1e-7);

    float* vel_neg_d = nullptr;
    CHECK(cudaMalloc(&vel_neg_d, want_neg.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(noise_d, noise.data(), noise.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    double max_step_err = 0.0, final_step_err = 0.0;
    for (int step = 0; step < 30; ++step) {
      dit.predict(noise_d, schedule[static_cast<std::size_t>(step)], prep, -1, vel_d, nullptr);
      dit.predict(noise_d, schedule[static_cast<std::size_t>(step)], neg_prep, models::moss_image::k_skip_layer,
                  vel_neg_d, nullptr);
      models::moss_image::kern::euler_update_f32(
          noise_d, vel_d, vel_neg_d, static_cast<float>(schedule[static_cast<std::size_t>(step + 1)] -
                                                        schedule[static_cast<std::size_t>(step)]),
          3.0f, latent_elems, nullptr);
      CHECK(cudaGetLastError() == cudaSuccess);
      CHECK(cudaDeviceSynchronize() == cudaSuccess);
      char key[64];
      std::snprintf(key, sizeof(key), "step.%02d.latent", step + 1);
      const auto want_latent = read_as<float>(stages, key);
      CHECK(want_latent.size() == latent_elems);
      CHECK(cudaMemcpy(got.data(), noise_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      const double err = rel_l2(got, want_latent);
      max_step_err = std::max(max_step_err, err);
      final_step_err = err;
    }
    std::printf("moss_dit 30-step latent relative L2: final %.6f max %.6f\n", final_step_err, max_step_err);
    CHECK(final_step_err < 0.20);
    cudaFree(vel_neg_d);

    prep = models::moss_image::PreparedContext{};
    neg_prep = models::moss_image::PreparedContext{};
    cudaFree(text_d);
    cudaFree(neg_text_d);
    cudaFree(noise_d);
    cudaFree(vel_d);
    std::printf("moss_dit ok (step1 conditional relative L2: %.6f)\n", cond_err);
  });
}
