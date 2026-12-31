#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/qwen_image21/vae.h"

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
double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    num += (x - y) * (x - y);
    den += y * y;
  }
  return std::sqrt(num / (den + 1e-30));
}
}

int main() {
  return check::run("qwen_image21_vae", [] {
    const std::filesystem::path assets = env_or("TELA_QWEN_IMAGE21_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_QWEN_IMAGE21_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("qwen_image21_vae: skip\n");
      return;
    }
    auto ckpt = std::make_shared<Safetensors>(assets / "vae/qwen-image2.1/qwen_image_2.1_vae_bf16.safetensors");
    Safetensors stages{stages_path};
    const auto vae_input = read_as<float>(stages, "vae_input");
    const auto want = read_as<float>(stages, "vae_rgba");
    CHECK(vae_input.size() == std::size_t(64) * 16 * 16);
    models::qwen_image21::VaeDecoder vae;
    vae.load(*ckpt, nullptr);
    float* latent_d = nullptr;
    CHECK(cudaMalloc(&latent_d, vae_input.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(latent_d, vae_input.data(), vae_input.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<float> got;
    vae.decode_rgba_f32(latent_d, 16, 16, got, nullptr);
    CHECK(cudaFree(latent_d) == cudaSuccess);
    CHECK(got.size() == std::size_t(4) * 256 * 256);
    CHECK(want.size() == got.size());
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(want[i])));
    const double err = rel_l2(got, want);
    std::printf("qwen_image21_vae rgba rel_l2=%.6f max_abs=%.6f\n", err, max_abs);
    CHECK(err < 0.01);

    const char* enc_ref_path = std::getenv("TELA_QWEN_IMAGE21_VAE_ENC_REF");
    if (enc_ref_path && *enc_ref_path) {
      Safetensors enc_ref{enc_ref_path};
      const auto rgb = read_as<float>(enc_ref, "rgb");
      const auto want_mu = read_as<float>(enc_ref, "mu");
      const auto rgb_shape = enc_ref.at("rgb").shape;
      const auto mu_shape = enc_ref.at("mu").shape;
      CHECK(rgb_shape.size() == 3 && mu_shape.size() == 3);
      const int h = static_cast<int>(rgb_shape[0]);
      const int w = static_cast<int>(rgb_shape[1]);
      const int lh = static_cast<int>(mu_shape[1]);
      const int lw = static_cast<int>(mu_shape[2]);
      CHECK(rgb.size() == std::size_t(h) * w * 3);
      CHECK(want_mu.size() == std::size_t(64) * lh * lw);
      models::qwen_image21::VaeEncoder enc;
      enc.load(*ckpt, nullptr);
      std::vector<float> got_mu;
      enc.encode_mu_f32(rgb.data(), h, w, got_mu, nullptr);
      CHECK(got_mu.size() == want_mu.size());
      double enc_max_abs = 0.0;
      for (std::size_t i = 0; i < got_mu.size(); ++i)
        enc_max_abs = std::max(enc_max_abs, std::fabs(double(got_mu[i]) - double(want_mu[i])));
      const double enc_err = rel_l2(got_mu, want_mu);
      std::printf("qwen_image21_vae encoder mu rel_l2=%.6f max_abs=%.6f\n", enc_err, enc_max_abs);
      CHECK(enc_err < 0.01);
    }
  });
}
