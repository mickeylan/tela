#include "common/test_support.h"

#include "models/krea2/math.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace {

std::vector<float> unpack_latent(const float* packed, int grid, int channels) {
  if (!packed || grid <= 0 || channels <= 0) throw std::invalid_argument("unpack_latent: invalid arguments");
  const int side = grid * 2;
  std::vector<float> out(static_cast<std::size_t>(channels) * side * side);
  const std::size_t token = static_cast<std::size_t>(channels) * 4;
  for (int r = 0; r < grid; ++r) {
    for (int c = 0; c < grid; ++c) {
      const float* src = packed + (static_cast<std::size_t>(r) * grid + c) * token;
      for (int ch = 0; ch < channels; ++ch) {
        for (int ph = 0; ph < 2; ++ph) {
          for (int pw = 0; pw < 2; ++pw) {
            out[(static_cast<std::size_t>(ch) * side + (r * 2 + ph)) * side + (c * 2 + pw)] =
                src[(static_cast<std::size_t>(ch) * 2 + ph) * 2 + pw];
          }
        }
      }
    }
  }
  return out;
}

void zero_centered_rmsnorm(const float* x, const float* weight, int dim, float eps, float* out) {
  if (!x || !weight || !out || dim <= 0) throw std::invalid_argument("zero_centered_rmsnorm: invalid arguments");
  double sum = 0.0;
  for (int i = 0; i < dim; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(dim) + static_cast<double>(eps)));
  for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * (1.0f + weight[i]);
}

std::vector<float> update_euler(const float* x, const float* velocity, std::size_t count, float sigma, float next_sigma) {
  if (!x || !velocity) throw std::invalid_argument("update_euler: null buffer");
  const float dt = next_sigma - sigma;
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = x[i] + dt * velocity[i];
  return out;
}

using check::require;
using namespace tela::models::krea2;

void test_sigmas() {
  const std::array<double, 9> expected = {1.0,
                                          0.9567237271222464,
                                          0.9045307667386397,
                                          0.8403488020923522,
                                          0.7595109169491111,
                                          0.6545668033876179,
                                          0.5128441015091338,
                                          0.3109010566906254,
                                          0.0};
  const std::vector<float> sigmas = exponential_sigmas(8, 1.15);
  require(sigmas.size() == expected.size(), "sigma count");
  for (std::size_t i = 0; i < sigmas.size(); ++i)
    require(std::fabs(static_cast<double>(sigmas[i]) - expected[i]) < 1e-7, "sigma value");
  require(sigmas.back() == 0.0f, "final sigma must be zero");
  for (std::size_t i = 1; i < sigmas.size(); ++i) require(sigmas[i] < sigmas[i - 1], "sigmas must decrease");
  bool threw = false;
  try {
    (void)exponential_sigmas(0, 1.15);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "zero steps must be rejected");
}

void test_euler() {
  const float x[3] = {1.0f, 2.0f, -1.0f};
  const float v[3] = {4.0f, 0.0f, 2.0f};
  const std::vector<float> out = update_euler(x, v, 3, 0.5f, 0.25f);
  require(out[0] == 0.0f && out[1] == 2.0f && out[2] == -1.5f, "euler update");
  require(update_euler(x, v, 3, 0.5f, 0.5f)[0] == x[0], "zero dt must not move");
}

void test_rmsnorm() {
  const float x[2] = {3.0f, 4.0f};
  const float w[2] = {0.0f, 1.0f};
  float out[2] = {};
  zero_centered_rmsnorm(x, w, 2, 0.0f, out);
  const float inv = static_cast<float>(1.0 / std::sqrt(12.5));
  require(std::fabs(out[0] - 3.0f * inv) < 1e-6f, "rmsnorm zero-centered scale 1");
  require(std::fabs(out[1] - 4.0f * inv * 2.0f) < 1e-6f, "rmsnorm zero-centered scale 1+w");
  zero_centered_rmsnorm(x, w, 2, 1e-5f, out);
  const float inv_eps = static_cast<float>(1.0 / std::sqrt(12.5 + 1e-5));
  require(std::fabs(out[0] - 3.0f * inv_eps) < 1e-6f, "rmsnorm epsilon");
}

void test_unpack() {
  std::vector<float> packed(4 * 4);
  for (int t = 0; t < 4; ++t)
    for (int k = 0; k < 4; ++k) packed[static_cast<std::size_t>(t) * 4 + k] = static_cast<float>(t * 10 + k);
  const std::vector<float> out = unpack_latent(packed.data(), 2, 1);
  require(out.size() == 16, "unpacked extent");
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      require(out[static_cast<std::size_t>(r) * 4 + c] ==
                  packed[static_cast<std::size_t>(r / 2 * 2 + c / 2) * 4 + (r % 2) * 2 + (c % 2)],
              "unpack mapping");
}

void test_cfg() {
  const float cond[2] = {3.0f, 4.0f};
  const float uncond[2] = {1.0f, 2.0f};
  const std::vector<float> out = combine_cfg(cond, uncond, 2, 0.5f);
  require(out[0] == 2.0f && out[1] == 3.0f, "conventional cfg combine");
  const std::vector<float> solo = combine_cfg(cond, nullptr, 2, 0.0f);
  require(solo[0] == 3.0f && solo[1] == 4.0f, "scale zero uses cond only");
  bool threw = false;
  try {
    (void)combine_cfg(cond, nullptr, 2, 1.0f);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "nonzero scale requires negative branch");
}

}

int main() {
  return check::run("krea2_math", [] {
    test_sigmas();
    test_euler();
    test_rmsnorm();
    test_unpack();
    test_cfg();
  });
}
