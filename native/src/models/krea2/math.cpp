#include "models/krea2/math.h"

#include <cmath>
#include <stdexcept>

namespace tela::models::krea2 {

std::vector<float> exponential_sigmas(int steps, double shift) {
  if (steps <= 0) throw std::invalid_argument("exponential_sigmas: steps must be positive");
  if (!std::isfinite(shift)) throw std::invalid_argument("exponential_sigmas: shift must be finite");
  const double factor = std::exp(shift);
  std::vector<float> out(static_cast<std::size_t>(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
    out[static_cast<std::size_t>(i)] = static_cast<float>((factor * t) / (1.0 + (factor - 1.0) * t));
  }
  out[static_cast<std::size_t>(steps)] = 0.0f;
  return out;
}

std::vector<float> update_euler(const float* x, const float* velocity, std::size_t count, float sigma, float next_sigma) {
  if (!x || !velocity) throw std::invalid_argument("update_euler: null buffer");
  const float dt = next_sigma - sigma;
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = x[i] + dt * velocity[i];
  return out;
}

void zero_centered_rmsnorm(const float* x, const float* weight, int dim, float eps, float* out) {
  if (!x || !weight || !out || dim <= 0) throw std::invalid_argument("zero_centered_rmsnorm: invalid arguments");
  double sum = 0.0;
  for (int i = 0; i < dim; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(dim) + static_cast<double>(eps)));
  for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * (1.0f + weight[i]);
}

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

std::vector<float> combine_cfg(const float* cond, const float* uncond, std::size_t count, float scale) {
  if (!cond) throw std::invalid_argument("combine_cfg: cond must not be null");
  if (!uncond && scale != 0.0f) throw std::invalid_argument("combine_cfg: negative branch required when scale is nonzero");
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i)
    out[i] = (scale == 0.0f) ? cond[i] : uncond[i] + scale * (cond[i] - uncond[i]);
  return out;
}

}
