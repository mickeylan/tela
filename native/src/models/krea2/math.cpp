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

std::vector<float> combine_cfg(const float* cond, const float* uncond, std::size_t count, float scale) {
  if (!cond) throw std::invalid_argument("combine_cfg: cond must not be null");
  if (!uncond && scale != 0.0f) throw std::invalid_argument("combine_cfg: negative branch required when scale is nonzero");
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i)
    out[i] = (scale == 0.0f) ? cond[i] : uncond[i] + scale * (cond[i] - uncond[i]);
  return out;
}

}
