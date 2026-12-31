#include "models/moss_image/math.h"

#include "models/moss_image/config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace tela::models::moss_image {

namespace {

std::vector<float> grid_linspace_f32(float start, float stop, int steps) {
  std::vector<float> out(static_cast<std::size_t>(steps));
  if (steps == 1) {
    out[0] = start;
    return out;
  }
  const float step = (stop - start) / static_cast<float>(steps - 1);
  for (int i = 0; i < steps; ++i) out[static_cast<std::size_t>(i)] = start + step * static_cast<float>(i);
  if (steps > 0) out.back() = stop;
  return out;
}

}  // namespace

std::vector<double> moss_schedule(int steps) {
  if (steps < 1 || steps > 1000) throw std::invalid_argument("moss_image: steps must be in [1, 1000]");
  const std::vector<float> t = grid_linspace_f32(1.0f, static_cast<float>(5.0 / 1004.0), steps);
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(steps) + 1);
  float prev = -1.0f;
  bool have_prev = false;
  for (float value : t) {
    const float scaled = (5.0f * value) / (1.0f + 4.0f * value);
    const float rounded = std::nearbyint(scaled * 1000.0f) / 1000.0f;
    if (have_prev && rounded == prev) continue;
    out.push_back(static_cast<double>(rounded));
    prev = rounded;
    have_prev = true;
  }
  out.push_back(0.0);
  return out;
}

void moss_time_features(double sigma, float* out256) {
  constexpr int kHalf = 128;
  double freq[kHalf];
  for (int i = 0; i < kHalf; ++i)
    freq[i] = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(kHalf));
  const double phase_base = sigma * 1000.0;
  for (int i = 0; i < kHalf; ++i) {
    const double phase = phase_base * freq[i];
    out256[i] = static_cast<float>(std::cos(phase));
    out256[kHalf + i] = static_cast<float>(std::sin(phase));
  }
}

void moss_rope_features(const float* positions, int tokens, float* cos_out, float* sin_out) {
  constexpr int k_bands = 16;
  float bands[k_bands];
  for (int i = 0; i < k_bands; ++i)
    bands[i] = static_cast<float>(std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(k_bands)));
  for (int t = 0; t < tokens; ++t) {
    for (int d = 0; d < k_rope_dim; ++d) {
      const float p = positions[static_cast<std::size_t>(t) * k_rope_axes + static_cast<std::size_t>(d / k_bands)] *
                      bands[d % k_bands];
      const float s = std::sin(p);
      const float c = std::cos(p);
      cos_out[static_cast<std::size_t>(t) * k_dit_head_dim + d] = c;
      cos_out[static_cast<std::size_t>(t) * k_dit_head_dim + k_rope_dim + d] = c;
      sin_out[static_cast<std::size_t>(t) * k_dit_head_dim + d] = s;
      sin_out[static_cast<std::size_t>(t) * k_dit_head_dim + k_rope_dim + d] = s;
    }
  }
}

}  // namespace tela::models::moss_image
