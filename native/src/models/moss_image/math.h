#pragma once

#include <cstddef>
#include <vector>

namespace tela::models::moss_image {

// Official preview.py schedule: linspace(1, 5/1004, steps) -> 5*t/(1+4*t),
// rounded to 1e-3, unique consecutive, followed by an exact zero. The float32
// grid values are widened to double before the recurrence, matching the
// reference implementation.
std::vector<double> moss_schedule(int steps);

// Time embedding phases for a single sigma: cat(cos(phase), sin(phase)) with
// phase = (sigma * 1000) * 10000^(-i/128), i in [0, 128).
void moss_time_features(double sigma, float* out256);

// Four-axis position features for image and text tokens. positions are
// [tokens, 4] floats in the reference order (t, h, w, ...); returns
// [tokens, 128] interleaved sin/cos for split-half RoPE.
void moss_rope_features(const float* positions, int tokens, float* cos_out, float* sin_out);

}  // namespace tela::models::moss_image
