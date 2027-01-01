#pragma once

#include <cstddef>
#include <vector>

namespace tela::models::moss_image {

std::vector<double> moss_schedule(int steps);

void moss_time_features(double sigma, float* out256);

void moss_rope_features(const float* positions, int tokens, float* cos_out, float* sin_out);

}  // namespace tela::models::moss_image
