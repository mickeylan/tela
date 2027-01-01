#pragma once

#include <cstddef>
#include <vector>

namespace tela::models::krea2 {

std::vector<float> exponential_sigmas(int steps, double shift);
std::vector<float> combine_cfg(const float* cond, const float* uncond, std::size_t count, float scale);

}
