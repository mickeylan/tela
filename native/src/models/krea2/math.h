#pragma once

#include <cstddef>
#include <vector>

namespace tela::models::krea2 {

std::vector<float> exponential_sigmas(int steps, double shift);
std::vector<float> update_euler(const float* x, const float* velocity, std::size_t count, float sigma, float next_sigma);
void zero_centered_rmsnorm(const float* x, const float* weight, int dim, float eps, float* out);
std::vector<float> unpack_latent(const float* packed, int grid, int channels);
std::vector<float> combine_cfg(const float* cond, const float* uncond, std::size_t count, float scale);

}
