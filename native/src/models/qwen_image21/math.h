#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::models::qwen_image21 {

float bf16_round_value(float value);

std::vector<float> simple_flux_sigmas(int steps, double shift);

float flux_sigma_to_timestep(float sigma);

std::vector<float> flux_timestep_embedding(float timestep_bf16, int dim);

void build_t2i_rope(int text_rows, int lat_h, int lat_w, std::vector<float>& cos_out,
                    std::vector<float>& sin_out);

void build_rope_from_coords(const float* t_coord, const float* h_coord, const float* w_coord, int rows,
                            std::vector<float>& cos_out, std::vector<float>& sin_out);

void resize_lanczos_rgb_f32(const float* in_rgb, int in_h, int in_w, int out_h, int out_w,
                            std::vector<float>& out_rgb);

void smart_resize_qwen(int height, int width, int& out_height, int& out_width);

void rope_axis_pair(int axis, float pos, double* omega_out);

std::vector<float> denormalize_latent(const float* normalized, int latent_channels);
std::vector<float> normalize_latent(const float* denormalized, int latent_channels);


}
