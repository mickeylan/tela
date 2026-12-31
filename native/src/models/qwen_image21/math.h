#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::models::qwen_image21 {

// Round a float32 value to nearest-even BF16 and return it as float32.
float bf16_round_value(float value);

// Comfy ModelSamplingFlux(shift, timesteps=10000) + simple_scheduler(steps),
// evaluated in the same float32 order as the reference. Returns steps + 1
// sigma values, ending in 0.
std::vector<float> simple_flux_sigmas(int steps, double shift);

// Exact BF16 timestep boundary applied by TimestepProjEmbeddings:
// ((sigma * 1000).to(bf16) / 1000).to(bf16).
float flux_sigma_to_timestep(float sigma);

// Sinusoidal embedding args for flux time embedder (timestep is the BF16
// boundary value as float, time_factor = 1000). Returns raw float32 cos/sin;
// the DiT rounds these to BF16 before linear_1, matching the reference.
std::vector<float> flux_timestep_embedding(float timestep_bf16, int dim);

// Text/image rope tables for T2I: text tokens use identical coordinates on all
// three axes and the image tokens use the centered (time, h, w) coordinates.
// Outputs rows x 64 float32 cos/sin tables (pair index 0..63).
void build_t2i_rope(int text_rows, int lat_h, int lat_w, std::vector<float>& cos_out,
                    std::vector<float>& sin_out);

// RoPE tables from explicit per-row coordinates on the (time, height, width)
// axes. Each coordinate array has `rows` float32 entries.
void build_rope_from_coords(const float* t_coord, const float* h_coord, const float* w_coord, int rows,
                            std::vector<float>& cos_out, std::vector<float>& sin_out);

// Comfy/torch antialiased Lanczos RGB resize. Input is NHWC float32 in [0,1],
// output is NHWC float32 clamped to [0,1]. Tela reference pixels are opaque RGB.
void resize_lanczos_rgb_f32(const float* in_rgb, int in_h, int in_w, int out_h, int out_w,
                            std::vector<float>& out_rgb);

// Qwen3VL smart_resize with factor = 32, min_pixels = 3136, max_pixels = 12845056.
void smart_resize_qwen(int height, int width, int& out_height, int& out_width);

// Axis-wise rope tables for one token (64 pairs) at float32 precision.
void rope_axis_pair(int axis, float pos, double* omega_out);

std::vector<float> denormalize_latent(const float* normalized, int latent_channels);
std::vector<float> normalize_latent(const float* denormalized, int latent_channels);

// Reference Euler update semantics: denoised = x - v*sigma; x += (x - denoised)/sigma * dt.
std::vector<float> euler_step(const float* x, const float* velocity, std::size_t count, float sigma, float next_sigma);

}
