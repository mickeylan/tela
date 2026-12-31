#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::models::krea2::vae_kern {

void im2col_f32(const float* x, float* col, int H, int W, int C, int kh, int kw, int pad, int p0, int chunk,
                cudaStream_t stream);
void rms_norm_f32(float* x, const float* gamma, int rows, int cols, cudaStream_t stream);
void rms_norm_silu_f32(float* x, const float* gamma, int rows, int cols, cudaStream_t stream);
void silu_f32(float* x, std::int64_t count, cudaStream_t stream);
void add_f32(float* dst, const float* src, std::int64_t count, cudaStream_t stream);
void upsample2x_f32(const float* x, float* y, int H, int W, int C, cudaStream_t stream);
void split_qkv_f32(const float* qkv, float* q, float* k, float* v, int rows, int dim, cudaStream_t stream);
void softmax_scaled_rows_f32(float* s, int rows, int cols, float scale, cudaStream_t stream);
void to_rgb_f32(const float* img, std::uint8_t* rgb, float* out_f, int pixels, cudaStream_t stream);
void unpack_latent_nhwc_f32(const __nv_bfloat16* packed, const float* mean, const float* std, float* out, int grid_h,
                            int grid_w, cudaStream_t stream);

}
