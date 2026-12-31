#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::models::qwen_image21::vae_kern {

void latent_f32_chw_to_bf16_hwc(const float* src_chw, __nv_bfloat16* dst_hwc, int channels, int h, int w,
                                cudaStream_t stream);
void im2col_3x3_pad1_hwc(const __nv_bfloat16* in, __nv_bfloat16* col, int h, int w, int channels, int p0, int nrows,
                         int k_pad, cudaStream_t stream);
void upsample_nearest2x_hwc(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int channels,
                            cudaStream_t stream);
void dup_up_shortcut_hwc(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int ci, int co, int ft, int fs,
                         cudaStream_t stream);
void rms_norm_hwc(const __nv_bfloat16* in, const __nv_bfloat16* gamma, __nv_bfloat16* out, int pixels, int channels,
                  bool silu, cudaStream_t stream);
void add_bf16_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);
void split_qkv_hwc(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, int pixels,
                   int channels, cudaStream_t stream);
void transpose_hwc_to_chw_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int cols, cudaStream_t stream);
void softmax_scaled_f32_to_bf16(const float* scores, __nv_bfloat16* p, int n, float scale, cudaStream_t stream);
void postprocess_rgba_chw(const __nv_bfloat16* raw_hwc4, float* out_chw, int pixels, cudaStream_t stream);

// Encoder kernels (WanVAE2.2 single-image path).
void encode_input_rgba_hwc(const float* rgb_nhwc_f32, __nv_bfloat16* out_rgba_hwc, int pixels,
                           cudaStream_t stream);
void im2col_3x3_stride2_zero_pad_hwc(const __nv_bfloat16* in, __nv_bfloat16* col, int h, int w, int channels,
                                     int out_w, int p0, int nrows, int k_pad, cudaStream_t stream);
void avg_down_bf16_hwc(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int in_channels, int out_channels,
                       int ft, int fs, int group_size, cudaStream_t stream);
void extract_channels_chw_f32(const __nv_bfloat16* in_hwc, float* out_chw, int pixels, int in_channels,
                              int out_channels, cudaStream_t stream);

}  // namespace tela::models::qwen_image21::vae_kern
