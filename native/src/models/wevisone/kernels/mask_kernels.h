#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace tela::models::wevisone::mask_ops {

void im2col_f32(const float* x, float* col, int H, int W, int C, int kh, int kw, int pad, int stride, int outH,
                int outW, int p0, int chunk, cudaStream_t stream);
void bias_add_inplace_f32(float* y, const float* bias, int rows, int cols, cudaStream_t stream);
void add_inplace_f32(float* dst, const float* src, std::size_t count, cudaStream_t stream);
void gelu_inplace_f32(float* x, std::size_t count, cudaStream_t stream);
void sigmoid_inplace_f32(float* x, std::size_t count, cudaStream_t stream);
void group_norm_f32(const float* x, const float* gamma, const float* beta, float* y, int H, int W, int C,
                    int groups, float eps, float* partial, cudaStream_t stream);
void layer_norm_f32(const float* x, const float* gamma, const float* beta, float* y, int rows, int cols, float eps,
                    cudaStream_t stream);
void pixel_shuffle2_f32(const float* x, float* y, int H, int W, int Cout, cudaStream_t stream);
void bilinear_resize_f32(const float* x, float* y, int Hin, int Win, int Hout, int Wout, int C,
                         cudaStream_t stream);
void adaptive_avg_pool_f32(const float* x, float* y, int Hin, int Win, int Hout, int Wout, int C,
                           cudaStream_t stream);
void depthwise_conv3_f32(const float* x, const float* w, float* y, int H, int W, int C, cudaStream_t stream);
void conv_transpose4s2_f32(const float* x, const float* w_packed, float* y, int H, int W, int Cout,
                           cudaStream_t stream);
void position_embedding_f32(float* out, const float* level_embed, int H, int W, cudaStream_t stream);
void self_attn_f32(const float* q, const float* k, const float* v, float* out, int rows, int heads, int dim,
                   cudaStream_t stream);
void softmax_rows_f32(float* x, int rows, int cols, cudaStream_t stream);
void deformable_attn_f32(const float* value, const float* offsets, const float* weights, const float* ref,
                         float* out, int Q, int q_stride, int heads, int dim, int levels, int H, int W,
                         cudaStream_t stream);
void condition_f32(float* feature, const float* scale, const float* bias, int pixels, int channels,
                   cudaStream_t stream);
void mask_params_reduce_f32(const float* feature, const float* params, const float* bias, float* logits, int pixels,
                            int channels, cudaStream_t stream);
void sigmoid_resize_f32(const float* logits, float* out, int S, int Hout, int Wout, cudaStream_t stream);
void premerge_reorder_f32(const float* src, float* dst, int grid_h, int grid_w, int channels,
                          cudaStream_t stream);

}  // namespace tela::models::wevisone::mask_ops
