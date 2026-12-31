#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::models::krea2::kern {

void modulate_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                   const __nv_bfloat16* shift, __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream);
void modulate_norm_quantize(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                            const __nv_bfloat16* shift, std::int8_t* codes, float* scales, int rows, int cols, float eps,
                            cudaStream_t stream);
void silu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
              cudaStream_t stream);
void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void add_modulation(const __nv_bfloat16* temb, const __nv_bfloat16* table, __nv_bfloat16* out, int rows, int dim,
                    cudaStream_t stream);
void gated_residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* gate, int rows, int dim,
                        cudaStream_t stream);
void bias_add(__nv_bfloat16* y, const float* bias, int rows, int cols, cudaStream_t stream);
void project_layers(const __nv_bfloat16* hidden, const std::int8_t* w, float scale, __nv_bfloat16* out, int tokens,
                    int dim, int layers, cudaStream_t stream);
void qk_norm_rope(__nv_bfloat16* q, const __nv_bfloat16* w, const float* cos_tbl, const float* sin_tbl, int rows,
                  int heads, int dim, cudaStream_t stream);
void add_tensors(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, std::size_t count,
                 cudaStream_t stream);
void residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, std::size_t count, cudaStream_t stream);
void attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out, int batch,
               int seq, int heads, int kv_heads, int dim, const __nv_bfloat16* gate, bool causal,
               cudaStream_t stream);
void norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim, float eps,
               cudaStream_t stream);
void text_qk_norm_rope(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* qw, const __nv_bfloat16* kw,
                       const float* cos, const float* sin, int rows, int q_heads, int kv_heads, int dim, float eps,
                       cudaStream_t stream);
void rotate_requant_weight(const std::int8_t* src, const float* src_scale, std::int8_t* dst, float* dst_scale,
                           int rows, int cols, cudaStream_t stream);
void int8_linear_small(const __nv_bfloat16* x, const std::int8_t* w, const float* scale, const float* bias,
                       __nv_bfloat16* y, int rows, int out_rows, int cols, cudaStream_t stream);
void copy_rows(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);
void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);
void euler_update_bf16(__nv_bfloat16* x, const __nv_bfloat16* vel, float dt, std::size_t count, cudaStream_t stream);

}
