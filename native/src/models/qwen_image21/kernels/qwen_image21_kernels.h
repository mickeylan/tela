#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::qwen_image21::kern {

void centered_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim,
                       float eps, cudaStream_t stream);
void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void silu_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void silu_copy(const __nv_bfloat16* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);
void swiglu_gate_up(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int ffn, cudaStream_t stream);

void tanh_chunk_inplace(__nv_bfloat16* mods, int rows, int row_stride, int chunk, int dim, cudaStream_t stream);
void adaln_mod(const __nv_bfloat16* x, const __nv_bfloat16* mods, int chunk, __nv_bfloat16* out, int rows, int dim,
               int prefix_len, float eps, cudaStream_t stream);
void adaln_scale(const __nv_bfloat16* x, const __nv_bfloat16* scale, __nv_bfloat16* out, int rows, int dim, float eps,
                 cudaStream_t stream);
void gated_residual_mod(__nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* mods, int chunk, int rows,
                        int dim, int prefix_len, cudaStream_t stream);
void rms_rope_interleaved(__nv_bfloat16* x, const __nv_bfloat16* w, const float* cos, const float* sin, int rows,
                          int heads, float eps, cudaStream_t stream);

void attention_d128_segment(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            __nv_bfloat16* out, int q_start, int q_len, int kv_start, int kv_len, int heads,
                            bool causal, cudaStream_t stream);

void f32_chw_to_bf16_tokens(const float* src, __nv_bfloat16* dst, int tokens, int channels, cudaStream_t stream);
void bf16_tokens_to_f32_chw(const __nv_bfloat16* src, float* dst, int tokens, int channels, cudaStream_t stream);
void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);
void euler_update_f32(float* x, const float* velocity, float sigma, float next_sigma, std::size_t count,
                      cudaStream_t stream);
void euler_update_cfg_f32(float* x, const float* cond_velocity, const float* uncond_velocity, float sigma,
                          float next_sigma, float cfg, std::size_t count, cudaStream_t stream);

}  // namespace tela::models::qwen_image21::kern
