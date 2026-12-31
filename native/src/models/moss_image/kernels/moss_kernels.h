#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::moss_image::kern {

void add_tensors(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, std::size_t count,
                 cudaStream_t stream);
void residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, std::size_t count, cudaStream_t stream);
void gated_residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* gate, int rows, int dim,
                        cudaStream_t stream);
void bias_add_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream);
void silu_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void silu_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                   cudaStream_t stream);

void rms_norm_plain(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim,
                    float eps, cudaStream_t stream);
void rms_norm_qwen(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim, float eps,
                   cudaStream_t stream);
void rms_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* gate, const __nv_bfloat16* w, __nv_bfloat16* out,
                    int rows, int dim, float eps, cudaStream_t stream);
void modulate_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                   const __nv_bfloat16* shift, __nv_bfloat16* out, int rows, int dim, float eps,
                   cudaStream_t stream);

void split_qkv(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, int rows, int dim,
               cudaStream_t stream);
void qk_norm_rope_128(__nv_bfloat16* q, const __nv_bfloat16* qw, __nv_bfloat16* k, const __nv_bfloat16* kw,
                      const __nv_bfloat16* cos, const __nv_bfloat16* sin, int rows, int heads, cudaStream_t stream);
void attention_d128(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
                    int seq, int heads, int kv_heads, bool causal, cudaStream_t stream);
void situ(const __nv_bfloat16* u, const __nv_bfloat16* g, __nv_bfloat16* out, int rows, int cols, int u_stride,
          int g_stride, cudaStream_t stream);
void copy_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);
void f32_chw_to_tokens(const float* src, __nv_bfloat16* dst, int tokens, int channels, cudaStream_t stream);
void tokens_to_f32_chw(const __nv_bfloat16* src, float* dst, int tokens, int channels, cudaStream_t stream);

void qwen_split_qgate(const __nv_bfloat16* qg, __nv_bfloat16* q, __nv_bfloat16* gate, int rows, int heads,
                      cudaStream_t stream);
void qwen_norm_rope_256(__nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* cos,
                        const __nv_bfloat16* sin, int rows, int heads, float eps, cudaStream_t stream);
void qwen_gate_mul(__nv_bfloat16* x, const __nv_bfloat16* gate, std::size_t count, cudaStream_t stream);
void conv1d_silu(const __nv_bfloat16* mixed, const __nv_bfloat16* weight, __nv_bfloat16* out, int seq, int channels,
                 cudaStream_t stream);
void qwen_gate_g(const __nv_bfloat16* a, const float* dt_bias, const float* a_log, float* g, int seq,
                 cudaStream_t stream);
void delta_recurrent(const __nv_bfloat16* mixed, const __nv_bfloat16* b, const float* g, __nv_bfloat16* out,
                     int seq, cudaStream_t stream);

void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);
void euler_update_f32(float* x, const float* cond, const float* uncond, float dt, float cfg, std::size_t count,
                      cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t count, cudaStream_t stream);
void vae_unpatchify(const float* latent, const float* bn_mean, const float* bn_var, float* out, int h, int w,
                    cudaStream_t stream);

}
