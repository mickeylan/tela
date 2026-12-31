#include "models/qwen_image21/kernels/qwen_image21_kernels.h"

#include "kernels/common/philox.cuh"

#include <cmath>
#include <cstddef>

namespace tela::models::qwen_image21::kern {
namespace {

constexpr int k_threads = 256;

__device__ __forceinline__ float block_reduce_sum(float v, float* sh) {
  const int tid = static_cast<int>(threadIdx.x);
  sh[tid] = v;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    __syncthreads();
  }
  return sh[0];
}

__global__ void centered_rms_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                                         int dim, float eps) {
  __shared__ float sh[k_threads];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const __nv_bfloat16* xr = x + std::size_t(row) * dim;
  float sumsq = 0.0f;
  for (int i = tid; i < dim; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(xr[i]);
    sumsq += v * v;
  }
  const float inv = rsqrtf(block_reduce_sum(sumsq, sh) / static_cast<float>(dim) + eps);
  __syncthreads();
  __nv_bfloat16* yr = out + std::size_t(row) * dim;
  for (int i = tid; i < dim; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(xr[i]);
    const float wplus = 1.0f + __bfloat162float(w[i]);
    yr[i] = __float2bfloat16((v * inv) * wplus);
  }
}

__global__ void gelu_tanh_inplace_kernel(__nv_bfloat16* x, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float v = __bfloat162float(x[idx]);
  const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  x[idx] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void silu_inplace_kernel(__nv_bfloat16* x, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float v = __bfloat162float(x[idx]);
  x[idx] = __float2bfloat16(v / (1.0f + __expf(-v)));
}

__global__ void silu_copy_kernel(const __nv_bfloat16* src, __nv_bfloat16* dst, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float v = __bfloat162float(src[idx]);
  dst[idx] = __float2bfloat16(v / (1.0f + __expf(-v)));
}

__global__ void swiglu_gate_up_kernel(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int ffn) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = static_cast<int>(idx / std::size_t(ffn));
  const int c = static_cast<int>(idx % std::size_t(ffn));
  const std::size_t base = std::size_t(row) * (2 * ffn);
  const float gate = __bfloat162float(gate_up[base + c]);
  const float up = __bfloat162float(gate_up[base + ffn + c]);
  const float s = __bfloat162float(__float2bfloat16(gate / (1.0f + __expf(-gate))));
  out[idx] = __float2bfloat16(s * up);
}

__global__ void tanh_chunk_inplace_kernel(__nv_bfloat16* mods, int rows, int row_stride, int chunk, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * dim) return;
  const int row = static_cast<int>(idx / std::size_t(dim));
  const int d = static_cast<int>(idx % std::size_t(dim));
  __nv_bfloat16* p = mods + std::size_t(row) * row_stride + std::size_t(chunk) * dim + d;
  *p = __float2bfloat16(tanhf(__bfloat162float(*p)));
}

__global__ void adaln_mod_kernel(const __nv_bfloat16* x, const __nv_bfloat16* mods, int chunk, int dim,
                                 int prefix_len, float eps, __nv_bfloat16* out) {
  __shared__ float s_sum[k_threads];
  __shared__ float s_sq[k_threads];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const __nv_bfloat16* xr = x + std::size_t(row) * dim;
  float sum = 0.0f;
  float sq = 0.0f;
  for (int i = tid; i < dim; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(xr[i]);
    sum += v;
    sq += v * v;
  }
  s_sum[tid] = sum;
  s_sq[tid] = sq;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
      s_sq[tid] += s_sq[tid + stride];
    }
    __syncthreads();
  }
  const float mean = s_sum[0] / static_cast<float>(dim);
  const float var = s_sq[0] / static_cast<float>(dim) - mean * mean;
  const float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);
  const int mod_row = (row < prefix_len) ? 1 : 0;
  const __nv_bfloat16* sc = mods + std::size_t(mod_row) * (4 * dim) + std::size_t(chunk) * dim;
  __nv_bfloat16* yr = out + std::size_t(row) * dim;
  for (int i = tid; i < dim; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(xr[i]);
    const float y = (v - mean) * rstd * (1.0f + __bfloat162float(sc[i]));
    yr[i] = __float2bfloat16(y);
  }
}

__global__ void adaln_scale_kernel(const __nv_bfloat16* x, const __nv_bfloat16* scale, int dim, float eps,
                                   __nv_bfloat16* out) {
  __shared__ float s_sum[k_threads];
  __shared__ float s_sq[k_threads];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const __nv_bfloat16* xr = x + std::size_t(row) * dim;
  float sum = 0.0f;
  float sq = 0.0f;
  for (int i = tid; i < dim; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(xr[i]);
    sum += v;
    sq += v * v;
  }
  s_sum[tid] = sum;
  s_sq[tid] = sq;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
      s_sq[tid] += s_sq[tid + stride];
    }
    __syncthreads();
  }
  const float mean = s_sum[0] / static_cast<float>(dim);
  const float var = s_sq[0] / static_cast<float>(dim) - mean * mean;
  const float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);
  __nv_bfloat16* yr = out + std::size_t(row) * dim;
  for (int i = tid; i < dim; i += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(xr[i]);
    const float y = (v - mean) * rstd * (1.0f + __bfloat162float(scale[i]));
    yr[i] = __float2bfloat16(y);
  }
}

__global__ void gated_residual_mod_kernel(__nv_bfloat16* x, const __nv_bfloat16* branch,
                                          const __nv_bfloat16* mods, int chunk, int rows, int prefix_len, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * dim) return;
  const int row = static_cast<int>(idx / std::size_t(dim));
  const int d = static_cast<int>(idx % std::size_t(dim));
  const int mod_row = (row < prefix_len) ? 1 : 0;
  const float gate = __bfloat162float(mods[std::size_t(mod_row) * (4 * dim) + std::size_t(chunk) * dim + d]);
  const float b = __bfloat162float(branch[idx]);
  const float xv = __bfloat162float(x[idx]);
  x[idx] = __float2bfloat16(xv + b * gate);
}

__global__ void rms_rope_interleaved_kernel(__nv_bfloat16* x, const __nv_bfloat16* w, const float* cos,
                                            const float* sin, int heads, float eps) {
  __shared__ float sh[64];
  const int row = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  __nv_bfloat16* p = x + (std::size_t(row) * heads + h) * 128;
  const float e = __bfloat162float(p[2 * tid]);
  const float o = __bfloat162float(p[2 * tid + 1]);
  sh[tid] = e * e + o * o;
  __syncthreads();
  for (int s = 32; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  const float inv = rsqrtf(sh[0] / 128.0f + eps);
  const float ne = __bfloat162float(__float2bfloat16(((e * inv) * __bfloat162float(w[2 * tid]))));
  const float no = __bfloat162float(__float2bfloat16(((o * inv) * __bfloat162float(w[2 * tid + 1]))));
  const float c = cos[std::size_t(row) * 64 + tid];
  const float s = sin[std::size_t(row) * 64 + tid];
  const float r0 = c * ne - s * no;
  const float r1 = s * ne + c * no;
  p[2 * tid] = __float2bfloat16(r0);
  p[2 * tid + 1] = __float2bfloat16(r1);
}

__global__ void f32_chw_to_bf16_tokens_kernel(const float* src, __nv_bfloat16* dst, int tokens, int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(tokens) * channels) return;
  const int c = static_cast<int>(idx % std::size_t(channels));
  const int t = static_cast<int>(idx / std::size_t(channels));
  dst[idx] = __float2bfloat16(src[std::size_t(c) * tokens + t]);
}

__global__ void bf16_tokens_to_f32_chw_kernel(const __nv_bfloat16* src, float* dst, int tokens, int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(tokens) * channels) return;
  const int c = static_cast<int>(idx % std::size_t(channels));
  const int t = static_cast<int>(idx / std::size_t(channels));
  dst[std::size_t(c) * tokens + t] = __bfloat162float(src[idx]);
}

__global__ void f32_to_bf16_kernel(const float* src, __nv_bfloat16* dst, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = __float2bfloat16(src[idx]);
}

__global__ void euler_update_f32_kernel(float* x, const float* velocity, float sigma, float dt, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float xv = x[idx];
  const float v = velocity[idx];
  const float denoised = __fsub_rn(xv, __fmul_rn(v, sigma));
  const float d = __fdiv_rn(__fsub_rn(xv, denoised), sigma);
  x[idx] = __fadd_rn(xv, __fmul_rn(d, dt));
}

__global__ void euler_update_cfg_f32_kernel(float* x, const float* cond_velocity, const float* uncond_velocity,
                                            float sigma, float dt, float cfg, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float xv = x[idx];
  const float vc = cond_velocity[idx];
  const float vu = uncond_velocity[idx];
  const float v = __fadd_rn(vu, __fmul_rn(cfg, __fsub_rn(vc, vu)));
  const float denoised = __fsub_rn(xv, __fmul_rn(v, sigma));
  const float d = __fdiv_rn(__fsub_rn(xv, denoised), sigma);
  x[idx] = __fadd_rn(xv, __fmul_rn(d, dt));
}

}  // namespace

void centered_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim,
                       float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  centered_rms_norm_kernel<<<rows, k_threads, 0, stream>>>(x, w, out, dim, eps);
}

void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  gelu_tanh_inplace_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, count);
}

void silu_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  silu_inplace_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, count);
}

void silu_copy(const __nv_bfloat16* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  silu_copy_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, count);
}

void swiglu_gate_up(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int ffn, cudaStream_t stream) {
  if (rows <= 0 || ffn <= 0) return;
  const std::size_t count = std::size_t(rows) * ffn;
  swiglu_gate_up_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(gate_up, out, ffn);
}

void tanh_chunk_inplace(__nv_bfloat16* mods, int rows, int row_stride, int chunk, int dim, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  const std::size_t count = std::size_t(rows) * dim;
  tanh_chunk_inplace_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(
      mods, rows, row_stride, chunk, dim);
}

void adaln_mod(const __nv_bfloat16* x, const __nv_bfloat16* mods, int chunk, __nv_bfloat16* out, int rows, int dim,
               int prefix_len, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  adaln_mod_kernel<<<rows, k_threads, 0, stream>>>(x, mods, chunk, dim, prefix_len, eps, out);
}

void adaln_scale(const __nv_bfloat16* x, const __nv_bfloat16* scale, __nv_bfloat16* out, int rows, int dim, float eps,
                 cudaStream_t stream) {
  if (rows <= 0) return;
  adaln_scale_kernel<<<rows, k_threads, 0, stream>>>(x, scale, dim, eps, out);
}

void gated_residual_mod(__nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* mods, int chunk, int rows,
                        int dim, int prefix_len, cudaStream_t stream) {
  if (rows <= 0) return;
  const std::size_t count = std::size_t(rows) * dim;
  gated_residual_mod_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, branch, mods, chunk, rows,
                                                                               prefix_len, dim);
}

void rms_rope_interleaved(__nv_bfloat16* x, const __nv_bfloat16* w, const float* cos, const float* sin, int rows,
                          int heads, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  rms_rope_interleaved_kernel<<<dim3(rows, heads, 1), 64, 0, stream>>>(x, w, cos, sin, heads, eps);
}

void f32_chw_to_bf16_tokens(const float* src, __nv_bfloat16* dst, int tokens, int channels, cudaStream_t stream) {
  if (tokens <= 0) return;
  const std::size_t count = std::size_t(tokens) * channels;
  f32_chw_to_bf16_tokens_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, tokens, channels);
}

void bf16_tokens_to_f32_chw(const __nv_bfloat16* src, float* dst, int tokens, int channels, cudaStream_t stream) {
  if (tokens <= 0) return;
  const std::size_t count = std::size_t(tokens) * channels;
  bf16_tokens_to_f32_chw_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, tokens, channels);
}

void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0, stream);
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  f32_to_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, count);
}

void euler_update_f32(float* x, const float* velocity, float sigma, float next_sigma, std::size_t count,
                      cudaStream_t stream) {
  if (count == 0 || sigma == 0.0f) return;
  const float dt = next_sigma - sigma;
  euler_update_f32_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, velocity, sigma, dt, count);
}

void euler_update_cfg_f32(float* x, const float* cond_velocity, const float* uncond_velocity, float sigma,
                          float next_sigma, float cfg, std::size_t count, cudaStream_t stream) {
  if (count == 0 || sigma == 0.0f) return;
  const float dt = next_sigma - sigma;
  euler_update_cfg_f32_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(
      x, cond_velocity, uncond_velocity, sigma, dt, cfg, count);
}

}  // namespace tela::models::qwen_image21::kern
