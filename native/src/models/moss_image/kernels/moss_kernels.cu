#include "models/moss_image/kernels/moss_kernels.h"

#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/philox.cuh"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace tela::models::moss_image::kern {
namespace {

constexpr int k_threads = 256;

__device__ __forceinline__ float block_sum(float v, float* sh) {
  const int tid = threadIdx.x;
  sh[tid] = v;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    __syncthreads();
  }
  return sh[0];
}

__global__ void add_tensors_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
                                   std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void residual_add_kernel(__nv_bfloat16* x, const __nv_bfloat16* branch, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(branch[i]));
}

__global__ void gated_residual_add_kernel(__nv_bfloat16* x, const __nv_bfloat16* branch,
                                          const __nv_bfloat16* gate, int rows, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t count = std::size_t(rows) * dim;
  if (idx >= count) return;
  const int d = int(idx % std::size_t(dim));
  const float b = __bfloat162float(branch[idx]);
  const float g = __bfloat162float(gate[d]);
  const float gated = __bfloat162float(__float2bfloat16(b * g));
  x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + gated);
}

__global__ void bias_add_bf16_kernel(__nv_bfloat16* y, const __nv_bfloat16* bias, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int d = int(idx % std::size_t(cols));
  y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(bias[d]));
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* x, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16(v / (1.f + __expf(-v)));
  }
}

__global__ void silu_mul_bf16_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                                     std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = __bfloat162float(__float2bfloat16(__bfloat162float(gate[i]) / (1.f + __expf(-__bfloat162float(gate[i])))));
  out[i] = __float2bfloat16(g * __bfloat162float(up[i]));
}

__global__ void rms_norm_plain_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int dim,
                                      float eps) {
  __shared__ float sh[k_threads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x + std::size_t(row) * dim;
  float sumsq = 0.f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(xr[i]);
    sumsq += v * v;
  }
  const float inv = rsqrtf(block_sum(sumsq, sh) / float(dim) + eps);
  __syncthreads();
  __nv_bfloat16* yr = out + std::size_t(row) * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float n = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * inv));
    yr[i] = __float2bfloat16(n * __bfloat162float(w[i]));
  }
}

__global__ void rms_norm_qwen_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int dim,
                                     float eps) {
  __shared__ float sh[k_threads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x + std::size_t(row) * dim;
  float sumsq = 0.f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(xr[i]);
    sumsq += v * v;
  }
  const float inv = rsqrtf(block_sum(sumsq, sh) / float(dim) + eps);
  __syncthreads();
  __nv_bfloat16* yr = out + std::size_t(row) * dim;
  for (int i = tid; i < dim; i += blockDim.x)
    yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * (1.f + __bfloat162float(w[i])));
}

__global__ void rms_norm_gated_kernel(const __nv_bfloat16* x, const __nv_bfloat16* gate, const __nv_bfloat16* w,
                                      __nv_bfloat16* out, int dim, float eps) {
  __shared__ float sh[128];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x + std::size_t(row) * dim;
  float sumsq = 0.f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(xr[i]);
    sumsq += v * v;
  }
  sh[tid] = sumsq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  const float inv = rsqrtf(sh[0] / float(dim) + eps);
  __syncthreads();
  __nv_bfloat16* yr = out + std::size_t(row) * dim;
  const __nv_bfloat16* gr = gate + std::size_t(row) * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float n = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * inv));
    const float nw = __bfloat162float(__float2bfloat16(n * __bfloat162float(w[i])));
    const float z = __bfloat162float(gr[i]);
    const float silu = z / (1.f + __expf(-z));
    yr[i] = __float2bfloat16(nw * silu);
  }
}

__global__ void modulate_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                                     const __nv_bfloat16* shift, __nv_bfloat16* out, int dim, float eps) {
  __shared__ float sh[k_threads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xr = x + std::size_t(row) * dim;
  float sumsq = 0.f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(xr[i]);
    sumsq += v * v;
  }
  const float inv = rsqrtf(block_sum(sumsq, sh) / float(dim) + eps);
  __syncthreads();
  __nv_bfloat16* yr = out + std::size_t(row) * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float n = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * inv));
    const float nw = __bfloat162float(__float2bfloat16(n * __bfloat162float(w[i])));
    const float t = __bfloat162float(__float2bfloat16(nw * (1.f + __bfloat162float(scale[i]))));
    yr[i] = __float2bfloat16(t + __bfloat162float(shift[i]));
  }
}

__global__ void split_qkv_kernel(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                                 int rows, int dim) {
  const int chunks = dim / 8;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * chunks) return;
  const int row = int(idx / std::size_t(chunks));
  const int c = int(idx % std::size_t(chunks));
  const std::size_t src = std::size_t(row) * (3 * dim) + std::size_t(c) * 8;
  const std::size_t dst = std::size_t(row) * dim + std::size_t(c) * 8;
  *reinterpret_cast<uint4*>(q + dst) = *reinterpret_cast<const uint4*>(qkv + src);
  *reinterpret_cast<uint4*>(k + dst) = *reinterpret_cast<const uint4*>(qkv + src + dim);
  *reinterpret_cast<uint4*>(v + dst) = *reinterpret_cast<const uint4*>(qkv + src + 2 * dim);
}

__global__ void qk_norm_rope_128_kernel(__nv_bfloat16* q, const __nv_bfloat16* qw, __nv_bfloat16* k,
                                        const __nv_bfloat16* kw, const __nv_bfloat16* cos, const __nv_bfloat16* sin,
                                        int heads) {
  __shared__ float sh[128];
  const int row = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const std::size_t off = (std::size_t(row) * heads + h) * 128;
  const __nv_bfloat16* cr = cos + std::size_t(row) * 128;
  const __nv_bfloat16* sr = sin + std::size_t(row) * 128;
  for (int pass = 0; pass < 2; ++pass) {
    __nv_bfloat16* p = (pass == 0 ? q : k) + off;
    const __nv_bfloat16* w = pass == 0 ? qw : kw;
    float sumsq = 0.f;
    if (tid < 64) {
      const float a = __bfloat162float(p[tid]);
      const float b = __bfloat162float(p[tid + 64]);
      sumsq = a * a + b * b;
    }
    sh[tid] = sumsq;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (tid < s) sh[tid] += sh[tid + s];
      __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / 128.f + 1e-6f);
    __syncthreads();
    float normed[2];
    if (tid < 64) {
      const float n0 = __bfloat162float(__float2bfloat16(__bfloat162float(p[tid]) * inv));
      const float n1 = __bfloat162float(__float2bfloat16(__bfloat162float(p[tid + 64]) * inv));
      normed[0] = __bfloat162float(__float2bfloat16(n0 * __bfloat162float(w[tid])));
      normed[1] = __bfloat162float(__float2bfloat16(n1 * __bfloat162float(w[tid + 64])));
      sh[tid] = normed[0];
      sh[tid + 64] = normed[1];
    }
    __syncthreads();
    if (tid < 64) {
      const float low = normed[0];
      const float high = normed[1];
      const float p0 = __bfloat162float(__float2bfloat16(low * __bfloat162float(cr[tid])));
      const float p1 = __bfloat162float(__float2bfloat16(-high * __bfloat162float(sr[tid])));
      const float o0 = __bfloat162float(__float2bfloat16(p0 + p1));
      const float q0 = __bfloat162float(__float2bfloat16(high * __bfloat162float(cr[tid + 64])));
      const float q1 = __bfloat162float(__float2bfloat16(low * __bfloat162float(sr[tid + 64])));
      const float o1 = __bfloat162float(__float2bfloat16(q0 + q1));
      p[tid] = __float2bfloat16(o0);
      p[tid + 64] = __float2bfloat16(o1);
    }
    __syncthreads();
  }
}

__global__ void qwen_split_qgate_kernel(const __nv_bfloat16* qg, __nv_bfloat16* q, __nv_bfloat16* gate, int rows) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * 16 * 256) return;
  const int rem = int(idx % (std::size_t(16) * 256));
  const int row = int(idx / (std::size_t(16) * 256));
  const int h = rem / 256;
  const int j = rem % 256;
  const std::size_t src = std::size_t(row) * 8192 + std::size_t(h) * 512 + std::size_t(j);
  q[idx] = qg[src];
  gate[idx] = qg[src + 256];
}

__global__ void qwen_norm_rope_256_kernel(__nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* cos,
                                          const __nv_bfloat16* sin, int heads, float eps) {
  __shared__ float sh[256];
  __shared__ float normed[256];
  const int row = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  __nv_bfloat16* p = x + (std::size_t(row) * heads + h) * 256;
  const float v = __bfloat162float(p[tid]);
  sh[tid] = v * v;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  const float inv = rsqrtf(sh[0] / 256.f + eps);
  __syncthreads();
  const float n = __bfloat162float(__float2bfloat16(v * inv * (1.f + __bfloat162float(w[tid]))));
  normed[tid] = n;
  __syncthreads();
  if (tid >= 64) {
    p[tid] = __float2bfloat16(normed[tid]);
  } else {
    const __nv_bfloat16* cr = cos + std::size_t(row) * 64;
    const __nv_bfloat16* sr = sin + std::size_t(row) * 64;
    const float a = normed[tid];
    const float rot = (tid < 32) ? -normed[tid + 32] : normed[tid - 32];
    const float p0 = __bfloat162float(__float2bfloat16(a * __bfloat162float(cr[tid])));
    const float p1 = __bfloat162float(__float2bfloat16(rot * __bfloat162float(sr[tid])));
    p[tid] = __float2bfloat16(p0 + p1);
  }
}

__global__ void qwen_gate_mul_kernel(__nv_bfloat16* x, const __nv_bfloat16* gate, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = __bfloat162float(gate[i]);
  const float sig = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-g))));
  x[i] = __float2bfloat16(__bfloat162float(x[i]) * sig);
}

__global__ void conv1d_silu_kernel(const __nv_bfloat16* mixed, const __nv_bfloat16* weight, __nv_bfloat16* out,
                                   int seq, int channels) {
  const int t = int(blockIdx.x);
  for (int c = int(threadIdx.x); c < channels; c += int(blockDim.x)) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx = t - 3 + k;
      if (idx >= 0) acc += __bfloat162float(mixed[std::size_t(idx) * channels + c]) *
                         __bfloat162float(weight[std::size_t(c) * 4 + k]);
    }
    const float conv = __bfloat162float(__float2bfloat16(acc));
    out[std::size_t(t) * channels + c] = __float2bfloat16(conv / (1.f + __expf(-conv)));
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
}

__global__ void qwen_gate_g_kernel(const __nv_bfloat16* a, const float* dt_bias, const float* a_log, float* g,
                                   int seq) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(seq) * 32) return;
  const int h = int(idx % 32);
  const float x = __bfloat162float(a[idx]) + dt_bias[h];
  const float sp = x > 20.f ? x : log1pf(__expf(x));
  g[idx] = -__expf(a_log[h]) * sp;
}

__global__ void __launch_bounds__(128) delta_recurrent_kernel(const __nv_bfloat16* mixed,
                                                              const __nv_bfloat16* b, const float* g,
                                                              __nv_bfloat16* out, int seq) {
  extern __shared__ float smem[];
  float* const S = smem;
  float* const qv = S + 16384;
  float* const kv = qv + 128;
  float* const vv = kv + 128;
  __shared__ float red_q[4];
  __shared__ float red_k[4];
  const int h = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int kh = h >> 1;
  const float scale = rsqrtf(128.f);
  for (int i = tid; i < 16384; i += 128) S[i] = 0.f;
  __syncthreads();
  for (int t = 0; t < seq; ++t) {
    const __nv_bfloat16* const base = mixed + std::size_t(t) * 8192;
    const __nv_bfloat16* qp = base + std::size_t(kh) * 128;
    const __nv_bfloat16* kp = base + 2048 + std::size_t(kh) * 128;
    const __nv_bfloat16* vp = base + 4096 + std::size_t(h) * 128;
    const float qval = __bfloat162float(qp[tid]);
    const float kval = __bfloat162float(kp[tid]);
    const float sq = warp_sum(qval * qval);
    const float sk = warp_sum(kval * kval);
    if ((tid & 31) == 0) {
      red_q[warp] = sq;
      red_k[warp] = sk;
    }
    __syncthreads();
    const float inv_q = rsqrtf(red_q[0] + red_q[1] + red_q[2] + red_q[3] + 1e-6f);
    const float inv_k = rsqrtf(red_k[0] + red_k[1] + red_k[2] + red_k[3] + 1e-6f);
    qv[tid] = qval * inv_q * scale;
    kv[tid] = kval * inv_k;
    vv[tid] = __bfloat162float(vp[tid]);
    __syncthreads();
    const float decay = __expf(g[std::size_t(t) * 32 + h]);
    const float bval = __bfloat162float(b[std::size_t(t) * 32 + h]);
    const float beta = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-bval))));
    float mem = 0.f;
    for (int kk = 0; kk < 128; ++kk) {
      float s = S[kk * 128 + tid] * decay;
      S[kk * 128 + tid] = s;
      mem += s * kv[kk];
    }
    const float delta = (vv[tid] - mem) * beta;
    float o = 0.f;
    for (int kk = 0; kk < 128; ++kk) {
      const float s = S[kk * 128 + tid] + kv[kk] * delta;
      S[kk * 128 + tid] = s;
      o += s * qv[kk];
    }
    out[(std::size_t(t) * 32 + h) * 128 + tid] = __float2bfloat16(o);
    __syncthreads();
  }
}

__global__ void situ_kernel(const __nv_bfloat16* u_ptr, const __nv_bfloat16* g_ptr, __nv_bfloat16* out, int rows,
                            int cols, int u_stride, int g_stride) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int c = int(idx % std::size_t(cols));
  const int row = int(idx / std::size_t(cols));
  const float u = __bfloat162float(u_ptr[std::size_t(row) * u_stride + c]);
  const float g = __bfloat162float(g_ptr[std::size_t(row) * g_stride + c]);
  const float gu = tanhf(g * 0.25f);
  const float a = (4.f * gu) * (1.f / (1.f + __expf(-g)));
  const float b = 25.f * tanhf(u * 0.04f);
  out[idx] = __float2bfloat16(a * b);
}

__global__ void copy_bf16_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = src[i];
}

__global__ void f32_chw_to_tokens_kernel(const float* src, __nv_bfloat16* dst, int tokens, int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(tokens) * channels) return;
  const int c = int(idx % std::size_t(channels));
  const int t = int(idx / std::size_t(channels));
  dst[idx] = __float2bfloat16(src[std::size_t(c) * tokens + t]);
}

__global__ void tokens_to_f32_chw_kernel(const __nv_bfloat16* src, float* dst, int tokens, int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(tokens) * channels) return;
  const int c = int(idx % std::size_t(channels));
  const int t = int(idx / std::size_t(channels));
  dst[std::size_t(c) * tokens + t] = __bfloat162float(src[idx]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16(src[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __bfloat162float(src[i]);
}

__global__ void euler_update_f32_kernel(float* __restrict__ x, const float* __restrict__ cond,
                                        const float* __restrict__ uncond, float dt, float cfg, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float u = uncond[i];
  const float c = cond[i];
  const float vel = fmaf(cfg, c - u, u);
  x[i] = fmaf(dt, vel, x[i]);
}

__global__ void vae_unpatchify_kernel(const float* __restrict__ latent, const float* __restrict__ bn_mean,
                                      const float* __restrict__ bn_var, float* __restrict__ out, int h, int w) {
  const int h2 = 2 * h;
  const int w2 = 2 * w;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(32) * h2 * w2;
  if (idx >= total) return;
  const int x = int(idx % std::size_t(w2));
  const int y = int((idx / std::size_t(w2)) % std::size_t(h2));
  const int c = int(idx / (std::size_t(w2) * h2));
  const int iy = y >> 1;
  const int ix = x >> 1;
  const int l = c * 4 + (y & 1) * 2 + (x & 1);
  const float v = latent[(std::size_t(l) * h + iy) * w + ix];
  out[idx] = v * sqrtf(bn_var[l] + 1e-4f) + bn_mean[l];
}

}  // namespace

void add_tensors(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, std::size_t count,
                 cudaStream_t stream) {
  if (count == 0) return;
  add_tensors_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(a, b, out, count);
}

void residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  residual_add_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, branch, count);
}

void gated_residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* gate, int rows, int dim,
                        cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  const std::size_t count = std::size_t(rows) * dim;
  gated_residual_add_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, branch, gate, rows, dim);
}

void bias_add_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const std::size_t count = std::size_t(rows) * cols;
  bias_add_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(y, bias, cols);
}

void silu_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  silu_inplace_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, count);
}

void silu_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                   cudaStream_t stream) {
  if (count == 0) return;
  silu_mul_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(gate, up, out, count);
}

void rms_norm_plain(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim,
                    float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  rms_norm_plain_kernel<<<rows, k_threads, 0, stream>>>(x, w, out, dim, eps);
}

void rms_norm_qwen(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim, float eps,
                   cudaStream_t stream) {
  if (rows <= 0) return;
  rms_norm_qwen_kernel<<<rows, k_threads, 0, stream>>>(x, w, out, dim, eps);
}

void rms_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* gate, const __nv_bfloat16* w, __nv_bfloat16* out,
                    int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  rms_norm_gated_kernel<<<rows, 128, 0, stream>>>(x, gate, w, out, dim, eps);
}

void modulate_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                   const __nv_bfloat16* shift, __nv_bfloat16* out, int rows, int dim, float eps,
                   cudaStream_t stream) {
  if (rows <= 0) return;
  modulate_norm_kernel<<<rows, k_threads, 0, stream>>>(x, w, scale, shift, out, dim, eps);
}

void split_qkv(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, int rows, int dim,
               cudaStream_t stream) {
  if (rows <= 0) return;
  if (dim % 8 != 0) throw std::invalid_argument("moss split_qkv: dim must be a multiple of 8");
  const std::size_t tasks = std::size_t(rows) * (dim / 8);
  split_qkv_kernel<<<unsigned((tasks + 255) / 256), 256, 0, stream>>>(qkv, q, k, v, rows, dim);
}

void qk_norm_rope_128(__nv_bfloat16* q, const __nv_bfloat16* qw, __nv_bfloat16* k, const __nv_bfloat16* kw,
                      const __nv_bfloat16* cos, const __nv_bfloat16* sin, int rows, int heads, cudaStream_t stream) {
  if (rows <= 0) return;
  qk_norm_rope_128_kernel<<<dim3(rows, heads), 128, 0, stream>>>(q, qw, k, kw, cos, sin, heads);
}

void situ(const __nv_bfloat16* u, const __nv_bfloat16* g, __nv_bfloat16* out, int rows, int cols, int u_stride,
          int g_stride, cudaStream_t stream) {
  if (rows <= 0) return;
  const std::size_t count = std::size_t(rows) * cols;
  situ_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(u, g, out, rows, cols, u_stride, g_stride);
}

void copy_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  copy_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(dst, src, count);
}

void f32_chw_to_tokens(const float* src, __nv_bfloat16* dst, int tokens, int channels, cudaStream_t stream) {
  if (tokens <= 0) return;
  const std::size_t count = std::size_t(tokens) * channels;
  f32_chw_to_tokens_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, tokens, channels);
}

void tokens_to_f32_chw(const __nv_bfloat16* src, float* dst, int tokens, int channels, cudaStream_t stream) {
  if (tokens <= 0) return;
  const std::size_t count = std::size_t(tokens) * channels;
  tokens_to_f32_chw_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, tokens, channels);
}

void qwen_split_qgate(const __nv_bfloat16* qg, __nv_bfloat16* q, __nv_bfloat16* gate, int rows, int heads,
                      cudaStream_t stream) {
  if (rows <= 0) return;
  if (heads != 16) throw std::invalid_argument("moss qwen_split_qgate: expected 16 heads");
  const std::size_t count = std::size_t(rows) * 16 * 256;
  qwen_split_qgate_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(qg, q, gate, rows);
}

void qwen_norm_rope_256(__nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* cos,
                        const __nv_bfloat16* sin, int rows, int heads, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  qwen_norm_rope_256_kernel<<<dim3(rows, heads), 256, 0, stream>>>(x, w, cos, sin, heads, eps);
}

void qwen_gate_mul(__nv_bfloat16* x, const __nv_bfloat16* gate, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  qwen_gate_mul_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, gate, count);
}

void conv1d_silu(const __nv_bfloat16* mixed, const __nv_bfloat16* weight, __nv_bfloat16* out, int seq, int channels,
                 cudaStream_t stream) {
  if (seq <= 0) return;
  conv1d_silu_kernel<<<seq, 256, 0, stream>>>(mixed, weight, out, seq, channels);
}

void qwen_gate_g(const __nv_bfloat16* a, const float* dt_bias, const float* a_log, float* g, int seq,
                 cudaStream_t stream) {
  if (seq <= 0) return;
  const std::size_t count = std::size_t(seq) * 32;
  qwen_gate_g_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(a, dt_bias, a_log, g, seq);
}

void delta_recurrent(const __nv_bfloat16* mixed, const __nv_bfloat16* b, const float* g, __nv_bfloat16* out,
                     int seq, cudaStream_t stream) {
  if (seq <= 0) return;
  constexpr std::size_t kSmemBytes = (16384 + 384) * sizeof(float);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(delta_recurrent_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes));
    configured = true;
  }
  delta_recurrent_kernel<<<32, 128, kSmemBytes, stream>>>(mixed, b, g, out, seq);
}

void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0, stream);
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  f32_to_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, count);
}

void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  bf16_to_f32_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, count);
}

void euler_update_f32(float* x, const float* cond, const float* uncond, float dt, float cfg, std::size_t count,
                      cudaStream_t stream) {
  if (count == 0) return;
  euler_update_f32_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, cond, uncond, dt, cfg, count);
}

void vae_unpatchify(const float* latent, const float* bn_mean, const float* bn_var, float* out, int h, int w,
                    cudaStream_t stream) {
  const std::size_t total = std::size_t(32) * (2 * h) * (2 * w);
  vae_unpatchify_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(latent, bn_mean, bn_var, out, h, w);
}

}  // namespace tela::models::moss_image::kern
