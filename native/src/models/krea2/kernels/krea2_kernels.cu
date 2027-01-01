#include "models/krea2/kernels/krea2_kernels.h"

#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/philox.cuh"
#include "kernels/linear/convrot.cuh"

#include <cstddef>
#include <stdexcept>

namespace tela::models::krea2::kern {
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

__global__ void __launch_bounds__(7 * 32, 2) modulate_norm_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale, const __nv_bfloat16* __restrict__ shift, std::int8_t* __restrict__ codes,
    float* __restrict__ scales, int cols, float eps) {
  constexpr int kWarps = 7;
  constexpr int kHalf = kWarps * 2;
  constexpr int kStride = tela::linear::k_convrot_group16_smem_stride;
  __shared__ float scratch[kHalf * kStride];
  __shared__ float warp_red[kWarps];
  const int row = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  const int n_groups = cols / 256;
  float* const sm = scratch + hw * kStride;
  const std::size_t row_base = std::size_t(row) * cols;
  float v[2][16];
  float ss = 0.f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int g = hw + p * kHalf;
    if (g >= n_groups) continue;
    const std::uint16_t* const xp = reinterpret_cast<const std::uint16_t*>(x + row_base + g * 256 + 16 * t);
    const uint4 r0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 r1 = *reinterpret_cast<const uint4*>(xp + 8);
    const auto* h0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const auto* h1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f0 = __bfloat1622float2(h0[k]);
      const float2 f1 = __bfloat1622float2(h1[k]);
      v[p][2 * k] = f0.x;
      v[p][2 * k + 1] = f0.y;
      v[p][8 + 2 * k] = f1.x;
      v[p][8 + 2 * k + 1] = f1.y;
      ss = fmaf(f0.x, f0.x, ss);
      ss = fmaf(f0.y, f0.y, ss);
      ss = fmaf(f1.x, f1.x, ss);
      ss = fmaf(f1.y, f1.y, ss);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  if (lane == 0) warp_red[warp] = ss;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w_ = 0; w_ < kWarps; ++w_) total += warp_red[w_];
  const float inv = rsqrtf(total / float(cols) + eps);
  __syncthreads();
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int g = hw + p * kHalf;
    if (g >= n_groups) continue;
    const int col = g * 256 + 16 * t;
    const uint4 wr0 = __ldg(reinterpret_cast<const uint4*>(w + col));
    const uint4 wr1 = __ldg(reinterpret_cast<const uint4*>(w + col + 8));
    uint4 sr0 = make_uint4(0, 0, 0, 0), sr1 = make_uint4(0, 0, 0, 0);
    if (scale) {
      sr0 = __ldg(reinterpret_cast<const uint4*>(scale + col));
      sr1 = __ldg(reinterpret_cast<const uint4*>(scale + col + 8));
    }
    uint4 tr0 = make_uint4(0, 0, 0, 0), tr1 = make_uint4(0, 0, 0, 0);
    if (shift) {
      tr0 = __ldg(reinterpret_cast<const uint4*>(shift + col));
      tr1 = __ldg(reinterpret_cast<const uint4*>(shift + col + 8));
    }
    const auto* wh0 = reinterpret_cast<const __nv_bfloat162*>(&wr0);
    const auto* wh1 = reinterpret_cast<const __nv_bfloat162*>(&wr1);
    const auto* sh0 = reinterpret_cast<const __nv_bfloat162*>(&sr0);
    const auto* sh1 = reinterpret_cast<const __nv_bfloat162*>(&sr1);
    const auto* th0 = reinterpret_cast<const __nv_bfloat162*>(&tr0);
    const auto* th1 = reinterpret_cast<const __nv_bfloat162*>(&tr1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 w0 = __bfloat1622float2(wh0[k]), w1 = __bfloat1622float2(wh1[k]);
      const float2 s0 = __bfloat1622float2(sh0[k]), s1 = __bfloat1622float2(sh1[k]);
      const float2 t0 = __bfloat1622float2(th0[k]), t1 = __bfloat1622float2(th1[k]);
      float a = v[p][2 * k] * inv * (1.f + w0.x);
      float b = v[p][2 * k + 1] * inv * (1.f + w0.y);
      float c = v[p][8 + 2 * k] * inv * (1.f + w1.x);
      float d = v[p][8 + 2 * k + 1] * inv * (1.f + w1.y);
      if (scale) {
        a *= 1.f + s0.x;
        b *= 1.f + s0.y;
        c *= 1.f + s1.x;
        d *= 1.f + s1.y;
      }
      if (shift) {
        a += t0.x;
        b += t0.y;
        c += t1.x;
        d += t1.y;
      }
      v[p][2 * k] = __bfloat162float(__float2bfloat16(a));
      v[p][2 * k + 1] = __bfloat162float(__float2bfloat16(b));
      v[p][8 + 2 * k] = __bfloat162float(__float2bfloat16(c));
      v[p][8 + 2 * k + 1] = __bfloat162float(__float2bfloat16(d));
    }
    tela::linear::rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    if (p == 0) asm volatile("" : "+f"(peak));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, off));
  if (lane == 0) warp_red[warp] = peak;
  __syncthreads();
  peak = 0.f;
#pragma unroll
  for (int w_ = 0; w_ < kWarps; ++w_) peak = fmaxf(peak, warp_red[w_]);
  const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
  if (tid == 0) scales[row] = top / 127.f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int g = hw + p * kHalf;
    if (g >= n_groups) continue;
    const uint4 packed = tela::kernels::pack_s8x16(v[p], inv_scale);
    tela::l2::store_f32x4_cs(reinterpret_cast<float*>(codes + row_base + g * 256 + 16 * t),
                             *reinterpret_cast<const float4*>(&packed));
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
    float v = __bfloat162float(xr[i]) * inv * (1.f + __bfloat162float(w[i]));
    if (scale) v *= (1.f + __bfloat162float(scale[i]));
    if (shift) v += __bfloat162float(shift[i]);
    yr[i] = __float2bfloat16(v);
  }
}

__global__ void silu_mul_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                                std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = __bfloat162float(gate[i]);
  out[i] = __float2bfloat16((g / (1.f + __expf(-g))) * __bfloat162float(up[i]));
}

__device__ __forceinline__ float gelu_tanh(float v) {
  return 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

__global__ void gelu_tanh_kernel(__nv_bfloat16* x, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  x[i] = __float2bfloat16(gelu_tanh(__bfloat162float(x[i])));
}

__global__ void add_modulation_kernel(const __nv_bfloat16* temb, const __nv_bfloat16* table, __nv_bfloat16* out,
                                      int rows, int dim) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t count = std::size_t(rows) * dim;
  if (i >= count) return;
  const int d = int(i % std::size_t(dim));
  out[i] = __float2bfloat16(__bfloat162float(temb[d]) + __bfloat162float(table[i]));
}

__global__ void gated_residual_add_kernel(__nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* gate,
                                          int dim) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int d = int(i % std::size_t(dim));
  x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(gate[d]) * __bfloat162float(branch[i]));
}

__global__ void __launch_bounds__(256) gated_residual_add_vec8_kernel(__nv_bfloat16* __restrict__ x,
                                                                     const __nv_bfloat16* __restrict__ branch,
                                                                     const __nv_bfloat16* __restrict__ gate,
                                                                     int rows, int dim) {
  extern __shared__ __align__(16) __nv_bfloat16 s_gate[];
  const int tid = int(threadIdx.x);
  const int chunks = dim >> 3;
  const uint4* const gp = reinterpret_cast<const uint4*>(gate);
  uint4* const sg = reinterpret_cast<uint4*>(s_gate);
  for (int c = tid; c < chunks; c += 256) sg[c] = gp[c];
  __syncthreads();
  const int r0 = int(blockIdx.x) * 8;
  const int r_end = min(r0 + 8, rows);
  for (int r = r0; r < r_end; ++r) {
    const uint4* const xp = reinterpret_cast<const uint4*>(x + std::size_t(r) * dim);
    const uint4* const bp = reinterpret_cast<const uint4*>(branch + std::size_t(r) * dim);
    uint4* const yp = reinterpret_cast<uint4*>(x + std::size_t(r) * dim);
    for (int c = tid; c < chunks; c += 256) {
      const uint4 xv = xp[c];
      const uint4 bv = bp[c];
      const uint4 gv = sg[c];
      const auto* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const auto* bh = reinterpret_cast<const __nv_bfloat162*>(&bv);
      const auto* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
      uint4 out;
      auto* oh = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 xf = __bfloat1622float2(xh[k]);
        const float2 bf = __bfloat1622float2(bh[k]);
        const float2 gf = __bfloat1622float2(gh[k]);
        oh[k] = __floats2bfloat162_rn(xf.x + gf.x * bf.x, xf.y + gf.y * bf.y);
      }
      yp[c] = out;
    }
  }
}

__global__ void bias_add_kernel(__nv_bfloat16* y, const float* bias, int cols) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int d = int(i % std::size_t(cols));
  y[i] = __float2bfloat16(__bfloat162float(y[i]) + bias[d]);
}

__global__ void project_layers_kernel(const __nv_bfloat16* hidden, const std::int8_t* w, float scale,
                                      __nv_bfloat16* out, int dim, int layers) {
  const int token = blockIdx.x;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = 0.f;
    for (int l = 0; l < layers; ++l)
      acc += __bfloat162float(hidden[(std::size_t(token) * layers + l) * dim + d]) * (float(w[l]) * scale);
    out[std::size_t(token) * dim + d] = __float2bfloat16(acc);
  }
}

__global__ void qk_norm_rope_kernel(__nv_bfloat16* q, const __nv_bfloat16* w, const float* cos_tbl,
                                    const float* sin_tbl, int heads, int dim) {
  __shared__ float sh[k_threads];
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  __nv_bfloat16* qr = q + (std::size_t(row) * heads + head) * dim;
  float sumsq = 0.f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(qr[i]);
    sumsq += v * v;
  }
  const float inv = rsqrtf(block_sum(sumsq, sh) / float(dim) + 1e-5f);
  __syncthreads();
  const float* cosr = cos_tbl + std::size_t(row) * dim;
  const float* sinr = sin_tbl + std::size_t(row) * dim;
  for (int i = tid * 2; i < dim; i += blockDim.x * 2) {
    const float x0 = __bfloat162float(qr[i]) * inv * (1.f + __bfloat162float(w[i]));
    const float x1 = __bfloat162float(qr[i + 1]) * inv * (1.f + __bfloat162float(w[i + 1]));
    const float c = cosr[i / 2];
    const float s = sinr[i / 2];
    qr[i] = __float2bfloat16(x0 * c - x1 * s);
    qr[i + 1] = __float2bfloat16(x0 * s + x1 * c);
  }
}

__global__ void __launch_bounds__(256) qk_norm_rope_warp_kernel(__nv_bfloat16* __restrict__ q,
                                                                const __nv_bfloat16* __restrict__ w,
                                                                const float* __restrict__ cos_tbl,
                                                                const float* __restrict__ sin_tbl, int heads) {
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* const cosr = cos_tbl + std::size_t(row) * 128;
  const float* const sinr = sin_tbl + std::size_t(row) * 128;
  const float2 c0 = *reinterpret_cast<const float2*>(cosr + 2 * lane);
  const float2 s0 = *reinterpret_cast<const float2*>(sinr + 2 * lane);
  const uint2 wraw = *reinterpret_cast<const uint2*>(w + 4 * lane);
  const auto* wh = reinterpret_cast<const __nv_bfloat162*>(&wraw);
  const float2 w01 = __bfloat1622float2(wh[0]);
  const float2 w23 = __bfloat1622float2(wh[1]);
  const float w0 = 1.f + w01.x, w1 = 1.f + w01.y, w2 = 1.f + w23.x, w3 = 1.f + w23.y;
  __nv_bfloat16* const base = q + std::size_t(row) * heads * 128;
  for (int h = warp; h < heads; h += 8) {
    __nv_bfloat16* const qr = base + std::size_t(h) * 128 + 4 * lane;
    const uint2 raw = *reinterpret_cast<const uint2*>(qr);
    const auto* qh = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 q01 = __bfloat1622float2(qh[0]);
    const float2 q23 = __bfloat1622float2(qh[1]);
    float ss = q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const float inv = rsqrtf(ss / 128.f + 1e-5f);
    const float x0 = q01.x * inv * w0, x1 = q01.y * inv * w1;
    const float x2 = q23.x * inv * w2, x3 = q23.y * inv * w3;
    uint2 out;
    auto* oh = reinterpret_cast<__nv_bfloat162*>(&out);
    oh[0] = __floats2bfloat162_rn(x0 * c0.x - x1 * s0.x, x0 * s0.x + x1 * c0.x);
    oh[1] = __floats2bfloat162_rn(x2 * c0.y - x3 * s0.y, x2 * s0.y + x3 * c0.y);
    *reinterpret_cast<uint2*>(qr) = out;
  }
}

constexpr int k_fa_d = 128;
constexpr int k_fa_dch = k_fa_d / 8;
constexpr int k_fa_nw = 4;
constexpr int k_fa_nt = k_fa_nw * 32;
constexpr int k_fa_br = k_fa_nw * 16;
constexpr int k_fa_bc = 32;
constexpr int k_fa_smem_bytes = k_fa_br * k_fa_d * int(sizeof(std::uint16_t)) +
                                 k_fa_bc * k_fa_d * int(sizeof(std::uint16_t));
constexpr float k_log2e = 1.4426950408889634074f;

__device__ __forceinline__ void stage_kv_tile_fa(std::uint16_t* dst, const std::uint16_t* ptr, int kv_heads, int g,
                                                  int j0, int kv_end, int tid) {
  for (int id = tid; id < k_fa_bc * k_fa_dch; id += k_fa_nt) {
    const int row = id >> 4;
    const int c = id & 15;
    const int j = j0 + row;
    const int bytes = (j < kv_end) ? 16 : 0;
    const int j_clamped = (j < kv_end) ? j : (kv_end - 1);
    const std::uint16_t* const src = ptr + (std::size_t(j_clamped) * kv_heads + g) * k_fa_d + c * 8;
    tela::kernels::cp_async16(dst + tela::kernels::swizzle_chunk<k_fa_dch>(row, c), src, bytes);
  }
  tela::kernels::cp_async_commit();
}

__global__ void __launch_bounds__(k_fa_nt, 3)
attention_kernel(const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
                 const std::uint16_t* __restrict__ v, std::uint16_t* __restrict__ out,
                 const std::uint16_t* __restrict__ gate, int q_heads, int kv_heads, int seq, int causal) {
  using namespace tela::kernels;
  extern __shared__ __align__(128) char smc[];
  std::uint16_t* const s_q = reinterpret_cast<std::uint16_t*>(smc);
  std::uint16_t* const s_kv = s_q + k_fa_br * k_fa_d;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int g = static_cast<int>(blockIdx.y);
  const int gqa = q_heads / kv_heads;
  const int rows = seq * gqa;
  const int bx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                        : static_cast<int>(blockIdx.x);
  const int r0 = bx * k_fa_br;
  const int b = static_cast<int>(blockIdx.z);
  const std::size_t q_base = std::size_t(b) * seq * q_heads * k_fa_d;
  const std::size_t kv_base = std::size_t(b) * seq * kv_heads * k_fa_d;

  for (int id = tid; id < k_fa_br * k_fa_dch; id += k_fa_nt) {
    const int r = id >> 4;
    const int c = id & 15;
    const int row_idx = (r0 + r < rows) ? (r0 + r) : (rows - 1);
    const int t = row_idx / gqa;
    const int h = g * gqa + (row_idx - t * gqa);
    cp_async16(s_q + swizzle_chunk<k_fa_dch>(r, c),
               q + q_base + (std::size_t(t) * q_heads + h) * k_fa_d + c * 8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int row_hi = (r0 + k_fa_br - 1 < rows) ? (r0 + k_fa_br - 1) : (rows - 1);
  const int qpos_cta_min = r0 / gqa;
  const int qpos_cta_max = row_hi / gqa;
  const int kv_cta_end = causal ? min(qpos_cta_max + 1, seq) : seq;

  int qpos[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
    qpos[r] = row_idx / gqa;
  }

  float o[k_fa_d / 8][4];
#pragma unroll
  for (int dt = 0; dt < k_fa_d / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.0f, 0.0f};
  const float scale_log2e = rsqrtf(static_cast<float>(k_fa_d)) * k_log2e;

#pragma unroll 1
  for (int j0 = 0; j0 < kv_cta_end; j0 += k_fa_bc) {
    stage_kv_tile_fa(s_kv, k + kv_base, kv_heads, g, j0, kv_cta_end, tid);
    cp_async_wait<0>();
    __syncthreads();

    float sc[k_fa_bc / 8][4];
#pragma unroll
    for (int nt = 0; nt < k_fa_bc / 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll 2
    for (int kk = 0; kk < k_fa_dch / 2; ++kk) {
      std::uint32_t qa[4];
      ldmatrix_x4(qa, s_q + swizzle_chunk<k_fa_dch>(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
      for (int np0 = 0; np0 < k_fa_bc / 16; np0 += 2) {
        std::uint32_t kb[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          ldmatrix_x4(kb[np], s_kv + swizzle_chunk<k_fa_dch>(
                                           (np0 + np) * 16 + (lane & 7) + ((lane >> 4) << 3),
                                           kk * 2 + ((lane >> 3) & 1)));
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          mma_m16n8k16_bf16(sc[2 * (np0 + np)], qa, kb[np][0], kb[np][1]);
          mma_m16n8k16_bf16(sc[2 * (np0 + np) + 1], qa, kb[np][2], kb[np][3]);
        }
      }
    }
    __syncthreads();

    stage_kv_tile_fa(s_kv, v + kv_base, kv_heads, g, j0, kv_cta_end, tid);

    float rmax[2] = {m[0], m[1]};
    const bool need_mask = (j0 + k_fa_bc > seq) || (causal && (j0 + k_fa_bc - 1 > qpos_cta_min));
    if (!need_mask) {
#pragma unroll
      for (int nt = 0; nt < k_fa_bc / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x = sc[nt][e] * scale_log2e;
          sc[nt][e] = x;
          rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < k_fa_bc / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = e >> 1;
          const int k_tok = j0 + nt * 8 + t4 * 2 + (e & 1);
          const bool ok = (k_tok < seq) && (!causal || k_tok <= qpos[r]);
          const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
          sc[nt][e] = x;
          rmax[r] = fmaxf(rmax[r], x);
        }
      }
    }

    float mref[2];
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
      mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
      alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
      m[r] = rmax[r];
      l[r] *= alpha[r];
    }
    if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
      for (int dt = 0; dt < k_fa_d / 8; ++dt) {
        o[dt][0] *= alpha[0];
        o[dt][1] *= alpha[0];
        o[dt][2] *= alpha[1];
        o[dt][3] *= alpha[1];
      }
    }

    std::uint32_t pa[k_fa_bc / 16][4];
#pragma unroll
    for (int kk = 0; kk < k_fa_bc / 16; ++kk) {
      const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
      const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
      const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
      const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
      const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
      const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
      const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
      const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
      l[0] += p00 + p01 + p10 + p11;
      l[1] += p02 + p03 + p12 + p13;
      pa[kk][0] = pack_bf16x2(p00, p01);
      pa[kk][1] = pack_bf16x2(p02, p03);
      pa[kk][2] = pack_bf16x2(p10, p11);
      pa[kk][3] = pack_bf16x2(p12, p13);
    }

    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < k_fa_bc / 16; ++kk) {
#pragma unroll
      for (int dp = 0; dp < k_fa_d / 16; ++dp) {
        std::uint32_t vb[4];
        ldmatrix_x4_trans(vb, s_kv + swizzle_chunk<k_fa_dch>(
                                      kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                      dp * 2 + (lane >> 4)));
        mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
        mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
      }
    }
    __syncthreads();
  }

  float inv_l[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
    inv_l[r] = (l[r] > 0.0f) ? __fdividef(1.0f, l[r]) : 0.0f;
  }

  float* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_fa_d;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int dt = 0; dt < k_fa_d / 8; ++dt) {
      s_out_w[gid * k_fa_d + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
      s_out_w[gid * k_fa_d + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
    }
    __syncwarp();
    for (int rr = 0; rr < 8; ++rr) {
      const int row_idx = r0 + warp * 16 + r * 8 + rr;
      if (row_idx >= rows) break;
      const float inv_l_row = __shfl_sync(0xFFFFFFFFu, inv_l[r], rr * 4);
      const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_fa_d + 4 * lane);
      const int t = row_idx / gqa;
      const int h = g * gqa + (row_idx - t * gqa);
      const std::size_t row_off = q_base + (std::size_t(t) * q_heads + h) * k_fa_d;
      std::uint16_t* const out_ptr = out + row_off;
      float a0 = f0.x * inv_l_row, a1 = f0.y * inv_l_row, a2 = f0.z * inv_l_row, a3 = f0.w * inv_l_row;
      if (gate) {
        const uint2 graw = *reinterpret_cast<const uint2*>(gate + row_off + 4 * lane);
        const auto* gh = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g01 = __bfloat1622float2(gh[0]);
        const float2 g23 = __bfloat1622float2(gh[1]);
        a0 = __bfloat162float(__float2bfloat16(a0)) / (1.f + __expf(-g01.x));
        a1 = __bfloat162float(__float2bfloat16(a1)) / (1.f + __expf(-g01.y));
        a2 = __bfloat162float(__float2bfloat16(a2)) / (1.f + __expf(-g23.x));
        a3 = __bfloat162float(__float2bfloat16(a3)) / (1.f + __expf(-g23.y));
      }
      store_bf16x4(out_ptr + 4 * lane, a0, a1, a2, a3);
    }
    __syncwarp();
  }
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

__device__ __forceinline__ void butterfly4(float& a0, float& a1, float& a2, float& a3) {
  const float s = (a0 + a1) + (a2 + a3);
  const float b0 = s - 2.f * a3, b1 = s - 2.f * a2, b2 = s - 2.f * a1, b3 = s - 2.f * a0;
  a0 = b0;
  a1 = b1;
  a2 = b2;
  a3 = b3;
}

__global__ void rotate_requant_weight_kernel(const std::int8_t* __restrict__ src, const float* __restrict__ src_scale,
                                             std::int8_t* __restrict__ dst, float* __restrict__ dst_scale, int rows,
                                             int cols) {
  constexpr int kWarpsPerBlock = 8;
  __shared__ float tiles[kWarpsPerBlock][256];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
  if (row >= rows) return;
  float* const tile = tiles[warp];
  const float scale_in = src_scale[row];
  const int ngroups = cols / 256;
  float peak = 0.f;
  for (int pass = 0; pass < 2; ++pass) {
    const float inv = (pass == 1) ? (127.f / fmaxf(peak, 1e-30f)) : 0.f;
    for (int g = 0; g < ngroups; ++g) {
      const std::size_t base = std::size_t(row) * cols + std::size_t(g) * 256;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        tile[std::size_t(r) * 32 + lane] = float(src[base + std::size_t(r) * 32 + lane]) * scale_in;
      }
      __syncwarp();
      for (int st = 0; st < 2; ++st) {
        const int step = st == 0 ? 4 : 1;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int q = lane + half * 32;
          const int line = q >> 2;
          const int quad = q & 3;
          const int at = line * 16 + (st == 0 ? quad : quad * 4);
          butterfly4(tile[at], tile[at + step], tile[at + 2 * step], tile[at + 3 * step]);
        }
        __syncwarp();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int q = lane + half * 32;
          const int quad = q & 3;
          const int line = q >> 2;
          const int at = (st == 0 ? quad : quad * 4) * 16 + line;
          butterfly4(tile[at], tile[at + step * 16], tile[at + 2 * step * 16], tile[at + 3 * step * 16]);
        }
        __syncwarp();
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int idx = r * 32 + lane;
        const float scaled = tile[idx] * 0.0625f;
        if (pass == 0) {
          peak = fmaxf(peak, fabsf(scaled));
        } else {
          const float qv = fminf(fmaxf(rintf(scaled * inv), -127.f), 127.f);
          dst[base + idx] = static_cast<std::int8_t>(qv);
        }
      }
      __syncwarp();
    }
    if (pass == 0) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, off));
      dst_scale[row] = fmaxf(peak, 1e-30f) / 127.f;
    }
  }
}

__global__ void int8_linear_small_kernel(const __nv_bfloat16* x, const std::int8_t* w, const float* scale,
                                         const float* bias, __nv_bfloat16* y, int out_rows, int cols) {
  const int r = blockIdx.x;
  const int o = blockIdx.y * blockDim.x + threadIdx.x;
  if (o >= out_rows) return;
  const __nv_bfloat16* xr = x + std::size_t(r) * cols;
  const std::int8_t* wr = w + std::size_t(o) * cols;
  float acc = 0.f;
  for (int k = 0; k < cols; ++k) acc += __bfloat162float(xr[k]) * float(wr[k]);
  float v = acc * scale[o];
  if (bias) v += bias[o];
  y[std::size_t(r) * out_rows + o] = __float2bfloat16(v);
}

__global__ void __launch_bounds__(256) int8_linear_small64_kernel(const __nv_bfloat16* __restrict__ x,
                                                                  const std::int8_t* __restrict__ w,
                                                                  const float* __restrict__ scale,
                                                                  const float* __restrict__ bias,
                                                                  __nv_bfloat16* __restrict__ y, int rows,
                                                                  int out_rows) {
  constexpr int kRows = 16;
  constexpr int kOut = 128;
  __shared__ __align__(16) __nv_bfloat16 xs[kRows][64];
  __shared__ __align__(16) std::int8_t ws[64][kOut];
  const int tid = int(threadIdx.x);
  const int r0 = int(blockIdx.y) * kRows;
  const int o0 = int(blockIdx.x) * kOut;
  if (tid < 128) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int row = r0 + rr;
    if (row < rows) {
      *reinterpret_cast<uint4*>(&xs[rr][cc * 8]) =
          *reinterpret_cast<const uint4*>(x + std::size_t(row) * 64 + cc * 8);
    } else {
      *reinterpret_cast<uint4*>(&xs[rr][cc * 8]) = make_uint4(0, 0, 0, 0);
    }
  }
  for (int task = tid; task < kOut * 4; task += 256) {
    const int oc = task >> 2;
    const int chunk = task & 3;
    const int o = o0 + oc;
    uint4 raw = make_uint4(0, 0, 0, 0);
    if (o < out_rows) raw = *reinterpret_cast<const uint4*>(w + std::size_t(o) * 64 + chunk * 16);
    const auto* bytes = reinterpret_cast<const std::int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 16; ++j) ws[chunk * 16 + j][oc] = bytes[j];
  }
  __syncthreads();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int o = o0 + lane * 4;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  const int row0 = 2 * warp;
  const int row1 = row0 + 1;
  for (int k = 0; k < 64; ++k) {
    const float x0 = __bfloat162float(xs[row0][k]);
    const float x1 = __bfloat162float(xs[row1][k]);
    const std::int8_t* const wp = &ws[k][lane * 4];
    const int w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    acc0[0] = fmaf(x0, float(w0), acc0[0]);
    acc0[1] = fmaf(x0, float(w1), acc0[1]);
    acc0[2] = fmaf(x0, float(w2), acc0[2]);
    acc0[3] = fmaf(x0, float(w3), acc0[3]);
    acc1[0] = fmaf(x1, float(w0), acc1[0]);
    acc1[1] = fmaf(x1, float(w1), acc1[1]);
    acc1[2] = fmaf(x1, float(w2), acc1[2]);
    acc1[3] = fmaf(x1, float(w3), acc1[3]);
  }
  if (o >= out_rows) return;
  const int g0 = r0 + row0;
  const int g1 = r0 + row1;
  float s[4] = {0.f, 0.f, 0.f, 0.f};
  float b[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (o + j < out_rows) {
      s[j] = scale[o + j];
      b[j] = bias ? bias[o + j] : 0.f;
    }
  }
  if (g0 < rows) {
    auto* dst = reinterpret_cast<__nv_bfloat162*>(y + std::size_t(g0) * out_rows + o);
    dst[0] = __floats2bfloat162_rn(fmaf(acc0[0], s[0], b[0]), fmaf(acc0[1], s[1], b[1]));
    dst[1] = __floats2bfloat162_rn(fmaf(acc0[2], s[2], b[2]), fmaf(acc0[3], s[3], b[3]));
  }
  if (g1 < rows) {
    auto* dst = reinterpret_cast<__nv_bfloat162*>(y + std::size_t(g1) * out_rows + o);
    dst[0] = __floats2bfloat162_rn(fmaf(acc1[0], s[0], b[0]), fmaf(acc1[1], s[1], b[1]));
    dst[1] = __floats2bfloat162_rn(fmaf(acc1[2], s[2], b[2]), fmaf(acc1[3], s[3], b[3]));
  }
}

__global__ void copy_rows_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = src[i];
}

}

void modulate_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                   const __nv_bfloat16* shift, __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream) {
  modulate_norm_kernel<<<rows, k_threads, 0, stream>>>(x, w, scale, shift, out, dim, eps);
}

void modulate_norm_quantize(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                            const __nv_bfloat16* shift, std::int8_t* codes, float* scales, int rows, int cols, float eps,
                            cudaStream_t stream) {
  if (rows <= 0) return;
  if (cols % 256 != 0 || cols / 256 > 28)
    throw std::invalid_argument("krea2 fused norm quantize: unsupported width");
  modulate_norm_quantize_kernel<<<rows, 7 * 32, 0, stream>>>(x, w, scale, shift, codes, scales, cols, eps);
}

void silu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
              cudaStream_t stream) {
  if (count == 0) return;
  silu_mul_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(gate, up, out, count);
}

void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  gelu_tanh_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, count);
}

void add_modulation(const __nv_bfloat16* temb, const __nv_bfloat16* table, __nv_bfloat16* out, int rows, int dim,
                    cudaStream_t stream) {
  const std::size_t count = std::size_t(rows) * dim;
  add_modulation_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(temb, table, out, rows, dim);
}

void gated_residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, const __nv_bfloat16* gate, int rows, int dim,
                        cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  if ((dim & 7) == 0 && std::size_t(dim) * sizeof(__nv_bfloat16) <= 32768) {
    const int grid = (rows + 7) / 8;
    gated_residual_add_vec8_kernel<<<grid, 256, std::size_t(dim) * sizeof(__nv_bfloat16), stream>>>(x, branch, gate,
                                                                                                   rows, dim);
    return;
  }
  const std::size_t count = std::size_t(rows) * dim;
  gated_residual_add_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, branch, gate, dim);
}

void bias_add(__nv_bfloat16* y, const float* bias, int rows, int cols, cudaStream_t stream) {
  const std::size_t count = std::size_t(rows) * cols;
  bias_add_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(y, bias, cols);
}

void project_layers(const __nv_bfloat16* hidden, const std::int8_t* w, float scale, __nv_bfloat16* out, int tokens,
                    int dim, int layers, cudaStream_t stream) {
  project_layers_kernel<<<tokens, 256, 0, stream>>>(hidden, w, scale, out, dim, layers);
}

void qk_norm_rope(__nv_bfloat16* q, const __nv_bfloat16* w, const float* cos_tbl, const float* sin_tbl, int rows,
                  int heads, int dim, cudaStream_t stream) {
  if (rows <= 0) return;
  if (dim == 128) {
    qk_norm_rope_warp_kernel<<<rows, 256, 0, stream>>>(q, w, cos_tbl, sin_tbl, heads);
    return;
  }
  qk_norm_rope_kernel<<<dim3(rows, heads), dim, 0, stream>>>(q, w, cos_tbl, sin_tbl, heads, dim);
}

void attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out, int batch,
               int seq, int heads, int kv_heads, int dim, const __nv_bfloat16* gate, bool causal,
               cudaStream_t stream) {
  if (dim != 128) throw std::invalid_argument("krea2 attention: head dim must be 128");
  if (heads % kv_heads != 0) throw std::invalid_argument("krea2 attention: heads must be a multiple of kv_heads");
  const int gqa = heads / kv_heads;
  const int rows = seq * gqa;
  const int grid_x = (rows + k_fa_br - 1) / k_fa_br;
  tela::kernels::configure_smem<attention_kernel>(k_fa_smem_bytes);
  attention_kernel<<<dim3(grid_x, kv_heads, batch), k_fa_nt, k_fa_smem_bytes, stream>>>(
      reinterpret_cast<const std::uint16_t*>(q), reinterpret_cast<const std::uint16_t*>(k),
      reinterpret_cast<const std::uint16_t*>(v), reinterpret_cast<std::uint16_t*>(out),
      reinterpret_cast<const std::uint16_t*>(gate), heads, kv_heads, seq, causal ? 1 : 0);
}

__global__ void norm_bf16_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int dim,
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
    yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(w[i]));
}

void norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int dim, float eps,
               cudaStream_t stream) {
  if (rows <= 0) return;
  norm_bf16_kernel<<<rows, k_threads, 0, stream>>>(x, w, out, dim, eps);
}

__global__ void text_qk_norm_rope_kernel(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* qw,
                                         const __nv_bfloat16* kw, const float* cos_tbl, const float* sin_tbl,
                                         int q_heads, int kv_heads, int dim, float eps) {
  __shared__ float sh[128];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* cr = cos_tbl + std::size_t(row) * (dim / 2);
  const float* sr = sin_tbl + std::size_t(row) * (dim / 2);
  for (int pass = 0; pass < 2; ++pass) {
    const int heads = pass == 0 ? q_heads : kv_heads;
    __nv_bfloat16* base = pass == 0 ? q : k;
    const __nv_bfloat16* w = pass == 0 ? qw : kw;
    for (int h = 0; h < heads; ++h) {
      __nv_bfloat16* p = base + (std::size_t(row) * heads + h) * dim;
      sh[tid] = __bfloat162float(p[tid]) * __bfloat162float(p[tid]);
      __syncthreads();
      for (int s = dim / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
      }
      const float inv = rsqrtf(sh[0] / float(dim) + eps);
      __syncthreads();
      if (tid < dim / 2) {
        const float a = __bfloat162float(p[tid]) * inv * __bfloat162float(w[tid]);
        const float b = __bfloat162float(p[tid + dim / 2]) * inv * __bfloat162float(w[tid + dim / 2]);
        const float c = cr[tid], s = sr[tid];
        p[tid] = __float2bfloat16(a * c - b * s);
        p[tid + dim / 2] = __float2bfloat16(b * c + a * s);
      }
      __syncthreads();
    }
  }
}

void text_qk_norm_rope(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* qw, const __nv_bfloat16* kw,
                       const float* cos, const float* sin, int rows, int q_heads, int kv_heads, int dim, float eps,
                       cudaStream_t stream) {
  if (dim != 128) throw std::invalid_argument("krea2 text qk norm: head dim must be 128");
  if (rows <= 0) return;
  text_qk_norm_rope_kernel<<<rows, dim, 0, stream>>>(q, k, qw, kw, cos, sin, q_heads, kv_heads, dim, eps);
}

void add_tensors(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, std::size_t count,
                 cudaStream_t stream) {
  if (count == 0) return;
  add_tensors_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(a, b, out, count);
}

void residual_add(__nv_bfloat16* x, const __nv_bfloat16* branch, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  residual_add_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, branch, count);
}

void rotate_requant_weight(const std::int8_t* src, const float* src_scale, std::int8_t* dst, float* dst_scale,
                           int rows, int cols, cudaStream_t stream) {
  if (cols % 256 != 0) throw std::invalid_argument("krea2 weight rotation: cols must be a multiple of 256");
  if (rows <= 0) return;
  constexpr int kWarpsPerBlock = 8;
  rotate_requant_weight_kernel<<<(rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
      src, src_scale, dst, dst_scale, rows, cols);
}

void int8_linear_small(const __nv_bfloat16* x, const std::int8_t* w, const float* scale, const float* bias,
                       __nv_bfloat16* y, int rows, int out_rows, int cols, cudaStream_t stream) {
  if (cols == 64 && out_rows % 4 == 0) {
    const dim3 grid((out_rows + 127) / 128, (rows + 15) / 16);
    int8_linear_small64_kernel<<<grid, 256, 0, stream>>>(x, w, scale, bias, y, rows, out_rows);
    return;
  }
  constexpr int threads = 128;
  int8_linear_small_kernel<<<dim3(rows, (out_rows + threads - 1) / threads), threads, 0, stream>>>(
      x, w, scale, bias, y, out_rows, cols);
}

void copy_rows(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  copy_rows_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(dst, src, count);
}

namespace {

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16(src[i]);
}

__global__ void euler_update_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ vel,
                                         float dt, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float v = __bfloat162float(x[i]);
    const float p = __bfloat162float(vel[i]);
    x[i] = __float2bfloat16(v + dt * p);
  }
}

}

void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0, stream);
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  f32_to_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(src, dst, count);
}

void euler_update_bf16(__nv_bfloat16* x, const __nv_bfloat16* vel, float dt, std::size_t count,
                       cudaStream_t stream) {
  if (count == 0) return;
  euler_update_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(x, vel, dt, count);
}

}
