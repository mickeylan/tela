#include "models/moss_image/kernels/moss_kernels.h"

#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <cstddef>
#include <stdexcept>

namespace tela::models::moss_image::kern {
namespace {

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

__global__ void __launch_bounds__(k_fa_nt, 4)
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
}

void attention_d128(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                    __nv_bfloat16* out, int seq, int heads, int kv_heads, bool causal,
                    cudaStream_t stream) {
  if (heads % kv_heads != 0) throw std::invalid_argument("moss attention: heads must be a multiple of kv_heads");
  const int gqa = heads / kv_heads;
  const int rows = seq * gqa;
  const int grid_x = (rows + k_fa_br - 1) / k_fa_br;
  tela::kernels::configure_smem<attention_kernel>(k_fa_smem_bytes);
  attention_kernel<<<dim3(grid_x, kv_heads, 1), k_fa_nt, k_fa_smem_bytes, stream>>>(
      reinterpret_cast<const std::uint16_t*>(q), reinterpret_cast<const std::uint16_t*>(k),
      reinterpret_cast<const std::uint16_t*>(v), reinterpret_cast<std::uint16_t*>(out),
      static_cast<const std::uint16_t*>(nullptr), heads, kv_heads, seq, causal ? 1 : 0);
}

}
