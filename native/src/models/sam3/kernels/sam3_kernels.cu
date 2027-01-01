#include "models/sam3/kernels/sam3_kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tela::models::sam3::kernels {
namespace {

constexpr float k_pi = 3.14159265358979323846f;
constexpr float k_inv_sqrt2 = 0.70710678118654752440f;

__device__ __forceinline__ float gelu_exact(float x) {
  return 0.5f * x * (1.0f + erff(x * k_inv_sqrt2));
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__global__ void add_f16_kernel(const __half* a, const __half* b, __half* y, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void add_f32_kernel(const float* a, const float* b, float* y, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a[i] + b[i];
}

__global__ void add_inplace_f16_kernel(__half* a, const __half* b, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void relu_inplace_f16_kernel(__half* x, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = __half2float(x[i]);
    x[i] = v > 0.f ? x[i] : __float2half_rn(0.f);
  }
}

__global__ void gelu_inplace_f16_kernel(__half* x, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = __half2float(x[i]);
    x[i] = __float2half_rn(gelu_exact(v));
  }
}

__global__ void gelu_inplace_f32_kernel(float* x, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = gelu_exact(x[i]);
}

__global__ void sigmoid_f16_kernel(const __half* x, __half* y, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = __half2float(x[i]);
    y[i] = __float2half_rn(1.f / (1.f + expf(-v)));
  }
}

__global__ void cast_f32_to_f16_kernel(const float* x, __half* y, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half_rn(x[i]);
}

__global__ void layer_norm_f16_kernel(const __half* x, const __half* w, const __half* b, __half* y, int rows,
                                      int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __half* xr = x + (long long)row * cols;
  __half* yr = y + (long long)row * cols;
  __shared__ float smem[32];
  float sum = 0.f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += __half2float(xr[i]);
  sum = warp_sum(sum);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v / cols;
  }
  __syncthreads();
  const float mean = smem[0];
  float var = 0.f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    float d = __half2float(xr[i]) - mean;
    var += d * d;
  }
  var = warp_sum(var);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = var;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = 1.f / sqrtf(v / cols + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    float v = (__half2float(xr[i]) - mean) * inv;
    if (w) v *= __half2float(w[i]);
    if (b) v += __half2float(b[i]);
    yr[i] = __float2half_rn(v);
  }
}

__global__ void layer_norm_f32_kernel(const float* x, const float* w, const float* b, float* y, int rows, int cols,
                                      float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float* xr = x + (long long)row * cols;
  float* yr = y + (long long)row * cols;
  __shared__ float smem[32];
  float sum = 0.f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += xr[i];
  sum = warp_sum(sum);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v / cols;
  }
  __syncthreads();
  const float mean = smem[0];
  float var = 0.f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    float d = xr[i] - mean;
    var += d * d;
  }
  var = warp_sum(var);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = var;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = 1.f / sqrtf(v / cols + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    float v = (xr[i] - mean) * inv;
    if (w) v *= w[i];
    if (b) v += b[i];
    yr[i] = v;
  }
}

__global__ void group_norm_f16_kernel(const __half* x, const __half* w, const __half* b, __half* y, int H, int W,
                                      int C, int groups, float eps) {
  const int g = blockIdx.x;
  if (g >= groups) return;
  const int cpg = C / groups;
  const long long spatial = (long long)H * W;
  __shared__ float smem[32];
  float sum = 0.f;
  for (int cg = 0; cg < cpg; ++cg) {
    const int c = g * cpg + cg;
    for (long long i = threadIdx.x; i < spatial; i += blockDim.x) sum += __half2float(x[i * C + c]);
  }
  sum = warp_sum(sum);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v / float(spatial * cpg);
  }
  __syncthreads();
  const float mean = smem[0];
  float var = 0.f;
  for (int cg = 0; cg < cpg; ++cg) {
    const int c = g * cpg + cg;
    for (long long i = threadIdx.x; i < spatial; i += blockDim.x) {
      float d = __half2float(x[i * C + c]) - mean;
      var += d * d;
    }
  }
  var = warp_sum(var);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = var;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? smem[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = 1.f / sqrtf(v / float(spatial * cpg) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int cg = 0; cg < cpg; ++cg) {
    const int c = g * cpg + cg;
    const float wc = w ? __half2float(w[c]) : 1.f;
    const float bc = b ? __half2float(b[c]) : 0.f;
    for (long long i = threadIdx.x; i < spatial; i += blockDim.x) {
      float v = (__half2float(x[i * C + c]) - mean) * inv * wc + bc;
      y[i * C + c] = __float2half_rn(v);
    }
  }
}

__global__ void patch_im2col_kernel(const __half* frame, __half* col) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= 72 * 72) return;
  const int py = row / 72;
  const int px = row % 72;
  __half* dst = col + (long long)row * 588;
  for (int c = 0; c < 3; ++c) {
    const __half* f = frame + (long long)c * 1008 * 1008;
    for (int ky = 0; ky < 14; ++ky) {
      for (int kx = 0; kx < 14; ++kx) {
        const int y = py * 14 + ky;
        const int x = px * 14 + kx;
        float v = __half2float(f[(long long)y * 1008 + x]);
        dst[(c * 14 + ky) * 14 + kx] = __float2half_rn(v * 2.0f - 1.0f);
      }
    }
  }
}

__global__ void vit_add_pos_kernel(__half* x, const __half* pos) {
  const long long total = 72LL * 72LL * 1024LL;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int c = int(idx & 1023);
    const long long tok = idx >> 10;
    const int gy = int(tok / 72), gx = int(tok - (long long)gy * 72);
    const int py = gy % 24, px = gx % 24;
    const long long pos_idx = ((long long)(1 + py * 24 + px)) * 1024 + c;
    const float v = __half2float(x[idx]) + __half2float(pos[pos_idx]);
    x[idx] = __float2half_rn(v);
  }
}

__global__ void im2col3x3_chunk_kernel(const __half* x, __half* col, int H, int W, int C, int row0, int rows) {
  const long long total = (long long)rows * C * 9;
  const int K = C * 9;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int r = int(idx / K);
    const int k = int(idx - (long long)r * K);
    const int row = row0 + r;
    const int y = row / W;
    const int xx = row - y * W;
    const int c = k / 9;
    const int rem = k - c * 9;
    const int ky = rem / 3;
    const int kx = rem - ky * 3;
    const int iy = y + ky - 1;
    const int ix = xx + kx - 1;
    __half v = __float2half_rn(0.f);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) v = x[((long long)iy * W + ix) * C + c];
    col[idx] = v;
  }
}

__global__ void conv_transpose_scatter_kernel(const __half* yk, __half* out, const __half* bias, int H, int W,
                                              int Cout) {
  const long long total = (long long)(2 * H) * (2 * W) * Cout;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int co = int(idx % Cout);
    const long long pix = idx / Cout;
    const int oy = int(pix / (2 * W));
    const int ox = int(pix - (long long)oy * (2 * W));
    const int ky = oy & 1;
    const int kx = ox & 1;
    const int iy = oy >> 1;
    const int ix = ox >> 1;
    float v = __half2float(yk[((long long)iy * W + ix) * (4 * Cout) + (ky * 2 + kx) * Cout + co]);
    if (bias) v += __half2float(bias[co]);
    out[idx] = __float2half_rn(v);
  }
}

__global__ void conv2d_k2s2_kernel(const __half* x, const __half* w, const __half* b, __half* y, int H, int W,
                                   int Cin, int Cout) {
  const int OH = H / 2, OW = W / 2;
  const long long total = (long long)OH * OW * Cout;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int co = int(idx % Cout);
    const long long pix = idx / Cout;
    const int oy = int(pix / OW);
    const int ox = int(pix - (long long)oy * OW);
    float acc = b ? __half2float(b[co]) : 0.f;
    for (int ci = 0; ci < Cin; ++ci) {
      const __half* wp = w + ((long long)co * Cin + ci) * 4;
      const __half* xp = x + (((long long)(oy * 2) * W + ox * 2) * Cin + ci);
      acc += __half2float(xp[0]) * __half2float(wp[0]);
      acc += __half2float(xp[Cin]) * __half2float(wp[1]);
      acc += __half2float(xp[(long long)W * Cin]) * __half2float(wp[2]);
      acc += __half2float(xp[(long long)W * Cin + Cin]) * __half2float(wp[3]);
    }
    y[idx] = __float2half_rn(acc);
  }
}

__global__ void nearest_up2_kernel(const __half* x, __half* y, int H, int W, int C) {
  const long long total = (long long)H * W * 4 * C;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int c = int(idx % C);
    const long long pix = idx / C;
    const int oy = int(pix / (2 * W));
    const int ox = int(pix - (long long)oy * (2 * W));
    const int iy = oy >> 1, ix = ox >> 1;
    y[idx] = x[((long long)iy * W + ix) * C + c];
  }
}

__device__ __forceinline__ int src_index(float coord, int n) {
  int i = int(coord);
  if (i < 0) i = 0;
  if (i > n - 1) i = n - 1;
  return i;
}

__global__ void bilinear_resize_kernel(const __half* x, __half* y, int C, int Hin, int Win, int Hout, int Wout,
                                       bool channel_last) {
  const long long total = (long long)C * Hout * Wout;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    int c, oy, ox;
    if (channel_last) {
      c = int(idx % C);
      long long pix = idx / C;
      oy = int(pix / Wout);
      ox = int(pix - (long long)oy * Wout);
    } else {
      long long pix = idx % ((long long)Hout * Wout);
      c = int(idx / ((long long)Hout * Wout));
      oy = int(pix / Wout);
      ox = int(pix - (long long)oy * Wout);
    }
    float sy = (oy + 0.5f) * ((float)Hin / Hout) - 0.5f;
    float sx = (ox + 0.5f) * ((float)Win / Wout) - 0.5f;
    float syc = fminf(fmaxf(sy, 0.f), float(Hin - 1));
    float sxc = fminf(fmaxf(sx, 0.f), float(Win - 1));
    int y0 = src_index(syc, Hin), x0 = src_index(sxc, Win);
    int y1 = y0 + 1 < Hin ? y0 + 1 : y0, x1 = x0 + 1 < Win ? x0 + 1 : x0;
    float wy = syc - y0, wx = sxc - x0;
    const auto at = [&](int yy, int xx) -> float {
      long long p = channel_last ? (((long long)yy * Win + xx) * C + c) : ((long long)c * Hin * Win + (long long)yy * Win + xx);
      return __half2float(x[p]);
    };
    float v = (1 - wy) * ((1 - wx) * at(y0, x0) + wx * at(y0, x1)) +
              wy * ((1 - wx) * at(y1, x0) + wx * at(y1, x1));
    long long out_idx = channel_last ? (((long long)oy * Wout + ox) * C + c)
                                     : ((long long)c * Hout * Wout + (long long)oy * Wout + ox);
    y[out_idx] = __float2half_rn(v);
  }
}

__device__ __forceinline__ float aa_weight(int i, float center, float inv_support) {
  float w = 1.0f - fabsf(((float)i + 0.5f - center) * inv_support);
  return w > 0.f ? w : 0.f;
}

__global__ void bilinear_resize_aa_kernel(const __half* x, __half* y, int C, int Hin, int Win, int Hout, int Wout,
                                          bool channel_last) {
  const long long total = (long long)C * Hout * Wout;
  const float sy_scale = (float)Hin / Hout;
  const float sx_scale = (float)Win / Wout;
  const float sy_support = fmaxf(sy_scale, 1.f);
  const float sx_support = fmaxf(sx_scale, 1.f);
  const float sy_inv = 1.f / sy_support;
  const float sx_inv = 1.f / sx_support;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    int c, oy, ox;
    if (channel_last) {
      c = int(idx % C);
      long long pix = idx / C;
      oy = int(pix / Wout);
      ox = int(pix - (long long)oy * Wout);
    } else {
      long long pix = idx % ((long long)Hout * Wout);
      c = int(idx / ((long long)Hout * Wout));
      oy = int(pix / Wout);
      ox = int(pix - (long long)oy * Wout);
    }
    const float cy = (oy + 0.5f) * sy_scale;
    const float cx = (ox + 0.5f) * sx_scale;
    int ylo = int(floorf(cy - sy_support - 0.5f)) - 1;
    int yhi = int(ceilf(cy + sy_support - 0.5f)) + 1;
    int xlo = int(floorf(cx - sx_support - 0.5f)) - 1;
    int xhi = int(ceilf(cx + sx_support - 0.5f)) + 1;
    if (ylo < 0) ylo = 0;
    if (xlo < 0) xlo = 0;
    if (yhi > Hin - 1) yhi = Hin - 1;
    if (xhi > Win - 1) xhi = Win - 1;
    float ysum = 0.f, xsum = 0.f;
    for (int i = ylo; i <= yhi; ++i) ysum += aa_weight(i, cy, sy_inv);
    for (int i = xlo; i <= xhi; ++i) xsum += aa_weight(i, cx, sx_inv);
    float acc = 0.f;
    for (int iy = ylo; iy <= yhi; ++iy) {
      float wy = aa_weight(iy, cy, sy_inv) / ysum;
      if (wy == 0.f) continue;
      for (int ix = xlo; ix <= xhi; ++ix) {
        float wx = aa_weight(ix, cx, sx_inv) / xsum;
        if (wx == 0.f) continue;
        long long p = channel_last ? (((long long)iy * Win + ix) * C + c)
                                   : ((long long)c * Hin * Win + (long long)iy * Win + ix);
        acc += wy * wx * __half2float(x[p]);
      }
    }
    long long out_idx = channel_last ? (((long long)oy * Wout + ox) * C + c)
                                     : ((long long)c * Hout * Wout + (long long)oy * Wout + ox);
    y[out_idx] = __float2half_rn(acc);
  }
}

__global__ void resize_rgb_f32_to_chw_f16_kernel(const float* rgb, int src_h, int src_w, int x0, int y0, int crop_w,
                                                 int crop_h, __half* out, int out_h, int out_w) {
  const long long total = (long long)3 * out_h * out_w;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int c = int(idx / ((long long)out_h * out_w));
    const long long pix = idx % ((long long)out_h * out_w);
    const int oy = int(pix / out_w);
    const int ox = int(pix - (long long)oy * out_w);
    float sy = (oy + 0.5f) * ((float)crop_h / out_h) - 0.5f;
    float sx = (ox + 0.5f) * ((float)crop_w / out_w) - 0.5f;
    float syc = fminf(fmaxf(sy, 0.f), float(crop_h - 1));
    float sxc = fminf(fmaxf(sx, 0.f), float(crop_w - 1));
    int iy0 = int(syc), ix0 = int(sxc);
    int iy1 = iy0 + 1 < crop_h ? iy0 + 1 : iy0;
    int ix1 = ix0 + 1 < crop_w ? ix0 + 1 : ix0;
    float wy = syc - iy0, wx = sxc - ix0;
    const auto at = [&](int yy, int xx) -> float {
      return rgb[((long long)(y0 + yy) * src_w + (x0 + xx)) * 3 + c];
    };
    float v = (1 - wy) * ((1 - wx) * at(iy0, ix0) + wx * at(iy0, ix1)) +
              wy * ((1 - wx) * at(iy1, ix0) + wx * at(iy1, ix1));
    out[idx] = __float2half_rn(v);
  }
}

__global__ void flux_rope_kernel(__half* qkv, int rows, int mode) {
  __shared__ float ctab[32];
  __shared__ float stab[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int p = tid;
    float coord = 0.f;
    if (mode == 0) {
      const int gy = row / 72, gx = row - gy * 72;
      coord = (p < 16) ? (float(gx) / 3.0f) : (float(gy) / 3.0f);
    } else {
      const int local = row % 576;
      const int lr = local / 24, lc = local - lr * 24;
      coord = (p < 16) ? float(lc) : float(lr);
    }
    const int j = p & 15;
    const float omega = expf(-0.5756462732485115f * float(j));
    const float ang = coord * omega;
    ctab[p] = __half2float(__float2half_rn(__cosf(ang)));
    stab[p] = __half2float(__float2half_rn(__sinf(ang)));
  }
  __syncthreads();
  __half* rp = qkv + (long long)row * 3072;
  for (int idx = tid; idx < 2 * 16 * 32; idx += blockDim.x) {
    const int which = idx / (16 * 32);
    const int rem = idx - which * (16 * 32);
    const int h = rem / 32;
    const int p = rem - h * 32;
    const int base = which * 1024 + h * 64 + 2 * p;
    const float x0 = __half2float(rp[base]);
    const float x1 = __half2float(rp[base + 1]);
    const float c = ctab[p], s = stab[p];
    rp[base] = __float2half_rn(x0 * c - x1 * s);
    rp[base + 1] = __float2half_rn(x0 * s + x1 * c);
  }
}

__global__ void window_gather_kernel(const __half* x, __half* y, int C) {
  const long long total = (long long)9 * 576 * C;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int c = int(idx % C);
    const long long t = idx / C;
    const int win = int(t / 576);
    const int loc = int(t - (long long)win * 576);
    const int wy = win / 3, wx = win - wy * 3;
    const int lr = loc / 24, lc = loc - lr * 24;
    const int gy = wy * 24 + lr, gx = wx * 24 + lc;
    y[idx] = x[((long long)gy * 72 + gx) * C + c];
  }
}

__global__ void window_scatter_add_kernel(const __half* win, __half* dst, int C) {
  const long long total = (long long)9 * 576 * C;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int c = int(idx % C);
    const long long t = idx / C;
    const int wn = int(t / 576);
    const int loc = int(t - (long long)wn * 576);
    const int wy = wn / 3, wx = wn - wn / 3 * 3;
    const int lr = loc / 24, lc = loc - lr * 24;
    const int gy = wy * 24 + lr, gx = wx * 24 + lc;
    const long long o = ((long long)gy * 72 + gx) * C + c;
    dst[o] = __float2half_rn(__half2float(dst[o]) + __half2float(win[idx]));
  }
}

template <int D>
__global__ void attn_f16_kernel(const __half* q, const __half* k, const __half* v, __half* out, int q_rows,
                                int kv_rows, int heads, const __half* bias, const std::int32_t* key_mask) {
  __shared__ __align__(16) __half q_s[4][D];
  __shared__ __align__(16) __half k_s[32][D];
  __shared__ __align__(16) __half v_s[32][D];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = blockIdx.y;
  const int qi = blockIdx.x * 4 + warp;
  const int hd = heads * D;
  const bool qvalid = qi < q_rows;
  for (int d = tid; d < 4 * D; d += blockDim.x) {
    const int w = d / D, dd = d - w * D;
    const int qrow = blockIdx.x * 4 + w;
    q_s[w][dd] = (qrow < q_rows) ? q[(long long)qrow * hd + h * D + dd] : __float2half_rn(0.f);
  }
  __syncthreads();
  const float scale = rsqrtf(float(D));
  float m = -1e30f;
  float l = 0.f;
  float acc = 0.f;
  for (int k0 = 0; k0 < kv_rows; k0 += 32) {
    for (int idx = tid; idx < 32 * D; idx += blockDim.x) {
      const int kk = idx / D, dd = idx - kk * D;
      const int kg = k0 + kk;
      if (kg < kv_rows) {
        const long long ko = (long long)kg * hd + h * D + dd;
        k_s[kk][dd] = k[ko];
        v_s[kk][dd] = v[ko];
      } else {
        k_s[kk][dd] = __float2half_rn(0.f);
        v_s[kk][dd] = __float2half_rn(0.f);
      }
    }
    __syncthreads();
    const int kg = k0 + lane;
    float score = -1e30f;
    if (qvalid && kg < kv_rows) {
      float dot = 0.f;
#pragma unroll
      for (int d = 0; d < D; ++d) {
        dot += __half2float(q_s[warp][d]) * __half2float(k_s[lane][d]);
      }
      bool valid = true;
      if (key_mask && key_mask[kg] == 0) valid = false;
      if (valid) {
        score = dot * scale;
        if (bias) score += __half2float(bias[((long long)h * q_rows + qi) * kv_rows + kg]);
      }
    }
    const float tmax = warp_max(score);
    if (tmax > -1e29f) {
      const float newmax = fmaxf(m, tmax);
      const float alpha = (m <= -1e29f) ? 0.f : expf(m - newmax);
      l *= alpha;
      acc *= alpha;
      m = newmax;
      const float p = (score > -1e29f) ? expf(score - m) : 0.f;
      l += warp_sum(p);
#pragma unroll
      for (int kk = 0; kk < 32; ++kk) {
        const float pk = __shfl_sync(0xffffffffu, p, kk);
        const float vv = (lane < D) ? __half2float(v_s[kk][lane]) : 0.f;
        acc += pk * vv;
      }
    }
    __syncthreads();
  }
  if (qvalid && lane < D) {
    const float o = l > 0.f ? acc / l : 0.f;
    out[(long long)qi * hd + h * D + lane] = __float2half_rn(o);
  }
}

__global__ void attn_f32_clip_kernel(const float* q, const float* k, const float* v, float* out, int rows,
                                     int heads, int head_dim, const std::int32_t* key_mask) {
  const int qi = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  if (qi >= rows) return;
  const int hd = heads * head_dim;
  const int kj = lane;
  const bool valid_key = kj < rows && (key_mask == nullptr || key_mask[kj] != 0) && kj <= qi;
  float score = -1e30f;
  if (valid_key) {
    float dot = 0.f;
    for (int d = 0; d < head_dim; ++d) {
      dot += q[(long long)qi * hd + h * head_dim + d] * k[(long long)kj * hd + h * head_dim + d];
    }
    score = dot * rsqrtf(float(head_dim));
  }
  const float tmax = warp_max(score);
  float p = (score > -1e29f) ? expf(score - tmax) : 0.f;
  const float sum = warp_sum(p);
  p = sum > 0.f ? p / sum : 0.f;
  float o0 = 0.f, o1 = 0.f;
  for (int kk = 0; kk < rows; ++kk) {
    const float pk = __shfl_sync(0xffffffffu, p, kk & 31);
    for (int d = lane; d < head_dim; d += 32) {
      const float vv = v[(long long)kk * hd + h * head_dim + d];
      if (d == lane) o0 += pk * vv;
      else o1 += pk * vv;
    }
  }
  for (int d = lane; d < head_dim; d += 32) {
    out[(long long)qi * hd + h * head_dim + d] = (d == lane) ? o0 : o1;
  }
}

__global__ void position_embedding_sine_kernel(int H, int W, __half* out) {
  const long long total = (long long)H * W * 256;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int d = int(idx % 256);
    const long long t = idx / 256;
    const int y = int(t / W), x = int(t - (long long)y * W);
    const bool is_x = d >= 128;
    const int dd = is_x ? d - 128 : d;
    const int k = dd >> 1;
    const float coord = is_x ? (float(x + 1) / (float(W) + 1e-6f)) : (float(y + 1) / (float(H) + 1e-6f));
    const float freq = powf(10000.0f, float(k) / 64.0f);
    const float raw = coord * (2.f * k_pi) / freq;
    const float v = (dd & 1) == 0 ? __sinf(raw) : __cosf(raw);
    out[idx] = __float2half_rn(v);
  }
}

__global__ void dense_pe_random_kernel(int H, int W, const __half* matrix, __half* out) {
  const long long total = (long long)H * W * 256;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int d = int(idx % 256);
    const long long t = idx / 256;
    const int y = int(t / W), x = int(t - (long long)y * W);
    const int k = d & 127;
    const float nx = (float(x) + 0.5f) / float(W);
    const float ny = (float(y) + 0.5f) / float(H);
    const float a = 2.f * k_pi * (2.f * nx - 1.f);
    const float b = 2.f * k_pi * (2.f * ny - 1.f);
    const float m0 = __half2float(matrix[k]);
    const float m1 = __half2float(matrix[128 + k]);
    const float proj = a * m0 + b * m1;
    const float v = d < 128 ? __sinf(proj) : __cosf(proj);
    out[idx] = __float2half_rn(v);
  }
}

__global__ void point_pe_kernel(const __half* coords, const __half* matrix, __half* out, int n, float img_w,
                                float img_h) {
  const long long total = (long long)n * 256;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int d = int(idx % 256);
    const int p = int(idx / 256);
    const int k = d & 127;
    const float cx = __half2float(coords[(long long)p * 2 + 0]);
    const float cy = __half2float(coords[(long long)p * 2 + 1]);
    const float xh = __half2float(__float2half_rn(cx + 0.5f));
    const float yh = __half2float(__float2half_rn(cy + 0.5f));
    const float nx = __half2float(__float2half_rn(xh / img_w));
    const float ny = __half2float(__float2half_rn(yh / img_h));
    const float a = 2.f * k_pi * (2.f * nx - 1.f);
    const float b = 2.f * k_pi * (2.f * ny - 1.f);
    const float m0 = __half2float(matrix[k]);
    const float m1 = __half2float(matrix[128 + k]);
    const float proj = a * m0 + b * m1;
    const float v = d < 128 ? __sinf(proj) : __cosf(proj);
    out[idx] = __float2half_rn(v);
  }
}

__global__ void add_broadcast_row_kernel(const __half* x, const __half* row, __half* y, int rows, int cols) {
  const long long total = (long long)rows * cols;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int c = int(idx % cols);
    y[idx] = __float2half_rn(__half2float(x[idx]) + __half2float(row[c]));
  }
}

__global__ void fill_rows_kernel(const __half* row, __half* y, int rows, int cols) {
  const long long total = (long long)rows * cols;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int c = int(idx % cols);
    y[idx] = row[c];
  }
}

__global__ void u8_to_f32_div_kernel(const std::uint8_t* x, float* y, long long n, float divisor) {
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
       idx += (long long)gridDim.x * blockDim.x) {
    y[idx] = float(x[idx]) / divisor;
  }
}

__global__ void fill_const_kernel(__half* y, long long n, __half value) {
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
       idx += (long long)gridDim.x * blockDim.x) {
    y[idx] = value;
  }
}

__global__ void gen_sineembed_ref_kernel(const __half* ref_points, __half* out, int queries) {
  const long long total = (long long)queries * 512;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int d = int(idx % 512);
    const int q = int(idx / 512);
    const int block = d / 128;
    const int within = d - block * 128;
    const int k = within >> 1;
    static constexpr int k_order[4] = {1, 0, 2, 3};
    const float val = __half2float(ref_points[(long long)q * 4 + k_order[block]]);
    const float freq = powf(10000.0f, float(k) / 64.0f);
    const float ang = val * (2.f * k_pi) / freq;
    const float v = (within & 1) == 0 ? __sinf(ang) : __cosf(ang);
    out[idx] = __float2half_rn(v);
  }
}

__global__ void gaussian_mlp_hidden_kernel(const __half* in, const __half* w0, const __half* b0, __half* out,
                                           int rows, int hidden) {
  const long long total = (long long)rows * hidden;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int j = int(idx % hidden);
    const int r = int(idx / hidden);
    const float x0 = __half2float(in[(long long)r * 2]);
    const float x1 = __half2float(in[(long long)r * 2 + 1]);
    const float acc = __half2float(b0[j]) + x0 * __half2float(w0[j * 2]) + x1 * __half2float(w0[j * 2 + 1]);
    out[idx] = acc > 0.f ? __float2half_rn(acc) : __float2half_rn(0.f);
  }
}

__global__ void box_rpb_delta_inputs_kernel(const __half* ref_points, __half* dx, __half* dy, int queries, int H,
                                            int W) {
  const int max_hw = H > W ? H : W;
  const long long total = (long long)queries * max_hw * 2;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int q = int(idx / (max_hw * 2));
    const int rem = int(idx - (long long)q * max_hw * 2);
    const int ci = rem >> 1;
    const int comp = rem & 1;
    const float cx = __half2float(ref_points[(long long)q * 4 + 0]);
    const float cy = __half2float(ref_points[(long long)q * 4 + 1]);
    const float w = __half2float(ref_points[(long long)q * 4 + 2]);
    const float h = __half2float(ref_points[(long long)q * 4 + 3]);
    const float x1 = __half2float(__float2half_rn(cx - 0.5f * w));
    const float x2 = __half2float(__float2half_rn(cx + 0.5f * w));
    const float y1 = __half2float(__float2half_rn(cy - 0.5f * h));
    const float y2 = __half2float(__float2half_rn(cy + 0.5f * h));
    const float inv_log2_8 = 1.0f / 3.0f;
    if (ci < W) {
      const float coord = float(ci) / float(W);
      const float d = coord - (comp == 0 ? x1 : x2);
      const float a = fabsf(d * 8.0f) + 1.0f;
      const float ls = (d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f)) * log2f(a) * inv_log2_8;
      dx[((long long)q * W + ci) * 2 + comp] = __float2half_rn(ls);
    }
    if (ci < H) {
      const float coord = float(ci) / float(H);
      const float d = coord - (comp == 0 ? y1 : y2);
      const float a = fabsf(d * 8.0f) + 1.0f;
      const float ls = (d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f)) * log2f(a) * inv_log2_8;
      dy[((long long)q * H + ci) * 2 + comp] = __float2half_rn(ls);
    }
  }
}

__global__ void box_rpb_combine_kernel(const __half* rpb_x, const __half* rpb_y, __half* bias) {
  const long long total = (long long)8 * 201 * 5184;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int h = int(idx / (201LL * 5184));
    const long long rem = idx - (long long)h * (201LL * 5184);
    const int qrow = int(rem / 5184);
    const int sp = int(rem - (long long)qrow * 5184);
    if (qrow == 0) {
      bias[idx] = __float2half_rn(0.f);
      continue;
    }
    const int qi = qrow - 1;
    const int gy = sp / 72, gx = sp - gy * 72;
    const float yv = __half2float(rpb_y[((long long)qi * 72 + gy) * 8 + h]);
    const float xv = __half2float(rpb_x[((long long)qi * 72 + gx) * 8 + h]);
    bias[idx] = __float2half_rn(yv + xv);
  }
}

__global__ void inverse_sigmoid_add_bbox_kernel(const __half* ref, const __half* delta, __half* out, int queries) {
  const long long total = (long long)queries * 4;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const float x = __half2float(ref[idx]);
    const float inv = logf(x / (1.f - x + 1e-6f) + 1e-6f);
    const __half invh = __float2half_rn(inv);
    const __half sumh = __float2half_rn(__half2float(invh) + __half2float(delta[idx]));
    const float s = __half2float(sumh);
    out[idx] = __float2half_rn(1.f / (1.f + expf(-s)));
  }
}

__global__ void boxes_cxcywh_to_xyxy_scale_kernel(const __half* boxes, __half* out, int queries, int ow, int oh) {
  const long long total = (long long)queries * 4;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    const int q = int(idx / 4);
    const int j = int(idx & 3);
    const float cx = __half2float(boxes[(long long)q * 4 + 0]);
    const float cy = __half2float(boxes[(long long)q * 4 + 1]);
    const float w = __half2float(boxes[(long long)q * 4 + 2]);
    const float h = __half2float(boxes[(long long)q * 4 + 3]);
    float v = 0.f;
    if (j == 0) v = cx - 0.5f * w;
    else if (j == 1) v = cy - 0.5f * h;
    else if (j == 2) v = cx + 0.5f * w;
    else v = cy + 0.5f * h;
    const __half vh = __float2half_rn(v);
    const float scale = (j == 0 || j == 2) ? float(ow) : float(oh);
    out[idx] = __float2half_rn(__half2float(vh) * scale);
  }
}

__global__ void masked_mean_kernel(const __half* x, const std::int32_t* mask, __half* out, int rows, int cols) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float sum = 0.f;
  int count = 0;
  for (int r = 0; r < rows; ++r) {
    if (mask[r] != 0) {
      sum += __half2float(x[(long long)r * cols + c]);
      ++count;
    }
  }
  const float denom = float(count > 1 ? count : 1);
  out[c] = __float2half_rn(sum / denom);
}

__global__ void matvec_scale_clamp_kernel(const __half* x, const __half* v, __half* out, int rows, int cols,
                                          float scale) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float dot = 0.f;
  for (int c = 0; c < cols; ++c) {
    dot += __half2float(x[(long long)r * cols + c]) * __half2float(v[c]);
  }
  const __half dh = __float2half_rn(dot);
  float s = __half2float(dh) * scale;
  if (s > 12.f) s = 12.f;
  if (s < -12.f) s = -12.f;
  out[r] = __float2half_rn(s);
}

__global__ void clip_token_embed_kernel(const float* table, const float* pos, const std::int32_t* ids, float* out) {
  const int total = 32 * 1024;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    const int t = idx / 1024;
    const int d = idx - t * 1024;
    out[idx] = table[(long long)ids[t] * 1024 + d] + pos[idx];
  }
}

int blocks_for(long long total, int threads) {
  long long b = (total + threads - 1) / threads;
  return int(b > 2147483647LL ? 2147483647LL : b);
}

}  // namespace

void add_f16(const __half* a, const __half* b, __half* y, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  add_f16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(a, b, y, n);
}

void add_f32(const float* a, const float* b, float* y, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  add_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(a, b, y, n);
}

void add_inplace_f16(__half* a, const __half* b, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  add_inplace_f16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(a, b, n);
}

void relu_inplace_f16(__half* x, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  relu_inplace_f16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
}

void gelu_inplace_f16(__half* x, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  gelu_inplace_f16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
}

void gelu_inplace_f32(float* x, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  gelu_inplace_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
}

void sigmoid_f16(const __half* x, __half* y, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  sigmoid_f16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, y, n);
}

void cast_f32_to_f16(const float* x, __half* y, long long n, cudaStream_t stream) {
  if (n <= 0) return;
  cast_f32_to_f16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, y, n);
}

void layer_norm_f16(const __half* x, const __half* w, const __half* b, __half* y, int rows, int cols, float eps,
                    cudaStream_t stream) {
  layer_norm_f16_kernel<<<rows, 256, 0, stream>>>(x, w, b, y, rows, cols, eps);
}

void layer_norm_f32(const float* x, const float* w, const float* b, float* y, int rows, int cols, float eps,
                    cudaStream_t stream) {
  layer_norm_f32_kernel<<<rows, 256, 0, stream>>>(x, w, b, y, rows, cols, eps);
}

void group_norm_f16(const __half* x, const __half* w, const __half* b, __half* y, int H, int W, int C, int groups,
                    float eps, cudaStream_t stream) {
  group_norm_f16_kernel<<<groups, 256, 0, stream>>>(x, w, b, y, H, W, C, groups, eps);
}

void patch_im2col_f16(const __half* frame_chw, __half* col, cudaStream_t stream) {
  patch_im2col_kernel<<<(5184 + 127) / 128, 128, 0, stream>>>(frame_chw, col);
}

void vit_add_pos_f16(__half* x, const __half* pos_embed, cudaStream_t stream) {
  const long long total = 72LL * 72LL * 1024LL;
  vit_add_pos_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, pos_embed);
}

void im2col3x3_chunk_f16(const __half* x, __half* col, int H, int W, int C, int row0, int rows,
                         cudaStream_t stream) {
  const long long total = (long long)rows * C * 9;
  im2col3x3_chunk_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, col, H, W, C, row0, rows);
}

void conv_transpose_scatter_f16(const __half* yk, __half* out, const __half* bias, int H, int W, int Cout,
                                cudaStream_t stream) {
  const long long total = (long long)(2 * H) * (2 * W) * Cout;
  conv_transpose_scatter_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(yk, out, bias, H, W, Cout);
}

void conv2d_k2s2_f16(const __half* x, const __half* w, const __half* b, __half* y, int H, int W, int Cin, int Cout,
                     cudaStream_t stream) {
  const long long total = (long long)(H / 2) * (W / 2) * Cout;
  conv2d_k2s2_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, w, b, y, H, W, Cin, Cout);
}

void nearest_up2_f16(const __half* x, __half* y, int H, int W, int C, cudaStream_t stream) {
  const long long total = (long long)H * W * 4 * C;
  nearest_up2_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, y, H, W, C);
}

void bilinear_resize_f16(const __half* x, __half* y, int C, int Hin, int Win, int Hout, int Wout, bool channel_last,
                         cudaStream_t stream) {
  const long long total = (long long)C * Hout * Wout;
  bilinear_resize_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, y, C, Hin, Win, Hout, Wout, channel_last);
}

void bilinear_resize_antialias_f16(const __half* x, __half* y, int C, int Hin, int Win, int Hout, int Wout,
                                   bool channel_last, cudaStream_t stream) {
  const long long total = (long long)C * Hout * Wout;
  bilinear_resize_aa_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, y, C, Hin, Win, Hout, Wout, channel_last);
}

void resize_rgb_f32_to_chw_f16(const float* rgb, int src_h, int src_w, int x0, int y0, int crop_w, int crop_h,
                               __half* out_chw, int out_h, int out_w, cudaStream_t stream) {
  const long long total = (long long)3 * out_h * out_w;
  resize_rgb_f32_to_chw_f16_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      rgb, src_h, src_w, x0, y0, crop_w, crop_h, out_chw, out_h, out_w);
}

void flux_rope_f16(__half* qkv, int rows, int mode, cudaStream_t stream) {
  flux_rope_kernel<<<rows, 128, 0, stream>>>(qkv, rows, mode);
}

void window_gather_f16(const __half* x, __half* y, int C, cudaStream_t stream) {
  const long long total = (long long)9 * 576 * C;
  window_gather_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, y, C);
}

void window_scatter_add_f16(const __half* win, __half* dst, int C, cudaStream_t stream) {
  const long long total = (long long)9 * 576 * C;
  window_scatter_add_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(win, dst, C);
}

void attn_f16(const __half* q, const __half* k, const __half* v, __half* out, int q_rows, int kv_rows, int heads,
              int head_dim, const __half* bias, const std::int32_t* key_mask, cudaStream_t stream) {
  if (q_rows <= 0 || kv_rows <= 0) return;
  const dim3 grid((q_rows + 3) / 4, heads);
  if (head_dim == 32) {
    attn_f16_kernel<32><<<grid, 128, 0, stream>>>(q, k, v, out, q_rows, kv_rows, heads, bias, key_mask);
  } else if (head_dim == 16) {
    attn_f16_kernel<16><<<grid, 128, 0, stream>>>(q, k, v, out, q_rows, kv_rows, heads, bias, key_mask);
  } else {
  }
}

void attn_f32_clip(const float* q, const float* k, const float* v, float* out, int rows, int heads, int head_dim,
                   const std::int32_t* key_mask, cudaStream_t stream) {
  const dim3 grid(rows, heads);
  attn_f32_clip_kernel<<<grid, 32, 0, stream>>>(q, k, v, out, rows, heads, head_dim, key_mask);
}

__global__ void box_roi_kernel(const __half* img, const float* boxes, __half* out, int count) {
  constexpr int side = 72, channels = 256, bins = 7;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * channels * bins * bins) return;
  const int bx = i % bins, by = (i / bins) % bins, c = (i / (bins * bins)) % channels;
  const float* box = boxes + 4 * (i / (channels * bins * bins));
  const float dx = fmaxf(box[2] - box[0], 1.f) / bins;
  const float dy = fmaxf(box[3] - box[1], 1.f) / bins;
  const int nx = int(ceilf(dx)), ny = int(ceilf(dy));
  float sum = 0.f;
  for (int iy = 0; iy < ny; ++iy) {
    const float y = box[1] + (by + (iy + 0.5f) / ny) * dy;
    if (y < -1.f || y > side) continue;
    const float yc = fminf(fmaxf(y, 0.f), side - 1.f);
    const int yl = int(yc), yh = min(yl + 1, side - 1);
    for (int ix = 0; ix < nx; ++ix) {
      const float x = box[0] + (bx + (ix + 0.5f) / nx) * dx;
      if (x < -1.f || x > side) continue;
      const float xc = fminf(fmaxf(x, 0.f), side - 1.f);
      const int xl = int(xc), xh = min(xl + 1, side - 1);
      const float a = xc - xl, b = yc - yl;
      sum += (1.f - b) * ((1.f - a) * __half2float(img[(yl * side + xl) * channels + c]) +
                          a * __half2float(img[(yl * side + xh) * channels + c])) +
             b * ((1.f - a) * __half2float(img[(yh * side + xl) * channels + c]) +
                   a * __half2float(img[(yh * side + xh) * channels + c]));
    }
  }
  out[i] = __float2half_rn(sum / (nx * ny));
}

void box_roi_f16(const __half* img, const float* boxes, __half* out, int count, cudaStream_t stream) {
  box_roi_kernel<<<blocks_for(count * 256 * 49, 256), 256, 0, stream>>>(img, boxes, out, count);
}

void position_embedding_sine_f16(int H, int W, __half* out, cudaStream_t stream) {
  const long long total = (long long)H * W * 256;
  position_embedding_sine_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(H, W, out);
}

void dense_pe_random_f16(int H, int W, const __half* matrix, __half* out, cudaStream_t stream) {
  const long long total = (long long)H * W * 256;
  dense_pe_random_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(H, W, matrix, out);
}

void point_pe_f16(const __half* coords, const __half* matrix, __half* out, int n, float img_w, float img_h,
                  cudaStream_t stream) {
  const long long total = (long long)n * 256;
  point_pe_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(coords, matrix, out, n, img_w, img_h);
}

void add_broadcast_row_f16(const __half* x, const __half* row, __half* y, int rows, int cols, cudaStream_t stream) {
  const long long total = (long long)rows * cols;
  add_broadcast_row_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, row, y, rows, cols);
}

void fill_rows_f16(const __half* row, __half* y, int rows, int cols, cudaStream_t stream) {
  const long long total = (long long)rows * cols;
  fill_rows_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(row, y, rows, cols);
}

void u8_to_f32_div(const std::uint8_t* x, float* y, long long n, float divisor, cudaStream_t stream) {
  u8_to_f32_div_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, y, n, divisor);
}

void fill_const_f16(__half* y, long long n, __half value, cudaStream_t stream) {
  fill_const_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(y, n, value);
}

void gen_sineembed_ref_f16(const __half* ref_points, __half* out, int queries, cudaStream_t stream) {
  const long long total = (long long)queries * 512;
  gen_sineembed_ref_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(ref_points, out, queries);
}

void gaussian_mlp_hidden_f16(const __half* in, const __half* w0, const __half* b0, __half* out, int rows,
                             int hidden, cudaStream_t stream) {
  const long long total = (long long)rows * hidden;
  gaussian_mlp_hidden_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(in, w0, b0, out, rows, hidden);
}

void box_rpb_delta_inputs_f16(const __half* ref_points, __half* dx_in, __half* dy_in, int queries, int H, int W,
                              cudaStream_t stream) {
  const int max_hw = H > W ? H : W;
  const long long total = (long long)queries * max_hw * 2;
  box_rpb_delta_inputs_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(ref_points, dx_in, dy_in, queries, H, W);
}

void box_rpb_combine_f16(const __half* rpb_x, const __half* rpb_y, __half* bias, cudaStream_t stream) {
  const long long total = (long long)8 * 201 * 5184;
  box_rpb_combine_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(rpb_x, rpb_y, bias);
}

void inverse_sigmoid_add_bbox_f16(const __half* ref, const __half* delta, __half* out, int queries,
                                  cudaStream_t stream) {
  const long long total = (long long)queries * 4;
  inverse_sigmoid_add_bbox_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(ref, delta, out, queries);
}

void boxes_cxcywh_to_xyxy_scale_f16(const __half* boxes, __half* out, int queries, int ow, int oh,
                                    cudaStream_t stream) {
  const long long total = (long long)queries * 4;
  boxes_cxcywh_to_xyxy_scale_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(boxes, out, queries, ow, oh);
}

void masked_mean_f16(const __half* x, const std::int32_t* mask, __half* out, int rows, int cols,
                     cudaStream_t stream) {
  masked_mean_kernel<<<(cols + 255) / 256, 256, 0, stream>>>(x, mask, out, rows, cols);
}

void matvec_scale_clamp_f16(const __half* x, const __half* v, __half* out, int rows, int cols, float scale,
                            cudaStream_t stream) {
  matvec_scale_clamp_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(x, v, out, rows, cols, scale);
}

void clip_token_embed_f32(const float* table, const float* pos, const std::int32_t* ids, float* out,
                          cudaStream_t stream) {
  clip_token_embed_kernel<<<(32 * 1024 + 255) / 256, 256, 0, stream>>>(table, pos, ids, out);
}

}  // namespace tela::models::sam3::kernels
