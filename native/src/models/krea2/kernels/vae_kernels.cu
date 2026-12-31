#include "models/krea2/kernels/vae_kernels.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>

namespace tela::models::krea2::vae_kern {
namespace {

constexpr int k_threads = 256;

__global__ void im2col_kernel(const float* __restrict__ x, float* __restrict__ col, int H, int W, int C, int kh,
                              int kw, int pad, int p0, int chunk) {
  const int kk_n = kh * kw;
  const int K = kk_n * C;
  if ((C & 3) == 0 && C <= k_threads * 4) {
    const int c4 = C >> 2;
    if (c4 <= k_threads) {
      const int ppb = k_threads / c4;
      const int t = static_cast<int>(threadIdx.x);
      if (t >= ppb * c4) return;
      const int pl = static_cast<int>(blockIdx.x) * ppb + t / c4;
      const int ci4 = t % c4;
      if (pl >= chunk) return;
      const int p = p0 + pl;
      const int oh = p / W, ow = p % W;
      float* dst = col + static_cast<std::size_t>(pl) * K;
      for (int kk = 0; kk < kk_n; ++kk) {
        const int ih = oh + kk / kw - pad;
        const int iw = ow + kk % kw - pad;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
          v = reinterpret_cast<const float4*>(x + (static_cast<std::size_t>(ih) * W + iw) * C)[ci4];
        reinterpret_cast<float4*>(dst + static_cast<std::size_t>(kk) * C)[ci4] = v;
      }
    } else {
      const int pl = static_cast<int>(blockIdx.x);
      if (pl >= chunk) return;
      const int p = p0 + pl;
      const int oh = p / W, ow = p % W;
      float* dst = col + static_cast<std::size_t>(pl) * K;
      for (int kk = 0; kk < kk_n; ++kk) {
        const int ih = oh + kk / kw - pad;
        const int iw = ow + kk % kw - pad;
        const float4* src = nullptr;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
          src = reinterpret_cast<const float4*>(x + (static_cast<std::size_t>(ih) * W + iw) * C);
        float4* out = reinterpret_cast<float4*>(dst + static_cast<std::size_t>(kk) * C);
        for (int c = static_cast<int>(threadIdx.x); c < c4; c += k_threads)
          out[c] = src ? src[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  } else if (C <= k_threads) {
    const int ppb = k_threads / C;
    const int t = static_cast<int>(threadIdx.x);
    if (t >= ppb * C) return;
    const int pl = static_cast<int>(blockIdx.x) * ppb + t / C;
    const int ci = t % C;
    if (pl >= chunk) return;
    const int p = p0 + pl;
    const int oh = p / W, ow = p % W;
    float* dst = col + static_cast<std::size_t>(pl) * K;
    for (int kk = 0; kk < kk_n; ++kk) {
      const int ih = oh + kk / kw - pad;
      const int iw = ow + kk % kw - pad;
      float v = 0.0f;
      if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        v = x[(static_cast<std::size_t>(ih) * W + iw) * C + ci];
      dst[static_cast<std::size_t>(kk) * C + ci] = v;
    }
  } else {
    const int pl = static_cast<int>(blockIdx.x);
    if (pl >= chunk) return;
    const int p = p0 + pl;
    const int oh = p / W, ow = p % W;
    float* dst = col + static_cast<std::size_t>(pl) * K;
    for (int kk = 0; kk < kk_n; ++kk) {
      const int ih = oh + kk / kw - pad;
      const int iw = ow + kk % kw - pad;
      const float* src = nullptr;
      if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        src = x + (static_cast<std::size_t>(ih) * W + iw) * C;
      float* out = dst + static_cast<std::size_t>(kk) * C;
      for (int c = static_cast<int>(threadIdx.x); c < C; c += k_threads) out[c] = src ? src[c] : 0.0f;
    }
  }
}

__global__ void rms_norm_kernel(float* __restrict__ x, const float* __restrict__ gamma, int rows, int cols) {
  __shared__ float sh[k_threads];
  const int row = blockIdx.x, tid = threadIdx.x;
  float* r = x + static_cast<std::size_t>(row) * cols;
  float ss = 0.0f;
  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = r[c];
    ss = fmaf(v, v, ss);
  }
  sh[tid] = ss;
  __syncthreads();
  for (int s = k_threads / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  const float norm = fmaxf(sqrtf(sh[0]), 1e-12f);
  const float scale = sqrtf(static_cast<float>(cols)) / norm;
  for (int c = tid; c < cols; c += blockDim.x) r[c] = r[c] * scale * gamma[c];
}

__global__ void rms_norm_silu_kernel(float* __restrict__ x, const float* __restrict__ gamma, int rows, int cols) {
  __shared__ float sh[k_threads];
  const int row = int(blockIdx.x), tid = int(threadIdx.x);
  float* const r = x + static_cast<std::size_t>(row) * cols;
  const bool has0 = tid < cols;
  const bool has1 = tid + k_threads < cols;
  const float v0 = has0 ? r[tid] : 0.f;
  const float v1 = has1 ? r[tid + k_threads] : 0.f;
  float ss = 0.f;
  if (has0) ss = fmaf(v0, v0, ss);
  if (has1) ss = fmaf(v1, v1, ss);
  sh[tid] = ss;
  __syncthreads();
  for (int s = k_threads / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  const float norm = fmaxf(sqrtf(sh[0]), 1e-12f);
  const float scale = sqrtf(static_cast<float>(cols)) / norm;
  if (has0) {
    const float y = v0 * scale * gamma[tid];
    r[tid] = y / (1.0f + expf(-y));
  }
  if (has1) {
    const int c = tid + k_threads;
    const float y = v1 * scale * gamma[c];
    r[c] = y / (1.0f + expf(-y));
  }
}

__global__ void silu_kernel(float* __restrict__ x, long long count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const float v = x[i];
    x[i] = v / (1.0f + expf(-v));
  }
}

__global__ void add_kernel(float* __restrict__ dst, const float* __restrict__ src, long long count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    dst[i] += src[i];
}

__global__ void upsample2x_kernel(const float* __restrict__ x, float* __restrict__ y, int H, int W, int C) {
  const int W2 = W * 2;
  const long long total = static_cast<long long>(H * 2) * W2 * C;
  for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int c = static_cast<int>(idx % C);
    const int p = static_cast<int>(idx / C);
    const int oh = p / W2, ow = p % W2;
    y[idx] = x[(static_cast<std::size_t>(oh / 2) * W + (ow / 2)) * C + c];
  }
}

__global__ void split_qkv_kernel(const float* __restrict__ qkv, float* __restrict__ q, float* __restrict__ k,
                                 float* __restrict__ v, int rows, int dim) {
  const long long total = static_cast<long long>(rows) * dim;
  for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int c = static_cast<int>(idx % dim);
    const int r = static_cast<int>(idx / dim);
    const std::size_t src = static_cast<std::size_t>(r) * (dim * 3) + c;
    q[idx] = qkv[src];
    k[idx] = qkv[src + dim];
    v[idx] = qkv[src + dim * 2];
  }
}

__global__ void softmax_rows_kernel(float* __restrict__ s, int cols, float scale) {
  __shared__ float sh[k_threads];
  const int row = blockIdx.x, tid = threadIdx.x;
  float* r = s + static_cast<std::size_t>(row) * cols;
  float mx = -INFINITY;
  for (int c = tid; c < cols; c += blockDim.x) mx = fmaxf(mx, r[c] * scale);
  sh[tid] = mx;
  __syncthreads();
  for (int k = k_threads / 2; k > 0; k >>= 1) {
    if (tid < k) sh[tid] = fmaxf(sh[tid], sh[tid + k]);
    __syncthreads();
  }
  const float row_max = sh[0];
  float sum = 0.0f;
  for (int c = tid; c < cols; c += blockDim.x) {
    const float e = expf(r[c] * scale - row_max);
    r[c] = e;
    sum += e;
  }
  sh[tid] = sum;
  __syncthreads();
  for (int k = k_threads / 2; k > 0; k >>= 1) {
    if (tid < k) sh[tid] += sh[tid + k];
    __syncthreads();
  }
  const float inv = 1.0f / sh[0];
  for (int c = tid; c < cols; c += blockDim.x) r[c] *= inv;
}

__global__ void to_rgb_kernel(const float* __restrict__ img, std::uint8_t* __restrict__ rgb, float* __restrict__ out_f,
                              long long count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const float v = fminf(1.0f, fmaxf(-1.0f, img[i]));
    if (out_f) out_f[i] = v;
    const int b = __float2int_rn((v + 1.0f) * 127.5f);
    rgb[i] = static_cast<std::uint8_t>(b < 0 ? 0 : (b > 255 ? 255 : b));
  }
}

__global__ void unpack_latent_kernel(const __nv_bfloat16* __restrict__ packed, const float* __restrict__ mean,
                                     const float* __restrict__ std, float* __restrict__ out, int grid_h,
                                     int grid_w) {
  const int side_h = grid_h * 2;
  const int side_w = grid_w * 2;
  const long long total = static_cast<long long>(side_h) * side_w * 16;
  for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int ch = static_cast<int>(idx % 16);
    const int p = static_cast<int>(idx / 16);
    const int oh = p / side_w, ow = p % side_w;
    const int ph = oh & 1, pw = ow & 1;
    const int r = oh >> 1, c = ow >> 1;
    const std::size_t token = static_cast<std::size_t>(r) * grid_w + c;
    const float v = __bfloat162float(packed[token * 64 + ch * 4 + ph * 2 + pw]);
    out[idx] = v * std[ch] + mean[ch];
  }
}

int blocks_for(long long count) {
  const long long b = (count + k_threads - 1) / k_threads;
  return static_cast<int>(b > 65535 ? 65535 : (b < 1 ? 1 : b));
}

}

void im2col_f32(const float* x, float* col, int H, int W, int C, int kh, int kw, int pad, int p0, int chunk,
                cudaStream_t stream) {
  const int lanes = ((C & 3) == 0 && C <= k_threads * 4) ? (C >> 2) : C;
  const int ppb = lanes <= k_threads ? std::max(1, k_threads / lanes) : 1;
  const int blocks = (chunk + ppb - 1) / ppb;
  im2col_kernel<<<blocks, k_threads, 0, stream>>>(x, col, H, W, C, kh, kw, pad, p0, chunk);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_f32(float* x, const float* gamma, int rows, int cols, cudaStream_t stream) {
  rms_norm_kernel<<<rows, k_threads, 0, stream>>>(x, gamma, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_silu_f32(float* x, const float* gamma, int rows, int cols, cudaStream_t stream) {
  if (cols > k_threads * 2) {
    rms_norm_f32(x, gamma, rows, cols, stream);
    silu_f32(x, static_cast<std::int64_t>(rows) * cols, stream);
    return;
  }
  rms_norm_silu_kernel<<<rows, k_threads, 0, stream>>>(x, gamma, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void silu_f32(float* x, std::int64_t count, cudaStream_t stream) {
  silu_kernel<<<blocks_for(count), k_threads, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

void add_f32(float* dst, const float* src, std::int64_t count, cudaStream_t stream) {
  add_kernel<<<blocks_for(count), k_threads, 0, stream>>>(dst, src, count);
  CUDA_CHECK(cudaGetLastError());
}

void upsample2x_f32(const float* x, float* y, int H, int W, int C, cudaStream_t stream) {
  const long long total = static_cast<long long>(H * 2) * (W * 2) * C;
  upsample2x_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x, y, H, W, C);
  CUDA_CHECK(cudaGetLastError());
}

void split_qkv_f32(const float* qkv, float* q, float* k, float* v, int rows, int dim, cudaStream_t stream) {
  const long long total = static_cast<long long>(rows) * dim;
  split_qkv_kernel<<<blocks_for(total), k_threads, 0, stream>>>(qkv, q, k, v, rows, dim);
  CUDA_CHECK(cudaGetLastError());
}

void softmax_scaled_rows_f32(float* s, int rows, int cols, float scale, cudaStream_t stream) {
  softmax_rows_kernel<<<rows, k_threads, 0, stream>>>(s, cols, scale);
  CUDA_CHECK(cudaGetLastError());
}

void to_rgb_f32(const float* img, std::uint8_t* rgb, float* out_f, int pixels, cudaStream_t stream) {
  const long long count = static_cast<long long>(pixels) * 3;
  to_rgb_kernel<<<blocks_for(count), k_threads, 0, stream>>>(img, rgb, out_f, count);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_latent_nhwc_f32(const __nv_bfloat16* packed, const float* mean, const float* std, float* out, int grid_h,
                            int grid_w, cudaStream_t stream) {
  const long long total = static_cast<long long>(grid_h * 2) * (grid_w * 2) * 16;
  unpack_latent_kernel<<<blocks_for(total), k_threads, 0, stream>>>(packed, mean, std, out, grid_h, grid_w);
  CUDA_CHECK(cudaGetLastError());
}

}
