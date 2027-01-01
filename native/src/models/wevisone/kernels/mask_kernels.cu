#include "models/wevisone/kernels/mask_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#define WEV_CHECK(expr)                                                                             \
  do {                                                                                              \
    const cudaError_t err__ = (expr);                                                               \
    if (err__ != cudaSuccess) throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__)); \
  } while (0)

namespace tela::models::wevisone::mask_ops {
namespace {

constexpr int k_threads = 256;

__global__ void im2col_kernel(const float* __restrict__ x, float* __restrict__ col, int H, int W, int C, int kh,
                              int kw, int pad, int stride, int outH, int outW, int p0, int chunk) {
  const int pl = int(blockIdx.x);
  if (pl >= chunk) return;
  const int p = p0 + pl;
  const int oh = p / outW;
  const int ow = p % outW;
  const int kk_n = kh * kw;
  const int K = kk_n * C;
  float* dst = col + std::size_t(pl) * K;
  for (int k = int(threadIdx.x); k < K; k += k_threads) {
    const int kk = k / C;
    const int ci = k % C;
    const int ih = oh * stride - pad + kk / kw;
    const int iw = ow * stride - pad + kk % kw;
    dst[k] = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                 ? x[(std::size_t(ih) * W + iw) * C + ci]
                 : 0.0f;
  }
}

__global__ void bias_add_kernel(float* __restrict__ y, const float* __restrict__ bias, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += std::size_t(gridDim.x) * blockDim.x)
    y[i] += bias[i % cols];
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x)
    dst[i] += src[i];
}

__global__ void gelu_kernel(float* __restrict__ x, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x) {
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
  }
}

__global__ void sigmoid_kernel(float* __restrict__ x, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x)
    x[i] = 1.0f / (1.0f + expf(-x[i]));
}

__device__ float block_reduce_sum_pair(float& a, float& b, float* sa, float* sb) {
  const int t = int(threadIdx.x);
  sa[t] = a;
  sb[t] = b;
  __syncthreads();
  for (int s = int(blockDim.x) / 2; s > 0; s >>= 1) {
    if (t < s) {
      sa[t] += sa[t + s];
      sb[t] += sb[t + s];
    }
    __syncthreads();
  }
  a = sa[0];
  b = sb[0];
  return a;
}

__global__ void group_norm_partial_kernel(const float* __restrict__ x, float* __restrict__ partial, int H, int W,
                                           int C, int groups, int splits) {
  const int g = int(blockIdx.x) / splits;
  const int s = int(blockIdx.x) % splits;
  const int cpg = C / groups;
  const int elems = H * W * cpg;
  float sum = 0.0f, sq = 0.0f;
  for (int e = s * k_threads + int(threadIdx.x); e < elems; e += splits * k_threads) {
    const int p = e / cpg;
    const int cl = e % cpg;
    const float v = x[std::size_t(p) * C + g * cpg + cl];
    sum += v;
    sq += v * v;
  }
  __shared__ float sa[k_threads], sb[k_threads];
  block_reduce_sum_pair(sum, sq, sa, sb);
  if (threadIdx.x == 0) {
    partial[(g * splits + s) * 2 + 0] = sum;
    partial[(g * splits + s) * 2 + 1] = sq;
  }
}

__global__ void group_norm_stats_kernel(const float* __restrict__ partial, float* __restrict__ stats, int groups,
                                        int splits, float inv_n, float eps) {
  const int g = int(blockIdx.x);
  float sum = 0.0f, sq = 0.0f;
  for (int s = int(threadIdx.x); s < splits; s += int(blockDim.x)) {
    sum += partial[(g * splits + s) * 2 + 0];
    sq += partial[(g * splits + s) * 2 + 1];
  }
  __shared__ float sa[k_threads], sb[k_threads];
  block_reduce_sum_pair(sum, sq, sa, sb);
  if (threadIdx.x == 0) {
    const float mean = sum * inv_n;
    float var = sq * inv_n - mean * mean;
    if (var < 0.0f) var = 0.0f;
    stats[g * 2 + 0] = mean;
    stats[g * 2 + 1] = rsqrtf(var + eps);
  }
}

__global__ void group_norm_apply_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                        const float* __restrict__ beta, const float* __restrict__ stats,
                                        float* __restrict__ y, int C, int groups, std::size_t total) {
  const int cpg = C / groups;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % C);
    const int g = c / cpg;
    y[idx] = (x[idx] - stats[g * 2 + 0]) * stats[g * 2 + 1] * gamma[c] + beta[c];
  }
}

__global__ void layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                  const float* __restrict__ beta, float* __restrict__ y, int rows, int cols,
                                  float eps) {
  const int r = int(blockIdx.x);
  if (r >= rows) return;
  const float* row = x + std::size_t(r) * cols;
  float sum = 0.0f, sq = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = row[c];
    sum += v;
    sq += v * v;
  }
  __shared__ float sa[k_threads], sb[k_threads];
  block_reduce_sum_pair(sum, sq, sa, sb);
  const float inv = 1.0f / float(cols);
  const float mean = sum * inv;
  float var = sq * inv - mean * mean;
  if (var < 0.0f) var = 0.0f;
  const float rstd = rsqrtf(var + eps);
  float* dst = y + std::size_t(r) * cols;
  for (int c = int(threadIdx.x); c < cols; c += k_threads)
    dst[c] = (row[c] - mean) * rstd * gamma[c] + beta[c];
}

__global__ void pixel_shuffle2_kernel(const float* __restrict__ x, float* __restrict__ y, int H, int W, int Cout) {
  const int OH = H * 2, OW = W * 2;
  const std::size_t total = std::size_t(OH) * OW * Cout;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int co = int(idx % Cout);
    const std::size_t p = idx / Cout;
    const int oy = int(p / OW), ox = int(p % OW);
    const int iy = oy / 2, ix = ox / 2;
    const int sub = (oy % 2) * 2 + (ox % 2);
    y[idx] = x[(std::size_t(iy) * W + ix) * (Cout * 4) + co * 4 + sub];
  }
}

__global__ void bilinear_resize_kernel(const float* __restrict__ x, float* __restrict__ y, int Hin, int Win,
                                       int Hout, int Wout, int C) {
  const std::size_t total = std::size_t(Hout) * Wout * C;
  const float sy = float(Hin) / float(Hout);
  const float sx = float(Win) / float(Wout);
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % C);
    const std::size_t p = idx / C;
    const int oy = int(p / Wout), ox = int(p % Wout);
    float fy = (float(oy) + 0.5f) * sy - 0.5f;
    float fx = (float(ox) + 0.5f) * sx - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), float(Hin - 1));
    fx = fminf(fmaxf(fx, 0.0f), float(Win - 1));
    const int y0 = int(floorf(fy)), x0 = int(floorf(fx));
    const int y1 = min(y0 + 1, Hin - 1), x1 = min(x0 + 1, Win - 1);
    const float wy = fy - float(y0), wx = fx - float(x0);
    const float v00 = x[(std::size_t(y0) * Win + x0) * C + c];
    const float v01 = x[(std::size_t(y0) * Win + x1) * C + c];
    const float v10 = x[(std::size_t(y1) * Win + x0) * C + c];
    const float v11 = x[(std::size_t(y1) * Win + x1) * C + c];
    const float top = v00 + (v01 - v00) * wx;
    const float bot = v10 + (v11 - v10) * wx;
    y[idx] = top + (bot - top) * wy;
  }
}

__global__ void adaptive_pool_kernel(const float* __restrict__ x, float* __restrict__ y, int Hin, int Win, int Hout,
                                     int Wout, int C) {
  const std::size_t total = std::size_t(Hout) * Wout * C;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % C);
    const std::size_t p = idx / C;
    const int oy = int(p / Wout), ox = int(p % Wout);
    const int y0 = (oy * Hin) / Hout;
    const int y1 = ((oy + 1) * Hin + Hout - 1) / Hout;
    const int x0 = (ox * Win) / Wout;
    const int x1 = ((ox + 1) * Win + Wout - 1) / Wout;
    float sum = 0.0f;
    for (int yy = y0; yy < y1; ++yy)
      for (int xx = x0; xx < x1; ++xx) sum += x[(std::size_t(yy) * Win + xx) * C + c];
    y[idx] = sum / float((y1 - y0) * (x1 - x0));
  }
}

__global__ void depthwise_conv3_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ y, int H, int W, int C) {
  const std::size_t total = std::size_t(H) * W * C;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % C);
    const std::size_t p = idx / C;
    const int oy = int(p / W), ox = int(p % W);
    const float* k = w + std::size_t(c) * 9;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
      const int iy = oy + kh - 1;
      if (iy < 0 || iy >= H) continue;
      for (int kw = 0; kw < 3; ++kw) {
        const int ix = ox + kw - 1;
        if (ix < 0 || ix >= W) continue;
        acc += x[(std::size_t(iy) * W + ix) * C + c] * k[kh * 3 + kw];
      }
    }
    y[idx] = acc;
  }
}

__global__ void conv_transpose4s2_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ y, int H, int W, int Cout) {
  const int OH = H * 2, OW = W * 2;
  const std::size_t total = std::size_t(OH) * OW * Cout;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int co = int(idx % Cout);
    const std::size_t p = idx / Cout;
    const int oy = int(p / OW), ox = int(p % OW);
    const float* wo = w + std::size_t(co) * 16 * Cout;
    float acc = 0.0f;
    for (int kh = 0; kh < 4; ++kh) {
      const int ty = oy + 1 - kh;
      if ((ty & 1) || ty < 0) continue;
      const int iy = ty >> 1;
      if (iy < 0 || iy >= H) continue;
      for (int kw = 0; kw < 4; ++kw) {
        const int tx = ox + 1 - kw;
        if ((tx & 1) || tx < 0) continue;
        const int ix = tx >> 1;
        if (ix < 0 || ix >= W) continue;
        const float* ww = wo + (kh * 4 + kw) * Cout;
        const float* xp = x + (std::size_t(iy) * W + ix) * Cout;
        const int ci = Cout;
        for (int c = 0; c < ci; ++c) acc += xp[c] * ww[c];
      }
    }
    y[idx] = acc;
  }
}

__global__ void position_embedding_kernel(float* __restrict__ out, const float* __restrict__ level_embed, int H, int W,
                                          int twopi_pairs) {
  const int total_pairs = H * W * 48;
  for (int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); idx < total_pairs;
       idx += int(gridDim.x) * int(blockDim.x)) {
    (void)twopi_pairs;
    const int k = idx % 48;
    const int p = idx / 48;
    const int y = p / W, x = p % W;
    const float fy = (float(y) + 0.5f) / float(H) * 6.28318530717958647692f;
    const float fx = (float(x) + 0.5f) / float(W) * 6.28318530717958647692f;
    const float dim_t = powf(10000.0f, float(k) / 48.0f);
    const float py = fy / dim_t;
    const float px = fx / dim_t;
    float* o = out + std::size_t(p) * 192;
    o[2 * k] = __sinf(py) + level_embed[2 * k];
    o[2 * k + 1] = __cosf(py) + level_embed[2 * k + 1];
    o[96 + 2 * k] = __sinf(px) + level_embed[96 + 2 * k];
    o[96 + 2 * k + 1] = __cosf(px) + level_embed[96 + 2 * k + 1];
  }
}

__global__ void self_attn_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                 const float* __restrict__ v, float* __restrict__ out, int rows, int heads,
                                 int dim) {
  const int bh = int(blockIdx.x);
  const int r = bh / heads;
  const int h = bh % heads;
  const int lane = int(threadIdx.x);
  if (lane >= 32) return;
  const int hidden = heads * dim;
  const float* qr = q + std::size_t(r) * hidden + h * dim;
  __shared__ float scores[64];
  for (int j = 0; j < rows; ++j) {
    float dot = 0.0f;
    for (int c = lane; c < dim; c += 32)
      dot += qr[c] * k[std::size_t(j) * hidden + h * dim + c];
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) scores[j] = dot / sqrtf(float(dim));
  }
  __syncwarp();
  if (lane == 0) {
    float mx = scores[0];
    for (int j = 1; j < rows; ++j) mx = fmaxf(mx, scores[j]);
    float sum = 0.0f;
    for (int j = 0; j < rows; ++j) {
      scores[j] = expf(scores[j] - mx);
      sum += scores[j];
    }
    const float inv = 1.0f / sum;
    for (int j = 0; j < rows; ++j) scores[j] *= inv;
  }
  __syncwarp();
  if (lane < dim) {
    float acc = 0.0f;
    for (int j = 0; j < rows; ++j)
      acc += scores[j] * v[std::size_t(j) * hidden + h * dim + lane];
    out[std::size_t(r) * hidden + h * dim + lane] = acc;
  }
}

__global__ void softmax_rows_kernel(float* __restrict__ x, int rows, int cols) {
  const int r = int(blockIdx.x);
  if (r >= rows) return;
  float* row = x + std::size_t(r) * cols;
  const int lane = int(threadIdx.x);
  float mx = -1e30f;
  for (int c = lane; c < cols; c += 32) mx = fmaxf(mx, row[c]);
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
  mx = __shfl_sync(0xffffffffu, mx, 0);
  float sum = 0.0f;
  for (int c = lane; c < cols; c += 32) {
    row[c] = expf(row[c] - mx);
    sum += row[c];
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  sum = __shfl_sync(0xffffffffu, sum, 0);
  const float inv = 1.0f / sum;
  for (int c = lane; c < cols; c += 32) row[c] *= inv;
}

__global__ void deformable_attn_kernel(const float* __restrict__ value, const float* __restrict__ offsets,
                                       const float* __restrict__ weights, const float* __restrict__ ref,
                                       float* __restrict__ out, int Q, int q_stride, int heads, int dim, int levels,
                                       int H, int W, int points) {
  const int bh = int(blockIdx.x);
  const int qi = bh / heads;
  const int h = bh % heads;
  if (qi >= Q) return;
  const int c = int(threadIdx.x);
  if (c >= dim) return;
  const int hidden = heads * dim;
  const int per_head = levels * points;
  const float cx = ref[std::size_t(qi) * 4 + 0];
  const float cy = ref[std::size_t(qi) * 4 + 1];
  const float rw = ref[std::size_t(qi) * 4 + 2];
  const float rh = ref[std::size_t(qi) * 4 + 3];
  const float* wrow = weights + (std::size_t(qi) * heads + h) * per_head;
  const float* orow = offsets + (std::size_t(qi) * heads + h) * per_head * 2;
  float acc = 0.0f;
  for (int l = 0; l < levels; ++l) {
    const int level_base = l * H * W;
    for (int p = 0; p < points; ++p) {
      const int slot = l * points + p;
      const float wt = wrow[slot];
      const float ox = orow[slot * 2 + 0];
      const float oy = orow[slot * 2 + 1];
      const float lx = cx + (ox / float(points)) * rw * 0.5f;
      const float ly = cy + (oy / float(points)) * rh * 0.5f;
      const float ix = lx * float(W) - 0.5f;
      const float iy = ly * float(H) - 0.5f;
      const int x0 = int(floorf(ix)), y0 = int(floorf(iy));
      const float fx = ix - float(x0), fy = iy - float(y0);
      float sampled = 0.0f;
      for (int dy = 0; dy < 2; ++dy) {
        const int yy = y0 + dy;
        if (yy < 0 || yy >= H) continue;
        const float wy = dy == 0 ? (1.0f - fy) : fy;
        for (int dx = 0; dx < 2; ++dx) {
          const int xx = x0 + dx;
          if (xx < 0 || xx >= W) continue;
          const float wx = dx == 0 ? (1.0f - fx) : fx;
          sampled += wy * wx * value[(std::size_t(level_base + yy * W + xx)) * hidden + h * dim + c];
        }
      }
      acc += wt * sampled;
    }
  }
  out[std::size_t(qi) * q_stride + h * dim + c] = acc;
}

__global__ void condition_kernel(float* __restrict__ feature, const float* __restrict__ scale,
                                 const float* __restrict__ bias, int pixels, int channels) {
  const std::size_t total = std::size_t(pixels) * channels;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % channels);
    feature[idx] = feature[idx] * (1.0f + 0.1f * tanhf(scale[c])) + 0.1f * bias[c];
  }
}

__global__ void mask_params_reduce_kernel(const float* __restrict__ feature, const float* __restrict__ params,
                                          const float* __restrict__ bias, float* __restrict__ logits, int pixels,
                                          int channels) {
  for (int p = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); p < pixels;
       p += int(gridDim.x) * int(blockDim.x)) {
    const float* f = feature + std::size_t(p) * channels;
    float acc = bias[0];
    for (int c = 0; c < channels; ++c) acc += f[c] * params[c];
    logits[p] = acc;
  }
}

__global__ void sigmoid_resize_kernel(const float* __restrict__ logits, float* __restrict__ out, int S, int Hout,
                                      int Wout) {
  const std::size_t total = std::size_t(Hout) * Wout;
  const float sy = float(S) / float(Hout);
  const float sx = float(S) / float(Wout);
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int oy = int(idx / Wout), ox = int(idx % Wout);
    float fy = (float(oy) + 0.5f) * sy - 0.5f;
    float fx = (float(ox) + 0.5f) * sx - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), float(S - 1));
    fx = fminf(fmaxf(fx, 0.0f), float(S - 1));
    const int y0 = int(floorf(fy)), x0 = int(floorf(fx));
    const int y1 = min(y0 + 1, S - 1), x1 = min(x0 + 1, S - 1);
    const float wy = fy - float(y0), wx = fx - float(x0);
    const float v00 = logits[std::size_t(y0) * S + x0];
    const float v01 = logits[std::size_t(y0) * S + x1];
    const float v10 = logits[std::size_t(y1) * S + x0];
    const float v11 = logits[std::size_t(y1) * S + x1];
    const float s00 = 1.0f / (1.0f + expf(-v00));
    const float s01 = 1.0f / (1.0f + expf(-v01));
    const float s10 = 1.0f / (1.0f + expf(-v10));
    const float s11 = 1.0f / (1.0f + expf(-v11));
    const float top_s = s00 + (s01 - s00) * wx;
    const float bot_s = s10 + (s11 - s10) * wx;
    out[idx] = top_s + (bot_s - top_s) * wy;
  }
}

__global__ void premerge_reorder_kernel(const float* __restrict__ src, float* __restrict__ dst, int grid_h,
                                        int grid_w, int channels) {
  const std::size_t total = std::size_t(grid_h) * grid_w * channels;
  const int mw_n = grid_w / 2;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % channels);
    const std::size_t p = idx / channels;
    const int row = int(p / grid_w), col = int(p % grid_w);
    const int mh = row / 2, ih = row % 2;
    const int mw = col / 2, iw = col % 2;
    const std::size_t sp = ((std::size_t(mh) * mw_n + mw) * 2 + ih) * 2 + iw;
    dst[idx] = src[sp * channels + c];
  }
}

}  // namespace

void im2col_f32(const float* x, float* col, int H, int W, int C, int kh, int kw, int pad, int stride, int outH,
                int outW, int p0, int chunk, cudaStream_t stream) {
  if (chunk <= 0) return;
  im2col_kernel<<<chunk, k_threads, 0, stream>>>(x, col, H, W, C, kh, kw, pad, stride, outH, outW, p0, chunk);
  WEV_CHECK(cudaGetLastError());
}

void bias_add_inplace_f32(float* y, const float* bias, int rows, int cols, cudaStream_t stream) {
  if (!bias || rows <= 0 || cols <= 0) return;
  const std::size_t total = std::size_t(rows) * cols;
  const int blocks = int(std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535));
  bias_add_kernel<<<blocks, k_threads, 0, stream>>>(y, bias, rows, cols);
  WEV_CHECK(cudaGetLastError());
}

void add_inplace_f32(float* dst, const float* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = std::min<std::size_t>((count + k_threads - 1) / k_threads, 65535);
  add_inplace_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(dst, src, count);
  WEV_CHECK(cudaGetLastError());
}

void gelu_inplace_f32(float* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = std::min<std::size_t>((count + k_threads - 1) / k_threads, 65535);
  gelu_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, count);
  WEV_CHECK(cudaGetLastError());
}

void sigmoid_inplace_f32(float* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = std::min<std::size_t>((count + k_threads - 1) / k_threads, 65535);
  sigmoid_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, count);
  WEV_CHECK(cudaGetLastError());
}

void group_norm_f32(const float* x, const float* gamma, const float* beta, float* y, int H, int W, int C,
                    int groups, float eps, float* partial, cudaStream_t stream) {
  constexpr int splits = 32;
  const int cpg = C / groups;
  if (partial == nullptr) throw std::runtime_error("group_norm: partial buffer required");
  group_norm_partial_kernel<<<groups * splits, k_threads, 0, stream>>>(x, partial, H, W, C, groups, splits);
  WEV_CHECK(cudaGetLastError());
  float* stats = partial + std::size_t(groups) * splits * 2;
  group_norm_stats_kernel<<<groups, k_threads, 0, stream>>>(partial, stats, groups, splits,
                                                            1.0f / float(H * W * cpg), eps);
  WEV_CHECK(cudaGetLastError());
  const std::size_t total = std::size_t(H) * W * C;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  group_norm_apply_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, gamma, beta, stats, y, C,
                                                                                   groups, total);
  WEV_CHECK(cudaGetLastError());
}

void layer_norm_f32(const float* x, const float* gamma, const float* beta, float* y, int rows, int cols, float eps,
                    cudaStream_t stream) {
  if (rows <= 0) return;
  layer_norm_kernel<<<rows, k_threads, 0, stream>>>(x, gamma, beta, y, rows, cols, eps);
  WEV_CHECK(cudaGetLastError());
}

void pixel_shuffle2_f32(const float* x, float* y, int H, int W, int Cout, cudaStream_t stream) {
  const std::size_t total = std::size_t(H) * 2 * W * 2 * Cout;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  pixel_shuffle2_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, y, H, W, Cout);
  WEV_CHECK(cudaGetLastError());
}

void bilinear_resize_f32(const float* x, float* y, int Hin, int Win, int Hout, int Wout, int C,
                         cudaStream_t stream) {
  if (Hin == Hout && Win == Wout) {
    const std::size_t bytes = std::size_t(Hin) * Win * C * sizeof(float);
    WEV_CHECK(cudaMemcpyAsync(y, x, bytes, cudaMemcpyDeviceToDevice, stream));
    return;
  }
  const std::size_t total = std::size_t(Hout) * Wout * C;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  bilinear_resize_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, y, Hin, Win, Hout, Wout, C);
  WEV_CHECK(cudaGetLastError());
}

void adaptive_avg_pool_f32(const float* x, float* y, int Hin, int Win, int Hout, int Wout, int C,
                           cudaStream_t stream) {
  if (Hin == Hout && Win == Wout) {
    const std::size_t bytes = std::size_t(Hin) * Win * C * sizeof(float);
    WEV_CHECK(cudaMemcpyAsync(y, x, bytes, cudaMemcpyDeviceToDevice, stream));
    return;
  }
  const std::size_t total = std::size_t(Hout) * Wout * C;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  adaptive_pool_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, y, Hin, Win, Hout, Wout, C);
  WEV_CHECK(cudaGetLastError());
}

void depthwise_conv3_f32(const float* x, const float* w, float* y, int H, int W, int C, cudaStream_t stream) {
  const std::size_t total = std::size_t(H) * W * C;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  depthwise_conv3_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, w, y, H, W, C);
  WEV_CHECK(cudaGetLastError());
}

void conv_transpose4s2_f32(const float* x, const float* w_packed, float* y, int H, int W, int Cout,
                           cudaStream_t stream) {
  const std::size_t total = std::size_t(H) * 2 * W * 2 * Cout;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  conv_transpose4s2_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(x, w_packed, y, H, W, Cout);
  WEV_CHECK(cudaGetLastError());
}

void position_embedding_f32(float* out, const float* level_embed, int H, int W, cudaStream_t stream) {
  const int total_pairs = H * W * 48;
  const int blocks = (total_pairs + k_threads - 1) / k_threads;
  position_embedding_kernel<<<blocks, k_threads, 0, stream>>>(out, level_embed, H, W, 0);
  WEV_CHECK(cudaGetLastError());
}

void self_attn_f32(const float* q, const float* k, const float* v, float* out, int rows, int heads, int dim,
                   cudaStream_t stream) {
  self_attn_kernel<<<rows * heads, 32, 0, stream>>>(q, k, v, out, rows, heads, dim);
  WEV_CHECK(cudaGetLastError());
}

void softmax_rows_f32(float* x, int rows, int cols, cudaStream_t stream) {
  softmax_rows_kernel<<<rows, 32, 0, stream>>>(x, rows, cols);
  WEV_CHECK(cudaGetLastError());
}

void deformable_attn_f32(const float* value, const float* offsets, const float* weights, const float* ref,
                         float* out, int Q, int q_stride, int heads, int dim, int levels, int H, int W,
                         cudaStream_t stream) {
  deformable_attn_kernel<<<Q * heads, 32, 0, stream>>>(value, offsets, weights, ref, out, Q, q_stride, heads, dim,
                                                       levels, H, W, 4);
  WEV_CHECK(cudaGetLastError());
}

void condition_f32(float* feature, const float* scale, const float* bias, int pixels, int channels,
                   cudaStream_t stream) {
  const std::size_t total = std::size_t(pixels) * channels;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  condition_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(feature, scale, bias, pixels, channels);
  WEV_CHECK(cudaGetLastError());
}

void mask_params_reduce_f32(const float* feature, const float* params, const float* bias, float* logits, int pixels,
                            int channels, cudaStream_t stream) {
  const int blocks = std::min((pixels + k_threads - 1) / k_threads, 65535);
  mask_params_reduce_kernel<<<blocks, k_threads, 0, stream>>>(feature, params, bias, logits, pixels, channels);
  WEV_CHECK(cudaGetLastError());
}

void sigmoid_resize_f32(const float* logits, float* out, int S, int Hout, int Wout, cudaStream_t stream) {
  const std::size_t total = std::size_t(Hout) * Wout;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  sigmoid_resize_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(logits, out, S, Hout, Wout);
  WEV_CHECK(cudaGetLastError());
}

void premerge_reorder_f32(const float* src, float* dst, int grid_h, int grid_w, int channels,
                          cudaStream_t stream) {
  const std::size_t total = std::size_t(grid_h) * grid_w * channels;
  const std::size_t blocks = std::min<std::size_t>((total + k_threads - 1) / k_threads, 65535);
  premerge_reorder_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(src, dst, grid_h, grid_w, channels);
  WEV_CHECK(cudaGetLastError());
}

}  // namespace tela::models::wevisone::mask_ops
