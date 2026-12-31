#include "models/qwen_image21/kernels/qwen_image21_vae_kernels.h"

#include <cmath>
#include <cstddef>

namespace tela::models::qwen_image21::vae_kern {
namespace {

__device__ __forceinline__ float block_sum(float v, float* sh) {
  const int tid = static_cast<int>(threadIdx.x);
  sh[tid] = v;
  __syncthreads();
  for (int s = static_cast<int>(blockDim.x) / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  return sh[0];
}

__device__ __forceinline__ float block_max(float v, float* sh) {
  const int tid = static_cast<int>(threadIdx.x);
  sh[tid] = v;
  __syncthreads();
  for (int s = static_cast<int>(blockDim.x) / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid + s]);
    __syncthreads();
  }
  return sh[0];
}

__global__ void latent_to_hwc_kernel(const float* src, __nv_bfloat16* dst, int channels, int hw) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(hw) * channels;
  if (idx >= total) return;
  const int p = static_cast<int>(idx / std::size_t(channels));
  const int c = static_cast<int>(idx % std::size_t(channels));
  dst[idx] = __float2bfloat16(src[std::size_t(c) * hw + p]);
}

__global__ void im2col_kernel(const __nv_bfloat16* in, __nv_bfloat16* col, int h, int w, int channels, int p0,
                              int nrows, int k_pad) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t k = std::size_t(channels) * 9;
  const std::size_t stride = std::size_t(k_pad);
  if (idx >= std::size_t(nrows) * stride) return;
  const int row = static_cast<int>(idx / stride);
  const int rem = static_cast<int>(idx % stride);
  __nv_bfloat16 v = __float2bfloat16(0.0f);
  if (rem < static_cast<int>(k)) {
    const int kk = rem / channels;
    const int c = rem % channels;
    const int p = p0 + row;
    const int oh = p / w;
    const int ow = p % w;
    const int ih = oh + (kk / 3) - 1;
    const int iw = ow + (kk % 3) - 1;
    if (ih >= 0 && ih < h && iw >= 0 && iw < w)
      v = in[(std::size_t(ih) * w + iw) * channels + c];
  }
  col[idx] = v;
}

__global__ void upsample2x_kernel(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(h) * 2 * w * 2 * channels;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % std::size_t(channels));
  std::size_t q = idx / std::size_t(channels);
  const int ow = static_cast<int>(q % std::size_t(w * 2));
  q /= std::size_t(w * 2);
  const int oh = static_cast<int>(q % std::size_t(h * 2));
  const int ih = oh >> 1;
  const int iw = ow >> 1;
  out[idx] = in[(std::size_t(ih) * w + iw) * channels + c];
}

__global__ void dup_up_kernel(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int ci, int co, int ft,
                              int fs, int repeats) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh_count = h * fs;
  const int ow_count = w * fs;
  const std::size_t total = std::size_t(oh_count) * ow_count * co;
  if (idx >= total) return;
  const int oc = static_cast<int>(idx % std::size_t(co));
  std::size_t q = idx / std::size_t(co);
  const int ow = static_cast<int>(q % std::size_t(ow_count));
  q /= std::size_t(ow_count);
  const int oh = static_cast<int>(q);
  const int fh = oh % fs;
  const int fw = ow % fs;
  const int factor = ft * fs * fs;
  const int channel_q = oc * factor + (ft - 1) * fs * fs + fh * fs + fw;
  const int cin = channel_q / repeats;
  const int ih = oh / fs;
  const int iw = ow / fs;
  if (cin >= 0 && cin < ci)
    out[idx] = in[(std::size_t(ih) * w + iw) * ci + cin];
  else
    out[idx] = __float2bfloat16(0.0f);
}

__global__ void rms_norm_hwc_kernel(const __nv_bfloat16* in, const __nv_bfloat16* gamma, __nv_bfloat16* out,
                                    int channels, int silu) {
  __shared__ float sh[256];
  const int p = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const __nv_bfloat16* x = in + std::size_t(p) * channels;
  float sumsq = 0.0f;
  for (int c = tid; c < channels; c += static_cast<int>(blockDim.x)) {
    const float v = __bfloat162float(x[c]);
    sumsq += v * v;
  }
  const float total = block_sum(sumsq, sh);
  const __nv_bfloat16 nb = __float2bfloat16(sqrtf(total));
  const float denom = fmaxf(__bfloat162float(nb), 1e-12f);
  __syncthreads();
  const float scale = sqrtf(static_cast<float>(channels));
  __nv_bfloat16* y = out + std::size_t(p) * channels;
  for (int c = tid; c < channels; c += static_cast<int>(blockDim.x)) {
    const __nv_bfloat16 xn = __float2bfloat16(__bfloat162float(x[c]) / denom);
    const __nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(xn) * scale);
    __nv_bfloat16 z = __float2bfloat16(__bfloat162float(scaled) * __bfloat162float(gamma[c]));
    if (silu) {
      const float zf = __bfloat162float(z);
      z = __float2bfloat16(zf / (1.0f + __expf(-zf)));
    }
    y[c] = z;
  }
}

__global__ void add_bf16_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void split_qkv_kernel(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                                 int pixels, int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(pixels) * channels) return;
  const int p = static_cast<int>(idx / std::size_t(channels));
  const int c = static_cast<int>(idx % std::size_t(channels));
  const std::size_t base = std::size_t(p) * 3 * channels;
  q[idx] = qkv[base + c];
  k[idx] = qkv[base + channels + c];
  v[idx] = qkv[base + 2 * channels + c];
}

__global__ void transpose_hwc_to_chw_kernel(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int r = static_cast<int>(idx / std::size_t(cols));
  const int c = static_cast<int>(idx % std::size_t(cols));
  dst[std::size_t(c) * rows + r] = src[idx];
}

__global__ void softmax_kernel(const float* scores, __nv_bfloat16* p, int n, float scale) {
  __shared__ float sh[256];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float* s = scores + std::size_t(row) * n;
  __nv_bfloat16* y = p + std::size_t(row) * n;
  float maxv = -INFINITY;
  for (int j = tid; j < n; j += static_cast<int>(blockDim.x)) maxv = fmaxf(maxv, s[j]);
  maxv = block_max(maxv, sh);
  __syncthreads();
  float sum = 0.0f;
  for (int j = tid; j < n; j += static_cast<int>(blockDim.x)) sum += __expf((s[j] - maxv) * scale);
  sum = block_sum(sum, sh);
  __syncthreads();
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (int j = tid; j < n; j += static_cast<int>(blockDim.x))
    y[j] = __float2bfloat16(__expf((s[j] - maxv) * scale) * inv);
}

__global__ void encode_input_rgba_kernel(const float* rgb, __nv_bfloat16* out, int pixels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(pixels) * 4;
  if (idx >= total) return;
  const int p = static_cast<int>(idx / 4);
  const int c = static_cast<int>(idx % 4);
  if (c < 3) {
    const float v = rgb[std::size_t(p) * 3 + c];
    const float y = __fsub_rn(__fmul_rn(v, 2.0f), 1.0f);
    out[idx] = __float2bfloat16(y);
  } else {
    out[idx] = __float2bfloat16(1.0f);
  }
}

__global__ void im2col_stride2_kernel(const __nv_bfloat16* in, __nv_bfloat16* col, int h, int w, int channels,
                                      int out_w, int p0, int nrows, int k_pad) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t k = std::size_t(channels) * 9;
  const std::size_t stride = std::size_t(k_pad);
  if (idx >= std::size_t(nrows) * stride) return;
  const int row = static_cast<int>(idx / stride);
  const int rem = static_cast<int>(idx % stride);
  __nv_bfloat16 v = __float2bfloat16(0.0f);
  if (rem < static_cast<int>(k)) {
    const int kk = rem / channels;
    const int c = rem % channels;
    const int p = p0 + row;
    const int oh = p / out_w;
    const int ow = p % out_w;
    const int ih = oh * 2 + (kk / 3);
    const int iw = ow * 2 + (kk % 3);
    if (ih >= 0 && ih < h && iw >= 0 && iw < w)
      v = in[(std::size_t(ih) * w + iw) * channels + c];
  }
  col[idx] = v;
}

__global__ void avg_down_kernel(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int in_channels,
                                int out_channels, int ft, int fs, int group_size) {
  const int out_h = h / fs;
  const int out_w = w / fs;
  const std::size_t total = std::size_t(out_h) * out_w * out_channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int oc = static_cast<int>(idx % std::size_t(out_channels));
  std::size_t q = idx / std::size_t(out_channels);
  const int wo = static_cast<int>(q % std::size_t(out_w));
  const int ho = static_cast<int>(q / std::size_t(out_w));
  const int base = oc * group_size;
  float acc = 0.0f;
  for (int j = 0; j < group_size; ++j) {
    int u = base + j;
    const int fw = u % fs;
    u /= fs;
    const int fh = u % fs;
    u /= fs;
    const int ti = u % ft;
    const int c = u / ft;
    if (ti < ft - 1) continue;
    const int ih = ho * fs + fh;
    const int iw = wo * fs + fw;
    acc += __bfloat162float(in[(std::size_t(ih) * w + iw) * in_channels + c]);
  }
  out[idx] = __float2bfloat16(acc / static_cast<float>(group_size));
}

__global__ void extract_channels_chw_kernel(const __nv_bfloat16* in, float* out, int pixels, int in_channels,
                                            int out_channels) {
  const std::size_t total = std::size_t(pixels) * out_channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % std::size_t(out_channels));
  const int p = static_cast<int>(idx / std::size_t(out_channels));
  out[std::size_t(c) * pixels + p] = __bfloat162float(in[std::size_t(p) * in_channels + c]);
}

__global__ void postprocess_kernel(const __nv_bfloat16* raw, float* out, int pixels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(pixels) * 4;
  if (idx >= total) return;
  const int p = static_cast<int>(idx / 4);
  const int c = static_cast<int>(idx % 4);
  float v = __bfloat162float(raw[idx]);
  v = fminf(fmaxf(v, -1.0f), 1.0f);
  v = (v + 1.0f) * 0.5f;
  v = fminf(fmaxf(v, 0.0f), 1.0f);
  out[std::size_t(c) * pixels + p] = v;
}

}  // namespace

void latent_f32_chw_to_bf16_hwc(const float* src_chw, __nv_bfloat16* dst_hwc, int channels, int h, int w,
                                cudaStream_t stream) {
  const int hw = h * w;
  const std::size_t total = std::size_t(hw) * channels;
  latent_to_hwc_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(src_chw, dst_hwc, channels, hw);
}

void im2col_3x3_pad1_hwc(const __nv_bfloat16* in, __nv_bfloat16* col, int h, int w, int channels, int p0, int nrows,
                         int k_pad, cudaStream_t stream) {
  const std::size_t total = std::size_t(nrows) * k_pad;
  im2col_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(in, col, h, w, channels, p0, nrows, k_pad);
}

void upsample_nearest2x_hwc(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int channels,
                            cudaStream_t stream) {
  const std::size_t total = std::size_t(h) * 2 * w * 2 * channels;
  upsample2x_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(in, out, h, w, channels);
}

void dup_up_shortcut_hwc(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int ci, int co, int ft, int fs,
                         cudaStream_t stream) {
  const int factor = ft * fs * fs;
  const int repeats = co * factor / ci;
  const std::size_t total = std::size_t(h * fs) * (w * fs) * co;
  dup_up_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(in, out, h, w, ci, co, ft, fs, repeats);
}

void rms_norm_hwc(const __nv_bfloat16* in, const __nv_bfloat16* gamma, __nv_bfloat16* out, int pixels, int channels,
                  bool silu, cudaStream_t stream) {
  rms_norm_hwc_kernel<<<pixels, 256, 0, stream>>>(in, gamma, out, channels, silu ? 1 : 0);
}

void add_bf16_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  add_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(dst, src, count);
}

void split_qkv_hwc(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, int pixels,
                   int channels, cudaStream_t stream) {
  const std::size_t total = std::size_t(pixels) * channels;
  split_qkv_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(qkv, q, k, v, pixels, channels);
}

void transpose_hwc_to_chw_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int cols, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * cols;
  transpose_hwc_to_chw_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(src, dst, rows, cols);
}

void softmax_scaled_f32_to_bf16(const float* scores, __nv_bfloat16* p, int n, float scale, cudaStream_t stream) {
  softmax_kernel<<<n, 256, 0, stream>>>(scores, p, n, scale);
}

void postprocess_rgba_chw(const __nv_bfloat16* raw_hwc4, float* out_chw, int pixels, cudaStream_t stream) {
  const std::size_t total = std::size_t(pixels) * 4;
  postprocess_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(raw_hwc4, out_chw, pixels);
}

void encode_input_rgba_hwc(const float* rgb_nhwc_f32, __nv_bfloat16* out_rgba_hwc, int pixels,
                           cudaStream_t stream) {
  const std::size_t total = std::size_t(pixels) * 4;
  encode_input_rgba_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(rgb_nhwc_f32, out_rgba_hwc,
                                                                               pixels);
}

void im2col_3x3_stride2_zero_pad_hwc(const __nv_bfloat16* in, __nv_bfloat16* col, int h, int w, int channels,
                                     int out_w, int p0, int nrows, int k_pad, cudaStream_t stream) {
  const std::size_t total = std::size_t(nrows) * k_pad;
  im2col_stride2_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(in, col, h, w, channels, out_w, p0,
                                                                           nrows, k_pad);
}

void avg_down_bf16_hwc(const __nv_bfloat16* in, __nv_bfloat16* out, int h, int w, int in_channels,
                       int out_channels, int ft, int fs, int group_size, cudaStream_t stream) {
  const std::size_t total = std::size_t(h / fs) * (w / fs) * out_channels;
  avg_down_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(in, out, h, w, in_channels,
                                                                    out_channels, ft, fs, group_size);
}

void extract_channels_chw_f32(const __nv_bfloat16* in_hwc, float* out_chw, int pixels, int in_channels,
                              int out_channels, cudaStream_t stream) {
  const std::size_t total = std::size_t(pixels) * out_channels;
  extract_channels_chw_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(in_hwc, out_chw, pixels,
                                                                                in_channels, out_channels);
}

}  // namespace tela::models::qwen_image21::vae_kern
