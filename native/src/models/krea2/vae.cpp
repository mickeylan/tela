#include "models/krea2/vae.h"

#include "core/check.h"
#include "kernels/linear/blas.h"
#include "models/krea2/checkpoint.h"
#include "models/krea2/config.h"
#include "models/krea2/kernels/vae_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::krea2 {
namespace {

thread_local cudaStream_t g_vae_stream = nullptr;

struct DevBuf {
  float* p = nullptr;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p) { o.p = nullptr; }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      clear();
      p = o.p;
      o.p = nullptr;
    }
    return *this;
  }
  ~DevBuf() { clear(); }
  void alloc(std::size_t count) {
    clear();
    if (count == 0) return;
    if (g_vae_stream) {
      CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&p), count * sizeof(float), g_vae_stream));
    } else {
      CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(float)));
    }
  }
  void clear() noexcept {
    if (p) {
      if (g_vae_stream)
        cudaFreeAsync(p, g_vae_stream);
      else
        cudaFree(p);
    }
    p = nullptr;
  }
};

struct FMap {
  DevBuf data;
  int H = 0, W = 0, C = 0;
  std::size_t rows() const noexcept { return static_cast<std::size_t>(H) * W; }
  std::size_t count() const noexcept { return rows() * C; }
};

struct ConvW {
  DevBuf w, b;
  int co = 0, ci = 0, kh = 0, kw = 0;
};

struct NormW {
  DevBuf gamma;
  int c = 0;
};

struct ResBlock {
  NormW n1, n2;
  ConvW c1, c2;
  bool has_shortcut = false;
  ConvW shortcut;
};

struct AttentionW {
  NormW norm;
  ConvW to_qkv, proj;
};

constexpr std::size_t k_gemm_workspace_bytes = 32u * 1024u * 1024u;

}

struct VaeDecoder::Impl {
  std::shared_ptr<const Safetensors> st;
  ConvW post_quant, conv_in;
  ResBlock mid0, mid2;
  AttentionW attn;
  ResBlock up[4][3];
  ConvW upsampler[3];
  NormW norm_out;
  ConvW conv_out;

  DevBuf col, workspace, mean_dev, std_dev;
  float* ws() noexcept { return workspace.p; }

  std::vector<float> read_f32(const std::string& key, std::initializer_list<std::int64_t> expected) const {
    const TensorView& tv = st->at(key);
    if (tv.dtype != Dtype::f32) throw std::runtime_error("krea2 VAE: " + key + " is not F32");
    if (tv.shape.size() != expected.size())
      throw std::runtime_error("krea2 VAE: unexpected rank for " + key + ": " + format_shape(tv.shape));
    std::size_t i = 0;
    for (const std::int64_t d : expected) {
      if (tv.shape[i] != d)
        throw std::runtime_error("krea2 VAE: unexpected shape for " + key + ": " + format_shape(tv.shape));
      ++i;
    }
    std::vector<float> host(tv.bytes / sizeof(float));
    const ByteSource src = st->slice(tv);
    if (const std::byte* p = src.ptr()) {
      std::memcpy(host.data(), p, tv.bytes);
    } else {
      src.file->read_cached(src.offset_bytes, host.data(), tv.bytes);
    }
    return host;
  }

  ConvW load_conv5d(const std::string& key, int co, int ci, int kt, int kh, int kw, int kslice) const {
    return load_conv_impl(key, co, ci, kt, kh, kw, kslice, true);
  }

  ConvW load_conv_impl(const std::string& key, int co, int ci, int kt, int kh, int kw, int kslice,
                       bool rank5) const {
    ConvW out;
    out.co = co;
    out.ci = ci;
    out.kh = kh;
    out.kw = kw;
    const TensorView& tv = st->at(key + ".weight");
    const std::size_t want_rank = rank5 ? 5u : 4u;
    if (tv.dtype != Dtype::f32 || tv.shape.size() != want_rank || tv.shape[0] != co || tv.shape[1] != ci ||
        (rank5 ? (tv.shape[2] != kt || tv.shape[3] != kh || tv.shape[4] != kw)
               : (tv.shape[2] != kh || tv.shape[3] != kw))) {
      throw std::runtime_error("krea2 VAE: unexpected shape or dtype for " + key + ".weight");
    }
    const ByteSource src = st->slice(tv);
    std::vector<float> raw_holder;
    const float* raw = nullptr;
    if (const std::byte* p = src.ptr()) {
      raw = reinterpret_cast<const float*>(p);
    } else {
      raw_holder.resize(tv.bytes / sizeof(float));
      src.file->read_cached(src.offset_bytes, raw_holder.data(), tv.bytes);
      raw = raw_holder.data();
    }
    const int kk_n = kh * kw;
    const int K = ci * kk_n;
    std::vector<float> packed(std::size_t(co) * K);
    for (int o = 0; o < co; ++o) {
      for (int c = 0; c < ci; ++c) {
        const std::size_t src_off = ((static_cast<std::size_t>(o) * ci + c) * kt + kslice) * kk_n;
        for (int kk = 0; kk < kk_n; ++kk)
          packed[static_cast<std::size_t>(o) * K + static_cast<std::size_t>(kk) * ci + c] = raw[src_off + kk];
      }
    }
    const std::vector<float> bias = read_f32(key + ".bias", {co});
    out.w.alloc(packed.size());
    out.b.alloc(bias.size());
    CUDA_CHECK(cudaMemcpy(out.w.p, packed.data(), packed.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(out.b.p, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    return out;
  }

  NormW load_norm(const std::string& key, int channels) const {
    NormW out;
    out.c = channels;
    const TensorView& tv = st->at(key);
    if (tv.dtype != Dtype::f32 || tv.bytes != std::size_t(channels) * sizeof(float))
      throw std::runtime_error("krea2 VAE: unexpected norm " + key);
    std::vector<float> host(channels);
    const ByteSource src = st->slice(tv);
    if (const std::byte* p = src.ptr()) {
      std::memcpy(host.data(), p, tv.bytes);
    } else {
      src.file->read_cached(src.offset_bytes, host.data(), tv.bytes);
    }
    out.gamma.alloc(host.size());
    CUDA_CHECK(cudaMemcpy(out.gamma.p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    return out;
  }

  ResBlock load_resblock(const std::string& prefix, int ci, int co, bool shortcut) const {
    ResBlock b;
    b.n1 = load_norm(prefix + ".residual.0.gamma", ci);
    b.c1 = load_conv5d(prefix + ".residual.2", co, ci, 3, 3, 3, 2);
    b.n2 = load_norm(prefix + ".residual.3.gamma", co);
    b.c2 = load_conv5d(prefix + ".residual.6", co, co, 3, 3, 3, 2);
    b.has_shortcut = shortcut;
    if (shortcut) b.shortcut = load_conv5d(prefix + ".shortcut", co, ci, 1, 1, 1, 0);
    return b;
  }

  ConvW load_conv4(const std::string& key, int co, int ci, int kh, int kw) const {
    return load_conv_impl(key, co, ci, 1, kh, kw, 0, false);
  }

  FMap alloc_map(int H, int W, int C) {
    FMap m;
    m.H = H;
    m.W = W;
    m.C = C;
    m.data.alloc(std::size_t(H) * W * C);
    return m;
  }

  FMap clone(const FMap& in) {
    FMap m = alloc_map(in.H, in.W, in.C);
    CUDA_CHECK(cudaMemcpyAsync(m.data.p, in.data.p, in.count() * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream_));
    return m;
  }

  cudaStream_t stream_ = nullptr;

  void gemm(const float* x, const float* w, const float* bias, float* y, int m, int n, int k) {
    linear::dense_gemm(linear::DenseGemm{.w = w,
                                         .x = x,
                                         .y = y,
                                         .bias = bias,
                                         .m = m,
                                         .n = n,
                                         .k = k,
                                         .ab_type = CUDA_R_32F,
                                         .cd_type = CUDA_R_32F,
                                         .compute = CUBLAS_COMPUTE_32F_FAST_TF32,
                                         .workspace = workspace.p,
                                         .workspace_bytes = k_gemm_workspace_bytes},
                       stream_);
  }

  FMap conv2d(const FMap& in, const ConvW& w) {
    const int H = in.H, W = in.W, P = H * W;
    FMap out = alloc_map(H, W, w.co);
    if (w.kh == 1 && w.kw == 1) {
      gemm(in.data.p, w.w.p, w.b.p, out.data.p, P, w.co, in.C);
      return out;
    }
    const int K = in.C * w.kh * w.kw;
    const std::size_t target = 64u * 1024u * 1024u;
    int chunk = static_cast<int>(target / (std::size_t(K) * sizeof(float)));
    chunk = std::min(P, std::max(256, chunk));
    if (static_cast<std::size_t>(chunk) * K > col_cap_) {
      col_cap_ = static_cast<std::size_t>(chunk) * K;
      col.alloc(col_cap_);
    }
    for (int p0 = 0; p0 < P; p0 += chunk) {
      const int n = std::min(chunk, P - p0);
      vae_kern::im2col_f32(in.data.p, col.p, H, W, in.C, w.kh, w.kw, w.kh / 2, p0, n, stream_);
      gemm(col.p, w.w.p, w.b.p, out.data.p + static_cast<std::size_t>(p0) * w.co, n, w.co, K);
    }
    return out;
  }

  void rms_norm(FMap& m, const NormW& n) {
    vae_kern::rms_norm_f32(m.data.p, n.gamma.p, static_cast<int>(m.rows()), m.C, stream_);
  }
  void rms_norm_silu(FMap& m, const NormW& n) {
    vae_kern::rms_norm_silu_f32(m.data.p, n.gamma.p, static_cast<int>(m.rows()), m.C, stream_);
  }

  FMap resnet(const FMap& in, const ResBlock& r) {
    FMap h;
    if (r.has_shortcut) h = conv2d(in, r.shortcut);
    const float* const residual = r.has_shortcut ? h.data.p : in.data.p;
    FMap x = clone(in);
    rms_norm_silu(x, r.n1);
    FMap y = conv2d(x, r.c1);
    rms_norm_silu(y, r.n2);
    FMap z = conv2d(y, r.c2);
    vae_kern::add_f32(z.data.p, residual, static_cast<std::int64_t>(z.count()), stream_);
    return z;
  }

  FMap attention(const FMap& in, const AttentionW& a) {
    const int P = in.H * in.W, C = in.C;
    FMap x = clone(in);
    rms_norm(x, a.norm);
    FMap qkv = conv2d(x, a.to_qkv);
    const std::size_t pc = std::size_t(P) * C;
    constexpr std::size_t k_score_chunk_floats = 16u * 1024u * 1024u;
    const int qchunk = std::min(P, std::max(1, static_cast<int>(k_score_chunk_floats / std::size_t(P))));
    DevBuf q, k, v, scores, o;
    q.alloc(pc);
    k.alloc(pc);
    v.alloc(pc);
    scores.alloc(std::size_t(qchunk) * P);
    o.alloc(pc);
    vae_kern::split_qkv_f32(qkv.data.p, q.p, k.p, v.p, P, C, stream_);
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    for (int q0 = 0; q0 < P; q0 += qchunk) {
      const int qn = std::min(qchunk, P - q0);
      linear::sgemm_rm(false, true, qn, P, C, 1.0f, q.p + std::size_t(q0) * C, C, k.p, C, 0.0f, scores.p, P, true,
                       workspace.p, k_gemm_workspace_bytes, stream_);
      vae_kern::softmax_scaled_rows_f32(scores.p, qn, P, scale, stream_);
      linear::sgemm_rm(false, false, qn, C, P, 1.0f, scores.p, P, v.p, C, 0.0f, o.p + std::size_t(q0) * C, C, true,
                       workspace.p, k_gemm_workspace_bytes, stream_);
    }
    gemm(o.p, a.proj.w.p, a.proj.b.p, x.data.p, P, C, C);
    vae_kern::add_f32(x.data.p, in.data.p, static_cast<std::int64_t>(pc), stream_);
    return x;
  }

  FMap upsample_conv(const FMap& in, const ConvW& w) {
    FMap up = alloc_map(in.H * 2, in.W * 2, in.C);
    vae_kern::upsample2x_f32(in.data.p, up.data.p, in.H, in.W, in.C, stream_);
    return conv2d(up, w);
  }

  std::size_t col_cap_ = 0;

  FMap decode_map(const FMap& z_in) {
    FMap z = conv2d(z_in, post_quant);
    FMap x = conv2d(z, conv_in);
    x = resnet(x, mid0);
    x = attention(x, attn);
    x = resnet(x, mid2);
    for (int b = 0; b < 4; ++b) {
      for (int j = 0; j < 3; ++j) x = resnet(x, up[b][j]);
      if (b < 3) x = upsample_conv(x, upsampler[b]);
    }
    rms_norm_silu(x, norm_out);
    return conv2d(x, conv_out);
  }

  std::vector<std::uint8_t> finish(const FMap& out, std::vector<float>* out_float) {
    const int pixels = out.H * out.W;
    const std::size_t n = std::size_t(pixels) * 3;
    DevBuf rgb_buf;
    rgb_buf.alloc((n + 3) / 4);
    std::uint8_t* rgb_dev = reinterpret_cast<std::uint8_t*>(rgb_buf.p);
    DevBuf fbuf;
    if (out_float) fbuf.alloc(n);
    vae_kern::to_rgb_f32(out.data.p, rgb_dev, out_float ? fbuf.p : nullptr, pixels, stream_);
    std::vector<std::uint8_t> rgb(n);
    CUDA_CHECK(cudaMemcpyAsync(rgb.data(), rgb_dev, n, cudaMemcpyDeviceToHost, stream_));
    if (out_float) out_float->resize(n);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (out_float)
      CUDA_CHECK(cudaMemcpy(out_float->data(), fbuf.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return rgb;
  }

  void load(const Safetensors& ck) {
    validate_vae(ck);
    post_quant = load_conv5d("conv2", 16, 16, 1, 1, 1, 0);
    conv_in = load_conv5d("decoder.conv1", 384, 16, 3, 3, 3, 2);
    mid0 = load_resblock("decoder.middle.0", 384, 384, false);
    attn.norm = load_norm("decoder.middle.1.norm.gamma", 384);
    attn.to_qkv = load_conv4("decoder.middle.1.to_qkv", 1152, 384, 1, 1);
    attn.proj = load_conv4("decoder.middle.1.proj", 384, 384, 1, 1);
    mid2 = load_resblock("decoder.middle.2", 384, 384, false);

    const int up_co[4] = {384, 384, 192, 96};
    for (int b = 0; b < 4; ++b) {
      for (int j = 0; j < 3; ++j) {
        const std::string prefix = "decoder.upsamples." + std::to_string(4 * b + j);
        const int ci = (b == 1 && j == 0) ? 192 : up_co[b];
        const int co = up_co[b];
        up[b][j] = load_resblock(prefix, ci, co, ci != co);
      }
      if (b < 3) {
        const std::string key = "decoder.upsamples." + std::to_string(4 * b + 3) + ".resample.1";
        const int co = b == 2 ? 96 : 192;
        upsampler[b] = load_conv4(key, co, up_co[b], 3, 3);
      }
    }
    norm_out = load_norm("decoder.head.0.gamma", 96);
    conv_out = load_conv5d("decoder.head.2", 3, 96, 3, 3, 3, 2);
    workspace.alloc(k_gemm_workspace_bytes / sizeof(float));
    mean_dev.alloc(k_vae_mean.size());
    std_dev.alloc(k_vae_std.size());
    CUDA_CHECK(cudaMemcpy(mean_dev.p, k_vae_mean.data(), k_vae_mean.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(std_dev.p, k_vae_std.data(), k_vae_std.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
};

VaeDecoder::VaeDecoder(std::shared_ptr<const Safetensors> checkpoint, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) {
  g_vae_stream = stream;
  impl_->st = std::move(checkpoint);
  impl_->stream_ = stream;
  impl_->load(*impl_->st);
}

VaeDecoder::~VaeDecoder() = default;

void VaeDecoder::free_vram(cudaStream_t stream) noexcept {
  if (!impl_) return;
  if (stream) cudaStreamSynchronize(stream);
  impl_->col.clear();
  impl_->col_cap_ = 0;
}

std::vector<std::uint8_t> VaeDecoder::decode_nhwc(const float* latent_nhwc_host, int hlat, int wlat,
                                                  cudaStream_t stream,
                                                  std::vector<float>* out_float) {
  Impl& im = *impl_;
  im.stream_ = stream;
  g_vae_stream = stream;
  FMap z = im.alloc_map(hlat, wlat, 16);
  CUDA_CHECK(cudaMemcpyAsync(z.data.p, latent_nhwc_host, z.count() * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  FMap out = im.decode_map(z);
  return im.finish(out, out_float);
}

std::vector<std::uint8_t> VaeDecoder::decode_packed(const __nv_bfloat16* packed_device, int grid_h, int grid_w,
                                                    cudaStream_t stream,
                                                    std::vector<float>* out_float) {
  Impl& im = *impl_;
  im.stream_ = stream;
  g_vae_stream = stream;
  FMap latent = im.alloc_map(grid_h * 2, grid_w * 2, 16);
  vae_kern::unpack_latent_nhwc_f32(packed_device, im.mean_dev.p, im.std_dev.p, latent.data.p, grid_h, grid_w, stream);
  FMap out = im.decode_map(latent);
  return im.finish(out, out_float);
}

}
