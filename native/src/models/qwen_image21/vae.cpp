#include "models/qwen_image21/vae.h"

#include "kernels/linear/blas.h"
#include "models/qwen_image21/checkpoint.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/device.h"
#include "models/qwen_image21/kernels/qwen_image21_vae_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

using bf16 = __nv_bfloat16;

std::vector<bf16> read_bf16_as_bf16(const Safetensors& st, std::string_view name) {
  const TensorView& v = st.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
  std::vector<bf16> out(count);
  read_bf16_bits_into(st, name, reinterpret_cast<std::uint16_t*>(out.data()), count);
  return out;
}

struct ConvW {
  DevBuffer w;
  DevBuffer b;
  int co = 0, ci = 0, kh = 0, kw = 0;
  int k_pad = 0;
};

struct NormW {
  DevBuffer gamma;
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

struct FMap {
  DevBuffer data;
  int H = 0, W = 0, C = 0;
  FMap() = default;
  FMap(FMap&&) noexcept = default;
  FMap& operator=(FMap&&) noexcept = default;
  FMap(const FMap&) = delete;
  FMap& operator=(const FMap&) = delete;
  std::size_t pixels() const noexcept { return std::size_t(H) * W; }
  std::size_t count() const noexcept { return pixels() * C; }
};

ConvW load_conv(const Safetensors& st, const std::string& key) {
  const TensorView& tv = st.at(key + ".weight");
  if (tv.dtype != Dtype::bf16) throw_schema_error(st, key + ".weight is not BF16");
  int co = 0, ci = 0, kh = 0, kw = 0;
  if (tv.shape.size() == 5) {
    if (tv.shape[2] != 1) throw_schema_error(st, key + ".weight temporal kernel must be 1");
    co = static_cast<int>(tv.shape[0]);
    ci = static_cast<int>(tv.shape[1]);
    kh = static_cast<int>(tv.shape[3]);
    kw = static_cast<int>(tv.shape[4]);
  } else if (tv.shape.size() == 4) {
    co = static_cast<int>(tv.shape[0]);
    ci = static_cast<int>(tv.shape[1]);
    kh = static_cast<int>(tv.shape[2]);
    kw = static_cast<int>(tv.shape[3]);
  } else {
    throw_schema_error(st, key + ".weight has unexpected rank");
  }
  if ((kh != 1 && kh != 3) || (kw != 1 && kw != 3) || (kh != kw))
    throw_schema_error(st, key + ".weight has unexpected kernel");
  const std::vector<bf16> raw = read_bf16_as_bf16(st, key + ".weight");
  const std::size_t kk_n = std::size_t(kh) * kw;
  if (raw.size() != std::size_t(co) * ci * kk_n)
    throw_schema_error(st, key + ".weight size mismatch");
  const std::size_t K = std::size_t(ci) * kk_n;
  const std::size_t Kpad = (K + 7) / 8 * 8;
  std::vector<bf16> packed(std::size_t(co) * Kpad, bf16(0.0f));
  for (int o = 0; o < co; ++o) {
    for (int c = 0; c < ci; ++c) {
      const bf16* src = raw.data() + (std::size_t(o) * ci + c) * kk_n;
      for (std::size_t kk = 0; kk < kk_n; ++kk)
        packed[std::size_t(o) * Kpad + kk * ci + c] = src[kk];
    }
  }
  const std::vector<bf16> bias = read_bf16_as_bf16(st, key + ".bias");
  if (bias.size() != std::size_t(co)) throw_schema_error(st, key + ".bias size mismatch");
  ConvW out;
  out.co = co;
  out.ci = ci;
  out.kh = kh;
  out.kw = kw;
  out.k_pad = static_cast<int>(Kpad);
  out.w.allocate(packed.size() * sizeof(bf16), "VAE conv weight");
  out.b.allocate(bias.size() * sizeof(bf16), "VAE conv bias");
  check_cuda(cudaMemcpy(out.w.raw(), packed.data(), packed.size() * sizeof(bf16), cudaMemcpyHostToDevice),
             "VAE weight upload");
  check_cuda(cudaMemcpy(out.b.raw(), bias.data(), bias.size() * sizeof(bf16), cudaMemcpyHostToDevice),
             "VAE bias upload");
  return out;
}

NormW load_norm(const Safetensors& st, const std::string& key, int channels) {
  const TensorView& tv = st.at(key);
  if (tv.dtype != Dtype::bf16) throw_schema_error(st, key + " is not BF16");
  const std::vector<bf16> gamma = read_bf16_as_bf16(st, key);
  if (gamma.size() != std::size_t(channels)) throw_schema_error(st, key + " size mismatch");
  NormW out;
  out.c = channels;
  out.gamma.allocate(gamma.size() * sizeof(bf16), "VAE norm gamma");
  check_cuda(cudaMemcpy(out.gamma.raw(), gamma.data(), gamma.size() * sizeof(bf16), cudaMemcpyHostToDevice),
             "VAE gamma upload");
  return out;
}

ResBlock load_resblock(const Safetensors& st, const std::string& p, int ci, int co) {
  ResBlock b;
  b.n1 = load_norm(st, p + ".residual.0.gamma", ci);
  b.c1 = load_conv(st, p + ".residual.2");
  b.n2 = load_norm(st, p + ".residual.3.gamma", co);
  b.c2 = load_conv(st, p + ".residual.6");
  b.has_shortcut = (ci != co);
  if (b.has_shortcut) b.shortcut = load_conv(st, p + ".shortcut");
  return b;
}

AttentionW load_attention(const Safetensors& st, const std::string& p, int dim) {
  AttentionW a;
  a.norm = load_norm(st, p + ".norm.gamma", dim);
  a.to_qkv = load_conv(st, p + ".to_qkv");
  a.proj = load_conv(st, p + ".proj");
  return a;
}

struct UpStage {
  ResBlock r[3];
  ConvW resample;
  int in_dim = 0;
  int out_dim = 0;
  bool has_resample = false;
  int ft = 1;
  int fs = 2;
};

struct DownStage {
  ResBlock r[2];
  ConvW resample;
  int in_dim = 0;
  int out_dim = 0;
  bool has_resample = false;
  int ft = 1;
  int fs = 1;
  int group_size = 1;
};

}

struct VaeDecoder::Impl {
  bool loaded_ = false;
  ConvW conv2;
  ConvW decoder_conv1;
  ResBlock mid[2];
  AttentionW attn;
  UpStage up[5];
  NormW head_norm;
  ConvW head_conv;

  DevBuffer col;
  DevBuffer latent_hwc;
  DevBuffer attn_scores;
  DevBuffer attn_p;
  DevBuffer attn_vt;

  cudaStream_t stream_ = nullptr;

  FMap alloc_map(int H, int W, int C, const char* what = "VAE scratch") {
    FMap m;
    m.H = H;
    m.W = W;
    m.C = C;
    m.data.allocate(std::size_t(H) * W * C * sizeof(bf16), what);
    return m;
  }

  void gemm_f32_out(const bf16* x, const bf16* w, float* y, int m, int n, int k) {
    linear::DenseGemm g;
    g.w = w;
    g.x = x;
    g.y = y;
    g.m = m;
    g.n = n;
    g.k = k;
    g.ab_type = CUDA_R_16BF;
    g.cd_type = CUDA_R_32F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.trans_w = true;
    linear::dense_gemm(g, stream_);
  }

  FMap conv2d(const FMap& in, const ConvW& w) {
    if (in.C != w.ci) throw std::runtime_error("qwen_image21 VAE: conv channel mismatch");
    const int H = in.H, W = in.W;
    const std::size_t P = std::size_t(H) * W;
    FMap out = alloc_map(H, W, w.co);
    if (w.kh == 1 && w.kw == 1) {
      bf16_linear(in.data.data<bf16>(), w.w.data<bf16>(), w.b.data<bf16>(), out.data.data<bf16>(),
                  static_cast<int>(P), w.co, w.ci, stream_);
      return out;
    }
    const std::size_t K = std::size_t(w.k_pad);
    constexpr std::size_t k_col_target = 32u * 1024u * 1024u;
    int chunk = static_cast<int>(k_col_target / (K * sizeof(bf16)));
    chunk = std::max(1, std::min(static_cast<int>(P), chunk));
    const std::size_t col_bytes = std::size_t(chunk) * K * sizeof(bf16);
    if (!col || col.bytes() < col_bytes) col.allocate(col_bytes, "VAE im2col");
    for (std::size_t p0 = 0; p0 < P; p0 += static_cast<std::size_t>(chunk)) {
      const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(chunk), P - p0));
      vae_kern::im2col_3x3_pad1_hwc(in.data.data<bf16>(), col.data<bf16>(), H, W, in.C,
                                    static_cast<int>(p0), n, w.k_pad, stream_);
      bf16_linear(col.data<bf16>(), w.w.data<bf16>(), w.b.data<bf16>(),
                  out.data.data<bf16>() + p0 * w.co, n, w.co, static_cast<int>(K), stream_);
    }
    return out;
  }

  FMap rms_norm_layer(const FMap& in, const NormW& n, bool silu) {
    if (in.C != n.c) throw std::runtime_error("qwen_image21 VAE: norm channel mismatch");
    FMap out = alloc_map(in.H, in.W, in.C);
    vae_kern::rms_norm_hwc(in.data.data<bf16>(), n.gamma.data<bf16>(), out.data.data<bf16>(),
                           static_cast<int>(in.pixels()), in.C, silu, stream_);
    return out;
  }

  FMap resnet(const FMap& in, const ResBlock& r) {
    FMap x = rms_norm_layer(in, r.n1, true);
    FMap y = conv2d(x, r.c1);
    FMap z = rms_norm_layer(y, r.n2, true);
    FMap out = conv2d(z, r.c2);
    if (r.has_shortcut) {
      FMap s = conv2d(in, r.shortcut);
      vae_kern::add_bf16_inplace(out.data.data<bf16>(), s.data.data<bf16>(), out.count(), stream_);
    } else {
      vae_kern::add_bf16_inplace(out.data.data<bf16>(), in.data.data<bf16>(), out.count(), stream_);
    }
    return out;
  }

  FMap attention(const FMap& in, const AttentionW& a) {
    const int H = in.H, W = in.W, C = in.C;
    const std::size_t P = std::size_t(H) * W;
    FMap normed = rms_norm_layer(in, a.norm, false);
    FMap qkv = conv2d(normed, a.to_qkv);
    FMap q = alloc_map(H, W, C), k = alloc_map(H, W, C), v = alloc_map(H, W, C);
    vae_kern::split_qkv_hwc(qkv.data.data<bf16>(), q.data.data<bf16>(), k.data.data<bf16>(),
                            v.data.data<bf16>(), static_cast<int>(P), C, stream_);
    if (!attn_scores || attn_scores.bytes() < P * P * sizeof(float))
      attn_scores.allocate(P * P * sizeof(float), "VAE attention scores");
    if (!attn_p || attn_p.bytes() < P * P * sizeof(bf16))
      attn_p.allocate(P * P * sizeof(bf16), "VAE attention probs");
    if (!attn_vt || attn_vt.bytes() < P * C * sizeof(bf16))
      attn_vt.allocate(P * C * sizeof(bf16), "VAE attention vt");
    gemm_f32_out(q.data.data<bf16>(), k.data.data<bf16>(), attn_scores.data<float>(),
                 static_cast<int>(P), static_cast<int>(P), C);
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    vae_kern::softmax_scaled_f32_to_bf16(attn_scores.data<float>(), attn_p.data<bf16>(),
                                         static_cast<int>(P), scale, stream_);
    vae_kern::transpose_hwc_to_chw_bf16(v.data.data<bf16>(), attn_vt.data<bf16>(),
                                        static_cast<int>(P), C, stream_);
    FMap o = alloc_map(H, W, C);
    bf16_linear(attn_p.data<bf16>(), attn_vt.data<bf16>(), nullptr, o.data.data<bf16>(),
                static_cast<int>(P), C, static_cast<int>(P), stream_);
    FMap proj = conv2d(o, a.proj);
    vae_kern::add_bf16_inplace(proj.data.data<bf16>(), in.data.data<bf16>(), proj.count(), stream_);
    return proj;
  }

  void ensure_latent_hwc(std::size_t pixels) {
    if (!latent_hwc || latent_hwc.bytes() < pixels * 64 * sizeof(bf16))
      latent_hwc.allocate(pixels * 64 * sizeof(bf16), "VAE latent");
  }
};

VaeDecoder::VaeDecoder() : impl_(std::make_unique<Impl>()) {}
VaeDecoder::~VaeDecoder() = default;
bool VaeDecoder::loaded() const noexcept { return impl_ && impl_->loaded_; }

void VaeDecoder::load(const Safetensors& st, cudaStream_t stream) {
  Impl& m = *impl_;
  if (m.loaded_) throw std::runtime_error("qwen_image21: VAE already loaded");
  validate_vae(st);
  m.stream_ = stream;
  m.conv2 = load_conv(st, "conv2");
  m.decoder_conv1 = load_conv(st, "decoder.conv1");
  m.mid[0] = load_resblock(st, "decoder.middle.0", 1152, 1152);
  m.attn = load_attention(st, "decoder.middle.1", 1152);
  m.mid[1] = load_resblock(st, "decoder.middle.2", 1152, 1152);
  const int dims[6] = {1152, 1152, 1152, 576, 288, 144};
  for (int i = 0; i < 5; ++i) {
    UpStage& s = m.up[i];
    s.in_dim = dims[i];
    s.out_dim = dims[i + 1];
    const std::string p = "decoder.upsamples." + std::to_string(i);
    for (int j = 0; j < 3; ++j) {
      const int ci = (j == 0) ? s.in_dim : s.out_dim;
      s.r[j] = load_resblock(st, p + ".upsamples." + std::to_string(j), ci, s.out_dim);
    }
    s.has_resample = (i != 4);
    if (s.has_resample) {
      s.resample = load_conv(st, p + ".upsamples.3.resample.1");
      s.ft = (i < 3) ? 2 : 1;
      s.fs = 2;
    }
  }
  m.head_norm = load_norm(st, "decoder.head.0.gamma", 144);
  m.head_conv = load_conv(st, "decoder.head.2");
  m.loaded_ = true;
}

void VaeDecoder::decode_rgba_f32(const float* latent_chw_f32, int h, int w, std::vector<float>& rgba_chw_f32,
                                 cudaStream_t stream) {
  Impl& m = *impl_;
  if (!m.loaded_) throw std::runtime_error("qwen_image21: VAE is not loaded");
  if (!latent_chw_f32 || h <= 0 || w <= 0) throw std::invalid_argument("qwen_image21 VAE: invalid latent");
  m.stream_ = stream;
  const std::size_t P = std::size_t(h) * w;
  m.ensure_latent_hwc(P);
  vae_kern::latent_f32_chw_to_bf16_hwc(latent_chw_f32, m.latent_hwc.data<bf16>(), 64, h, w, stream);

  FMap z = m.alloc_map(h, w, 64);
  bf16_linear(m.latent_hwc.data<bf16>(), m.conv2.w.data<bf16>(), m.conv2.b.data<bf16>(),
              z.data.data<bf16>(), static_cast<int>(P), 64, 64, stream);
  FMap x = m.conv2d(z, m.decoder_conv1);
  x = m.resnet(x, m.mid[0]);
  x = m.attention(x, m.attn);
  x = m.resnet(x, m.mid[1]);

  for (int i = 0; i < 5; ++i) {
    const UpStage& s = m.up[i];
    FMap shortcut;
    if (s.has_resample) {
      shortcut = m.alloc_map(x.H * 2, x.W * 2, s.out_dim, "VAE shortcut");
      vae_kern::dup_up_shortcut_hwc(x.data.data<bf16>(), shortcut.data.data<bf16>(), x.H, x.W, s.in_dim,
                                    s.out_dim, s.ft, s.fs, stream);
    }
    for (int j = 0; j < 3; ++j) x = m.resnet(x, s.r[j]);
    if (s.has_resample) {
      FMap upmap = m.alloc_map(x.H * 2, x.W * 2, x.C, "VAE upsample");
      vae_kern::upsample_nearest2x_hwc(x.data.data<bf16>(), upmap.data.data<bf16>(), x.H, x.W, x.C, stream);
      FMap upconv = m.conv2d(upmap, s.resample);
      vae_kern::add_bf16_inplace(upconv.data.data<bf16>(), shortcut.data.data<bf16>(), upconv.count(), stream);
      x = std::move(upconv);
    }
  }

  FMap head_in = m.rms_norm_layer(x, m.head_norm, true);
  FMap raw = m.conv2d(head_in, m.head_conv);
  const std::size_t out_pixels = raw.pixels();
  DevBuffer rgba_dev;
  rgba_dev.allocate(out_pixels * 4 * sizeof(float), "VAE rgba");
  vae_kern::postprocess_rgba_chw(raw.data.data<bf16>(), rgba_dev.data<float>(),
                                 static_cast<int>(out_pixels), stream);
  rgba_chw_f32.resize(out_pixels * 4);
  check_cuda(cudaMemcpyAsync(rgba_chw_f32.data(), rgba_dev.data<float>(), rgba_dev.bytes(),
                             cudaMemcpyDeviceToHost, stream),
             "VAE rgba download");
  check_cuda(cudaStreamSynchronize(stream), "VAE decode synchronize");
}

struct VaeEncoder::Impl {
  bool loaded_ = false;
  ConvW root_conv1;
  ConvW enc_conv1;
  DownStage down[5];
  ResBlock mid[2];
  AttentionW attn;
  NormW head_norm;
  ConvW head_conv;

  DevBuffer col;
  DevBuffer attn_scores;
  DevBuffer attn_p;
  DevBuffer attn_vt;
  DevBuffer mu_dev;
  DevBuffer input_rgb;

  cudaStream_t stream_ = nullptr;

  FMap alloc_map(int H, int W, int C, const char* what = "VAE encoder scratch") {
    FMap m;
    m.H = H;
    m.W = W;
    m.C = C;
    m.data.allocate(std::size_t(H) * W * C * sizeof(bf16), what);
    return m;
  }

  void gemm_f32_out(const bf16* x, const bf16* w, float* y, int m, int n, int k) {
    linear::DenseGemm g;
    g.w = w;
    g.x = x;
    g.y = y;
    g.m = m;
    g.n = n;
    g.k = k;
    g.ab_type = CUDA_R_16BF;
    g.cd_type = CUDA_R_32F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.trans_w = true;
    linear::dense_gemm(g, stream_);
  }

  FMap conv2d(const FMap& in, const ConvW& w) {
    if (in.C != w.ci) throw std::runtime_error("qwen_image21 VAE encoder: conv channel mismatch");
    const int H = in.H, W = in.W;
    const std::size_t P = std::size_t(H) * W;
    FMap out = alloc_map(H, W, w.co);
    if (w.kh == 1 && w.kw == 1) {
      bf16_linear(in.data.data<bf16>(), w.w.data<bf16>(), w.b.data<bf16>(), out.data.data<bf16>(),
                  static_cast<int>(P), w.co, w.ci, stream_);
      return out;
    }
    const std::size_t K = std::size_t(w.k_pad);
    constexpr std::size_t k_col_target = 32u * 1024u * 1024u;
    int chunk = static_cast<int>(k_col_target / (K * sizeof(bf16)));
    chunk = std::max(1, std::min(static_cast<int>(P), chunk));
    const std::size_t col_bytes = std::size_t(chunk) * K * sizeof(bf16);
    if (!col || col.bytes() < col_bytes) col.allocate(col_bytes, "VAE encoder im2col");
    for (std::size_t p0 = 0; p0 < P; p0 += static_cast<std::size_t>(chunk)) {
      const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(chunk), P - p0));
      vae_kern::im2col_3x3_pad1_hwc(in.data.data<bf16>(), col.data<bf16>(), H, W, in.C,
                                    static_cast<int>(p0), n, w.k_pad, stream_);
      bf16_linear(col.data<bf16>(), w.w.data<bf16>(), w.b.data<bf16>(),
                  out.data.data<bf16>() + p0 * w.co, n, w.co, static_cast<int>(K), stream_);
    }
    return out;
  }

  FMap conv2d_down(const FMap& in, const ConvW& w) {
    if (in.C != w.ci) throw std::runtime_error("qwen_image21 VAE encoder: downsample conv channel mismatch");
    if (in.H % 2 != 0 || in.W % 2 != 0)
      throw std::runtime_error("qwen_image21 VAE encoder: downsample requires even spatial size");
    const int H = in.H, W = in.W;
    const int OH = H / 2, OW = W / 2;
    const std::size_t P = std::size_t(OH) * OW;
    FMap out = alloc_map(OH, OW, w.co);
    const std::size_t K = std::size_t(w.k_pad);
    constexpr std::size_t k_col_target = 32u * 1024u * 1024u;
    int chunk = static_cast<int>(k_col_target / (K * sizeof(bf16)));
    chunk = std::max(1, std::min(static_cast<int>(P), chunk));
    const std::size_t col_bytes = std::size_t(chunk) * K * sizeof(bf16);
    if (!col || col.bytes() < col_bytes) col.allocate(col_bytes, "VAE encoder im2col");
    for (std::size_t p0 = 0; p0 < P; p0 += static_cast<std::size_t>(chunk)) {
      const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(chunk), P - p0));
      vae_kern::im2col_3x3_stride2_zero_pad_hwc(in.data.data<bf16>(), col.data<bf16>(), H, W, in.C, OW,
                                                static_cast<int>(p0), n, w.k_pad, stream_);
      bf16_linear(col.data<bf16>(), w.w.data<bf16>(), w.b.data<bf16>(),
                  out.data.data<bf16>() + p0 * w.co, n, w.co, static_cast<int>(K), stream_);
    }
    return out;
  }

  FMap rms_norm_layer(const FMap& in, const NormW& n, bool silu) {
    if (in.C != n.c) throw std::runtime_error("qwen_image21 VAE encoder: norm channel mismatch");
    FMap out = alloc_map(in.H, in.W, in.C);
    vae_kern::rms_norm_hwc(in.data.data<bf16>(), n.gamma.data<bf16>(), out.data.data<bf16>(),
                           static_cast<int>(in.pixels()), in.C, silu, stream_);
    return out;
  }

  FMap resnet(const FMap& in, const ResBlock& r) {
    FMap x = rms_norm_layer(in, r.n1, true);
    FMap y = conv2d(x, r.c1);
    FMap z = rms_norm_layer(y, r.n2, true);
    FMap out = conv2d(z, r.c2);
    if (r.has_shortcut) {
      FMap s = conv2d(in, r.shortcut);
      vae_kern::add_bf16_inplace(out.data.data<bf16>(), s.data.data<bf16>(), out.count(), stream_);
    } else {
      vae_kern::add_bf16_inplace(out.data.data<bf16>(), in.data.data<bf16>(), out.count(), stream_);
    }
    return out;
  }

  FMap attention(const FMap& in, const AttentionW& a) {
    const int H = in.H, W = in.W, C = in.C;
    const std::size_t P = std::size_t(H) * W;
    FMap normed = rms_norm_layer(in, a.norm, false);
    FMap qkv = conv2d(normed, a.to_qkv);
    FMap q = alloc_map(H, W, C), k = alloc_map(H, W, C), v = alloc_map(H, W, C);
    vae_kern::split_qkv_hwc(qkv.data.data<bf16>(), q.data.data<bf16>(), k.data.data<bf16>(),
                            v.data.data<bf16>(), static_cast<int>(P), C, stream_);
    if (!attn_scores || attn_scores.bytes() < P * P * sizeof(float))
      attn_scores.allocate(P * P * sizeof(float), "VAE encoder attention scores");
    if (!attn_p || attn_p.bytes() < P * P * sizeof(bf16))
      attn_p.allocate(P * P * sizeof(bf16), "VAE encoder attention probs");
    if (!attn_vt || attn_vt.bytes() < P * C * sizeof(bf16))
      attn_vt.allocate(P * C * sizeof(bf16), "VAE encoder attention vt");
    gemm_f32_out(q.data.data<bf16>(), k.data.data<bf16>(), attn_scores.data<float>(),
                 static_cast<int>(P), static_cast<int>(P), C);
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    vae_kern::softmax_scaled_f32_to_bf16(attn_scores.data<float>(), attn_p.data<bf16>(),
                                         static_cast<int>(P), scale, stream_);
    vae_kern::transpose_hwc_to_chw_bf16(v.data.data<bf16>(), attn_vt.data<bf16>(),
                                        static_cast<int>(P), C, stream_);
    FMap o = alloc_map(H, W, C);
    bf16_linear(attn_p.data<bf16>(), attn_vt.data<bf16>(), nullptr, o.data.data<bf16>(),
                static_cast<int>(P), C, static_cast<int>(P), stream_);
    FMap proj = conv2d(o, a.proj);
    vae_kern::add_bf16_inplace(proj.data.data<bf16>(), in.data.data<bf16>(), proj.count(), stream_);
    return proj;
  }

  FMap down_stage(const FMap& in, const DownStage& s) {
    FMap x = resnet(in, s.r[0]);
    x = resnet(x, s.r[1]);
    if (s.has_resample) x = conv2d_down(x, s.resample);
    FMap avg = alloc_map(in.H / s.fs, in.W / s.fs, s.out_dim, "VAE encoder avg shortcut");
    vae_kern::avg_down_bf16_hwc(in.data.data<bf16>(), avg.data.data<bf16>(), in.H, in.W, in.C, s.out_dim,
                                s.ft, s.fs, s.group_size, stream_);
    if (avg.H != x.H || avg.W != x.W || avg.C != x.C)
      throw std::runtime_error("qwen_image21 VAE encoder: shortcut shape mismatch");
    vae_kern::add_bf16_inplace(x.data.data<bf16>(), avg.data.data<bf16>(), x.count(), stream_);
    return x;
  }
};

VaeEncoder::VaeEncoder() : impl_(std::make_unique<Impl>()) {}
VaeEncoder::~VaeEncoder() = default;
bool VaeEncoder::loaded() const noexcept { return impl_ && impl_->loaded_; }

void VaeEncoder::load(const Safetensors& st, cudaStream_t stream) {
  Impl& m = *impl_;
  if (m.loaded_) throw std::runtime_error("qwen_image21: VAE encoder already loaded");
  validate_vae(st);
  m.stream_ = stream;
  m.root_conv1 = load_conv(st, "conv1");
  m.enc_conv1 = load_conv(st, "encoder.conv1");
  const int dims[6] = {96, 96, 192, 384, 768, 768};
  for (int i = 0; i < 5; ++i) {
    DownStage& s = m.down[i];
    s.in_dim = dims[i];
    s.out_dim = dims[i + 1];
    const std::string p = "encoder.downsamples." + std::to_string(i) + ".downsamples";
    s.r[0] = load_resblock(st, p + ".0", s.in_dim, s.out_dim);
    s.r[1] = load_resblock(st, p + ".1", s.out_dim, s.out_dim);
    s.has_resample = (i != 4);
    s.ft = (i >= 1 && i <= 3) ? 2 : 1;
    s.fs = s.has_resample ? 2 : 1;
    if (s.has_resample) s.resample = load_conv(st, p + ".2.resample.1");
    s.group_size = s.in_dim * s.ft * s.fs * s.fs / s.out_dim;
    if (s.group_size * s.out_dim != s.in_dim * s.ft * s.fs * s.fs)
      throw std::runtime_error("qwen_image21 VAE encoder: invalid AvgDown group");
  }
  m.mid[0] = load_resblock(st, "encoder.middle.0", 768, 768);
  m.attn = load_attention(st, "encoder.middle.1", 768);
  m.mid[1] = load_resblock(st, "encoder.middle.2", 768, 768);
  m.head_norm = load_norm(st, "encoder.head.0.gamma", 768);
  m.head_conv = load_conv(st, "encoder.head.2");
  if (m.head_conv.co != 128) throw std::runtime_error("qwen_image21 VAE encoder: head channels mismatch");
  m.loaded_ = true;
}

void VaeEncoder::encode_mu_f32(const float* rgb_nhwc_f32, int h, int w, std::vector<float>& mu_chw_f32,
                               cudaStream_t stream) {
  Impl& m = *impl_;
  if (!m.loaded_) throw std::runtime_error("qwen_image21: VAE encoder is not loaded");
  if (!rgb_nhwc_f32 || h <= 0 || w <= 0) throw std::invalid_argument("qwen_image21 VAE encoder: invalid image");
  if ((h % 16) != 0 || (w % 16) != 0)
    throw std::invalid_argument("qwen_image21 VAE encoder: image dimensions must be multiples of 16");
  m.stream_ = stream;
  const std::size_t pixels = std::size_t(h) * w;
  if (!m.input_rgb || m.input_rgb.bytes() < pixels * 3 * sizeof(float))
    m.input_rgb.allocate(pixels * 3 * sizeof(float), "VAE encoder input");
  check_cuda(cudaMemcpyAsync(m.input_rgb.raw(), rgb_nhwc_f32, pixels * 3 * sizeof(float),
                             cudaMemcpyHostToDevice, stream),
             "VAE encoder input upload");
  FMap x = m.alloc_map(h, w, 4);
  vae_kern::encode_input_rgba_hwc(m.input_rgb.data<float>(), x.data.data<bf16>(), static_cast<int>(pixels),
                                  stream);
  x = m.conv2d(x, m.enc_conv1);
  for (int i = 0; i < 5; ++i) x = m.down_stage(x, m.down[i]);
  x = m.resnet(x, m.mid[0]);
  x = m.attention(x, m.attn);
  x = m.resnet(x, m.mid[1]);
  FMap head_in = m.rms_norm_layer(x, m.head_norm, true);
  FMap raw = m.conv2d(head_in, m.head_conv);
  FMap root = m.conv2d(raw, m.root_conv1);
  const std::size_t out_pixels = root.pixels();
  if (!m.mu_dev || m.mu_dev.bytes() < out_pixels * 64 * sizeof(float))
    m.mu_dev.allocate(out_pixels * 64 * sizeof(float), "VAE encoder mu");
  vae_kern::extract_channels_chw_f32(root.data.data<bf16>(), m.mu_dev.data<float>(),
                                     static_cast<int>(out_pixels), 128, 64, stream);
  mu_chw_f32.resize(out_pixels * 64);
  check_cuda(cudaMemcpyAsync(mu_chw_f32.data(), m.mu_dev.data<float>(), m.mu_dev.bytes(),
                             cudaMemcpyDeviceToHost, stream),
             "VAE encoder mu download");
  check_cuda(cudaStreamSynchronize(stream), "VAE encode synchronize");
}

}
