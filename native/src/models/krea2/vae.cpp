#include "models/krea2/vae.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/blas.h"
#include "models/krea2/checkpoint.h"
#include "models/krea2/config.h"
#include "models/krea2/kernels/vae_kernels.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::krea2 {
namespace {

struct DevBuf {
  Arena storage;
  float* p = nullptr;
  void alloc(std::size_t count) {
    storage.resize(count * sizeof(float));
    p = reinterpret_cast<float*>(storage.at(0));
  }
};

struct FMap {
  float* data = nullptr;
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

  Arena scratch;
  DevBuf workspace, mean_dev, std_dev;
  PinnedUploader transfers{"krea2_vae"};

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

  ConvW load_conv5d(const std::string& key, int co, int ci, int kt, int kh, int kw, int kslice) {
    return load_conv_impl(key, co, ci, kt, kh, kw, kslice, true);
  }

  ConvW load_conv_impl(const std::string& key, int co, int ci, int kt, int kh, int kw, int kslice,
                       bool rank5) {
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
    transfers.upload(out.w.p, packed.data(), packed.size() * sizeof(float), stream_);
    transfers.upload(out.b.p, bias.data(), bias.size() * sizeof(float), stream_);
    return out;
  }

  NormW load_norm(const std::string& key, int channels) {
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
    transfers.upload(out.gamma.p, host.data(), host.size() * sizeof(float), stream_);
    return out;
  }

  ResBlock load_resblock(const std::string& prefix, int ci, int co, bool shortcut) {
    ResBlock b;
    b.n1 = load_norm(prefix + ".residual.0.gamma", ci);
    b.c1 = load_conv5d(prefix + ".residual.2", co, ci, 3, 3, 3, 2);
    b.n2 = load_norm(prefix + ".residual.3.gamma", co);
    b.c2 = load_conv5d(prefix + ".residual.6", co, co, 3, 3, 3, 2);
    b.has_shortcut = shortcut;
    if (shortcut) b.shortcut = load_conv5d(prefix + ".shortcut", co, ci, 1, 1, 1, 0);
    return b;
  }

  ConvW load_conv4(const std::string& key, int co, int ci, int kh, int kw) {
    return load_conv_impl(key, co, ci, 1, kh, kw, 0, false);
  }

  static float* take(nn::Ctx& ctx, std::size_t count) {
    return static_cast<float*>(ctx.alloc_ws(count * sizeof(float)).data);
  }

  static FMap map(nn::Ctx& ctx, int h, int w, int c) {
    return {take(ctx, std::size_t(h) * w * c), h, w, c};
  }

  void copy(const FMap& in, const FMap& out) {
    CUDA_CHECK(cudaMemcpyAsync(out.data, in.data, in.count() * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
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

  void conv2d(nn::Ctx& ctx, const FMap& in, const ConvW& w, const FMap& out) {
    const int H = in.H, W = in.W, P = H * W;
    if (w.kh == 1 && w.kw == 1) {
      if (!ctx.is_measuring()) gemm(in.data, w.w.p, w.b.p, out.data, P, w.co, in.C);
      return;
    }
    const int K = in.C * w.kh * w.kw;
    const std::size_t target = 64u * 1024u * 1024u;
    int chunk = static_cast<int>(target / (std::size_t(K) * sizeof(float)));
    chunk = std::min(P, std::max(256, chunk));
    const auto local = ctx.scope();
    float* col = take(ctx, std::size_t(chunk) * K);
    if (ctx.is_measuring()) return;
    for (int p0 = 0; p0 < P; p0 += chunk) {
      const int n = std::min(chunk, P - p0);
      vae_kern::im2col_f32(in.data, col, H, W, in.C, w.kh, w.kw, w.kh / 2, p0, n, stream_);
      gemm(col, w.w.p, w.b.p, out.data + static_cast<std::size_t>(p0) * w.co, n, w.co, K);
    }
  }

  void rms_norm(FMap& m, const NormW& n) {
    vae_kern::rms_norm_f32(m.data, n.gamma.p, static_cast<int>(m.rows()), m.C, stream_);
  }
  void rms_norm_silu(FMap& m, const NormW& n) {
    vae_kern::rms_norm_silu_f32(m.data, n.gamma.p, static_cast<int>(m.rows()), m.C, stream_);
  }

  void resnet(nn::Ctx& ctx, const FMap& in, const ResBlock& r, const FMap& out) {
    const auto local = ctx.scope();
    const FMap shortcut = r.has_shortcut ? map(ctx, in.H, in.W, r.shortcut.co) : in;
    if (r.has_shortcut) conv2d(ctx, in, r.shortcut, shortcut);
    FMap y = map(ctx, in.H, in.W, r.c1.co);
    {
      const auto intermediate = ctx.scope();
      FMap x = map(ctx, in.H, in.W, in.C);
      if (!ctx.is_measuring()) { copy(in, x); rms_norm_silu(x, r.n1); }
      conv2d(ctx, x, r.c1, y);
    }
    if (!ctx.is_measuring()) rms_norm_silu(y, r.n2);
    conv2d(ctx, y, r.c2, out);
    if (!ctx.is_measuring()) vae_kern::add_f32(out.data, shortcut.data, static_cast<std::int64_t>(out.count()), stream_);
  }

  void attention(nn::Ctx& ctx, const FMap& in, const AttentionW& a, const FMap& out) {
    const auto local = ctx.scope();
    const int P = in.H * in.W, C = in.C;
    const std::size_t pc = std::size_t(P) * C;
    float* q = take(ctx, pc);
    float* k = take(ctx, pc);
    float* v = take(ctx, pc);
    {
      const auto intermediate = ctx.scope();
      FMap x = map(ctx, in.H, in.W, C);
      FMap qkv = map(ctx, in.H, in.W, a.to_qkv.co);
      if (!ctx.is_measuring()) { copy(in, x); rms_norm(x, a.norm); }
      conv2d(ctx, x, a.to_qkv, qkv);
      if (!ctx.is_measuring()) vae_kern::split_qkv_f32(qkv.data, q, k, v, P, C, stream_);
    }
    constexpr std::size_t k_score_chunk_floats = 16u * 1024u * 1024u;
    const int qchunk = std::min(P, std::max(1, static_cast<int>(k_score_chunk_floats / std::size_t(P))));
    float* scores = take(ctx, std::size_t(qchunk) * P);
    float* o = take(ctx, pc);
    if (ctx.is_measuring()) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    for (int q0 = 0; q0 < P; q0 += qchunk) {
      const int qn = std::min(qchunk, P - q0);
      linear::sgemm_rm(false, true, qn, P, C, 1.0f, q + std::size_t(q0) * C, C, k, C, 0.0f, scores, P, true,
                       workspace.p, k_gemm_workspace_bytes, stream_);
      vae_kern::softmax_scaled_rows_f32(scores, qn, P, scale, stream_);
      linear::sgemm_rm(false, false, qn, C, P, 1.0f, scores, P, v, C, 0.0f, o + std::size_t(q0) * C, C, true,
                       workspace.p, k_gemm_workspace_bytes, stream_);
    }
    gemm(o, a.proj.w.p, a.proj.b.p, out.data, P, C, C);
    vae_kern::add_f32(out.data, in.data, static_cast<std::int64_t>(pc), stream_);
  }

  std::vector<std::uint8_t> decode_map(nn::Ctx& ctx, VaeDecoder::Latent input, int h, int w,
                                       std::vector<float>* out_float) {
    const auto* nhwc = std::get_if<const float*>(&input);
    const int H = nhwc ? h : h * 2, W = nhwc ? w : w * 2;
    const std::size_t lane_elems = std::size_t(H) * W * 64 * norm_out.c;
    float* lanes[] = {take(ctx, lane_elems), take(ctx, lane_elems)};
    FMap x{lanes[0], H, W, post_quant.co};
    {
      const auto local = ctx.scope();
      const FMap latent = map(ctx, H, W, post_quant.ci);
      if (!ctx.is_measuring()) {
        if (nhwc) {
          transfers.upload(latent.data, *nhwc, latent.count() * sizeof(float), stream_);
        } else {
          vae_kern::unpack_latent_nhwc_f32(std::get<const __nv_bfloat16*>(input), mean_dev.p, std_dev.p,
                                          latent.data, h, w, stream_);
        }
      }
      conv2d(ctx, latent, post_quant, x);
    }
    int next_lane = 1;
    const auto next = [&](int height, int width, int channels) {
      FMap out{lanes[next_lane], height, width, channels};
      if (out.count() > lane_elems) throw std::logic_error("krea2 VAE: activation exceeds lane capacity");
      next_lane ^= 1;
      return out;
    };
    const FMap embedded = next(H, W, conv_in.co);
    conv2d(ctx, x, conv_in, embedded);
    x = embedded;
    const auto residual = [&](const ResBlock& block) {
      const FMap out = next(x.H, x.W, block.c2.co);
      resnet(ctx, x, block, out);
      x = out;
    };
    residual(mid0);
    const FMap attended = next(x.H, x.W, x.C);
    attention(ctx, x, attn, attended);
    x = attended;
    residual(mid2);
    for (int b = 0; b < 4; ++b) {
      for (const auto& block : up[b]) residual(block);
      if (b < 3) {
        const auto local = ctx.scope();
        const FMap expanded = map(ctx, x.H * 2, x.W * 2, x.C);
        const FMap out = next(expanded.H, expanded.W, upsampler[b].co);
        if (!ctx.is_measuring()) vae_kern::upsample2x_f32(x.data, expanded.data, x.H, x.W, x.C, stream_);
        conv2d(ctx, expanded, upsampler[b], out);
        x = out;
      }
    }
    const FMap out = next(x.H, x.W, conv_out.co);
    if (!ctx.is_measuring()) rms_norm_silu(x, norm_out);
    conv2d(ctx, x, conv_out, out);
    const std::size_t n = out.count();
    auto* rgb_dev = static_cast<std::uint8_t*>(ctx.alloc_ws(n).data);
    float* fbuf = out_float ? take(ctx, n) : nullptr;
    if (ctx.is_measuring()) return {};
    vae_kern::to_rgb_f32(out.data, rgb_dev, fbuf, static_cast<int>(out.rows()), stream_);
    std::vector<std::uint8_t> rgb(n);
    transfers.download(rgb.data(), rgb_dev, n, stream_);
    if (out_float) {
      out_float->resize(n);
      transfers.download(out_float->data(), fbuf, n * sizeof(float), stream_);
    }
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
    transfers.upload(mean_dev.p, k_vae_mean.data(), k_vae_mean.size() * sizeof(float), stream_);
    transfers.upload(std_dev.p, k_vae_std.data(), k_vae_std.size() * sizeof(float), stream_);
    gpu::sync_setup(stream_);
  }
};

VaeDecoder::VaeDecoder(std::shared_ptr<const Safetensors> checkpoint, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) {
  impl_->st = std::move(checkpoint);
  impl_->stream_ = stream;
  impl_->load(*impl_->st);
}

VaeDecoder::~VaeDecoder() = default;

void VaeDecoder::free_vram(cudaStream_t stream) noexcept {
  if (!impl_) return;
  gpu::drain_teardown(stream);
  impl_->scratch.release();
}

std::vector<std::uint8_t> VaeDecoder::decode(Latent input, int h, int w, cudaStream_t stream,
                                            std::vector<float>* out_float) {
  const int scale = std::holds_alternative<const float*>(input) ? 8 : 16;
  if (h <= 0 || w <= 0 || std::int64_t(h) * w > std::numeric_limits<int>::max() / (scale * scale) ||
      !std::visit([](const auto* data) { return data != nullptr; }, input))
    throw std::invalid_argument("krea2 VAE: invalid latent");
  Impl& im = *impl_;
  im.stream_ = stream;
  auto measure = nn::Ctx::measure();
  im.decode_map(measure, input, h, w, out_float);
  im.scratch.ensure(measure.total_bytes());
  auto placed = nn::Ctx::over(im.scratch.at(0), im.scratch.capacity(), stream);
  gpu::StreamSyncGuard drain(stream);
  auto rgb = im.decode_map(placed, input, h, w, out_float);
  drain.dismiss();
  return rgb;
}

}
