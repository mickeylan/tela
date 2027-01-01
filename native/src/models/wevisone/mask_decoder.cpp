#include "models/wevisone/mask_decoder.h"

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/blas.h"
#include "models/wevisone/kernels/mask_kernels.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::wevisone {
namespace {

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#define WEV_CUDA(expr) check_cuda((expr), #expr)

struct Conv {
  const float* w = nullptr;
  const float* b = nullptr;
  int ci = 0, co = 0, kh = 1, kw = 1;
};

struct Linear {
  const float* w = nullptr;
  const float* b = nullptr;
  int in = 0, out = 0;
};

struct Gn {
  const float* gamma = nullptr;
  const float* beta = nullptr;
  int channels = 0;
  int groups = 32;
};

struct Ln {
  const float* gamma = nullptr;
  const float* beta = nullptr;
};

struct Block {
  Gn gn0;
  Conv conv0;
  Gn gn1;
  Conv conv1;
};

struct DecoderLayer {
  Linear q, k, v, out;
  Linear sampling_offsets, attention_weights, value_proj, output_proj;
  Ln norm1, norm2, norm3;
  Linear lin1, lin2;
};

constexpr int k_hidden = 192;
constexpr int k_ffn = 768;
constexpr int k_levels = 4;
constexpr int k_heads = 8;
constexpr int k_head_dim = 24;
constexpr int k_alpha = 48;
constexpr int k_mask_dim = 64;
constexpr int k_canvas = 1024;

}  // namespace

struct MaskDecoder::Impl {
  std::vector<Arena> owned;
  Arena scratch;
  PinnedUploader uploader{"wevisone_decoder"};
  cudaStream_t load_stream = nullptr;
  int llm_dim = 0;

  Conv input_proj[k_levels];
  Gn input_gn[k_levels];
  const float* level_embed = nullptr;

  struct SpatialLayer {
    const float* dw = nullptr;
    Conv pointwise;
    Ln norm1, norm2;
    Linear lin1, lin2;
  } spatial[3];

  Linear content_proj;
  Linear box0, box2;
  Ln content_norm, position_norm;

  DecoderLayer decoder[6];

  Conv lateral[k_levels];
  Conv fpn_out[3];
  Gn fpn_gn[3];

  Conv up0_conv, up1_conv, s2up_conv;
  Conv fpn_proj, cnn_proj;
  Conv stem0, stem1;
  Gn stem_gn0, stem_gn1;
  Gn smooth_gn;
  Conv smooth_conv;

  Linear mask_kernel0, mask_kernel2;

  Conv semantic;
  Gn semantic_gn;
  Conv rgb_s4, rgb_s2, rgb_s1;
  Gn rgb_gn4, rgb_gn2, rgb_gn1;
  Conv coarse_s4, coarse_s2;
  Gn coarse_gn4, coarse_gn2;
  Conv previous_s2, previous_s1;
  Gn previous_gn2, previous_gn1;
  Conv fuse_s4, fuse_s2, fuse_s1;
  const float* up_s4_to_s2 = nullptr;
  const float* up_s2_to_s1 = nullptr;
  Block blocks_s4[2], blocks_s2[2], blocks_s1[2];
  Linear query_s4, query_s2, query_s1;
  Conv output_s4, output_s2, output_s1;

  const float* upload(const std::vector<float>& host) {
    Arena& data = owned.emplace_back();
    data.ensure(std::max<std::size_t>(host.size(), 1) * sizeof(float));
    uploader.upload(data.at(0), host.data(), host.size() * sizeof(float), load_stream);
    return reinterpret_cast<const float*>(data.at(0));
  }

  const TensorView& tensor(const Safetensors& st, const std::string& name, std::initializer_list<std::int64_t> shape) {
    const TensorView& v = st.at(name);
    if (v.dtype != Dtype::f32) throw std::runtime_error("wevisone mask_decoder: " + name + " is not f32");
    if (v.shape.size() != shape.size())
      throw std::runtime_error("wevisone mask_decoder: " + name + " rank mismatch");
    std::size_t k = 0;
    for (std::int64_t d : shape) {
      if (v.shape[k++] != d)
        throw std::runtime_error("wevisone mask_decoder: " + name + " shape mismatch");
    }
    return v;
  }

  std::vector<float> read(const Safetensors& st, const std::string& name, std::initializer_list<std::int64_t> shape) {
    const TensorView& v = tensor(st, name, shape);
    const std::size_t count = v.bytes / sizeof(float);
    std::vector<float> out(count);
    std::memcpy(out.data(), v.data, count * sizeof(float));
    return out;
  }

  Conv load_conv(const Safetensors& st, const std::string& prefix, int ci, int co, int kh, int kw, bool bias) {
    Conv c;
    c.ci = ci;
    c.co = co;
    c.kh = kh;
    c.kw = kw;
    const auto host = read(st, prefix + ".weight", {co, ci, kh, kw});
    if (kh == 1 && kw == 1) {
      c.w = upload(host);
    } else {
      const int K = kh * kw * ci;
      std::vector<float> packed(std::size_t(co) * K);
      for (int o = 0; o < co; ++o)
        for (int ci_i = 0; ci_i < ci; ++ci_i)
          for (int y = 0; y < kh; ++y)
            for (int x = 0; x < kw; ++x)
              packed[std::size_t(o) * K + (y * kw + x) * ci + ci_i] =
                  host[(((std::size_t(o) * ci + ci_i) * kh + y) * kw + x)];
      c.w = upload(packed);
    }
    if (bias) {
      c.b = upload(read(st, prefix + ".bias", {co}));
    }
    return c;
  }

  const float* load_deconv(const Safetensors& st, const std::string& prefix, int cin, int cout) {
    const auto host = read(st, prefix + ".weight", {cin, cout, 4, 4});
    std::vector<float> packed(std::size_t(cout) * 16 * cin);
    for (int ci = 0; ci < cin; ++ci)
      for (int co = 0; co < cout; ++co)
        for (int kh = 0; kh < 4; ++kh)
          for (int kw = 0; kw < 4; ++kw)
            packed[(((std::size_t(co) * 4 + kh) * 4 + kw) * cin + ci)] =
                host[(((std::size_t(ci) * cout + co) * 4 + kh) * 4 + kw)];
    return upload(packed);
  }

  Linear load_linear(const Safetensors& st, const std::string& prefix, int in, int out, bool bias = true) {
    Linear l;
    l.in = in;
    l.out = out;
    l.w = upload(read(st, prefix + ".weight", {out, in}));
    if (bias) l.b = upload(read(st, prefix + ".bias", {out}));
    return l;
  }

  Gn load_gn(const Safetensors& st, const std::string& prefix, int channels) {
    Gn g;
    g.channels = channels;
    g.groups = 32;
    while (channels % g.groups) --g.groups;
    g.gamma = upload(read(st, prefix + ".weight", {channels}));
    g.beta = upload(read(st, prefix + ".bias", {channels}));
    return g;
  }

  Ln load_ln(const Safetensors& st, const std::string& prefix, int channels) {
    Ln l;
    l.gamma = upload(read(st, prefix + ".weight", {channels}));
    l.beta = upload(read(st, prefix + ".bias", {channels}));
    return l;
  }

  Block load_block(const Safetensors& st, const std::string& prefix) {
    Block b;
    b.gn0 = load_gn(st, prefix + ".net.0", k_alpha);
    b.conv0 = load_conv(st, prefix + ".net.2", k_alpha, k_alpha, 3, 3, false);
    b.gn1 = load_gn(st, prefix + ".net.3", k_alpha);
    b.conv1 = load_conv(st, prefix + ".net.5", k_alpha, k_alpha, 3, 3, false);
    return b;
  }

  void load(const Safetensors& st) {
    const TensorView& cw = st.at("mask_decoder.query_builder.content_proj.weight");
    if (cw.dtype != Dtype::f32 || cw.shape.size() != 2 || cw.shape[0] != k_hidden)
      throw std::runtime_error("wevisone mask_decoder: invalid content_proj");
    llm_dim = int(cw.shape[1]);
    if (llm_dim != 2048 && llm_dim != 2560)
      throw std::runtime_error("wevisone mask_decoder: unexpected llm_dim " + std::to_string(llm_dim));

    const std::string p = "mask_decoder.";
    for (int l = 0; l < k_levels; ++l) {
      input_proj[l] = load_conv(st, p + "visual_encoder.input_proj." + std::to_string(l) + ".0", 1024, k_hidden, 1, 1,
                               false);
      input_gn[l] = load_gn(st, p + "visual_encoder.input_proj." + std::to_string(l) + ".1", k_hidden);
    }
    level_embed = upload(read(st, p + "visual_encoder.level_embed", {k_levels, k_hidden}));
    for (int l = 0; l < 3; ++l) {
      const std::string lp = p + "visual_encoder.encoder.layers." + std::to_string(l) + ".";
      const auto dw = read(st, lp + "depthwise.weight", {k_hidden, 1, 3, 3});
      spatial[l].dw = upload(dw);
      spatial[l].pointwise = load_conv(st, lp + "pointwise", k_hidden, k_hidden, 1, 1, false);
      spatial[l].norm1 = load_ln(st, lp + "norm1", k_hidden);
      spatial[l].norm2 = load_ln(st, lp + "norm2", k_hidden);
      spatial[l].lin1 = load_linear(st, lp + "linear1", k_hidden, k_ffn);
      spatial[l].lin2 = load_linear(st, lp + "linear2", k_ffn, k_hidden);
    }

    content_proj = load_linear(st, p + "query_builder.content_proj", llm_dim, k_hidden);
    content_norm = load_ln(st, p + "query_builder.content_norm", k_hidden);
    box0 = load_linear(st, p + "query_builder.box_position.mlp.0", 256, k_hidden);
    box2 = load_linear(st, p + "query_builder.box_position.mlp.2", k_hidden, k_hidden);
    position_norm = load_ln(st, p + "query_builder.position_norm", k_hidden);

    for (int l = 0; l < 6; ++l) {
      const std::string lp = p + "transformer.layers." + std::to_string(l) + ".";
      DecoderLayer& d = decoder[l];
      d.q = load_linear(st, lp + "self_attn.q_proj", k_hidden, k_hidden);
      d.k = load_linear(st, lp + "self_attn.k_proj", k_hidden, k_hidden);
      d.v = load_linear(st, lp + "self_attn.v_proj", k_hidden, k_hidden);
      d.out = load_linear(st, lp + "self_attn.out_proj", k_hidden, k_hidden);
      d.sampling_offsets = load_linear(st, lp + "cross_attn.sampling_offsets", k_hidden, 256);
      d.attention_weights = load_linear(st, lp + "cross_attn.attention_weights", k_hidden, 128);
      d.value_proj = load_linear(st, lp + "cross_attn.value_proj", k_hidden, k_hidden);
      d.output_proj = load_linear(st, lp + "cross_attn.output_proj", k_hidden, k_hidden);
      d.norm1 = load_ln(st, lp + "norm1", k_hidden);
      d.norm2 = load_ln(st, lp + "norm2", k_hidden);
      d.norm3 = load_ln(st, lp + "norm3", k_hidden);
      d.lin1 = load_linear(st, lp + "linear1", k_hidden, k_ffn);
      d.lin2 = load_linear(st, lp + "linear2", k_ffn, k_hidden);
    }

    for (int l = 0; l < k_levels; ++l)
      lateral[l] = load_conv(st, p + "pixel_fusion.fpn.lateral." + std::to_string(l), k_hidden, k_hidden, 1, 1, false);
    for (int l = 0; l < 3; ++l) {
      const std::string lp = p + "pixel_fusion.fpn.output." + std::to_string(l) + ".";
      fpn_out[l] = load_conv(st, lp + "0", k_hidden, k_hidden, 3, 3, false);
      fpn_gn[l] = load_gn(st, lp + "1", k_hidden);
    }
    up0_conv = load_conv(st, p + "pixel_fusion.upsample.0.conv", k_hidden, k_hidden * 4, 3, 3, true);
    up1_conv = load_conv(st, p + "pixel_fusion.upsample.1.conv", k_hidden, k_mask_dim * 4, 3, 3, true);
    s2up_conv = load_conv(st, p + "pixel_fusion.s2_upsample.conv", k_mask_dim, k_mask_dim * 4, 3, 3, true);
    fpn_proj = load_conv(st, p + "pixel_fusion.fpn_proj", k_mask_dim, k_mask_dim, 1, 1, false);
    cnn_proj = load_conv(st, p + "pixel_fusion.cnn_proj", k_mask_dim, k_mask_dim, 1, 1, false);
    smooth_gn = load_gn(st, p + "pixel_fusion.smooth.0", k_mask_dim);
    smooth_conv = load_conv(st, p + "pixel_fusion.smooth.2", k_mask_dim, k_mask_dim, 3, 3, false);
    stem0 = load_conv(st, p + "pixel_fusion.cnn.net.0", 3, 128, 3, 3, false);
    stem_gn0 = load_gn(st, p + "pixel_fusion.cnn.net.1", 128);
    stem1 = load_conv(st, p + "pixel_fusion.cnn.net.3", 128, k_mask_dim, 3, 3, false);
    stem_gn1 = load_gn(st, p + "pixel_fusion.cnn.net.4", k_mask_dim);

    mask_kernel0 = load_linear(st, p + "mask_predictor.kernel.0", k_hidden, k_hidden);
    mask_kernel2 = load_linear(st, p + "mask_predictor.kernel.2", k_hidden, k_mask_dim + 1);

    semantic = load_conv(st, p + "highres_refine.semantic.0", k_mask_dim, k_alpha, 3, 3, false);
    semantic_gn = load_gn(st, p + "highres_refine.semantic.1", k_alpha);
    rgb_s4 = load_conv(st, p + "highres_refine.rgb_s4.0", 3, k_alpha, 3, 3, false);
    rgb_gn4 = load_gn(st, p + "highres_refine.rgb_s4.1", k_alpha);
    rgb_s2 = load_conv(st, p + "highres_refine.rgb_s2.0", 3, k_alpha, 3, 3, false);
    rgb_gn2 = load_gn(st, p + "highres_refine.rgb_s2.1", k_alpha);
    rgb_s1 = load_conv(st, p + "highres_refine.rgb_s1.0", 3, k_alpha, 3, 3, false);
    rgb_gn1 = load_gn(st, p + "highres_refine.rgb_s1.1", k_alpha);
    coarse_s4 = load_conv(st, p + "highres_refine.coarse_s4.0", 1, k_alpha, 3, 3, false);
    coarse_gn4 = load_gn(st, p + "highres_refine.coarse_s4.1", k_alpha);
    coarse_s2 = load_conv(st, p + "highres_refine.coarse_s2.0", 1, k_alpha, 3, 3, false);
    coarse_gn2 = load_gn(st, p + "highres_refine.coarse_s2.1", k_alpha);
    previous_s2 = load_conv(st, p + "highres_refine.previous_s2.0", 1, k_alpha, 3, 3, false);
    previous_gn2 = load_gn(st, p + "highres_refine.previous_s2.1", k_alpha);
    previous_s1 = load_conv(st, p + "highres_refine.previous_s1.0", 1, k_alpha, 3, 3, false);
    previous_gn1 = load_gn(st, p + "highres_refine.previous_s1.1", k_alpha);
    fuse_s4 = load_conv(st, p + "highres_refine.fuse_s4", 3 * k_alpha, k_alpha, 1, 1, false);
    fuse_s2 = load_conv(st, p + "highres_refine.fuse_s2", 5 * k_alpha, k_alpha, 1, 1, false);
    fuse_s1 = load_conv(st, p + "highres_refine.fuse_s1", 4 * k_alpha, k_alpha, 1, 1, false);
    up_s4_to_s2 = load_deconv(st, p + "highres_refine.up_s4_to_s2", k_alpha, k_alpha);
    up_s2_to_s1 = load_deconv(st, p + "highres_refine.up_s2_to_s1", k_alpha, k_alpha);
    for (int b = 0; b < 2; ++b) {
      blocks_s4[b] = load_block(st, p + "highres_refine.blocks_s4." + std::to_string(b));
      blocks_s2[b] = load_block(st, p + "highres_refine.blocks_s2." + std::to_string(b));
      blocks_s1[b] = load_block(st, p + "highres_refine.blocks_s1." + std::to_string(b));
    }
    query_s4 = load_linear(st, p + "highres_refine.query_s4", k_hidden, 2 * k_alpha);
    query_s2 = load_linear(st, p + "highres_refine.query_s2", k_hidden, 2 * k_alpha);
    query_s1 = load_linear(st, p + "highres_refine.query_s1", k_hidden, 2 * k_alpha);
    output_s4 = load_conv(st, p + "highres_refine.output_s4", k_alpha, 1, 1, 1, true);
    output_s2 = load_conv(st, p + "highres_refine.output_s2", k_alpha, 1, 1, 1, true);
    output_s1 = load_conv(st, p + "highres_refine.output_s1", k_alpha, 1, 1, 1, true);
  }
};

MaskDecoder::MaskDecoder(const Safetensors& st, cudaStream_t stream) : impl_(std::make_unique<Impl>()) {
  impl_->load_stream = stream;
  impl_->load(st);
  gpu::sync_setup(stream);
}

MaskDecoder::~MaskDecoder() = default;

namespace {

constexpr std::size_t k_col_floats = 8u << 20;  // 32 MiB im2col chunk

void run_conv(const Conv& c, const float* x, int H, int W, float* y, int stride, float* col, cudaStream_t stream) {
  const int pad = (c.kh == 3) ? 1 : 0;
  const int outH = (H + 2 * pad - c.kh) / stride + 1;
  const int outW = (W + 2 * pad - c.kw) / stride + 1;
  const int rows = outH * outW;
  const int K = c.kh * c.kw * c.ci;
  if (c.kh == 1 && c.kw == 1 && stride == 1) {
    linear::sgemm_rm(false, true, rows, c.co, c.ci, 1.0f, x, c.ci, c.w, c.ci, 0.0f, y, c.co, false, nullptr, 0, stream);
  } else {
    const int max_rows = int(std::max<std::size_t>(1, k_col_floats / std::size_t(K)));
    const int chunk_rows = std::min(rows, max_rows);
    for (int p0 = 0; p0 < rows; p0 += chunk_rows) {
      const int n = std::min(chunk_rows, rows - p0);
      mask_ops::im2col_f32(x, col, H, W, c.ci, c.kh, c.kw, pad, stride, outH, outW, p0, n, stream);
      linear::sgemm_rm(false, true, n, c.co, K, 1.0f, col, K, c.w, K, 0.0f, y + std::size_t(p0) * c.co, c.co,
                       false, nullptr, 0, stream);
    }
  }
  if (c.b) mask_ops::bias_add_inplace_f32(y, c.b, rows, c.co, stream);
}

void run_linear(const Linear& l, const float* x, int rows, float* y, cudaStream_t stream) {
  linear::sgemm_rm(false, true, rows, l.out, l.in, 1.0f, x, l.in, l.w, l.in, 0.0f, y, l.out, false, nullptr, 0,
                   stream);
  if (l.b) mask_ops::bias_add_inplace_f32(y, l.b, rows, l.out, stream);
}

void run_gn(const Gn& g, float* x, int H, int W, float* partial, cudaStream_t stream) {
  mask_ops::group_norm_f32(x, g.gamma, g.beta, x, H, W, g.channels, g.groups, 1e-5f, partial, stream);
}

void run_gelu(float* x, std::size_t count, cudaStream_t stream) {
  mask_ops::gelu_inplace_f32(x, count, stream);
}

void run_project(const Conv& c, const Gn& g, const float* x, int H, int W, float* y, float* col, float* partial,
                 cudaStream_t stream) {
  run_conv(c, x, H, W, y, 1, col, stream);
  run_gn(g, y, H, W, partial, stream);
  run_gelu(y, std::size_t(H) * W * g.channels, stream);
}

void run_linear_gn(const Linear& l, const Ln& norm, const float* x, int rows, float* y, cudaStream_t stream) {
  run_linear(l, x, rows, y, stream);
  mask_ops::layer_norm_f32(y, norm.gamma, norm.beta, y, rows, l.out, 1e-5f, stream);
}

void run_block(const Block& b, float* feat, float* tmp_a, float* tmp_b, int H, int W, float* col, float* partial,
               cudaStream_t stream) {
  const std::size_t count = std::size_t(H) * W * k_alpha;
  mask_ops::group_norm_f32(feat, b.gn0.gamma, b.gn0.beta, tmp_a, H, W, k_alpha, b.gn0.groups, 1e-5f, partial,
                           stream);
  run_gelu(tmp_a, count, stream);
  run_conv(b.conv0, tmp_a, H, W, tmp_b, 1, col, stream);
  mask_ops::group_norm_f32(tmp_b, b.gn1.gamma, b.gn1.beta, tmp_b, H, W, k_alpha, b.gn1.groups, 1e-5f, partial,
                           stream);
  run_gelu(tmp_b, count, stream);
  run_conv(b.conv1, tmp_b, H, W, tmp_a, 1, col, stream);
  mask_ops::add_inplace_f32(feat, tmp_a, count, stream);
}

void run_fuse(const Conv& c, const float* const* inputs, int n_inputs, int H, int W, float* y, cudaStream_t stream) {
  const int rows = H * W;
  const int seg = c.ci / n_inputs;
  const int total_k = c.ci;
  for (int i = 0; i < n_inputs; ++i) {
    linear::sgemm_rm(false, true, rows, c.co, seg, 1.0f, inputs[i], seg, c.w + std::size_t(i) * seg, total_k,
                     i == 0 ? 0.0f : 1.0f, y, c.co, false, nullptr, 0, stream);
  }
}

void condition_query(float* feat, const float* affine, int q, int pixels, cudaStream_t stream) {
  mask_ops::condition_f32(feat, affine + std::size_t(q) * (2 * k_alpha), affine + std::size_t(q) * (2 * k_alpha) + k_alpha,
                          pixels, k_alpha, stream);
}

void conv1x1_accum(const Conv& c, const float* x, const float* init, float* y, int rows, cudaStream_t stream) {
  WEV_CUDA(cudaMemcpyAsync(y, init, std::size_t(rows) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  linear::sgemm_rm(false, true, rows, c.co, c.ci, 1.0f, x, c.ci, c.w, c.ci, 1.0f, y, c.co, false, nullptr, 0, stream);
  mask_ops::bias_add_inplace_f32(y, c.b, rows, c.co, stream);
}

}  // namespace

std::vector<float> MaskDecoder::decode_impl(const float* canvas_device, const float* const* premerge_device,
                                            int grid_h, int grid_w, const float* t_seg_host, const float* boxes_host,
                                            int Q, int out_h, int out_w, bool logits_mode, cudaStream_t stream) {
  Impl& w = *impl_;
  const int gh = grid_h, gw = grid_w;
  if (gh <= 0 || gw <= 0 || std::int64_t(gh) * gw > INT_MAX / 3072 || Q > INT_MAX / 256 ||
      (!logits_mode && (out_h <= 0 || out_w <= 0 || std::int64_t(out_h) * out_w > INT_MAX)))
    throw std::invalid_argument("wevisone: invalid mask decoder shape");
  const int P = gh * gw;
  const int total_tokens = k_levels * P;
  const int cnn_px = (k_canvas / 2) * (k_canvas / 2);
  const int fpn_h = gh * 4, fpn_w = gw * 4;
  constexpr int dst_h = 256, dst_w = 256;
  const int pool_h = std::min(fpn_h, dst_h), pool_w = std::min(fpn_w, dst_w);
  constexpr int s4_px = 256 * 256, s2_px_a = 512 * 512, s1_px = 1024 * 1024;
  constexpr int s2_px = s2_px_a, k_chunk = 16;
  enum Phase { project, spatial_phase, lateral_phase, up_phase, cnn_phase, smooth_phase, pixel_phase,
               prompt_phase, queries_phase, params_phase, pyramid_phase, affine_phase, full };
  enum Buffer : std::size_t {
      b_col, b_gn_partial, b_reorder, b_proj_tmp, b_memory, b_pos,
      b_sp_a, b_sp_b, b_sp_mixed, b_sp_full, b_mlp, b_fused,
      b_lat, b_convtmp, b_up0, b_up0_out, b_up1_buf, b_fpn_map,
      b_cnn_a, b_cnn_b, b_fpn_pool, b_fpn_dst, b_smooth_in, b_smooth_out,
      b_s2_conv, b_s2_shuffled, b_pixel_feature, b_t_seg_dev, b_boxfeat_dev, b_qb0,
      b_refs_dev, b_content, b_position, b_queries, b_chunk_target, b_chunk_qk,
      b_chunk_q, b_chunk_k, b_chunk_v, b_chunk_attn, b_chunk_tmp, b_chunk_mlp,
      b_chunk_off, b_chunk_wt, b_chunk_cross, b_value_buf, b_params, b_qtmp,
      b_semantic_s2, b_semantic_s4, b_semantic_s1, b_rgb4, b_rgb2, b_rgb1,
      b_img4, b_img2, b_aff4, b_aff2, b_aff1, b_coarse_s2,
      b_coarse4, b_logits4, b_tmp_logits2, b_logits2, b_prev1, b_sig1,
      b_final_l, b_mask_dev, b_s1_feat, b_s1_b, b_s1_c,
      buffer_count
  };
  std::array<Slot, buffer_count> slots{};
  slots[b_col] = {(k_col_floats) * sizeof(float), project, full};
  slots[b_gn_partial] = {(4096) * sizeof(float), project, full};
  slots[b_reorder] = {(std::size_t(P) * 1024) * sizeof(float), project, project};
  slots[b_proj_tmp] = {(std::size_t(P) * k_hidden) * sizeof(float), project, project};
  slots[b_memory] = {(std::size_t(k_levels) * P * k_hidden) * sizeof(float), project, queries_phase};
  slots[b_pos] = {(std::size_t(k_levels) * P * k_hidden) * sizeof(float), project, spatial_phase};
  slots[b_sp_a] = {(std::size_t(P) * k_hidden) * sizeof(float), spatial_phase, spatial_phase};
  slots[b_sp_b] = {(std::size_t(P) * k_hidden) * sizeof(float), spatial_phase, spatial_phase};
  slots[b_sp_mixed] = {(std::size_t(k_levels) * P * k_hidden) * sizeof(float), spatial_phase, spatial_phase};
  slots[b_sp_full] = {(std::size_t(total_tokens) * k_hidden) * sizeof(float), spatial_phase, spatial_phase};
  slots[b_mlp] = {(std::size_t(total_tokens) * k_ffn) * sizeof(float), spatial_phase, spatial_phase};
  slots[b_fused] = {(std::size_t(P) * k_hidden) * sizeof(float), lateral_phase, up_phase};
  slots[b_lat] = {(std::size_t(P) * k_hidden) * sizeof(float), lateral_phase, lateral_phase};
  slots[b_convtmp] = {(std::size_t(P) * k_hidden) * sizeof(float), lateral_phase, lateral_phase};
  slots[b_up0] = {(std::size_t(P) * k_hidden * 4) * sizeof(float), up_phase, up_phase};
  slots[b_up0_out] = {(std::size_t(P) * 4 * k_hidden) * sizeof(float), up_phase, up_phase};
  slots[b_up1_buf] = {(std::size_t(P) * 4 * k_mask_dim * 4) * sizeof(float), up_phase, up_phase};
  slots[b_fpn_map] = {(std::size_t(P) * 16 * k_mask_dim) * sizeof(float), up_phase, smooth_phase};
  slots[b_cnn_a] = {(std::size_t(cnn_px) * 128) * sizeof(float), cnn_phase, cnn_phase};
  slots[b_cnn_b] = {(std::size_t(cnn_px) * k_mask_dim) * sizeof(float), cnn_phase, pixel_phase};
  slots[b_fpn_pool] = {((pool_h != fpn_h || pool_w != fpn_w) ? std::size_t(pool_h) * pool_w * k_mask_dim : 0) * sizeof(float), smooth_phase, smooth_phase};
  slots[b_fpn_dst] = {((pool_h != dst_h || pool_w != dst_w) ? std::size_t(dst_h) * dst_w * k_mask_dim : 0) * sizeof(float), smooth_phase, smooth_phase};
  slots[b_smooth_in] = {(std::size_t(dst_h) * dst_w * k_mask_dim) * sizeof(float), smooth_phase, smooth_phase};
  slots[b_smooth_out] = {(std::size_t(dst_h) * dst_w * k_mask_dim) * sizeof(float), smooth_phase, pixel_phase};
  slots[b_s2_conv] = {(std::size_t(dst_h) * dst_w * k_mask_dim * 4) * sizeof(float), pixel_phase, pixel_phase};
  slots[b_s2_shuffled] = {(std::size_t(s2_px) * k_mask_dim) * sizeof(float), pixel_phase, pixel_phase};
  slots[b_pixel_feature] = {(std::size_t(s2_px) * k_mask_dim) * sizeof(float), pixel_phase, full};
  slots[b_t_seg_dev] = {(std::size_t(Q) * w.llm_dim) * sizeof(float), prompt_phase, prompt_phase};
  slots[b_boxfeat_dev] = {(std::size_t(Q) * 256) * sizeof(float), prompt_phase, prompt_phase};
  slots[b_qb0] = {(std::size_t(Q) * k_hidden) * sizeof(float), prompt_phase, prompt_phase};
  slots[b_refs_dev] = {(std::size_t(Q) * 4) * sizeof(float), prompt_phase, queries_phase};
  slots[b_content] = {(std::size_t(Q) * k_hidden) * sizeof(float), prompt_phase, queries_phase};
  slots[b_position] = {(std::size_t(Q) * k_hidden) * sizeof(float), prompt_phase, queries_phase};
  slots[b_queries] = {(std::size_t(Q) * k_hidden) * sizeof(float), queries_phase, affine_phase};
  slots[b_chunk_target] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_qk] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_q] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_k] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_v] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_attn] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_tmp] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_mlp] = {(std::size_t(k_chunk) * k_ffn) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_off] = {(std::size_t(k_chunk) * 256) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_wt] = {(std::size_t(k_chunk) * 128) * sizeof(float), queries_phase, queries_phase};
  slots[b_chunk_cross] = {(std::size_t(k_chunk) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_value_buf] = {(std::size_t(total_tokens) * k_hidden) * sizeof(float), queries_phase, queries_phase};
  slots[b_params] = {(std::size_t(Q) * (k_mask_dim + 1)) * sizeof(float), params_phase, full};
  slots[b_qtmp] = {(std::size_t(Q) * k_hidden) * sizeof(float), params_phase, params_phase};
  slots[b_semantic_s2] = {(std::size_t(s2_px_a) * k_alpha) * sizeof(float), pyramid_phase, full};
  slots[b_semantic_s4] = {(std::size_t(s4_px) * k_alpha) * sizeof(float), pyramid_phase, full};
  slots[b_semantic_s1] = {(std::size_t(s1_px) * k_alpha) * sizeof(float), pyramid_phase, full};
  slots[b_rgb4] = {(std::size_t(s4_px) * k_alpha) * sizeof(float), pyramid_phase, full};
  slots[b_rgb2] = {(std::size_t(s2_px_a) * k_alpha) * sizeof(float), pyramid_phase, full};
  slots[b_rgb1] = {(std::size_t(s1_px) * k_alpha) * sizeof(float), pyramid_phase, full};
  slots[b_img4] = {(std::size_t(s4_px) * 3) * sizeof(float), pyramid_phase, pyramid_phase};
  slots[b_img2] = {(std::size_t(s2_px_a) * 3) * sizeof(float), pyramid_phase, pyramid_phase};
  slots[b_aff4] = {(std::size_t(Q) * 2 * k_alpha) * sizeof(float), affine_phase, full};
  slots[b_aff2] = {(std::size_t(Q) * 2 * k_alpha) * sizeof(float), affine_phase, full};
  slots[b_aff1] = {(std::size_t(Q) * 2 * k_alpha) * sizeof(float), affine_phase, full};
  slots[b_coarse_s2] = {(std::size_t(s2_px_a)) * sizeof(float), full, full};
  slots[b_coarse4] = {(std::size_t(s4_px)) * sizeof(float), full, full};
  slots[b_logits4] = {(std::size_t(s4_px)) * sizeof(float), full, full};
  slots[b_tmp_logits2] = {(std::size_t(s2_px_a)) * sizeof(float), full, full};
  slots[b_logits2] = {(std::size_t(s2_px_a)) * sizeof(float), full, full};
  slots[b_prev1] = {(std::size_t(s1_px)) * sizeof(float), full, full};
  slots[b_sig1] = {(std::size_t(s1_px)) * sizeof(float), full, full};
  slots[b_final_l] = {(std::size_t(s1_px)) * sizeof(float), full, full};
  slots[b_mask_dev] = {(logits_mode ? 0 : std::size_t(out_h) * out_w) * sizeof(float), full, full};
  slots[b_s1_feat] = {(std::size_t(s1_px) * k_alpha) * sizeof(float), full, full};
  slots[b_s1_b] = {(std::size_t(s1_px) * k_alpha) * sizeof(float), full, full};
  slots[b_s1_c] = {(std::size_t(s1_px) * k_alpha) * sizeof(float), full, full};
  const Placement layout = arena::pack_slots(slots);
  w.scratch.ensure(layout.peak);
  gpu::StreamSyncGuard drain(stream);
  const auto buffer = [&](Buffer i) { return reinterpret_cast<float*>(w.scratch.at(layout.offsets[i])); };
  float* const col = buffer(b_col);
  float* const gn_partial = buffer(b_gn_partial);
  float* const reorder = buffer(b_reorder);
  float* const proj_tmp = buffer(b_proj_tmp);
  float* const memory = buffer(b_memory);
  float* const pos = buffer(b_pos);
  float* const sp_a = buffer(b_sp_a);
  float* const sp_b = buffer(b_sp_b);
  float* const sp_mixed = buffer(b_sp_mixed);
  float* const sp_full = buffer(b_sp_full);
  float* const mlp = buffer(b_mlp);
  float* const fused = buffer(b_fused);
  float* const lat = buffer(b_lat);
  float* const convtmp = buffer(b_convtmp);
  float* const up0 = buffer(b_up0);
  float* const up0_out = buffer(b_up0_out);
  float* const up1_buf = buffer(b_up1_buf);
  float* const fpn_map = buffer(b_fpn_map);
  float* const cnn_a = buffer(b_cnn_a);
  float* const cnn_b = buffer(b_cnn_b);
  float* const fpn_pool = buffer(b_fpn_pool);
  float* const fpn_dst = buffer(b_fpn_dst);
  float* const smooth_in = buffer(b_smooth_in);
  float* const smooth_out = buffer(b_smooth_out);
  float* const s2_conv = buffer(b_s2_conv);
  float* const s2_shuffled = buffer(b_s2_shuffled);
  float* const pixel_feature = buffer(b_pixel_feature);
  float* const t_seg_dev = buffer(b_t_seg_dev);
  float* const boxfeat_dev = buffer(b_boxfeat_dev);
  float* const qb0 = buffer(b_qb0);
  float* const refs_dev = buffer(b_refs_dev);
  float* const content = buffer(b_content);
  float* const position = buffer(b_position);
  float* const queries = buffer(b_queries);
  float* const chunk_target = buffer(b_chunk_target);
  float* const chunk_qk = buffer(b_chunk_qk);
  float* const chunk_q = buffer(b_chunk_q);
  float* const chunk_k = buffer(b_chunk_k);
  float* const chunk_v = buffer(b_chunk_v);
  float* const chunk_attn = buffer(b_chunk_attn);
  float* const chunk_tmp = buffer(b_chunk_tmp);
  float* const chunk_mlp = buffer(b_chunk_mlp);
  float* const chunk_off = buffer(b_chunk_off);
  float* const chunk_wt = buffer(b_chunk_wt);
  float* const chunk_cross = buffer(b_chunk_cross);
  float* const value_buf = buffer(b_value_buf);
  float* const params = buffer(b_params);
  float* const qtmp = buffer(b_qtmp);
  float* const semantic_s2 = buffer(b_semantic_s2);
  float* const semantic_s4 = buffer(b_semantic_s4);
  float* const semantic_s1 = buffer(b_semantic_s1);
  float* const rgb4 = buffer(b_rgb4);
  float* const rgb2 = buffer(b_rgb2);
  float* const rgb1 = buffer(b_rgb1);
  float* const img4 = buffer(b_img4);
  float* const img2 = buffer(b_img2);
  float* const aff4 = buffer(b_aff4);
  float* const aff2 = buffer(b_aff2);
  float* const aff1 = buffer(b_aff1);
  float* const coarse_s2 = buffer(b_coarse_s2);
  float* const coarse4 = buffer(b_coarse4);
  float* const logits4 = buffer(b_logits4);
  float* const tmp_logits2 = buffer(b_tmp_logits2);
  float* const logits2 = buffer(b_logits2);
  float* const prev1 = buffer(b_prev1);
  float* const sig1 = buffer(b_sig1);
  float* const final_l = buffer(b_final_l);
  float* const mask_dev = buffer(b_mask_dev);
  float* const s1_feat = buffer(b_s1_feat);
  float* const s1_b = buffer(b_s1_b);
  float* const s1_c = buffer(b_s1_c);
  float* const s4_feat = s1_feat;
  float* const s4_tmpA = s1_b;
  float* const s4_tmpB = s1_c;
  float* const s4_cproj = s1_b;
  float* const s2_feat = s1_feat;
  float* const s2_up = s1_b;
  float* const s2_prevproj = s1_c;
  float* const s2_cproj = s1_c + std::size_t(s2_px_a) * k_alpha;


  for (int l = 0; l < k_levels; ++l) {
    mask_ops::premerge_reorder_f32(premerge_device[l], reorder, gh, gw, 1024, stream);
    run_conv(w.input_proj[l], reorder, gh, gw, proj_tmp, 1, col, stream);
    float* dst = memory + std::size_t(l) * P * k_hidden;
    mask_ops::group_norm_f32(proj_tmp, w.input_gn[l].gamma, w.input_gn[l].beta, dst, gh, gw, k_hidden,
                             w.input_gn[l].groups, 1e-5f, gn_partial, stream);
    mask_ops::position_embedding_f32(pos + std::size_t(l) * P * k_hidden,
                                     w.level_embed + std::size_t(l) * k_hidden, gh, gw, stream);
  }

  for (int l = 0; l < 3; ++l) {
    const auto& sl = w.spatial[l];
    for (int lev = 0; lev < k_levels; ++lev) {
      const float* src_l = memory + std::size_t(lev) * P * k_hidden;
      const float* pos_l = pos + std::size_t(lev) * P * k_hidden;
      WEV_CUDA(cudaMemcpyAsync(sp_a, src_l, std::size_t(P) * k_hidden * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
      mask_ops::add_inplace_f32(sp_a, pos_l, std::size_t(P) * k_hidden, stream);
      mask_ops::depthwise_conv3_f32(sp_a, sl.dw, sp_b, gh, gw, k_hidden, stream);
      run_gelu(sp_b, std::size_t(P) * k_hidden, stream);
      run_conv(sl.pointwise, sp_b, gh, gw, sp_mixed + std::size_t(lev) * P * k_hidden, 1, col, stream);
    }
    mask_ops::add_inplace_f32(memory, sp_mixed, std::size_t(total_tokens) * k_hidden, stream);
    mask_ops::layer_norm_f32(memory, sl.norm1.gamma, sl.norm1.beta, memory, total_tokens, k_hidden, 1e-5f,
                             stream);
    run_linear(sl.lin1, memory, total_tokens, mlp, stream);
    run_gelu(mlp, std::size_t(total_tokens) * k_ffn, stream);
    run_linear(sl.lin2, mlp, total_tokens, sp_full, stream);
    mask_ops::add_inplace_f32(memory, sp_full, std::size_t(total_tokens) * k_hidden, stream);
    mask_ops::layer_norm_f32(memory, sl.norm2.gamma, sl.norm2.beta, memory, total_tokens, k_hidden, 1e-5f,
                             stream);
  }

  run_conv(w.lateral[3], memory + std::size_t(3) * P * k_hidden, gh, gw, fused, 1, col, stream);
  for (int i = 0; i < 3; ++i) {
    const int lev = 2 - i;
    run_conv(w.lateral[lev], memory + std::size_t(lev) * P * k_hidden, gh, gw, lat, 1, col, stream);
    mask_ops::add_inplace_f32(fused, lat, std::size_t(P) * k_hidden, stream);
    run_conv(w.fpn_out[i], fused, gh, gw, convtmp, 1, col, stream);
    mask_ops::group_norm_f32(convtmp, w.fpn_gn[i].gamma, w.fpn_gn[i].beta, fused, gh, gw, k_hidden,
                             w.fpn_gn[i].groups, 1e-5f, gn_partial, stream);
    run_gelu(fused, std::size_t(P) * k_hidden, stream);
  }

  run_conv(w.up0_conv, fused, gh, gw, up0, 1, col, stream);
  run_gelu(up0, std::size_t(P) * k_hidden * 4, stream);
  mask_ops::pixel_shuffle2_f32(up0, up0_out, gh, gw, k_hidden, stream);
  run_conv(w.up1_conv, up0_out, gh * 2, gw * 2, up1_buf, 1, col, stream);
  run_gelu(up1_buf, std::size_t(P) * 4 * k_mask_dim * 4, stream);
  mask_ops::pixel_shuffle2_f32(up1_buf, fpn_map, gh * 2, gw * 2, k_mask_dim, stream);

  run_conv(w.stem0, canvas_device, k_canvas, k_canvas, cnn_a, 2, col, stream);
  mask_ops::group_norm_f32(cnn_a, w.stem_gn0.gamma, w.stem_gn0.beta, cnn_a, k_canvas / 2, k_canvas / 2, 128,
                           w.stem_gn0.groups, 1e-5f, gn_partial, stream);
  run_gelu(cnn_a, std::size_t(cnn_px) * 128, stream);
  run_conv(w.stem1, cnn_a, k_canvas / 2, k_canvas / 2, cnn_b, 1, col, stream);
  mask_ops::group_norm_f32(cnn_b, w.stem_gn1.gamma, w.stem_gn1.beta, cnn_b, k_canvas / 2, k_canvas / 2,
                           k_mask_dim, w.stem_gn1.groups, 1e-5f, gn_partial, stream);
  run_gelu(cnn_b, std::size_t(cnn_px) * k_mask_dim, stream);

  const float* fpn_final = fpn_map;
  if (pool_h != fpn_h || pool_w != fpn_w) {
    mask_ops::adaptive_avg_pool_f32(fpn_map, fpn_pool, fpn_h, fpn_w, pool_h, pool_w, k_mask_dim, stream);
    fpn_final = fpn_pool;
  }
  if (pool_h != dst_h || pool_w != dst_w) {
    mask_ops::bilinear_resize_f32(fpn_final, fpn_dst, pool_h, pool_w, dst_h, dst_w, k_mask_dim, stream);
    fpn_final = fpn_dst;
  }
  run_conv(w.fpn_proj, fpn_final, dst_h, dst_w, smooth_in, 1, col, stream);
  mask_ops::group_norm_f32(smooth_in, w.smooth_gn.gamma, w.smooth_gn.beta, smooth_in, dst_h, dst_w, k_mask_dim,
                           w.smooth_gn.groups, 1e-5f, gn_partial, stream);
  run_gelu(smooth_in, std::size_t(dst_h) * dst_w * k_mask_dim, stream);
  run_conv(w.smooth_conv, smooth_in, dst_h, dst_w, smooth_out, 1, col, stream);
  mask_ops::bilinear_resize_f32(smooth_out, pixel_feature, dst_h, dst_w, dst_h * 2, dst_w * 2, k_mask_dim,
                                stream);
  run_conv(w.s2up_conv, smooth_out, dst_h, dst_w, s2_conv, 1, col, stream);
  mask_ops::pixel_shuffle2_f32(s2_conv, s2_shuffled, dst_h, dst_w, k_mask_dim, stream);
  mask_ops::add_inplace_f32(pixel_feature, s2_shuffled, std::size_t(s2_px) * k_mask_dim, stream);
  linear::sgemm_rm(false, true, s2_px, k_mask_dim, k_mask_dim, 1.0f, cnn_b, k_mask_dim, w.cnn_proj.w,
                   k_mask_dim, 1.0f, pixel_feature, k_mask_dim, false, nullptr, 0, stream);

  w.uploader.upload(t_seg_dev, t_seg_host, std::size_t(Q) * w.llm_dim * sizeof(float), stream);
  std::vector<float> boxfeat_h(std::size_t(Q) * 256);
  std::vector<float> refs_h(std::size_t(Q) * 4);
  for (int q = 0; q < Q; ++q) {
    const float x1 = boxes_host[q * 4 + 0];
    const float y1 = boxes_host[q * 4 + 1];
    const float x2 = boxes_host[q * 4 + 2];
    const float y2 = boxes_host[q * 4 + 3];
    const float bw = x2 - x1;
    const float bh = y2 - y1;
    const float width = 0.2f * std::log(bw) + 0.5f;
    const float height = 0.2f * std::log(bh) + 0.5f;
    const float vals[4] = {x1, y1, width, height};
    float* dst = boxfeat_h.data() + std::size_t(q) * 256;
    for (int vi = 0; vi < 4; ++vi) {
      float* f = dst + vi * 64;
      for (int k = 0; k < 32; ++k) {
        const float phase = 6.28318530717958647692f * vals[vi] * std::ldexp(1.0f, k);
        f[k] = std::sin(phase);
        f[32 + k] = std::cos(phase);
      }
    }
    refs_h[q * 4 + 0] = (x1 + x2) * 0.5f;
    refs_h[q * 4 + 1] = (y1 + y2) * 0.5f;
    refs_h[q * 4 + 2] = bw;
    refs_h[q * 4 + 3] = bh;
  }
  w.uploader.upload(boxfeat_dev, boxfeat_h.data(), boxfeat_h.size() * sizeof(float), stream);
  w.uploader.upload(refs_dev, refs_h.data(), refs_h.size() * sizeof(float), stream);
  run_linear_gn(w.content_proj, w.content_norm, t_seg_dev, Q, content, stream);

  run_linear(w.box0, boxfeat_dev, Q, qb0, stream);
  run_gelu(qb0, std::size_t(Q) * k_hidden, stream);
  run_linear_gn(w.box2, w.position_norm, qb0, Q, position, stream);


  for (int base = 0; base < Q; base += k_chunk) {
    const int n = std::min(k_chunk, Q - base);
    WEV_CUDA(cudaMemcpyAsync(chunk_target, content + std::size_t(base) * k_hidden,
                             std::size_t(n) * k_hidden * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    const float* qpos = position + std::size_t(base) * k_hidden;
    for (int l = 0; l < 6; ++l) {
      const DecoderLayer& d = w.decoder[l];
      WEV_CUDA(cudaMemcpyAsync(chunk_qk, chunk_target, std::size_t(n) * k_hidden * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
      mask_ops::add_inplace_f32(chunk_qk, qpos, std::size_t(n) * k_hidden, stream);
      run_linear(d.q, chunk_qk, n, chunk_q, stream);
      run_linear(d.k, chunk_qk, n, chunk_k, stream);
      run_linear(d.v, chunk_target, n, chunk_v, stream);
      mask_ops::self_attn_f32(chunk_q, chunk_k, chunk_v, chunk_attn, n, k_heads, k_head_dim, stream);
      run_linear(d.out, chunk_attn, n, chunk_tmp, stream);
      mask_ops::add_inplace_f32(chunk_target, chunk_tmp, std::size_t(n) * k_hidden, stream);
      mask_ops::layer_norm_f32(chunk_target, d.norm1.gamma, d.norm1.beta, chunk_target, n, k_hidden, 1e-5f,
                               stream);

      WEV_CUDA(cudaMemcpyAsync(chunk_qk, chunk_target, std::size_t(n) * k_hidden * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
      mask_ops::add_inplace_f32(chunk_qk, qpos, std::size_t(n) * k_hidden, stream);
      run_linear(d.value_proj, memory, total_tokens, value_buf, stream);
      run_linear(d.sampling_offsets, chunk_qk, n, chunk_off, stream);
      run_linear(d.attention_weights, chunk_qk, n, chunk_wt, stream);
      mask_ops::softmax_rows_f32(chunk_wt, n * k_heads, 16, stream);
      mask_ops::deformable_attn_f32(value_buf, chunk_off, chunk_wt, refs_dev + std::size_t(base) * 4,
                                    chunk_cross, n, k_hidden, k_heads, k_head_dim, k_levels, gh, gw, stream);
      run_linear(d.output_proj, chunk_cross, n, chunk_tmp, stream);
      mask_ops::add_inplace_f32(chunk_target, chunk_tmp, std::size_t(n) * k_hidden, stream);
      mask_ops::layer_norm_f32(chunk_target, d.norm2.gamma, d.norm2.beta, chunk_target, n, k_hidden, 1e-5f,
                               stream);

      run_linear(d.lin1, chunk_target, n, chunk_mlp, stream);
      run_gelu(chunk_mlp, std::size_t(n) * k_ffn, stream);
      run_linear(d.lin2, chunk_mlp, n, chunk_tmp, stream);
      mask_ops::add_inplace_f32(chunk_target, chunk_tmp, std::size_t(n) * k_hidden, stream);
      mask_ops::layer_norm_f32(chunk_target, d.norm3.gamma, d.norm3.beta, chunk_target, n, k_hidden, 1e-5f,
                               stream);
    }
    WEV_CUDA(cudaMemcpyAsync(queries + std::size_t(base) * k_hidden, chunk_target,
                             std::size_t(n) * k_hidden * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  run_linear(w.mask_kernel0, queries, Q, qtmp, stream);
  run_gelu(qtmp, std::size_t(Q) * k_hidden, stream);
  run_linear(w.mask_kernel2, qtmp, Q, params, stream);

  run_project(w.semantic, w.semantic_gn, pixel_feature, 512, 512, semantic_s2, col, gn_partial, stream);
  mask_ops::bilinear_resize_f32(semantic_s2, semantic_s4, 512, 512, 256, 256, k_alpha, stream);
  mask_ops::bilinear_resize_f32(semantic_s2, semantic_s1, 512, 512, 1024, 1024, k_alpha, stream);

  {
    mask_ops::bilinear_resize_f32(canvas_device, img4, 1024, 1024, 256, 256, 3, stream);
    mask_ops::bilinear_resize_f32(canvas_device, img2, 1024, 1024, 512, 512, 3, stream);
    run_project(w.rgb_s4, w.rgb_gn4, img4, 256, 256, rgb4, col, gn_partial, stream);
    run_project(w.rgb_s2, w.rgb_gn2, img2, 512, 512, rgb2, col, gn_partial, stream);
  }
  run_project(w.rgb_s1, w.rgb_gn1, canvas_device, 1024, 1024, rgb1, col, gn_partial, stream);

  run_linear(w.query_s4, queries, Q, aff4, stream);
  run_linear(w.query_s2, queries, Q, aff2, stream);
  run_linear(w.query_s1, queries, Q, aff1, stream);





  std::vector<float> out;
  if (logits_mode)
    out.resize(std::size_t(Q) * s1_px);
  else
    out.resize(std::size_t(Q) * out_h * out_w);

  for (int q = 0; q < Q; ++q) {
    const float* pq = params + std::size_t(q) * (k_mask_dim + 1);
    mask_ops::mask_params_reduce_f32(pixel_feature, pq, pq + k_mask_dim, coarse_s2, s2_px_a, k_mask_dim, stream);

    mask_ops::bilinear_resize_f32(coarse_s2, coarse4, 512, 512, 256, 256, 1, stream);
    run_project(w.coarse_s4, w.coarse_gn4, coarse4, 256, 256, s4_cproj, col, gn_partial, stream);
    {
      const float* ins[3] = {semantic_s4, rgb4, s4_cproj};
      run_fuse(w.fuse_s4, ins, 3, 256, 256, s4_feat, stream);
    }
    condition_query(s4_feat, aff4, q, s4_px, stream);
    run_block(w.blocks_s4[0], s4_feat, s4_tmpA, s4_tmpB, 256, 256, col, gn_partial, stream);
    run_block(w.blocks_s4[1], s4_feat, s4_tmpA, s4_tmpB, 256, 256, col, gn_partial, stream);
    conv1x1_accum(w.output_s4, s4_feat, coarse4, logits4, s4_px, stream);

    mask_ops::bilinear_resize_f32(logits4, tmp_logits2, 256, 256, 512, 512, 1, stream);
    mask_ops::sigmoid_inplace_f32(tmp_logits2, std::size_t(s2_px_a), stream);
    run_project(w.previous_s2, w.previous_gn2, tmp_logits2, 512, 512, s2_prevproj, col, gn_partial, stream);
    mask_ops::conv_transpose4s2_f32(s4_feat, w.up_s4_to_s2, s2_up, 256, 256, k_alpha, stream);
    run_project(w.coarse_s2, w.coarse_gn2, coarse_s2, 512, 512, s2_cproj, col, gn_partial, stream);
    {
      const float* ins[5] = {s2_up, semantic_s2, rgb2, s2_cproj, s2_prevproj};
      run_fuse(w.fuse_s2, ins, 5, 512, 512, s2_feat, stream);
    }
    condition_query(s2_feat, aff2, q, s2_px_a, stream);
    run_block(w.blocks_s2[0], s2_feat, s2_up, s2_cproj, 512, 512, col, gn_partial, stream);
    run_block(w.blocks_s2[1], s2_feat, s2_up, s2_cproj, 512, 512, col, gn_partial, stream);
    conv1x1_accum(w.output_s2, s2_feat, coarse_s2, logits2, s2_px_a, stream);

    mask_ops::bilinear_resize_f32(logits2, prev1, 512, 512, 1024, 1024, 1, stream);
    WEV_CUDA(cudaMemcpyAsync(sig1, prev1, std::size_t(s1_px) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    mask_ops::sigmoid_inplace_f32(sig1, std::size_t(s1_px), stream);
    run_project(w.previous_s1, w.previous_gn1, sig1, 1024, 1024, s1_c, col, gn_partial, stream);
    mask_ops::conv_transpose4s2_f32(s2_feat, w.up_s2_to_s1, s1_b, 512, 512, k_alpha, stream);
    {
      const float* ins[4] = {s1_b, semantic_s1, rgb1, s1_c};
      run_fuse(w.fuse_s1, ins, 4, 1024, 1024, s1_feat, stream);
    }
    condition_query(s1_feat, aff1, q, s1_px, stream);
    run_block(w.blocks_s1[0], s1_feat, s1_b, s1_c, 1024, 1024, col, gn_partial, stream);
    run_block(w.blocks_s1[1], s1_feat, s1_b, s1_c, 1024, 1024, col, gn_partial, stream);
    conv1x1_accum(w.output_s1, s1_feat, prev1, final_l, s1_px, stream);

    if (logits_mode) {
      w.uploader.download(out.data() + std::size_t(q) * s1_px, final_l, std::size_t(s1_px) * sizeof(float), stream);
    } else {
      mask_ops::sigmoid_resize_f32(final_l, mask_dev, 1024, out_h, out_w, stream);
      const std::size_t pixels = std::size_t(out_h) * out_w;
      w.uploader.download(out.data() + std::size_t(q) * pixels, mask_dev, pixels * sizeof(float), stream);
    }
  }
  drain.dismiss();
  return out;
}

std::vector<float> MaskDecoder::forward(const float* canvas_device, const float* const* premerge_device, int grid_h,
                                        int grid_w, const float* t_seg_host, const float* boxes_host, int Q,
                                        int out_h, int out_w, cudaStream_t stream) {
  return forward(canvas_device, premerge_device, grid_h, grid_w, t_seg_host, boxes_host, Q, out_h, out_w,
                 stream, Output::masks);
}

std::vector<float> MaskDecoder::forward(const float* canvas_device, const float* const* premerge_device, int grid_h,
                                        int grid_w, const float* t_seg_host, const float* boxes_host, int Q,
                                        int out_h, int out_w, cudaStream_t stream, Output output) {
  if (Q <= 0) return {};
  return decode_impl(canvas_device, premerge_device, grid_h, grid_w, t_seg_host, boxes_host, Q, out_h, out_w,
                     output == Output::logits, stream);
}

}  // namespace tela::models::wevisone
