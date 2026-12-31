#include "models/moss_image/text.h"

#include "kernels/attn/gqa_prefill.h"
#include "kernels/linear/linear.h"
#include "models/moss_image/config.h"
#include "models/moss_image/device.h"
#include "models/moss_image/kernels/moss_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::moss_image {
namespace {

using bf16 = __nv_bfloat16;

struct WeightI8 {
  linear::Weight view;
};

std::string layer_key(int i, std::string_view suffix) {
  std::string out = "model.language_model.layers." + std::to_string(i) + ".";
  out.append(suffix);
  return out;
}

std::string scale_key(std::string_view weight_name) {
  std::string out(weight_name);
  constexpr std::string_view kWeight = ".weight";
  if (out.ends_with(kWeight)) out.resize(out.size() - kWeight.size());
  out.append(".weight_scale");
  return out;
}

struct LayerW {
  bf16* input_norm = nullptr;
  bf16* post_norm = nullptr;
  WeightI8 gate_proj;
  WeightI8 up_proj;
  WeightI8 down_proj;
  bool full_attention = false;

  // linear attention
  bf16* conv_w = nullptr;
  bf16* in_a_w = nullptr;
  bf16* in_b_w = nullptr;
  float* a_log = nullptr;
  float* dt_bias = nullptr;
  bf16* gated_norm_w = nullptr;
  WeightI8 in_qkv;
  WeightI8 in_z;
  WeightI8 out_proj;

  // full attention
  bf16* q_norm = nullptr;
  bf16* k_norm = nullptr;
  WeightI8 q_proj;
  WeightI8 k_proj;
  WeightI8 v_proj;
  WeightI8 o_proj;
};

}  // namespace

std::string trim_prompt_whitespace(std::string_view prompt) {
  std::size_t begin = 0;
  std::size_t end = prompt.size();
  const auto is_space = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
  };
  while (begin < end && is_space(static_cast<unsigned char>(prompt[begin]))) ++begin;
  while (end > begin && is_space(static_cast<unsigned char>(prompt[end - 1]))) --end;
  return std::string(prompt.substr(begin, end - begin));
}

std::string format_moss_prompt(std::string_view prompt) {
  std::string out = "<|im_start|>user\n";
  out.append(trim_prompt_whitespace(prompt));
  out.append("<|im_end|>\n<|im_start|>assistant\n<think>\n");
  return out;
}

struct TextEncoder::Impl {
  std::shared_ptr<const Safetensors> st;
  DevBuffer arena_buf;
  BumpArena arena;
  int scratch_seq = 0;

  DevBuffer x, y, proj, z, mixed, conv, up, gate, k_buf, v_buf, a_buf, b_buf, g_buf, cos_buf, sin_buf, coded;

  std::array<float, 256 * 256> basis{};

  explicit Impl(std::shared_ptr<const Safetensors> checkpoint) : st(std::move(checkpoint)) {
    if (!st) throw std::invalid_argument("moss_image: text encoder checkpoint is null");
    arena_buf.allocate(256u * 1024u * 1024u, "text layer arena");
    arena.reset(static_cast<std::byte*>(arena_buf.raw()), arena_buf.bytes());

    float h4[4][4];
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) h4[i][j] = 1.f - (j == 3 - i ? 2.f : 0.f);
    float h16[16][16];
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b)
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 4; ++j) h16[a * 4 + i][b * 4 + j] = h4[a][b] * h4[i][j];
    for (int a = 0; a < 16; ++a)
      for (int b = 0; b < 16; ++b)
        for (int i = 0; i < 16; ++i)
          for (int j = 0; j < 16; ++j)
            basis[static_cast<std::size_t>(a * 16 + i) * 256 + static_cast<std::size_t>(b * 16 + j)] =
                h16[a][b] * h16[i][j] * 0.0625f;
  }

  void ensure_scratch(int seq) {
    if (seq <= scratch_seq) return;
    const std::size_t s = static_cast<std::size_t>(seq);
    const std::size_t h = k_text_hidden;
    const std::size_t qkv = k_text_linear_qkv_dim;
    const std::size_t ffn = k_text_ffn;
    x.allocate(s * h * sizeof(bf16), "text x");
    y.allocate(s * h * sizeof(bf16), "text y");
    proj.allocate(s * h * sizeof(bf16), "text proj");
    z.allocate(s * h * sizeof(bf16), "text z");
    mixed.allocate(s * qkv * sizeof(bf16), "text mixed");
    conv.allocate(s * qkv * sizeof(bf16), "text conv");
    up.allocate(s * ffn * sizeof(bf16), "text up");
    gate.allocate(s * ffn * sizeof(bf16), "text gate");
    k_buf.allocate(s * k_text_kv_heads * k_text_head_dim * sizeof(bf16), "text k");
    v_buf.allocate(s * k_text_kv_heads * k_text_head_dim * sizeof(bf16), "text v");
    a_buf.allocate(s * k_text_linear_value_heads * sizeof(bf16), "text a");
    b_buf.allocate(s * k_text_linear_value_heads * sizeof(bf16), "text b");
    g_buf.allocate(s * k_text_linear_value_heads * sizeof(float), "text g");
    cos_buf.allocate(s * k_text_rotary_dim * sizeof(bf16), "text cos");
    sin_buf.allocate(s * k_text_rotary_dim * sizeof(bf16), "text sin");
    const std::size_t c0 = linear::int8::coded_bytes(linear::Input::plain, seq, k_text_hidden);
    const std::size_t c1 = linear::int8::coded_bytes(linear::Input::plain, seq, k_text_linear_qkv_dim);
    const std::size_t c2 = linear::int8::coded_bytes(linear::Input::plain, seq, k_text_ffn);
    coded.allocate(std::max(c0, std::max(c1, c2)), "text coded");
    scratch_seq = seq;
  }

  bf16* load_bf16(const std::string& name, cudaStream_t stream) {
    const TensorView& v = st->at(name);
    auto* p = arena.alloc<bf16>(v.bytes / sizeof(bf16));
    upload_tensor(*st, name, p, stream);
    return p;
  }

  float* load_f32(const std::string& name, cudaStream_t stream) {
    const TensorView& v = st->at(name);
    auto* p = arena.alloc<float>(v.bytes / sizeof(float));
    upload_tensor(*st, name, p, stream);
    return p;
  }

  bf16* load_f32_as_bf16(const std::string& name, cudaStream_t stream) {
    const TensorView& v = st->at(name);
    const std::size_t count = v.bytes / sizeof(float);
    auto* src = reinterpret_cast<const float*>(v.data);
    std::vector<bf16> host(count);
    for (std::size_t i = 0; i < count; ++i) host[i] = __float2bfloat16(src[i]);
    auto* p = arena.alloc<bf16>(count);
    check_cuda(cudaMemcpyAsync(p, host.data(), count * sizeof(bf16), cudaMemcpyHostToDevice, stream),
               "f32->bf16 upload");
    check_cuda(cudaStreamSynchronize(stream), "f32->bf16 upload sync");
    return p;
  }

  float* load_bf16_as_f32(const std::string& name, cudaStream_t stream) {
    const TensorView& v = st->at(name);
    const std::size_t count = v.bytes / sizeof(bf16);
    auto* src = reinterpret_cast<const bf16*>(v.data);
    std::vector<float> host(count);
    for (std::size_t i = 0; i < count; ++i) host[i] = __bfloat162float(src[i]);
    auto* p = arena.alloc<float>(count);
    check_cuda(cudaMemcpyAsync(p, host.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream),
               "bf16->f32 upload");
    check_cuda(cudaStreamSynchronize(stream), "bf16->f32 upload sync");
    return p;
  }

  WeightI8 load_i8(const std::string& name, int rows, int cols, cudaStream_t stream) {
    const TensorView& v = st->at(name);
    if (v.bytes != std::size_t(rows) * cols) throw std::runtime_error("moss_image: invalid INT8 weight " + name);
    auto* codes = arena.alloc<std::int8_t>(std::size_t(rows) * cols);
    auto* scales = arena.alloc<float>(static_cast<std::size_t>(rows));
    upload_tensor(*st, name, codes, stream);
    upload_tensor(*st, scale_key(name), scales, stream);
    linear::Weight w;
    w.codes = codes;
    w.scale = scales;
    w.rows = rows;
    w.cols = cols;
    return WeightI8{w};
  }

  linear::Coded quantize(const bf16* input, int rows, int cols, cudaStream_t stream) {
    return linear::int8::quantize(linear::Input::plain, input, rows, cols, coded.raw(), stream);
  }

  void embed_rows(const std::vector<std::int32_t>& ids, bf16* out_host) {
    const std::string wname = "model.language_model.embed_tokens.weight";
    const std::string sname = "model.language_model.embed_tokens.weight_scale";
    const TensorView& w = st->at(wname);
    const TensorView& sv = st->at(sname);
    const auto* codes = reinterpret_cast<const std::int8_t*>(w.data);
    const auto* scales = reinterpret_cast<const float*>(sv.data);
    const std::size_t n_scales = sv.bytes / sizeof(float);
    const int seq = static_cast<int>(ids.size());
    std::vector<float> vals(256);
    for (int t = 0; t < seq; ++t) {
      const std::int32_t id = ids[static_cast<std::size_t>(t)];
      if (id < 0 || id >= k_text_vocab) throw std::out_of_range("moss_image: token id out of range");
      const float scale = scales[n_scales == 1 ? 0 : static_cast<std::size_t>(id)];
      const std::int8_t* row = codes + static_cast<std::size_t>(id) * k_text_hidden;
      for (int g = 0; g < k_text_hidden / 256; ++g) {
        for (int i = 0; i < 256; ++i) vals[static_cast<std::size_t>(i)] = static_cast<float>(row[g * 256 + i]) * scale;
        for (int j = 0; j < 256; ++j) {
          float acc = 0.f;
          for (int i = 0; i < 256; ++i)
            acc += vals[static_cast<std::size_t>(i)] * basis[static_cast<std::size_t>(i) * 256 + static_cast<std::size_t>(j)];
          out_host[static_cast<std::size_t>(t) * k_text_hidden + static_cast<std::size_t>(g) * 256 +
                   static_cast<std::size_t>(j)] = __float2bfloat16(acc);
        }
      }
    }
  }

  void make_rope(int seq, std::vector<bf16>& cos_h, std::vector<bf16>& sin_h) {
    constexpr int kHalf = k_text_rotary_dim / 2;
    std::array<float, kHalf> inv{};
    for (int i = 0; i < kHalf; ++i) {
      const double exponent = static_cast<double>(2 * i) / static_cast<double>(k_text_rotary_dim);
      inv[static_cast<std::size_t>(i)] = static_cast<float>(1.0 / std::pow(1e7, exponent));
    }
    cos_h.resize(static_cast<std::size_t>(seq) * k_text_rotary_dim);
    sin_h.resize(static_cast<std::size_t>(seq) * k_text_rotary_dim);
    for (int t = 0; t < seq; ++t) {
      for (int i = 0; i < kHalf; ++i) {
        const float phase = static_cast<float>(t) * inv[static_cast<std::size_t>(i)];
        const bf16 c = __float2bfloat16(std::cos(phase));
        const bf16 s = __float2bfloat16(std::sin(phase));
        for (int rep = 0; rep < 2; ++rep) {
          const std::size_t at = static_cast<std::size_t>(t) * k_text_rotary_dim +
                                 static_cast<std::size_t>(rep * kHalf + i);
          cos_h[at] = c;
          sin_h[at] = s;
        }
      }
    }
  }

  void encode(const std::vector<std::int32_t>& ids, bf16* out, cudaStream_t stream) {
    if (ids.empty()) throw std::invalid_argument("moss_image: empty token sequence");
    const int seq = static_cast<int>(ids.size());
    ensure_scratch(seq);
    bf16* xp = x.data<bf16>();
    bf16* yp = y.data<bf16>();
    bf16* pp = proj.data<bf16>();
    bf16* zp = z.data<bf16>();
    bf16* mxp = mixed.data<bf16>();
    bf16* cvp = conv.data<bf16>();
    bf16* upp = up.data<bf16>();
    bf16* gtp = gate.data<bf16>();
    bf16* kp = k_buf.data<bf16>();
    bf16* vp = v_buf.data<bf16>();
    bf16* ap = a_buf.data<bf16>();
    bf16* bp = b_buf.data<bf16>();
    float* gp = g_buf.data<float>();
    bf16* cosp = cos_buf.data<bf16>();
    bf16* sinp = sin_buf.data<bf16>();

    std::vector<bf16> emb_host(static_cast<std::size_t>(seq) * k_text_hidden);
    embed_rows(ids, emb_host.data());
    check_cuda(cudaMemcpyAsync(xp, emb_host.data(), emb_host.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream),
               "embedding upload");
    check_cuda(cudaStreamSynchronize(stream), "embedding upload sync");

    std::vector<bf16> cos_h, sin_h;
    make_rope(seq, cos_h, sin_h);
    check_cuda(cudaMemcpyAsync(cosp, cos_h.data(), cos_h.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream),
               "text cos upload");
    check_cuda(cudaMemcpyAsync(sinp, sin_h.data(), sin_h.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream),
               "text sin upload");
    check_cuda(cudaStreamSynchronize(stream), "text rope upload sync");

    for (int i = 0; i < k_text_layers; ++i) {
      arena.clear();
      LayerW l{};
      l.full_attention = ((i + 1) % 4) == 0;
      l.input_norm = load_bf16(layer_key(i, "input_layernorm.weight"), stream);
      l.post_norm = load_bf16(layer_key(i, "post_attention_layernorm.weight"), stream);
      l.gate_proj = load_i8(layer_key(i, "mlp.gate_proj.weight"), k_text_ffn, k_text_hidden, stream);
      l.up_proj = load_i8(layer_key(i, "mlp.up_proj.weight"), k_text_ffn, k_text_hidden, stream);
      l.down_proj = load_i8(layer_key(i, "mlp.down_proj.weight"), k_text_hidden, k_text_ffn, stream);
      if (l.full_attention) {
        l.q_norm = load_bf16(layer_key(i, "self_attn.q_norm.weight"), stream);
        l.k_norm = load_bf16(layer_key(i, "self_attn.k_norm.weight"), stream);
        l.q_proj = load_i8(layer_key(i, "self_attn.q_proj.weight"), 2 * k_text_heads * k_text_head_dim,
                           k_text_hidden, stream);
        l.k_proj =
            load_i8(layer_key(i, "self_attn.k_proj.weight"), k_text_kv_heads * k_text_head_dim, k_text_hidden, stream);
        l.v_proj =
            load_i8(layer_key(i, "self_attn.v_proj.weight"), k_text_kv_heads * k_text_head_dim, k_text_hidden, stream);
        l.o_proj = load_i8(layer_key(i, "self_attn.o_proj.weight"), k_text_hidden, k_text_hidden, stream);
      } else {
        l.conv_w = load_bf16(layer_key(i, "linear_attn.conv1d.weight"), stream);
        l.in_a_w = load_bf16(layer_key(i, "linear_attn.in_proj_a.weight"), stream);
        l.in_b_w = load_bf16(layer_key(i, "linear_attn.in_proj_b.weight"), stream);
        l.a_log = load_f32(layer_key(i, "linear_attn.A_log"), stream);
        l.dt_bias = load_bf16_as_f32(layer_key(i, "linear_attn.dt_bias"), stream);
        l.gated_norm_w = load_f32_as_bf16(layer_key(i, "linear_attn.norm.weight"), stream);
        l.in_qkv = load_i8(layer_key(i, "linear_attn.in_proj_qkv.weight"), k_text_linear_qkv_dim, k_text_hidden,
                           stream);
        l.in_z = load_i8(layer_key(i, "linear_attn.in_proj_z.weight"), k_text_hidden, k_text_hidden, stream);
        l.out_proj = load_i8(layer_key(i, "linear_attn.out_proj.weight"), k_text_hidden, k_text_hidden, stream);
      }

      kern::rms_norm_qwen(xp, l.input_norm, yp, seq, k_text_hidden, k_text_eps, stream);
      if (l.full_attention) {
        linear::Coded c = quantize(yp, seq, k_text_hidden, stream);
        linear::int8::multiply(c, l.q_proj.view, mxp, stream);
        linear::int8::multiply(c, l.k_proj.view, kp, stream);
        linear::int8::multiply(c, l.v_proj.view, vp, stream);
        kern::qwen_split_qgate(mxp, zp, pp, seq, k_text_heads, stream);
        kern::qwen_norm_rope_256(zp, l.q_norm, cosp, sinp, seq, k_text_heads, k_text_eps, stream);
        kern::qwen_norm_rope_256(kp, l.k_norm, cosp, sinp, seq, k_text_kv_heads, k_text_eps, stream);
        tela::kernels::GqaPrefill gp_args;
        gp_args.q = zp;
        gp_args.k = kp;
        gp_args.v = vp;
        gp_args.out = yp;
        gp_args.tokens = seq;
        gp_args.kv_len = seq;
        gp_args.pos0 = 0;
        gp_args.q_heads = k_text_heads;
        gp_args.kv_heads = k_text_kv_heads;
        gp_args.head_dim = k_text_head_dim;
        gp_args.attn_scale = 1.f / std::sqrt(static_cast<float>(k_text_head_dim));
        gp_args.causal = true;
        gp_args.window_size = 0;
        gp_args.softcap = 0.f;
        tela::kernels::gqa_prefill(gp_args, stream);
        kern::qwen_gate_mul(yp, pp, static_cast<std::size_t>(seq) * k_text_hidden, stream);
        linear::Coded co = quantize(yp, seq, k_text_hidden, stream);
        linear::int8::multiply(co, l.o_proj.view, pp, stream);
        kern::residual_add(xp, pp, static_cast<std::size_t>(seq) * k_text_hidden, stream);
      } else {
        linear::Coded cqvk = quantize(yp, seq, k_text_hidden, stream);
        linear::int8::multiply(cqvk, l.in_qkv.view, mxp, stream);
        linear::int8::multiply(cqvk, l.in_z.view, zp, stream);
        bf16_linear(yp, l.in_a_w, nullptr, ap, seq, k_text_linear_value_heads, k_text_hidden, stream);
        bf16_linear(yp, l.in_b_w, nullptr, bp, seq, k_text_linear_value_heads, k_text_hidden, stream);
        kern::conv1d_silu(mxp, l.conv_w, cvp, seq, k_text_linear_qkv_dim, stream);
        kern::qwen_gate_g(ap, l.dt_bias, l.a_log, gp, seq, stream);
        kern::delta_recurrent(cvp, bp, gp, pp, seq, stream);
        kern::rms_norm_gated(pp, zp, l.gated_norm_w, pp, seq * k_text_linear_value_heads, k_text_linear_key_dim,
                             k_text_eps, stream);
        linear::Coded co = quantize(pp, seq, k_text_hidden, stream);
        linear::int8::multiply(co, l.out_proj.view, yp, stream);
        kern::residual_add(xp, yp, static_cast<std::size_t>(seq) * k_text_hidden, stream);
      }

      kern::rms_norm_qwen(xp, l.post_norm, yp, seq, k_text_hidden, k_text_eps, stream);
      linear::Coded cm = quantize(yp, seq, k_text_hidden, stream);
      linear::int8::multiply(cm, l.gate_proj.view, upp, stream);
      linear::int8::multiply(cm, l.up_proj.view, gtp, stream);
      kern::silu_mul_bf16(upp, gtp, upp, static_cast<std::size_t>(seq) * k_text_ffn, stream);
      linear::Coded cd = quantize(upp, seq, k_text_ffn, stream);
      linear::int8::multiply(cd, l.down_proj.view, pp, stream);
      kern::residual_add(xp, pp, static_cast<std::size_t>(seq) * k_text_hidden, stream);
    }

    arena.clear();
    bf16* const final_norm = load_bf16("model.language_model.norm.weight", stream);
    kern::rms_norm_qwen(xp, final_norm, out, seq, k_text_hidden, k_text_eps, stream);
  }
};

TextEncoder::TextEncoder(std::shared_ptr<const Safetensors> checkpoint)
    : impl_(std::make_unique<Impl>(std::move(checkpoint))) {}
TextEncoder::~TextEncoder() = default;
void TextEncoder::release_vram() noexcept { impl_.reset(); }
void TextEncoder::encode(const std::vector<std::int32_t>& ids, __nv_bfloat16* out, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("moss_image: text encoder released");
  impl_->encode(ids, out, stream);
}

}  // namespace tela::models::moss_image
