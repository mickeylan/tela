#include "models/qwen_image21/dit.h"

#include "kernels/linear/linear.h"
#include "models/qwen_image21/checkpoint.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/kernels/qwen_image21_kernels.h"
#include "models/qwen_image21/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

using bf16 = __nv_bfloat16;

struct WeightI8 {
  linear::Weight view;
};

struct LayerW {
  bf16* q_norm = nullptr;
  bf16* k_norm = nullptr;
  WeightI8 q;
  WeightI8 k;
  WeightI8 v;
  WeightI8 o;
  WeightI8 gate_up;
  WeightI8 out;
};

std::string scale_key(std::string_view weight_name) {
  std::string out(weight_name);
  constexpr std::string_view kWeight = ".weight";
  if (out.ends_with(kWeight)) out.resize(out.size() - kWeight.size());
  out.append(".weight_scale");
  return out;
}

}

struct Dit::Impl {
  DevBuffer weights_;
  BumpArena arena_;
  bool loaded_ = false;

  bf16* img_in_w_ = nullptr;
  bf16* modulation_w_ = nullptr;
  bf16* norm_out_w_ = nullptr;
  bf16* proj_out_w_ = nullptr;
  bf16* time1_w_ = nullptr;
  bf16* time2_w_ = nullptr;
  bf16* in_layer_w_ = nullptr;
  bf16* out_layer_w_ = nullptr;
  bf16* text_norm_w_ = nullptr;
  std::vector<LayerW> layers_;

  int scratch_tokens_ = 0;
  DevBuffer x_, y_, q_, k_, v_, attn_, proj_, up_, situ_, ffn_, embed_, coded_, ref_;
  DevBuffer tfeat_, time0_, temb_, mod_in_, mods_, scale_;

  bf16* load_bf16(const Safetensors& st, const std::string& name, cudaStream_t stream) {
    const TensorView& v = st.at(name);
    auto* p = arena_.alloc<bf16>(v.bytes / sizeof(bf16));
    upload_tensor(st, name, p, stream);
    return p;
  }

  WeightI8 load_i8(const Safetensors& st, const std::string& name, int rows, int cols, cudaStream_t stream) {
    const TensorView& v = st.at(name);
    if (v.bytes != std::size_t(rows) * cols) throw_schema_error(st, name + " payload size mismatch");
    auto* codes = arena_.alloc<std::int8_t>(std::size_t(rows) * cols);
    auto* scales = arena_.alloc<float>(std::size_t(rows));
    upload_tensor(st, name, codes, stream);
    upload_tensor(st, scale_key(name), scales, stream);
    linear::Weight w;
    w.codes = codes;
    w.scale = scales;
    w.rows = rows;
    w.cols = cols;
    return WeightI8{w};
  }

  void ensure_scratch(int tokens) {
    if (tokens <= 0) throw std::runtime_error("qwen_image21: empty token sequence");
    if (tokens <= scratch_tokens_) return;
    const std::size_t t = static_cast<std::size_t>(tokens);
    x_.allocate(t * k_dit_width * sizeof(bf16), "scratch x");
    y_.allocate(t * k_dit_width * sizeof(bf16), "scratch y");
    q_.allocate(t * k_dit_width * sizeof(bf16), "scratch q");
    k_.allocate(t * k_dit_width * sizeof(bf16), "scratch k");
    v_.allocate(t * k_dit_width * sizeof(bf16), "scratch v");
    attn_.allocate(t * k_dit_width * sizeof(bf16), "scratch attn");
    proj_.allocate(t * k_dit_width * sizeof(bf16), "scratch proj");
    up_.allocate(t * 2 * k_dit_ffn * sizeof(bf16), "scratch gate_up");
    situ_.allocate(t * k_dit_ffn * sizeof(bf16), "scratch swiglu");
    ffn_.allocate(t * k_dit_width * sizeof(bf16), "scratch ffn");
    embed_.allocate(t * k_latent_channels * sizeof(bf16), "scratch embed");
    ref_.allocate(t * k_latent_channels * sizeof(float), "scratch ref latent");
    const std::size_t coded_a = linear::int8::coded_bytes(linear::Input::plain, tokens, k_dit_width);
    const std::size_t coded_b = linear::int8::coded_bytes(linear::Input::plain, tokens, k_dit_ffn);
    coded_.allocate(coded_a > coded_b ? coded_a : coded_b, "scratch coded");
    scratch_tokens_ = tokens;
  }

  void int8_linear(const bf16* input, const WeightI8& w, bf16* output, int rows, cudaStream_t stream) {
    const linear::Coded coded =
        linear::int8::quantize(linear::Input::plain, input, rows, w.view.cols, coded_.raw(), stream);
    linear::int8::multiply(coded, w.view, output, stream);
  }
};

Dit::Dit() : impl_(std::make_unique<Impl>()) {}
Dit::~Dit() = default;
bool Dit::loaded() const noexcept { return impl_ && impl_->loaded_; }

void Dit::load(const Safetensors& st, cudaStream_t stream) {
  Impl& m = *impl_;
  if (m.loaded_) throw std::runtime_error("qwen_image21: DiT already loaded");
  validate_dit(st);

  std::size_t payload = 0;
  for (const std::string& name : st.names()) {
    if (name.ends_with(".comfy_quant")) continue;
    payload += align_up(st.at(name).bytes, 256);
  }
  std::size_t free_bytes = 0, total_bytes = 0;
  check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "query free memory");
  if (payload + (std::size_t(768) << 20) > free_bytes) {
    throw std::runtime_error("qwen_image21: not enough free VRAM for DiT weights (" +
                             std::to_string(payload >> 20) + " MiB needed, " + std::to_string(free_bytes >> 20) +
                             " MiB free)");
  }
  m.weights_.allocate(payload, "DiT weights");
  m.arena_.reset(static_cast<std::byte*>(m.weights_.raw()), m.weights_.bytes());

  m.img_in_w_ = m.load_bf16(st, "img_in.weight", stream);
  m.modulation_w_ = m.load_bf16(st, "modulation.1.weight", stream);
  m.norm_out_w_ = m.load_bf16(st, "norm_out.linear.weight", stream);
  m.proj_out_w_ = m.load_bf16(st, "proj_out.weight", stream);
  m.time1_w_ = m.load_bf16(st, "time_text_embed.timestep_embedder.linear_1.weight", stream);
  m.time2_w_ = m.load_bf16(st, "time_text_embed.timestep_embedder.linear_2.weight", stream);
  m.in_layer_w_ = m.load_bf16(st, "txt_in.in_layer.weight", stream);
  m.out_layer_w_ = m.load_bf16(st, "txt_in.out_layer.weight", stream);
  m.text_norm_w_ = m.load_bf16(st, "txt_in.text_norm.weight", stream);

  m.layers_.resize(k_dit_layers);
  for (int i = 0; i < k_dit_layers; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i);
    LayerW& l = m.layers_[static_cast<std::size_t>(i)];
    l.q_norm = m.load_bf16(st, p + ".attn.norm_q.weight", stream);
    l.k_norm = m.load_bf16(st, p + ".attn.norm_k.weight", stream);
    l.q = m.load_i8(st, p + ".attn.to_q.weight", k_dit_width, k_dit_width, stream);
    l.k = m.load_i8(st, p + ".attn.to_k.weight", k_dit_width, k_dit_width, stream);
    l.v = m.load_i8(st, p + ".attn.to_v.weight", k_dit_width, k_dit_width, stream);
    l.o = m.load_i8(st, p + ".attn.to_out.0.weight", k_dit_width, k_dit_width, stream);
    l.gate_up = m.load_i8(st, p + ".img_mlp.gate_up.weight", 2 * k_dit_ffn, k_dit_width, stream);
    l.out = m.load_i8(st, p + ".img_mlp.out.weight", k_dit_width, k_dit_ffn, stream);
  }

  m.tfeat_.allocate(2 * k_timestep_dim * sizeof(bf16));
  m.time0_.allocate(2 * k_dit_width * sizeof(bf16));
  m.temb_.allocate(2 * k_dit_width * sizeof(bf16));
  m.mod_in_.allocate(2 * k_dit_width * sizeof(bf16));
  m.mods_.allocate(2 * 4 * k_dit_width * sizeof(bf16));
  m.scale_.allocate(k_dit_width * sizeof(bf16));
  m.loaded_ = true;
}

void Dit::prepare(const bf16* context, int n_text, int h, int w, PreparedContext& out, cudaStream_t stream) {
  Impl& m = *impl_;
  if (!m.loaded_) throw std::runtime_error("qwen_image21: DiT is not loaded");
  if (!context || n_text <= 0 || h <= 0 || w <= 0)
    throw std::invalid_argument("qwen_image21: invalid prepare shape");
  out.reset();
  out.n_text = n_text;
  out.image_tokens = h * w;
  out.tokens = out.image_tokens + n_text;
  out.h = h;
  out.w = w;
  m.ensure_scratch(out.tokens);

  std::vector<float> cos_f, sin_f;
  build_t2i_rope(n_text, h, w, cos_f, sin_f);
  const std::size_t rope_elems = static_cast<std::size_t>(out.tokens) * (k_head_dim / 2);
  out.cos_.allocate(rope_elems * sizeof(float), "prepared cos");
  out.sin_.allocate(rope_elems * sizeof(float), "prepared sin");
  check_cuda(cudaMemcpyAsync(out.cos_.data<float>(), cos_f.data(), rope_elems * sizeof(float),
                             cudaMemcpyHostToDevice, stream),
             "cos upload");
  check_cuda(cudaMemcpyAsync(out.sin_.data<float>(), sin_f.data(), rope_elems * sizeof(float),
                             cudaMemcpyHostToDevice, stream),
             "sin upload");

  out.text_.allocate(static_cast<std::size_t>(n_text) * k_dit_width * sizeof(bf16), "prepared text");
  bf16* const x = m.x_.data<bf16>();
  bf16* const y = m.y_.data<bf16>();
  kern::centered_rms_norm(context, m.text_norm_w_, x, n_text, k_context_dim, k_dit_eps, stream);
  bf16_linear(x, m.in_layer_w_, nullptr, y, n_text, k_dit_width, k_context_dim, stream);
  kern::gelu_tanh_inplace(y, static_cast<std::size_t>(n_text) * k_dit_width, stream);
  bf16_linear(y, m.out_layer_w_, nullptr, x, n_text, k_dit_width, k_dit_width, stream);
  check_cuda(cudaMemcpyAsync(out.text_.data<bf16>(), x, static_cast<std::size_t>(n_text) * k_dit_width * sizeof(bf16),
                             cudaMemcpyDeviceToDevice, stream),
             "prepared text copy");
}

void Dit::prepare_edit(const bf16* context, int n_text, std::span<const RefLatent> refs,
                       std::span<const int> image_slots, int target_h, int target_w, PreparedContext& out,
                       cudaStream_t stream) {
  Impl& m = *impl_;
  if (!m.loaded_) throw std::runtime_error("qwen_image21: DiT is not loaded");
  if (!context || n_text <= 0 || refs.empty() || image_slots.size() > refs.size() || target_h <= 0 ||
      target_w <= 0) {
    throw std::invalid_argument("qwen_image21: invalid prepare_edit arguments");
  }
  std::vector<int> slots;
  slots.reserve(refs.size());
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const int slot = i < image_slots.size() ? image_slots[i] : n_text;
    if (slot < 0 || slot > n_text) throw std::invalid_argument("qwen_image21: image slot out of range");
    if (!slots.empty() && slot < slots.back())
      throw std::invalid_argument("qwen_image21: image slots must be nondecreasing");
    slots.push_back(slot);
  }
  for (const RefLatent& ref : refs) {
    if (ref.h <= 0 || ref.w <= 0 ||
        ref.normalized_chw.size() != std::size_t(k_latent_channels) * ref.h * ref.w) {
      throw std::invalid_argument("qwen_image21: invalid reference latent shape");
    }
  }

  out.reset();
  const int n_refs = static_cast<int>(refs.size());
  std::vector<int> bounds;
  bounds.reserve(static_cast<std::size_t>(n_refs) + 2u);
  bounds.push_back(0);
  for (int slot : slots) bounds.push_back(slot);
  bounds.push_back(n_text);

  struct Part {
    bool is_text = false;
    int source = 0;
    int rows = 0;
    int dst_row = 0;
  };
  std::vector<Part> parts;
  std::vector<Segment> segments;
  std::vector<float> ct, ch, cw;
  std::size_t expected_rows = static_cast<std::size_t>(n_text) +
                              static_cast<std::size_t>(target_h) * target_w;
  for (const RefLatent& ref : refs) expected_rows += std::size_t(ref.h) * ref.w;
  ct.reserve(expected_rows);
  ch.reserve(expected_rows);
  cw.reserve(expected_rows);
  segments.reserve(static_cast<std::size_t>(n_refs) * 2u + 1u);

  int pos = 0;
  int length = 0;
  int dst_row = 0;
  for (int i = 0; i <= n_refs; ++i) {
    const int start = bounds[static_cast<std::size_t>(i)];
    const int end = bounds[static_cast<std::size_t>(i + 1)];
    const int n = end - start;
    if (n > 0) {
      segments.push_back({length, n, 0, length + n, true});
      for (int r0 = 0; r0 < n; ++r0) {
        const float v = static_cast<float>(pos + r0);
        ct.push_back(v);
        ch.push_back(v);
        cw.push_back(v);
      }
      parts.push_back({true, start, n, dst_row});
      dst_row += n;
      pos += n;
      length += n;
    }
    const int seg_start = length;
    const bool is_target = (i == n_refs);
    const int ih = is_target ? target_h : refs[static_cast<std::size_t>(i)].h;
    const int iw = is_target ? target_w : refs[static_cast<std::size_t>(i)].w;
    if (is_target) {
      if (seg_start != dst_row) throw std::runtime_error("qwen_image21: edit prefix layout mismatch");
    } else {
      const int rows = ih * iw;
      parts.push_back({false, i, rows, dst_row});
      dst_row += rows;
    }
    const float h_bias = 0.5f * static_cast<float>((ih & 1) - (target_h & 1));
    const float w_bias = 0.5f * static_cast<float>((iw & 1) - (target_w & 1));
    const float h_center = static_cast<float>(ih - ih / 2);
    const float w_center = static_cast<float>(iw - iw / 2);
    for (int y = 0; y < ih; ++y) {
      const float hy = static_cast<float>(y) - h_center + h_bias;
      for (int x = 0; x < iw; ++x) {
        ct.push_back(static_cast<float>(pos));
        ch.push_back(hy);
        cw.push_back(static_cast<float>(x) - w_center + w_bias);
      }
    }
    pos += std::max(ih, iw);
    length += ih * iw;
    segments.push_back({seg_start, length - seg_start, 0, length, false});
  }
  if (length != static_cast<int>(expected_rows) || dst_row + target_h * target_w != length ||
      static_cast<int>(ct.size()) != length) {
    throw std::runtime_error("qwen_image21: edit sequence layout mismatch");
  }
  int covered = 0;
  for (const Segment& s : segments) {
    if (s.q_len <= 0 || s.q_start != covered || s.kv_start != 0 || s.kv_len != s.q_start + s.q_len) {
      throw std::runtime_error("qwen_image21: invalid edit attention segments");
    }
    covered += s.q_len;
  }
  if (covered != length) throw std::runtime_error("qwen_image21: edit segments do not cover sequence");

  out.n_text = dst_row;
  out.image_tokens = target_h * target_w;
  out.tokens = length;
  out.h = target_h;
  out.w = target_w;
  out.segments_ = std::move(segments);
  m.ensure_scratch(out.tokens);

  std::vector<float> cos_f, sin_f;
  build_rope_from_coords(ct.data(), ch.data(), cw.data(), out.tokens, cos_f, sin_f);
  const std::size_t rope_elems = static_cast<std::size_t>(out.tokens) * (k_head_dim / 2);
  out.cos_.allocate(rope_elems * sizeof(float), "prepared cos");
  out.sin_.allocate(rope_elems * sizeof(float), "prepared sin");
  check_cuda(cudaMemcpyAsync(out.cos_.data<float>(), cos_f.data(), rope_elems * sizeof(float),
                             cudaMemcpyHostToDevice, stream),
             "cos upload");
  check_cuda(cudaMemcpyAsync(out.sin_.data<float>(), sin_f.data(), rope_elems * sizeof(float),
                             cudaMemcpyHostToDevice, stream),
             "sin upload");

  out.text_.allocate(static_cast<std::size_t>(dst_row) * k_dit_width * sizeof(bf16), "prepared edit prefix");
  bf16* const x = m.x_.data<bf16>();
  bf16* const y = m.y_.data<bf16>();
  kern::centered_rms_norm(context, m.text_norm_w_, x, n_text, k_context_dim, k_dit_eps, stream);
  bf16_linear(x, m.in_layer_w_, nullptr, y, n_text, k_dit_width, k_context_dim, stream);
  kern::gelu_tanh_inplace(y, static_cast<std::size_t>(n_text) * k_dit_width, stream);
  bf16_linear(y, m.out_layer_w_, nullptr, x, n_text, k_dit_width, k_dit_width, stream);

  bf16* const prefix = out.text_.data<bf16>();
  for (const Part& part : parts) {
    if (!part.is_text) continue;
    check_cuda(cudaMemcpyAsync(prefix + static_cast<std::size_t>(part.dst_row) * k_dit_width,
                               x + static_cast<std::size_t>(part.source) * k_dit_width,
                               static_cast<std::size_t>(part.rows) * k_dit_width * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, stream),
               "edit text slice copy");
  }
  for (const Part& part : parts) {
    if (part.is_text) continue;
    const RefLatent& ref = refs[static_cast<std::size_t>(part.source)];
    const std::size_t elems = std::size_t(part.rows) * k_latent_channels;
    check_cuda(cudaMemcpyAsync(m.ref_.data<float>(), ref.normalized_chw.data(), elems * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
               "reference latent upload");
    kern::f32_chw_to_bf16_tokens(m.ref_.data<float>(), m.embed_.data<bf16>(), part.rows, k_latent_channels,
                                 stream);
    bf16_linear(m.embed_.data<bf16>(), m.img_in_w_, nullptr,
                prefix + static_cast<std::size_t>(part.dst_row) * k_dit_width, part.rows, k_dit_width,
                k_latent_channels, stream);
  }
}

void Dit::predict(const float* latent_norm_f32, double sigma, const PreparedContext& prep, int skip_layer,
                  float* velocity, cudaStream_t stream) {
  Impl& m = *impl_;
  if (!m.loaded_) throw std::runtime_error("qwen_image21: DiT is not loaded");
  if (!latent_norm_f32 || !velocity || prep.tokens <= 0 || prep.image_tokens <= 0 || prep.n_text <= 0)
    throw std::invalid_argument("qwen_image21: invalid predict arguments");
  m.ensure_scratch(prep.tokens);

  const int n_text = prep.n_text;
  const int image_tokens = prep.image_tokens;
  const int tokens = prep.tokens;

  // Time embedding: reference rounds sigma*1000 and sigma to BF16 and builds
  // two rows [sampled_t, 0].
  const float sigma_f = static_cast<float>(sigma);
  const float tb = flux_sigma_to_timestep(sigma_f);
  const std::vector<float> emb0 = flux_timestep_embedding(tb, k_timestep_dim);
  const std::vector<float> emb1 = flux_timestep_embedding(0.0f, k_timestep_dim);
  std::vector<bf16> embed_b(static_cast<std::size_t>(2) * k_timestep_dim);
  for (int i = 0; i < k_timestep_dim; ++i) {
    embed_b[static_cast<std::size_t>(i)] = __float2bfloat16(emb0[static_cast<std::size_t>(i)]);
    embed_b[static_cast<std::size_t>(k_timestep_dim + i)] =
        __float2bfloat16(emb1[static_cast<std::size_t>(i)]);
  }
  check_cuda(cudaMemcpyAsync(m.tfeat_.data<bf16>(), embed_b.data(), embed_b.size() * sizeof(bf16),
                             cudaMemcpyHostToDevice, stream),
             "time embedding upload");

  bf16* const time0 = m.time0_.data<bf16>();
  bf16* const temb = m.temb_.data<bf16>();
  bf16* const mod_in = m.mod_in_.data<bf16>();
  bf16* const mods = m.mods_.data<bf16>();
  bf16* const last_scale = m.scale_.data<bf16>();
  bf16_linear(m.tfeat_.data<bf16>(), m.time1_w_, nullptr, time0, 2, k_dit_width, k_timestep_dim, stream);
  kern::silu_inplace(time0, static_cast<std::size_t>(2) * k_dit_width, stream);
  bf16_linear(time0, m.time2_w_, nullptr, temb, 2, k_dit_width, k_dit_width, stream);
  kern::silu_copy(temb, mod_in, static_cast<std::size_t>(2) * k_dit_width, stream);
  bf16_linear(mod_in, m.modulation_w_, nullptr, mods, 2, 4 * k_dit_width, k_dit_width, stream);
  kern::tanh_chunk_inplace(mods, 2, 4 * k_dit_width, 1, k_dit_width, stream);
  kern::tanh_chunk_inplace(mods, 2, 4 * k_dit_width, 3, k_dit_width, stream);

  bf16* const x = m.x_.data<bf16>();
  bf16* const y = m.y_.data<bf16>();
  bf16* const q = m.q_.data<bf16>();
  bf16* const k = m.k_.data<bf16>();
  bf16* const v = m.v_.data<bf16>();
  bf16* const attn = m.attn_.data<bf16>();
  bf16* const proj = m.proj_.data<bf16>();
  bf16* const up = m.up_.data<bf16>();
  bf16* const situ = m.situ_.data<bf16>();
  bf16* const ffn = m.ffn_.data<bf16>();

  bf16* const x_img = x + static_cast<std::size_t>(n_text) * k_dit_width;
  bf16* const y_img = y + static_cast<std::size_t>(n_text) * k_dit_width;

  kern::f32_chw_to_bf16_tokens(latent_norm_f32, m.embed_.data<bf16>(), image_tokens, k_latent_channels, stream);
  bf16_linear(m.embed_.data<bf16>(), m.img_in_w_, nullptr, x_img, image_tokens, k_dit_width, k_latent_channels,
              stream);
  check_cuda(cudaMemcpyAsync(x, prep.text(), static_cast<std::size_t>(n_text) * k_dit_width * sizeof(bf16),
                             cudaMemcpyDeviceToDevice, stream),
             "text context copy");

  for (int i = 0; i < k_dit_layers; ++i) {
    if (i == skip_layer) continue;
    const LayerW& l = m.layers_[static_cast<std::size_t>(i)];
    kern::adaln_mod(x, mods, 0, y, tokens, k_dit_width, n_text, k_dit_eps, stream);
    m.int8_linear(y, l.q, q, tokens, stream);
    m.int8_linear(y, l.k, k, tokens, stream);
    m.int8_linear(y, l.v, v, tokens, stream);
    kern::rms_rope_interleaved(q, l.q_norm, prep.cos(), prep.sin(), tokens, k_dit_heads, k_dit_eps, stream);
    kern::rms_rope_interleaved(k, l.k_norm, prep.cos(), prep.sin(), tokens, k_dit_heads, k_dit_eps, stream);
    if (prep.segments_.empty()) {
      kern::attention_d128_segment(q, k, v, attn, 0, n_text, 0, n_text, k_dit_heads, true, stream);
      kern::attention_d128_segment(q, k, v, attn, n_text, image_tokens, 0, tokens, k_dit_heads, false, stream);
    } else {
      for (const Segment& seg : prep.segments_) {
        kern::attention_d128_segment(q, k, v, attn, seg.q_start, seg.q_len, seg.kv_start, seg.kv_len, k_dit_heads,
                                     seg.causal, stream);
      }
    }
    m.int8_linear(attn, l.o, proj, tokens, stream);
    kern::gated_residual_mod(x, proj, mods, 1, tokens, k_dit_width, n_text, stream);
    kern::adaln_mod(x, mods, 2, y, tokens, k_dit_width, n_text, k_dit_eps, stream);
    m.int8_linear(y, l.gate_up, up, tokens, stream);
    kern::swiglu_gate_up(up, situ, tokens, k_dit_ffn, stream);
    m.int8_linear(situ, l.out, ffn, tokens, stream);
    kern::gated_residual_mod(x, ffn, mods, 3, tokens, k_dit_width, n_text, stream);
  }

  bf16_linear(mod_in, m.norm_out_w_, nullptr, last_scale, 1, k_dit_width, k_dit_width, stream);
  kern::adaln_scale(x_img, last_scale, y_img, image_tokens, k_dit_width, k_dit_eps, stream);
  bf16_linear(y_img, m.proj_out_w_, nullptr, m.embed_.data<bf16>(), image_tokens, k_latent_channels, k_dit_width,
              stream);
  kern::bf16_tokens_to_f32_chw(m.embed_.data<bf16>(), velocity, image_tokens, k_latent_channels, stream);
}

}
