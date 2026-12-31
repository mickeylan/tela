#include "models/moss_image/dit.h"

#include "kernels/linear/linear.h"
#include "models/moss_image/checkpoint.h"
#include "models/moss_image/config.h"
#include "models/moss_image/kernels/moss_kernels.h"
#include "models/moss_image/math.h"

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

struct TextBlockW {
  bf16* norm1 = nullptr;
  bf16* norm2 = nullptr;
  bf16* qkv_w = nullptr;
  bf16* qkv_b = nullptr;
  bf16* q_norm = nullptr;
  bf16* k_norm = nullptr;
  bf16* proj_w = nullptr;
  bf16* proj_b = nullptr;
  bf16* up_w = nullptr;
  bf16* up_b = nullptr;
  bf16* gate_w = nullptr;
  bf16* gate_b = nullptr;
  bf16* down_w = nullptr;
  bf16* down_b = nullptr;
};

struct LayerW {
  bf16* norm1 = nullptr;
  bf16* norm2 = nullptr;
  bf16* q_norm = nullptr;
  bf16* k_norm = nullptr;
  WeightI8 qkv;
  WeightI8 o;
  WeightI8 upgate;
  WeightI8 down;
};

std::string scale_key(std::string_view weight_name) {
  std::string out(weight_name);
  constexpr std::string_view kWeight = ".weight";
  if (out.ends_with(kWeight)) out.resize(out.size() - kWeight.size());
  out.append(".weight_scale");
  return out;
}

}  // namespace

struct Dit::Impl {
  DevBuffer weights_;
  BumpArena arena_;
  bool loaded_ = false;
  cudaStream_t load_stream_ = nullptr;

  bf16* video_w_ = nullptr;
  bf16* video_b_ = nullptr;
  bf16* text_proj_w_ = nullptr;
  bf16* text_proj_b_ = nullptr;
  std::array<TextBlockW, 2> text_{};
  bf16* time0_w_ = nullptr;
  bf16* time0_b_ = nullptr;
  bf16* time2_w_ = nullptr;
  bf16* time2_b_ = nullptr;
  bf16* shared_mod_w_ = nullptr;
  bf16* shared_mod_b_ = nullptr;
  bf16* head_mod_w_ = nullptr;
  bf16* head_mod_b_ = nullptr;
  bf16* final_norm_ = nullptr;
  bf16* final_linear_ = nullptr;
  std::vector<LayerW> layers_;

  int scratch_tokens_ = 0;
  DevBuffer x_, y_, qkv_, q_, k_, v_, attn_, proj_, upgate_, situ_, ffn_, embed_, coded_;
  DevBuffer tfeat_, time_, time2_, mods_, head_mods_;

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
    if (tokens <= 0) throw std::runtime_error("moss_image: empty token sequence");
    if (tokens <= scratch_tokens_) return;
    const std::size_t t = static_cast<std::size_t>(tokens);
    x_.allocate(t * k_dit_width * sizeof(bf16), "scratch x");
    y_.allocate(t * k_dit_width * sizeof(bf16), "scratch y");
    qkv_.allocate(t * 3 * k_dit_width * sizeof(bf16), "scratch qkv");
    q_.allocate(t * k_dit_width * sizeof(bf16), "scratch q");
    k_.allocate(t * k_dit_width * sizeof(bf16), "scratch k");
    v_.allocate(t * k_dit_width * sizeof(bf16), "scratch v");
    attn_.allocate(t * k_dit_width * sizeof(bf16), "scratch attn");
    proj_.allocate(t * k_dit_width * sizeof(bf16), "scratch proj");
    upgate_.allocate(t * 2 * k_dit_ffn * sizeof(bf16), "scratch upgate");
    situ_.allocate(t * k_dit_ffn * sizeof(bf16), "scratch situ");
    ffn_.allocate(t * k_dit_width * sizeof(bf16), "scratch ffn");
    embed_.allocate(t * k_latent_channels * sizeof(bf16), "scratch embed");
    const std::size_t coded_a = linear::int8::coded_bytes(linear::Input::plain, tokens, k_dit_width);
    const std::size_t coded_b = linear::int8::coded_bytes(linear::Input::plain, tokens, k_dit_ffn);
    coded_.allocate(std::max(coded_a, coded_b), "scratch coded");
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
  if (m.loaded_) throw std::runtime_error("moss_image: DiT already loaded");
  validate_dit(st);
  m.load_stream_ = stream;

  std::size_t payload = 0;
  for (const std::string& name : st.names()) {
    if (name.ends_with(".comfy_quant") || name.ends_with(".comfy_attention.config") || name == "rope.bands") continue;
    payload += align_up(st.at(name).bytes, 256);
  }
  m.weights_.allocate(payload, "DiT weights");
  m.arena_.reset(static_cast<std::byte*>(m.weights_.raw()), m.weights_.bytes());

  m.video_w_ = m.load_bf16(st, "video_embedder.weight", stream);
  m.video_b_ = m.load_bf16(st, "video_embedder.bias", stream);
  m.text_proj_w_ = m.load_bf16(st, "text_embedder.proj.weight", stream);
  m.text_proj_b_ = m.load_bf16(st, "text_embedder.proj.bias", stream);
  for (int b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b);
    TextBlockW& t = m.text_[static_cast<std::size_t>(b)];
    t.norm1 = m.load_bf16(st, p + ".norm1.weight", stream);
    t.norm2 = m.load_bf16(st, p + ".norm2.weight", stream);
    t.qkv_w = m.load_bf16(st, p + ".qkv.weight", stream);
    t.qkv_b = m.load_bf16(st, p + ".qkv.bias", stream);
    t.q_norm = m.load_bf16(st, p + ".q_norm.weight", stream);
    t.k_norm = m.load_bf16(st, p + ".k_norm.weight", stream);
    t.proj_w = m.load_bf16(st, p + ".proj.weight", stream);
    t.proj_b = m.load_bf16(st, p + ".proj.bias", stream);
    t.up_w = m.load_bf16(st, p + ".ffn_up.weight", stream);
    t.up_b = m.load_bf16(st, p + ".ffn_up.bias", stream);
    t.gate_w = m.load_bf16(st, p + ".ffn_gate.weight", stream);
    t.gate_b = m.load_bf16(st, p + ".ffn_gate.bias", stream);
    t.down_w = m.load_bf16(st, p + ".ffn_down.weight", stream);
    t.down_b = m.load_bf16(st, p + ".ffn_down.bias", stream);
  }
  m.time0_w_ = m.load_bf16(st, "time_embedding.0.weight", stream);
  m.time0_b_ = m.load_bf16(st, "time_embedding.0.bias", stream);
  m.time2_w_ = m.load_bf16(st, "time_embedding.2.weight", stream);
  m.time2_b_ = m.load_bf16(st, "time_embedding.2.bias", stream);
  m.shared_mod_w_ = m.load_bf16(st, "shared_block_modulation.weight", stream);
  m.shared_mod_b_ = m.load_bf16(st, "shared_block_modulation.bias", stream);
  m.head_mod_w_ = m.load_bf16(st, "video_head_modulation.weight", stream);
  m.head_mod_b_ = m.load_bf16(st, "video_head_modulation.bias", stream);
  m.final_norm_ = m.load_bf16(st, "final_norm_video.weight", stream);
  m.final_linear_ = m.load_bf16(st, "final_linear_video.weight", stream);

  m.layers_.resize(k_dit_layers);
  for (int i = 0; i < k_dit_layers; ++i) {
    const std::string p = "layers." + std::to_string(i);
    LayerW& l = m.layers_[static_cast<std::size_t>(i)];
    l.norm1 = m.load_bf16(st, p + ".norm1.weight", stream);
    l.norm2 = m.load_bf16(st, p + ".norm2.weight", stream);
    l.q_norm = m.load_bf16(st, p + ".q_norm.weight", stream);
    l.k_norm = m.load_bf16(st, p + ".k_norm.weight", stream);
    l.qkv = m.load_i8(st, p + ".proj.qkv.weight", 3 * k_dit_width, k_dit_width, stream);
    l.o = m.load_i8(st, p + ".proj.o.weight", k_dit_width, k_dit_width, stream);
    l.upgate = m.load_i8(st, p + ".proj.ffn_up_gate.weight", 2 * k_dit_ffn, k_dit_width, stream);
    l.down = m.load_i8(st, p + ".proj.ffn_down.weight", k_dit_width, k_dit_ffn, stream);
  }

  constexpr std::size_t kSmall = 256 * sizeof(bf16);
  m.tfeat_.allocate(kSmall);
  m.time_.allocate(k_dit_width * sizeof(bf16));
  m.time2_.allocate(k_dit_width * sizeof(bf16));
  m.mods_.allocate(6 * k_dit_width * sizeof(bf16));
  m.head_mods_.allocate(2 * k_dit_width * sizeof(bf16));
  m.loaded_ = true;
}

void Dit::prepare(const bf16* context, int n_text, int h, int w, PreparedContext& out, cudaStream_t stream) {
  Impl& m = *impl_;
  if (!m.loaded_) throw std::runtime_error("moss_image: DiT is not loaded");
  if (n_text <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("moss_image: invalid prepare shape");
  out.n_text = n_text;
  out.image_tokens = h * w;
  out.tokens = out.image_tokens + n_text;
  out.h = h;
  out.w = w;
  m.ensure_scratch(out.tokens);

  const int tokens = out.tokens;
  const int image_tokens = out.image_tokens;
  std::vector<float> positions(static_cast<std::size_t>(tokens) * 4);
  const float hmid = 0.5f * static_cast<float>(h - 1);
  const float wmid = 0.5f * static_cast<float>(w - 1);
  for (int p = 0; p < image_tokens; ++p) {
    const int row = p / w;
    const int col = p % w;
    positions[static_cast<std::size_t>(p) * 4 + 0] = 0.f;
    positions[static_cast<std::size_t>(p) * 4 + 1] = static_cast<float>(n_text);
    positions[static_cast<std::size_t>(p) * 4 + 2] = static_cast<float>(row) - hmid;
    positions[static_cast<std::size_t>(p) * 4 + 3] = static_cast<float>(col) - wmid;
  }
  for (int i = 0; i < n_text; ++i) {
    const std::size_t at = static_cast<std::size_t>(image_tokens + i) * 4;
    positions[at + 0] = 0.f;
    positions[at + 1] = static_cast<float>(i);
    positions[at + 2] = 0.f;
    positions[at + 3] = 0.f;
  }
  std::vector<float> cos_f(static_cast<std::size_t>(tokens) * k_dit_head_dim);
  std::vector<float> sin_f(static_cast<std::size_t>(tokens) * k_dit_head_dim);
  moss_rope_features(positions.data(), tokens, cos_f.data(), sin_f.data());
  std::vector<bf16> cos_b(cos_f.size()), sin_b(sin_f.size());
  for (std::size_t i = 0; i < cos_f.size(); ++i) {
    cos_b[i] = __float2bfloat16(cos_f[i]);
    sin_b[i] = __float2bfloat16(sin_f[i]);
  }
  out.cos_.allocate(cos_b.size() * sizeof(bf16), "prepared cos");
  out.sin_.allocate(sin_b.size() * sizeof(bf16), "prepared sin");
  check_cuda(cudaMemcpyAsync(out.cos_.data<bf16>(), cos_b.data(), cos_b.size() * sizeof(bf16),
                             cudaMemcpyHostToDevice, stream),
             "cos upload");
  check_cuda(cudaMemcpyAsync(out.sin_.data<bf16>(), sin_b.data(), sin_b.size() * sizeof(bf16),
                             cudaMemcpyHostToDevice, stream),
             "sin upload");
  out.text_.allocate(static_cast<std::size_t>(n_text) * k_dit_width * sizeof(bf16), "prepared text");

  bf16* const x = m.x_.data<bf16>();
  bf16* const y = m.y_.data<bf16>();
  bf16* const qkv = m.qkv_.data<bf16>();
  bf16* const q = m.q_.data<bf16>();
  bf16* const k = m.k_.data<bf16>();
  bf16* const v = m.v_.data<bf16>();
  bf16* const attn = m.attn_.data<bf16>();
  bf16* const proj = m.proj_.data<bf16>();
  bf16* const up = m.upgate_.data<bf16>();
  bf16* const scratch_ffn = m.situ_.data<bf16>();
  const bf16* const text_cos = out.cos() + static_cast<std::size_t>(image_tokens) * k_dit_head_dim;
  const bf16* const text_sin = out.sin() + static_cast<std::size_t>(image_tokens) * k_dit_head_dim;

  bf16_linear(context, m.text_proj_w_, m.text_proj_b_, x, n_text, k_dit_width, k_dit_text_width, stream);
  for (int bi = 0; bi < 2; ++bi) {
    const TextBlockW& t = m.text_[static_cast<std::size_t>(bi)];
    kern::rms_norm_plain(x, t.norm1, y, n_text, k_dit_width, k_rms_eps, stream);
    bf16_linear(y, t.qkv_w, t.qkv_b, qkv, n_text, 3 * k_dit_width, k_dit_width, stream);
    kern::split_qkv(qkv, q, k, v, n_text, k_dit_width, stream);
    kern::qk_norm_rope_128(q, t.q_norm, k, t.k_norm, text_cos, text_sin, n_text, k_dit_heads, stream);
    kern::attention_d128(q, k, v, attn, n_text, k_dit_heads, k_dit_heads, false, stream);
    bf16_linear(attn, t.proj_w, t.proj_b, proj, n_text, k_dit_width, k_dit_width, stream);
    kern::residual_add(x, proj, static_cast<std::size_t>(n_text) * k_dit_width, stream);
    kern::rms_norm_plain(x, t.norm2, y, n_text, k_dit_width, k_rms_eps, stream);
    bf16_linear(y, t.up_w, t.up_b, up, n_text, k_dit_ffn, k_dit_width, stream);
    bf16_linear(y, t.gate_w, t.gate_b, scratch_ffn, n_text, k_dit_ffn, k_dit_width, stream);
    kern::situ(up, scratch_ffn, up, n_text, k_dit_ffn, k_dit_ffn, k_dit_ffn, stream);
    bf16_linear(up, t.down_w, t.down_b, proj, n_text, k_dit_width, k_dit_ffn, stream);
    kern::residual_add(x, proj, static_cast<std::size_t>(n_text) * k_dit_width, stream);
  }
  kern::copy_bf16(out.text_.data<bf16>(), x, static_cast<std::size_t>(n_text) * k_dit_width, stream);
}

void Dit::predict(const float* latent, double sigma, const PreparedContext& prep, int skip_layer, float* velocity,
                  cudaStream_t stream) {
  Impl& m = *impl_;
  if (!m.loaded_) throw std::runtime_error("moss_image: DiT is not loaded");
  const int tokens = prep.tokens;
  const int image_tokens = prep.image_tokens;
  if (tokens <= 0 || image_tokens <= 0) throw std::invalid_argument("moss_image: invalid prepared context");
  m.ensure_scratch(tokens);

  float feat[256];
  moss_time_features(sigma, feat);
  bf16 feat_b[256];
  for (int i = 0; i < 256; ++i) feat_b[i] = __float2bfloat16(feat[i]);
  check_cuda(cudaMemcpyAsync(m.tfeat_.data<bf16>(), feat_b, sizeof(feat_b), cudaMemcpyHostToDevice, stream),
             "time feature upload");
  bf16* const time0 = m.time_.data<bf16>();
  bf16* const time = m.time2_.data<bf16>();
  bf16* const mods = m.mods_.data<bf16>();
  bf16* const head_mods = m.head_mods_.data<bf16>();
  bf16_linear(m.tfeat_.data<bf16>(), m.time0_w_, m.time0_b_, time0, 1, k_dit_width, 256, stream);
  kern::silu_inplace_bf16(time0, k_dit_width, stream);
  bf16_linear(time0, m.time2_w_, m.time2_b_, time, 1, k_dit_width, k_dit_width, stream);
  bf16_linear(time, m.shared_mod_w_, m.shared_mod_b_, mods, 1, 6 * k_dit_width, k_dit_width, stream);
  bf16_linear(time, m.head_mod_w_, m.head_mod_b_, head_mods, 1, 2 * k_dit_width, k_dit_width, stream);

  bf16* const x = m.x_.data<bf16>();
  bf16* const y = m.y_.data<bf16>();
  bf16* const qkv = m.qkv_.data<bf16>();
  bf16* const q = m.q_.data<bf16>();
  bf16* const k = m.k_.data<bf16>();
  bf16* const v = m.v_.data<bf16>();
  bf16* const attn = m.attn_.data<bf16>();
  bf16* const proj = m.proj_.data<bf16>();
  bf16* const up = m.upgate_.data<bf16>();
  bf16* const situ = m.situ_.data<bf16>();
  bf16* const ffn = m.ffn_.data<bf16>();

  kern::f32_chw_to_tokens(latent, m.embed_.data<bf16>(), image_tokens, k_latent_channels, stream);
  bf16_linear(m.embed_.data<bf16>(), m.video_w_, m.video_b_, x, image_tokens, k_dit_width, k_latent_channels,
              stream);
  kern::copy_bf16(x + static_cast<std::size_t>(image_tokens) * k_dit_width, prep.text(),
                  static_cast<std::size_t>(prep.n_text) * k_dit_width, stream);

  const bf16* const cos = prep.cos();
  const bf16* const sin = prep.sin();
  for (int i = 0; i < k_dit_layers; ++i) {
    if (i == skip_layer) continue;
    const LayerW& l = m.layers_[static_cast<std::size_t>(i)];
    kern::modulate_norm(x, l.norm1, mods + k_dit_width, mods, y, tokens, k_dit_width, k_rms_eps, stream);
    m.int8_linear(y, l.qkv, qkv, tokens, stream);
    kern::split_qkv(qkv, q, k, v, tokens, k_dit_width, stream);
    kern::qk_norm_rope_128(q, l.q_norm, k, l.k_norm, cos, sin, tokens, k_dit_heads, stream);
    kern::attention_d128(q, k, v, attn, tokens, k_dit_heads, k_dit_heads, false, stream);
    m.int8_linear(attn, l.o, proj, tokens, stream);
    kern::gated_residual_add(x, proj, mods + 2 * k_dit_width, tokens, k_dit_width, stream);
    kern::modulate_norm(x, l.norm2, mods + 4 * k_dit_width, mods + 3 * k_dit_width, y, tokens, k_dit_width,
                        k_rms_eps, stream);
    m.int8_linear(y, l.upgate, up, tokens, stream);
    kern::situ(up, up + k_dit_ffn, situ, tokens, k_dit_ffn, 2 * k_dit_ffn, 2 * k_dit_ffn, stream);
    m.int8_linear(situ, l.down, ffn, tokens, stream);
    kern::gated_residual_add(x, ffn, mods + 5 * k_dit_width, tokens, k_dit_width, stream);
  }

  kern::modulate_norm(x, m.final_norm_, head_mods + k_dit_width, head_mods, y, image_tokens, k_dit_width,
                      k_rms_eps, stream);
  bf16_linear(y, m.final_linear_, nullptr, proj, image_tokens, k_latent_channels, k_dit_width, stream);
  kern::tokens_to_f32_chw(proj, velocity, image_tokens, k_latent_channels, stream);
}

}  // namespace tela::models::moss_image
