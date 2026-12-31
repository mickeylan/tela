#include "models/moss_image/checkpoint.h"

#include "models/common/quantize.h"
#include "models/ideogram4/vae.h"
#include "models/moss_image/config.h"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::models::moss_image {

namespace {

using quant::check_int8_row_scales;
using quant::parse_comfy_quant;
using quant::verify_convrot_256;

std::string join_key(std::string_view prefix, std::string_view suffix) {
  std::string out;
  out.reserve(prefix.size() + suffix.size());
  out.append(prefix);
  out.append(suffix);
  return out;
}

void expect_bf16(const Safetensors& st, std::string_view name, std::initializer_list<std::int64_t> shape) {
  expect_tensor(st, name, Dtype::bf16, shape);
}

void expect_f32(const Safetensors& st, std::string_view name, std::initializer_list<std::int64_t> shape) {
  expect_tensor(st, name, Dtype::f32, shape);
}

std::string quant_base(std::string_view weight_name) {
  std::string out(weight_name);
  constexpr std::string_view kSuffix = ".weight";
  if (out.ends_with(kSuffix)) out.resize(out.size() - kSuffix.size());
  return out;
}

void expect_int8_weight(const Safetensors& st, std::string_view name, int rows, int cols) {
  expect_tensor(st, name, Dtype::i8, {rows, cols});
  const std::string base = quant_base(name);
  const auto spec = parse_comfy_quant(st, base);
  if (!spec || spec->format != "int8_tensorwise" || !spec->convrot.has_value() || !*spec->convrot)
    throw_schema_error(st, std::string(name) + " must use int8_tensorwise with convrot=true");
  verify_convrot_256(st, base, cols);
  check_int8_row_scales(st, base, rows);
}

void check_uint8_payload(const Safetensors& st, std::string_view name, std::size_t bytes) {
  expect_tensor(st, name, Dtype::u8, {static_cast<std::int64_t>(bytes)});
}

void validate_dit_base(const Safetensors& st) {
  expect_bf16(st, "video_embedder.weight", {k_dit_width, k_latent_channels});
  expect_bf16(st, "video_embedder.bias", {k_dit_width});
  expect_bf16(st, "text_embedder.proj.weight", {k_dit_width, k_dit_text_width});
  expect_bf16(st, "text_embedder.proj.bias", {k_dit_width});
  for (int b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b);
    expect_bf16(st, p + ".norm1.weight", {k_dit_width});
    expect_bf16(st, p + ".norm2.weight", {k_dit_width});
    expect_bf16(st, p + ".qkv.weight", {3 * k_dit_width, k_dit_width});
    expect_bf16(st, p + ".qkv.bias", {3 * k_dit_width});
    expect_bf16(st, p + ".q_norm.weight", {k_dit_head_dim});
    expect_bf16(st, p + ".k_norm.weight", {k_dit_head_dim});
    expect_bf16(st, p + ".proj.weight", {k_dit_width, k_dit_width});
    expect_bf16(st, p + ".proj.bias", {k_dit_width});
    expect_bf16(st, p + ".ffn_up.weight", {k_dit_ffn, k_dit_width});
    expect_bf16(st, p + ".ffn_up.bias", {k_dit_ffn});
    expect_bf16(st, p + ".ffn_gate.weight", {k_dit_ffn, k_dit_width});
    expect_bf16(st, p + ".ffn_gate.bias", {k_dit_ffn});
    expect_bf16(st, p + ".ffn_down.weight", {k_dit_width, k_dit_ffn});
    expect_bf16(st, p + ".ffn_down.bias", {k_dit_width});
  }
  expect_bf16(st, "time_embedding.0.weight", {k_dit_width, 256});
  expect_bf16(st, "time_embedding.0.bias", {k_dit_width});
  expect_bf16(st, "time_embedding.2.weight", {k_dit_width, k_dit_width});
  expect_bf16(st, "time_embedding.2.bias", {k_dit_width});
  expect_bf16(st, "shared_block_modulation.weight", {6 * k_dit_width, k_dit_width});
  expect_bf16(st, "shared_block_modulation.bias", {6 * k_dit_width});
  expect_bf16(st, "video_head_modulation.weight", {2 * k_dit_width, k_dit_width});
  expect_bf16(st, "video_head_modulation.bias", {2 * k_dit_width});
  expect_bf16(st, "final_norm_video.weight", {k_dit_width});
  expect_bf16(st, "final_linear_video.weight", {k_latent_channels, k_dit_width});
  expect_f32(st, "rope.bands", {16});
}

void validate_dit_layers(const Safetensors& st) {
  for (int i = 0; i < k_dit_layers; ++i) {
    const std::string p = "layers." + std::to_string(i);
    expect_bf16(st, p + ".norm1.weight", {k_dit_width});
    expect_bf16(st, p + ".norm2.weight", {k_dit_width});
    expect_bf16(st, p + ".q_norm.weight", {k_dit_head_dim});
    expect_bf16(st, p + ".k_norm.weight", {k_dit_head_dim});
    expect_int8_weight(st, p + ".proj.qkv.weight", 3 * k_dit_width, k_dit_width);
    expect_int8_weight(st, p + ".proj.o.weight", k_dit_width, k_dit_width);
    expect_int8_weight(st, p + ".proj.ffn_up_gate.weight", 2 * k_dit_ffn, k_dit_width);
    expect_int8_weight(st, p + ".proj.ffn_down.weight", k_dit_width, k_dit_ffn);
    check_uint8_payload(st, p + ".comfy_attention.config", 35);
  }
}

void validate_text_layer_common(const Safetensors& st, const std::string& p) {
  expect_bf16(st, p + ".input_layernorm.weight", {k_text_hidden});
  expect_bf16(st, p + ".post_attention_layernorm.weight", {k_text_hidden});
  expect_int8_weight(st, p + ".mlp.gate_proj.weight", k_text_ffn, k_text_hidden);
  expect_int8_weight(st, p + ".mlp.up_proj.weight", k_text_ffn, k_text_hidden);
  expect_int8_weight(st, p + ".mlp.down_proj.weight", k_text_hidden, k_text_ffn);
}

void validate_text_linear_layer(const Safetensors& st, const std::string& p) {
  validate_text_layer_common(st, p);
  const std::string a = p + ".linear_attn";
  expect_f32(st, a + ".A_log", {k_text_linear_value_heads});
  expect_bf16(st, a + ".dt_bias", {k_text_linear_value_heads});
  expect_bf16(st, a + ".conv1d.weight", {k_text_linear_qkv_dim, 1, 4});
  expect_bf16(st, a + ".in_proj_a.weight", {k_text_linear_value_heads, k_text_hidden});
  expect_bf16(st, a + ".in_proj_b.weight", {k_text_linear_value_heads, k_text_hidden});
  expect_f32(st, a + ".norm.weight", {k_text_linear_value_dim});
  expect_int8_weight(st, a + ".in_proj_qkv.weight", k_text_linear_qkv_dim, k_text_hidden);
  expect_int8_weight(st, a + ".in_proj_z.weight", k_text_hidden, k_text_hidden);
  expect_int8_weight(st, a + ".out_proj.weight", k_text_hidden, k_text_hidden);
}

void validate_text_full_layer(const Safetensors& st, const std::string& p) {
  validate_text_layer_common(st, p);
  const std::string a = p + ".self_attn";
  expect_int8_weight(st, a + ".q_proj.weight", 2 * k_text_hidden, k_text_hidden);
  expect_int8_weight(st, a + ".k_proj.weight", k_text_kv_heads * k_text_head_dim, k_text_hidden);
  expect_int8_weight(st, a + ".v_proj.weight", k_text_kv_heads * k_text_head_dim, k_text_hidden);
  expect_int8_weight(st, a + ".o_proj.weight", k_text_hidden, k_text_hidden);
  expect_bf16(st, a + ".q_norm.weight", {k_text_head_dim});
  expect_bf16(st, a + ".k_norm.weight", {k_text_head_dim});
}

}  // namespace

[[noreturn]] void throw_schema_error(const Safetensors& st, const std::string& message) {
  throw std::runtime_error(st.path().string() + ": MOSS-Image checkpoint schema error: " + message);
}

void validate_dit(const Safetensors& st) {
  validate_dit_base(st);
  validate_dit_layers(st);
}

void validate_text_encoder(const Safetensors& st) {
  const std::string root = "model.language_model.";
  expect_int8_weight(st, root + "embed_tokens.weight", k_text_vocab, k_text_hidden);
  expect_bf16(st, root + "norm.weight", {k_text_hidden});
  for (int i = 0; i < k_text_layers; ++i) {
    const std::string p = root + "layers." + std::to_string(i);
    if ((i + 1) % 4 == 0) validate_text_full_layer(st, p);
    else validate_text_linear_layer(st, p);
  }
}

void validate_vae(const Safetensors& st) {
  const flux2_vae::Config cfg = flux2_vae::Config::probe(st);
  if (!cfg.is_diffusers) throw_schema_error(st, "Flux2 VAE must use the diffusers encoder/decoder layout");
  if (cfg.z_channels != k_vae_channels) throw_schema_error(st, "Flux2 VAE z_channels must be 32");
  expect_f32(st, "bn.running_mean", {k_vae_latent_channels});
  expect_f32(st, "bn.running_var", {k_vae_latent_channels});
  if (st.has("bn.num_batches_tracked")) expect_tensor(st, "bn.num_batches_tracked", Dtype::i64, {});
  expect_tensor(st, "decoder.conv_in.weight", Dtype::f32, {512, 32, 3, 3});
  expect_tensor(st, "decoder.conv_out.weight", Dtype::f32, {3, 128, 3, 3});
}

}  // namespace tela::models::moss_image
