#include "models/qwen_image21/checkpoint.h"

#include "models/common/quantize.h"
#include "models/qwen_image21/config.h"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::models::qwen_image21 {

namespace {

using quant::check_int8_row_scales;
using quant::parse_comfy_quant;
using quant::verify_convrot_256;

void expect_bf16(const Safetensors& st, std::string_view name, std::initializer_list<std::int64_t> shape) {
  expect_tensor(st, name, Dtype::bf16, shape);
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

void validate_dit_top(const Safetensors& st) {
  expect_bf16(st, "img_in.weight", {k_dit_width, k_latent_channels});
  expect_bf16(st, "modulation.1.weight", {4 * k_dit_width, k_dit_width});
  expect_bf16(st, "norm_out.linear.weight", {k_dit_width, k_dit_width});
  expect_bf16(st, "proj_out.weight", {k_latent_channels, k_dit_width});
  expect_bf16(st, "time_text_embed.timestep_embedder.linear_1.weight", {k_dit_width, k_timestep_dim});
  expect_bf16(st, "time_text_embed.timestep_embedder.linear_2.weight", {k_dit_width, k_dit_width});
  expect_bf16(st, "txt_in.in_layer.weight", {k_dit_width, k_context_dim});
  expect_bf16(st, "txt_in.out_layer.weight", {k_dit_width, k_dit_width});
  expect_bf16(st, "txt_in.text_norm.weight", {k_dit_width});
}

void validate_dit_layers(const Safetensors& st) {
  for (int i = 0; i < k_dit_layers; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i);
    expect_bf16(st, p + ".attn.norm_q.weight", {k_head_dim});
    expect_bf16(st, p + ".attn.norm_k.weight", {k_head_dim});
    expect_int8_weight(st, p + ".attn.to_q.weight", k_dit_width, k_dit_width);
    expect_int8_weight(st, p + ".attn.to_k.weight", k_dit_width, k_dit_width);
    expect_int8_weight(st, p + ".attn.to_v.weight", k_dit_width, k_dit_width);
    expect_int8_weight(st, p + ".attn.to_out.0.weight", k_dit_width, k_dit_width);
    expect_int8_weight(st, p + ".img_mlp.gate_up.weight", 2 * k_dit_ffn, k_dit_width);
    expect_int8_weight(st, p + ".img_mlp.out.weight", k_dit_width, k_dit_ffn);
  }
}

void validate_residual_block(const Safetensors& st, const std::string& p, int in_dim, int out_dim) {
  expect_bf16(st, p + ".residual.0.gamma", {in_dim, 1, 1, 1});
  expect_bf16(st, p + ".residual.2.weight", {out_dim, in_dim, 1, 3, 3});
  expect_bf16(st, p + ".residual.2.bias", {out_dim});
  expect_bf16(st, p + ".residual.3.gamma", {out_dim, 1, 1, 1});
  expect_bf16(st, p + ".residual.6.weight", {out_dim, out_dim, 1, 3, 3});
  expect_bf16(st, p + ".residual.6.bias", {out_dim});
  if (in_dim != out_dim) {
    expect_bf16(st, p + ".shortcut.weight", {out_dim, in_dim, 1, 1, 1});
    expect_bf16(st, p + ".shortcut.bias", {out_dim});
  }
}

void validate_attention_block(const Safetensors& st, const std::string& p, int dim) {
  expect_bf16(st, p + ".norm.gamma", {dim, 1, 1});
  expect_bf16(st, p + ".to_qkv.weight", {3 * dim, dim, 1, 1});
  expect_bf16(st, p + ".to_qkv.bias", {3 * dim});
  expect_bf16(st, p + ".proj.weight", {dim, dim, 1, 1});
  expect_bf16(st, p + ".proj.bias", {dim});
}

void validate_vae_encoder(const Safetensors& st) {
  expect_bf16(st, "encoder.conv1.weight", {k_vae_dim, k_vae_channels, 1, 3, 3});
  expect_bf16(st, "encoder.conv1.bias", {k_vae_dim});
  const int dims[6] = {96, 96, 192, 384, 768, 768};
  for (int i = 0; i < 5; ++i) {
    const int in_dim = dims[i];
    const int out_dim = dims[i + 1];
    const std::string p = "encoder.downsamples." + std::to_string(i);
    validate_residual_block(st, p + ".downsamples.0", in_dim, out_dim);
    validate_residual_block(st, p + ".downsamples.1", out_dim, out_dim);
    if (i != 4) {
      expect_bf16(st, p + ".downsamples.2.resample.1.weight", {out_dim, out_dim, 3, 3});
      expect_bf16(st, p + ".downsamples.2.resample.1.bias", {out_dim});
      if (i != 0) {
        expect_bf16(st, p + ".downsamples.2.time_conv.weight", {out_dim, out_dim, 1, 1, 1});
        expect_bf16(st, p + ".downsamples.2.time_conv.bias", {out_dim});
      }
    }
  }
  validate_residual_block(st, "encoder.middle.0", 768, 768);
  validate_attention_block(st, "encoder.middle.1", 768);
  validate_residual_block(st, "encoder.middle.2", 768, 768);
  expect_bf16(st, "encoder.head.0.gamma", {768, 1, 1, 1});
  expect_bf16(st, "encoder.head.2.weight", {128, 768, 1, 3, 3});
  expect_bf16(st, "encoder.head.2.bias", {128});
}

void validate_vae_decoder(const Safetensors& st) {
  expect_bf16(st, "decoder.conv1.weight", {1152, k_vae_z_dim, 1, 3, 3});
  expect_bf16(st, "decoder.conv1.bias", {1152});
  validate_residual_block(st, "decoder.middle.0", 1152, 1152);
  validate_attention_block(st, "decoder.middle.1", 1152);
  validate_residual_block(st, "decoder.middle.2", 1152, 1152);
  const int dims[6] = {1152, 1152, 1152, 576, 288, 144};
  for (int i = 0; i < 5; ++i) {
    const int in_dim = dims[i];
    const int out_dim = dims[i + 1];
    const std::string p = "decoder.upsamples." + std::to_string(i);
    for (int j = 0; j < 3; ++j)
      validate_residual_block(st, p + ".upsamples." + std::to_string(j), j == 0 ? in_dim : out_dim, out_dim);
    if (i != 4) {
      expect_bf16(st, p + ".upsamples.3.resample.1.weight", {out_dim, out_dim, 3, 3});
      expect_bf16(st, p + ".upsamples.3.resample.1.bias", {out_dim});
      if (i != 3) {
        expect_bf16(st, p + ".upsamples.3.time_conv.weight", {2 * out_dim, out_dim, 1, 1, 1});
        expect_bf16(st, p + ".upsamples.3.time_conv.bias", {2 * out_dim});
      }
    }
  }
  expect_bf16(st, "decoder.head.0.gamma", {144, 1, 1, 1});
  expect_bf16(st, "decoder.head.2.weight", {k_vae_channels, 144, 1, 3, 3});
  expect_bf16(st, "decoder.head.2.bias", {k_vae_channels});
}

}  // namespace

[[noreturn]] void throw_schema_error(const Safetensors& st, const std::string& message) {
  throw std::runtime_error(st.path().string() + ": Qwen-Image 2.1 checkpoint schema error: " + message);
}

void validate_dit(const Safetensors& st) {
  validate_dit_top(st);
  validate_dit_layers(st);
}

void validate_vae(const Safetensors& st) {
  expect_bf16(st, "conv1.weight", {128, 128, 1, 1, 1});
  expect_bf16(st, "conv1.bias", {128});
  expect_bf16(st, "conv2.weight", {64, 64, 1, 1, 1});
  expect_bf16(st, "conv2.bias", {64});
  validate_vae_encoder(st);
  validate_vae_decoder(st);
}

}
