#include "models/krea2/checkpoint.h"
#include "models/krea2/config.h"
#include "models/common/quantize.h"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::models::krea2 {
namespace {

struct Builder {
  std::vector<ExpectedTensor>& out;

  void add(std::string name, Dtype dtype, std::initializer_list<std::int64_t> shape) const {
    out.push_back(ExpectedTensor{std::move(name), TensorDesc{dtype, std::vector<std::int64_t>(shape)}});
  }

  void matrix(const std::string& base, std::int64_t rows, std::int64_t cols) const {
    add(base + ".weight", Dtype::i8, {rows, cols});
    add(base + ".comfy_quant", Dtype::u8, {46});
    add(base + ".weight_scale", Dtype::f32, {rows, 1});
  }

  void qk_norm(const std::string& base) const {
    add(base + ".qnorm.scale", Dtype::bf16, {k_head_dim});
    add(base + ".knorm.scale", Dtype::bf16, {k_head_dim});
  }

  void add_attention(const std::string& base, std::int64_t dim, std::int64_t kv_dim) const {
    qk_norm(base + ".qknorm");
    matrix(base + ".wq", dim, dim);
    matrix(base + ".wk", kv_dim, dim);
    matrix(base + ".wv", kv_dim, dim);
    matrix(base + ".wo", dim, dim);
    matrix(base + ".gate", dim, dim);
  }

  void add_mlp(const std::string& base, std::int64_t dim, std::int64_t ffn) const {
    matrix(base + ".gate", ffn, dim);
    matrix(base + ".up", ffn, dim);
    matrix(base + ".down", dim, ffn);
  }

  void fusion_block(const std::string& base, std::int64_t dim, std::int64_t ffn, std::int64_t kv_dim) const {
    add(base + ".prenorm.scale", Dtype::bf16, {dim});
    add(base + ".postnorm.scale", Dtype::bf16, {dim});
    add_attention(base + ".attn", dim, kv_dim);
    add_mlp(base + ".mlp", dim, ffn);
  }
};

constexpr std::int64_t k_dit_kv_width = std::int64_t(k_head_dim) * k_dit_kv_heads;

std::string indexed(std::string_view prefix, int index) {
  return std::string(prefix) + std::to_string(index);
}

}

std::vector<ExpectedTensor> dit_expected() {
  std::vector<ExpectedTensor> out;
  out.reserve(958);
  const Builder b{out};
  const std::string root = "model.diffusion_model.";
  for (int i = 0; i < k_dit_layers; ++i) {
    const std::string base = root + indexed("blocks.", i);
    b.add(base + ".prenorm.scale", Dtype::bf16, {k_dit_width});
    b.add(base + ".postnorm.scale", Dtype::bf16, {k_dit_width});
    b.add(base + ".mod.lin", Dtype::bf16, {6 * k_dit_width});
    b.add_attention(base + ".attn", k_dit_width, k_dit_kv_width);
    b.add_mlp(base + ".mlp", k_dit_width, k_dit_ffn);
  }
  const std::int64_t text_dim = k_text_width;
  for (int i = 0; i < k_fusion_layerwise; ++i) {
    b.fusion_block(root + indexed("txtfusion.layerwise_blocks.", i), text_dim, k_text_ffn, text_dim);
  }
  for (int i = 0; i < k_fusion_refiner; ++i) {
    b.fusion_block(root + indexed("txtfusion.refiner_blocks.", i), text_dim, k_text_ffn, text_dim);
  }
  b.add(root + "first.weight", Dtype::i8, {k_dit_width, 4 * k_latent_channels});
  b.add(root + "first.comfy_quant", Dtype::u8, {46});
  b.add(root + "first.weight_scale", Dtype::f32, {k_dit_width, 1});
  b.add(root + "first.bias", Dtype::f32, {k_dit_width});
  b.matrix(root + "last.linear", k_patch_size * k_patch_size * k_latent_channels, k_dit_width);
  b.add(root + "last.linear.bias", Dtype::f32, {k_patch_size * k_patch_size * k_latent_channels});
  b.add(root + "last.modulation.lin", Dtype::bf16, {2, k_dit_width});
  b.add(root + "last.norm.scale", Dtype::bf16, {k_dit_width});
  b.add(root + "tmlp.0.weight", Dtype::i8, {k_dit_width, k_timestep_dim});
  b.add(root + "tmlp.0.comfy_quant", Dtype::u8, {46});
  b.add(root + "tmlp.0.weight_scale", Dtype::f32, {k_dit_width, 1});
  b.add(root + "tmlp.0.bias", Dtype::f32, {k_dit_width});
  b.matrix(root + "tmlp.2", k_dit_width, k_dit_width);
  b.add(root + "tmlp.2.bias", Dtype::f32, {k_dit_width});
  b.matrix(root + "tproj.1", 6 * k_dit_width, k_dit_width);
  b.add(root + "tproj.1.bias", Dtype::f32, {6 * k_dit_width});
  b.add(root + "txtfusion.projector.weight", Dtype::i8, {1, k_text_layers});
  b.add(root + "txtfusion.projector.comfy_quant", Dtype::u8, {46});
  b.add(root + "txtfusion.projector.weight_scale", Dtype::f32, {});
  b.add(root + "txtmlp.0.scale", Dtype::bf16, {text_dim});
  b.matrix(root + "txtmlp.1", k_dit_width, text_dim);
  b.add(root + "txtmlp.1.bias", Dtype::f32, {k_dit_width});
  b.matrix(root + "txtmlp.3", k_dit_width, k_dit_width);
  b.add(root + "txtmlp.3.bias", Dtype::f32, {k_dit_width});
  return out;
}

TensorLookup safetensors_lookup(const Safetensors& st) {
  return [&st](std::string_view name) -> std::optional<TensorDesc> {
    if (!st.has(name)) return std::nullopt;
    const TensorView& v = st.at(name);
    return TensorDesc{v.dtype, v.shape};
  };
}

std::optional<std::string> check_expected(const std::vector<ExpectedTensor>& expected, const TensorLookup& lookup) {
  for (const ExpectedTensor& e : expected) {
    const std::optional<TensorDesc> got = lookup(e.name);
    if (!got) return "missing tensor " + e.name;
    if (got->dtype != e.desc.dtype)
      return e.name + ": dtype " + dtype_name(got->dtype) + ", expected " + dtype_name(e.desc.dtype);
    if (got->shape != e.desc.shape) return e.name + ": shape " + format_shape(got->shape) + ", expected " +
                                                format_shape(e.desc.shape);
  }
  return std::nullopt;
}

std::optional<std::string> check_stored(const std::vector<StoredTensor>& expected, const TensorLookup& lookup) {
  for (const StoredTensor& e : expected) {
    const std::optional<TensorDesc> got = lookup(e.name);
    if (!got) return "missing tensor " + e.name;
    if (got->dtype != e.dtype)
      return e.name + ": dtype " + dtype_name(got->dtype) + ", expected " + dtype_name(e.dtype);
    if (got->shape != e.shape)
      return e.name + ": shape " + format_shape(got->shape) + ", expected " + format_shape(e.shape);
  }
  return std::nullopt;
}

void validate_text_encoder(const Safetensors& st) {
  const std::vector<StoredTensor> expected = text_stored_expected();
  if (const std::optional<std::string> err = check_stored(expected, safetensors_lookup(st)))
    throw std::runtime_error(st.path().string() + ": " + *err);
  if (st.names().size() != expected.size())
    throw std::runtime_error(st.path().string() + ": unexpected tensor count " + std::to_string(st.names().size()));
  for (const StoredTensor& e : expected) {
    if (e.dtype != Dtype::i8) continue;
    const std::string base = e.name.substr(0, e.name.size() - std::string_view(".weight").size());
    const int cols = static_cast<int>(e.shape[1]);
    if (quant::require_convrot_groupsize(st, base, cols) != 256)
      throw std::runtime_error(st.path().string() + ": ConvRot group must be 256 for " + e.name);
    const int rows = static_cast<int>(e.shape[0]);
    std::vector<float> scales(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(st, base, rows, scales.data());
  }
}

void validate_vae(const Safetensors& st) {
  const std::vector<StoredTensor> expected = vae_stored_expected();
  if (const std::optional<std::string> err = check_stored(expected, safetensors_lookup(st)))
    throw std::runtime_error(st.path().string() + ": " + *err);
  if (st.names().size() != expected.size())
    throw std::runtime_error(st.path().string() + ": unexpected tensor count " + std::to_string(st.names().size()));
}

void validate_dit(const Safetensors& st) {
  const std::vector<ExpectedTensor> expected = dit_expected();
  if (const std::optional<std::string> err = check_expected(expected, safetensors_lookup(st)))
    throw std::runtime_error(st.path().string() + ": " + *err);
  if (st.names().size() != expected.size())
    throw std::runtime_error(st.path().string() + ": unexpected tensor count " + std::to_string(st.names().size()));
  for (const ExpectedTensor& e : expected) {
    if (e.desc.dtype != Dtype::i8) continue;
    const std::string base = e.name.substr(0, e.name.size() - std::string_view(".weight").size());
    const std::optional<quant::ComfyQuantSpec> spec = quant::parse_comfy_quant(st, base);
    if (!spec || spec->format != "int8_tensorwise" || (spec->convrot && *spec->convrot))
      throw std::runtime_error(st.path().string() + ": unsupported quantization for " + e.name);
    const int rows = static_cast<int>(e.desc.shape[0]);
    std::vector<float> scales(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(st, base, rows, scales.data());
  }
}

}
