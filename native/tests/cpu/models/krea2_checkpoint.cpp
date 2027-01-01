#include "common/test_support.h"

#include "models/krea2/checkpoint.h"
#include "models/krea2/config.h"

#include <cstdlib>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::krea2;

using Table = std::map<std::string, tela::models::krea2::TensorSpec>;

Table baseline() {
  Table m;
  for (const ExpectedTensor& e : dit_expected()) m.emplace(e.name, e.desc);
  return m;
}

std::optional<std::string> check_table(const Table& m) {
  const std::vector<ExpectedTensor> expected = dit_expected();
  const TensorLookup lookup = [&m](std::string_view name) -> std::optional<tela::models::krea2::TensorSpec> {
    const auto it = m.find(std::string(name));
    if (it == m.end()) return std::nullopt;
    return it->second;
  };
  return check_expected(expected, lookup);
}

void test_schema() {
  const std::vector<ExpectedTensor> expected = dit_expected();
  require(expected.size() == 958, "Krea2 DiT schema must contain 958 records");
  const Table m = baseline();
  require(m.size() == expected.size(), "DiT schema names must be unique");
  require(!check_table(m).has_value(), "complete schema must pass");
  require(m.at("model.diffusion_model.blocks.27.attn.gate.weight").shape ==
              std::vector<std::int64_t>({6144, 6144}),
          "DiT attention gate shape");
  require(m.at("model.diffusion_model.blocks.0.attn.wk.weight").shape ==
              std::vector<std::int64_t>({1536, 6144}),
          "DiT KV projection shape");
  require(m.at("model.diffusion_model.txtfusion.projector.weight_scale").shape.empty(),
          "projector scale is a scalar");
}

void test_mutations() {
  {
    Table m = baseline();
    m.erase("model.diffusion_model.blocks.3.mlp.down.weight");
    const std::optional<std::string> err = check_table(m);
    require(err && err->find("missing") != std::string::npos, "missing weight must fail");
  }
  {
    Table m = baseline();
    m["model.diffusion_model.blocks.3.attn.gate.weight"].dtype = Dtype::bf16;
    const std::optional<std::string> err = check_table(m);
    require(err && err->find("dtype") != std::string::npos, "wrong dtype must fail");
  }
  {
    Table m = baseline();
    m["model.diffusion_model.blocks.5.attn.wk.weight"].shape = {6144, 6144};
    const std::optional<std::string> err = check_table(m);
    require(err && err->find("shape") != std::string::npos, "wrong KV shape must fail");
  }
  {
    Table m = baseline();
    m["model.diffusion_model.txtfusion.refiner_blocks.1.attn.qknorm.knorm.scale"].shape = {2560};
    const std::optional<std::string> err = check_table(m);
    require(err && err->find("shape") != std::string::npos, "wrong norm shape must fail");
  }
  {
    Table m = baseline();
    m["model.diffusion_model.first.bias"].dtype = Dtype::bf16;
    const std::optional<std::string> err = check_table(m);
    require(err && err->find("dtype") != std::string::npos, "wrong bias dtype must fail");
  }
}

void test_stored_tables() {
  const std::vector<StoredTensor> text = text_stored_expected();
  const std::vector<StoredTensor> vae = vae_stored_expected();
  require(text.size() == 1724, "text checkpoint record count");
  require(vae.size() == 194, "VAE checkpoint record count");
  std::size_t i8 = 0, quant = 0, scale = 0, input_scale = 0;
  for (const StoredTensor& e : text) {
    if (e.dtype == Dtype::i8 && e.name.starts_with("model.language_model.")) {
      ++i8;
      require(e.shape.size() == 2 && e.shape[1] % 256 == 0, "ConvRot matrix shape");
    }
    if (!e.name.starts_with("model.language_model.")) continue;
    if (e.name.ends_with(".comfy_quant")) ++quant;
    if (e.name.ends_with(".weight_scale")) ++scale;
    if (e.name.ends_with(".input_scale")) ++input_scale;
  }
  require(i8 == 245 && quant == 245 && scale == 245 && input_scale == 245, "text quant companion counts");
  for (const StoredTensor& e : vae) require(e.dtype == Dtype::f32, "VAE records are FP32");
}

void test_real_files() {
  const char* root = std::getenv("TELA_KREA2_ASSETS");
  if (!root || !*root) return;
  const std::filesystem::path dir(root);
  const Safetensors dit(dir / "diffusion_models/krea2/Krea2-kreamania_v3_int8.safetensors");
  validate_dit(dit);
  const Safetensors text(dir / "text_encoders/krea2/qwen3vl_4b_uncensored_int8_convrot.safetensors");
  validate_text_encoder(text);
  const Safetensors vae(dir / "vae/krea2/krea2RealVae_v10.safetensors");
  validate_vae(vae);
}

}

int main() {
  return check::run("krea2_checkpoint", [] {
    test_schema();
    test_mutations();
    test_stored_tables();
    test_real_files();
  });
}
