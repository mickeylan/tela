#pragma once

#include "core/safetensors.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::krea2 {

struct TensorSpec {
  Dtype dtype = Dtype::bf16;
  std::vector<std::int64_t> shape;
  bool operator==(const TensorSpec&) const = default;
};

struct ExpectedTensor {
  std::string name;
  TensorSpec desc;
};

using TensorLookup = std::function<std::optional<TensorSpec>(std::string_view)>;

struct StoredTensor {
  std::string name;
  Dtype dtype = Dtype::f32;
  std::vector<std::int64_t> shape;
};

std::vector<ExpectedTensor> dit_expected();
std::vector<StoredTensor> text_stored_expected();
std::vector<StoredTensor> vae_stored_expected();
std::optional<std::string> check_expected(const std::vector<ExpectedTensor>& expected, const TensorLookup& lookup);
std::optional<std::string> check_stored(const std::vector<StoredTensor>& expected, const TensorLookup& lookup);
TensorLookup safetensors_lookup(const Safetensors& st);
void validate_dit(const Safetensors& st);
void validate_text_encoder(const Safetensors& st);
void validate_vae(const Safetensors& st);

}
