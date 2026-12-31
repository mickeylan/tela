#pragma once

#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/moss_image/config.h"

#include <filesystem>
#include <optional>
#include <span>

namespace tela::models::moss_image {

struct Options {
  std::filesystem::path vae;
  int steps = k_default_steps;
  double cfg = k_default_cfg;
};

std::span<const engine::OptionDef> option_defs() noexcept;
engine::ModelSpec model_spec() noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

Options parse(const engine::Options& base);
void validate(const engine::Options& base);

std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts);
std::filesystem::path resolve_text_encoder_path(const engine::Options& base);
std::filesystem::path resolve_tokenizer_path(const engine::Options& base);

}  // namespace tela::models::moss_image
