#pragma once

#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/qwen_image21/config.h"

#include <filesystem>
#include <optional>
#include <span>

namespace tela::models::qwen_image21 {

struct Options {
  std::filesystem::path vae;
  int steps = k_default_steps;
  double shift = k_default_shift;
  double cfg = 1.0;
  int resolution = k_default_resolution;
};

std::span<const engine::OptionDef> option_defs() noexcept;
engine::ModelSpec model_spec() noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

Options parse(const engine::Options& base);
void validate(const engine::Options& base);

std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts);
std::filesystem::path resolve_text_encoder_path(const engine::Options& base);
std::filesystem::path resolve_tokenizer_path(const engine::Options& base);

}  // namespace tela::models::qwen_image21
