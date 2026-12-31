#include "models/krea2/options.h"

#include "core/parse.h"
#include "models/krea2/checkpoint.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::krea2 {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::split_pair;

bool is_tokenizer_dir(const fs::path& dir) noexcept {
  std::error_code ec;
  return fs::is_directory(dir, ec) && !ec &&
         (fs::is_regular_file(dir / "tokenizer.json", ec) ||
          (fs::is_regular_file(dir / "vocab.json", ec) && fs::is_regular_file(dir / "merges.txt", ec)));
}

fs::path model_root_for(const fs::path& checkpoint) {
  const fs::path parent = checkpoint.parent_path();
  const fs::path grand = parent.parent_path();
  if (ascii_lower(parse::utf8_from_path(parent.filename())) == "krea2") return grand.parent_path();
  return grand;
}

fs::path first_safetensors_containing(const fs::path& dir, std::initializer_list<std::string_view> needles) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec) || ec) return {};
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) break;
    std::error_code fec;
    if (!entry.is_regular_file(fec) || fec) continue;
    if (ascii_lower(parse::utf8_from_path(entry.path().extension())) != ".safetensors") continue;
    files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  const std::string dir_low = ascii_lower(parse::utf8_from_path(dir));
  for (const fs::path& file : files) {
    const std::string low = ascii_lower(parse::utf8_from_path(file.filename()));
    if (dir_low.find("krea2") != std::string::npos) return file;
    for (std::string_view needle : needles) {
      if (low.find(ascii_lower(needle)) != std::string::npos) return file;
    }
  }
  return {};
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpMode;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpMode::deny, .model_subdir = "vae"},
      {.key = "shift", .kind = OptionKind::number, .http = HttpMode::allow},
  };
  return k_defs;
}

engine::ModelSpec model_spec() noexcept {
  engine::ModelSpec ms{};
  ms.family = "krea2";
  ms.total_blocks = k_dit_layers;
  ms.spatial_multiple = k_spatial_multiple;
  ms.latent_channels = k_latent_channels;
  ms.default_fps = 0.f;
  ms.supports_video = false;
  ms.supports_audio = false;
  ms.requires_prompt = true;
  ms.is_upscaler = false;
  ms.supports_image = true;
  ms.supports_controlnet = false;
  ms.supports_dials = false;
  ms.supports_prompt_refs = false;
  ms.supports_spectral_trace = false;
  ms.min_vram_bytes = 0;
  return ms;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  try {
    validate_dit(st);
  } catch (...) {
    return std::nullopt;
  }
  return model_spec();
}

Options parse(const engine::Options& base) {
  Options opts{};
  if (base.steps > 0) opts.steps = base.steps;
  for (const std::string& raw : base.extra) {
    const parse::OptionPair pair = split_pair(raw);
    const std::string_view key = pair.key;
    const std::string_view value = pair.value;
    if (key == "vae") {
      if (value.empty()) fail("vae", value, "path must not be empty");
      opts.vae = parse::path_from_utf8(value);
    } else if (key == "shift") {
      opts.shift = parse::number<double>("shift", value, value);
    }
  }
  return opts;
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts) {
  if (!opts.vae.empty()) return opts.vae;
  if (base.checkpoint.empty()) return {};
  const fs::path root = model_root_for(base.checkpoint);
  for (const fs::path& dir : {root / "vae" / "krea2", root / "vae"}) {
    if (const fs::path found = first_safetensors_containing(dir, {"krea2", "qwen", "vae"}); !found.empty()) return found;
  }
  return {};
}

fs::path resolve_text_encoder_path(const engine::Options& base) {
  if (!base.text_encoder.empty()) return base.text_encoder;
  if (base.checkpoint.empty()) return {};
  const fs::path root = model_root_for(base.checkpoint);
  for (const fs::path& dir : {root / "text_encoders" / "krea2", root / "text_encoders"}) {
    if (const fs::path found = first_safetensors_containing(dir, {"qwen3vl", "krea2", "int8"}); !found.empty())
      return found;
  }
  return {};
}

fs::path resolve_tokenizer_path(const engine::Options& base) {
  if (!base.tokenizer.empty()) return base.tokenizer;
  std::vector<fs::path> cands;
  if (!base.text_encoder.empty()) cands.push_back(base.text_encoder.parent_path() / "tokenizer");
  if (!base.checkpoint.empty()) {
    const fs::path root = model_root_for(base.checkpoint);
    cands.push_back(root / "text_encoders" / "qwen25_tokenizer");
    cands.push_back(root / "tokenizer");
  }
  for (const fs::path& cand : cands) {
    if (is_tokenizer_dir(cand)) return cand;
  }
  return {};
}

void validate(const engine::Options& base) {
  if (base.has_explicit_cfg && base.cfg_scale > 1.0f) {
    throw parse::ValidationError("krea2: model is CFG-free (--cfg > 1 is not supported)", "cfg");
  }
  if (!base.prompt_neg.empty()) {
    throw parse::ValidationError("krea2: model is CFG-free (--prompt-neg is not supported)", "prompt-neg");
  }
  if (base.has_explicit_sampler && !base.sampler_name.empty() && ascii_lower(base.sampler_name) != "euler") {
    throw parse::ValidationError("krea2: only --sampler euler is supported (got '" + base.sampler_name + "')",
                                 "sampler");
  }
  if (base.steps < 0) {
    throw parse::ValidationError("krea2: --steps must be >= 1", "steps");
  }
  if (base.overrides.weights && *base.overrides.weights != linear::Format::int8) {
    throw parse::ValidationError("krea2: checkpoint is pre-quantized INT8; only --quant dit=int8 is supported",
                                 "quant");
  }
  const Options opts = parse(base);
  if (opts.steps < 1) {
    throw parse::ValidationError("krea2: --steps must be >= 1", "steps");
  }
  if (!std::isfinite(opts.shift) || opts.shift <= 0.0) {
    throw parse::ValidationError("krea2: --shift must be a positive number", "shift");
  }
  if (!base.checkpoint.empty()) {
    const fs::path vae_path = resolve_vae_path(base, opts);
    if (vae_path.empty()) {
      throw parse::ValidationError("krea2: VAE not found (pass --vae <path>)", "vae");
    }
    std::error_code ec;
    if (!fs::is_regular_file(vae_path, ec) || ec) {
      throw parse::ValidationError("krea2: VAE file not found: " + parse::utf8_from_path(vae_path), "vae");
    }
    const fs::path te_path = resolve_text_encoder_path(base);
    if (te_path.empty()) {
      throw parse::ValidationError("krea2: text encoder not found (pass --text-encoder <path>)", "text-encoder");
    }
    if (!fs::is_regular_file(te_path, ec) || ec) {
      throw parse::ValidationError("krea2: text encoder file not found: " + parse::utf8_from_path(te_path),
                                   "text-encoder");
    }
    if (!base.tokenizer.empty() && !is_tokenizer_dir(base.tokenizer)) {
      throw parse::ValidationError("krea2: tokenizer directory invalid: " + parse::utf8_from_path(base.tokenizer),
                                   "tokenizer");
    }
    const fs::path tok_path = resolve_tokenizer_path(base);
    if (tok_path.empty()) {
      throw parse::ValidationError("krea2: tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
    }
  }
}

}
