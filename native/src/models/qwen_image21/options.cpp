#include "models/qwen_image21/options.h"

#include "core/parse.h"
#include "models/qwen_image21/checkpoint.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::qwen_image21 {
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
  const std::string parent_low = ascii_lower(parse::utf8_from_path(parent.filename()));
  if (parent_low.find("qwen") != std::string::npos) return grand.parent_path();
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
    if (dir_low.find("qwen") != std::string::npos) return file;
    for (std::string_view needle : needles) {
      if (low.find(ascii_lower(needle)) != std::string::npos) return file;
    }
  }
  return {};
}

}  // namespace

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpMode;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpMode::deny, .model_subdir = "vae"},
      {.key = "shift", .kind = OptionKind::number, .http = HttpMode::allow},
      {.key = "resolution", .kind = OptionKind::integer, .http = HttpMode::allow},
  };
  return k_defs;
}

engine::ModelSpec model_spec() noexcept {
  engine::ModelSpec ms{};
  ms.family = "qwen_image21";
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
  if (base.has_explicit_cfg) opts.cfg = static_cast<double>(base.cfg_scale);
  for (const std::string& raw : base.extra) {
    const parse::OptionPair pair = split_pair(raw);
    const std::string_view key = pair.key;
    const std::string_view value = pair.value;
    if (key == "vae") {
      if (value.empty()) fail("vae", value, "path must not be empty");
      opts.vae = parse::path_from_utf8(value);
    } else if (key == "shift") {
      opts.shift = parse::number<double>("shift", value, value);
    } else if (key == "cfg") {
      opts.cfg = parse::number<double>("cfg", value, value);
    } else if (key == "resolution") {
      opts.resolution = parse::number<int>("resolution", value, value);
    }
  }
  return opts;
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts) {
  if (!opts.vae.empty()) return opts.vae;
  if (base.checkpoint.empty()) return {};
  const fs::path root = model_root_for(base.checkpoint);
  for (const fs::path& dir : {root / "vae" / "qwen-image2.1", root / "vae" / "qwen_image2.1", root / "vae"}) {
    if (const fs::path found = first_safetensors_containing(dir, {"qwen", "vae"}); !found.empty()) return found;
  }
  return {};
}

fs::path resolve_text_encoder_path(const engine::Options& base) {
  if (!base.text_encoder.empty()) return base.text_encoder;
  if (base.checkpoint.empty()) return {};
  const fs::path root = model_root_for(base.checkpoint);
  for (const fs::path& dir :
       {root / "text_encoders" / "qwen-image2.1", root / "text_encoders" / "qwen_image2.1", root / "text_encoders"}) {
    if (const fs::path found = first_safetensors_containing(dir, {"qwen3vl", "qwen", "int8"}); !found.empty())
      return found;
  }
  return {};
}

fs::path resolve_tokenizer_path(const engine::Options& base) {
  if (!base.tokenizer.empty()) return base.tokenizer;
  std::vector<fs::path> cands;
  if (!base.text_encoder.empty()) {
    cands.push_back(base.text_encoder.parent_path() / "tokenizer");
    cands.push_back(base.text_encoder.parent_path() / "qwen25_tokenizer");
  }
  if (!base.checkpoint.empty()) {
    const fs::path root = model_root_for(base.checkpoint);
    cands.push_back(root / "text_encoders" / "qwen-image2.1" / "tokenizer");
    cands.push_back(root / "text_encoders" / "qwen25_tokenizer");
    cands.push_back(root / "tokenizer");
  }
  for (const fs::path& cand : cands) {
    if (is_tokenizer_dir(cand)) return cand;
  }
  return {};
}

void validate(const engine::Options& base) {
  if (base.has_explicit_cfg && !(std::isfinite(base.cfg_scale) && base.cfg_scale > 0.f)) {
    throw parse::ValidationError("qwen_image21: --cfg must be positive", "cfg");
  }
  if (base.has_explicit_sampler && !base.sampler_name.empty() && ascii_lower(base.sampler_name) != "euler") {
    throw parse::ValidationError("qwen_image21: only --sampler euler is supported (got '" + base.sampler_name + "')",
                                 "sampler");
  }
  if (base.steps < 0) throw parse::ValidationError("qwen_image21: --steps must be >= 1", "steps");
  if (base.overrides.weights && *base.overrides.weights != linear::Format::int8) {
    throw parse::ValidationError("qwen_image21: checkpoint is pre-quantized INT8; only --quant dit=int8 is supported",
                                 "quant");
  }
  if (!base.loras.empty()) throw parse::ValidationError("qwen_image21: LoRA is not supported", "lora");
  if (!base.dials.empty()) throw parse::ValidationError("qwen_image21: dials are not supported", "dial");
  if (!base.prompt_refs.empty()) {
    throw parse::ValidationError("qwen_image21: prompt references are not supported", "prompt-refs");
  }
  if (!base.controlnet.empty()) {
    throw parse::ValidationError("qwen_image21: controlnet is not supported", "controlnet");
  }
  if (base.upscaler.has_value()) throw parse::ValidationError("qwen_image21: upscaling is not supported", "upscaler");
  const Options opts = parse(base);
  if (opts.steps < 1) throw parse::ValidationError("qwen_image21: --steps must be >= 1", "steps");
  if (!(std::isfinite(opts.shift) && opts.shift > 0.0)) {
    throw parse::ValidationError("qwen_image21: --shift must be a positive number", "shift");
  }
  if (!(std::isfinite(opts.cfg) && opts.cfg > 0.0)) {
    throw parse::ValidationError("qwen_image21: --cfg must be positive", "cfg");
  }
  if (opts.resolution < 0 || opts.resolution > 4096) {
    throw parse::ValidationError("qwen_image21: --resolution must be between 0 and 4096", "resolution");
  }
  if (!base.checkpoint.empty()) {
    const fs::path vae_path = resolve_vae_path(base, opts);
    if (vae_path.empty()) throw parse::ValidationError("qwen_image21: VAE not found (pass --vae <path>)", "vae");
    std::error_code ec;
    if (!fs::is_regular_file(vae_path, ec) || ec) {
      throw parse::ValidationError("qwen_image21: VAE file not found: " + parse::utf8_from_path(vae_path), "vae");
    }
    const fs::path te_path = resolve_text_encoder_path(base);
    if (te_path.empty()) {
      throw parse::ValidationError("qwen_image21: text encoder not found (pass --text-encoder <path>)",
                                   "text-encoder");
    }
    if (!fs::is_regular_file(te_path, ec) || ec) {
      throw parse::ValidationError("qwen_image21: text encoder file not found: " + parse::utf8_from_path(te_path),
                                   "text-encoder");
    }
    if (!base.tokenizer.empty() && !is_tokenizer_dir(base.tokenizer)) {
      throw parse::ValidationError("qwen_image21: tokenizer directory invalid: " + parse::utf8_from_path(base.tokenizer),
                                   "tokenizer");
    }
    const fs::path tok_path = resolve_tokenizer_path(base);
    if (tok_path.empty()) {
      throw parse::ValidationError("qwen_image21: tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
    }
  }
}

}  // namespace tela::models::qwen_image21
