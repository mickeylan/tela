#include "engine/pipeline_types.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"

#include <exception>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace tela::engine {
namespace {

namespace fs = std::filesystem;

}  // namespace

DecodeProbe probe_decode_segments(std::span<const DecodeLatentInput> inputs,
                                  std::span<const Family> available_families,
                                  bool check_exists,
                                  bool include_path_in_error) {
  if (inputs.empty()) {
    throw ValidationError("decode: at least one latent .safetensors input is required", "inputs");
  }

  std::string resolved_family;
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    const fs::path& segment_path = inputs[index].path;
    if (check_exists) {
      if (include_path_in_error) {
        check_file(segment_path, "decode");
      } else {
        std::error_code ec;
        if (!fs::exists(segment_path, ec) || ec || !fs::is_regular_file(segment_path, ec) || ec) {
          throw ValidationError(std::format("decode: segment {} does not exist or is not a regular file", index),
                                "inputs");
        }
      }
    }
    std::optional<Safetensors> safetensors_opt;
    try {
      safetensors_opt.emplace(segment_path);
    } catch (const parse::ValidationError&) {
      throw;
    } catch (const std::exception& err) {
      throw ValidationError(
          std::format("decode: invalid safetensors file for segment {}: {}", index,
                      parse::strip_path_prefix(err.what(), segment_path)),
          "inputs");
    }
    const auto& metadata = safetensors_opt->metadata();
    std::string segment_family;
    if (const auto family_it = metadata.find("family"); family_it != metadata.end()) {
      segment_family = parse::ascii_lower(parse::trim(family_it->second));
    }
    if (segment_family.empty()) {
      const auto format_it = metadata.find("format");
      if (format_it != metadata.end()) {
        const std::string_view format_value = parse::trim(format_it->second);
        for (const Family& candidate : available_families) {
          if (candidate.decode_spec.legacy_format != nullptr &&
              format_value == candidate.decode_spec.legacy_format &&
              candidate.name != nullptr && *candidate.name != '\0') {
            segment_family = parse::ascii_lower(candidate.name);
            break;
          }
        }
      }
    }
    if (segment_family.empty()) {
      if (include_path_in_error) {
        throw ValidationError(
            std::format("decode: '{}' is missing 'family' metadata (expected a tela latent file)",
                        parse::utf8_from_path(segment_path)),
            "inputs");
      }
      throw ValidationError(
          std::format("decode: segment {} is missing 'family' metadata (expected a tela latent file)", index),
          "inputs");
    }
    if (index == 0) {
      resolved_family = std::move(segment_family);
    } else if (segment_family != resolved_family) {
      throw ValidationError(
          std::format("decode: cannot mix latent families '{}' and '{}' across inputs", resolved_family,
                      segment_family),
          "inputs");
    }
  }

  const Family* matched = nullptr;
  for (const Family& candidate : available_families) {
    if (candidate.name != nullptr && parse::ascii_lower(candidate.name) == resolved_family) {
      matched = &candidate;
      break;
    }
  }
  if (!matched) {
    throw ValidationError(std::format("decode: unsupported latent family '{}'", resolved_family), "family");
  }
  if (!matched->decode_spec.supported && !matched->decode_latents) {
    throw ValidationError(std::format("decode: model family '{}' does not support `tela decode`", resolved_family),
                          "family");
  }
  if (matched->decode_spec.max_segments > 0 && inputs.size() > matched->decode_spec.max_segments) {
    throw ValidationError(
        std::format("decode: at most {} latent segments are supported for family '{}', got {}",
                    matched->decode_spec.max_segments, resolved_family, inputs.size()),
        "segments");
  }
  return DecodeProbe{matched, std::move(resolved_family)};
}

}  // namespace tela::engine
