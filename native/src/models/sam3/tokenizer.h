#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::models::sam3 {

inline constexpr int k_clip_max_length = 32;
inline constexpr int k_clip_start_token = 49406;
inline constexpr int k_clip_end_token = 49407;
inline constexpr int k_clip_pad_token = 0;

struct PromptPart {
  std::string text;
  int max_detections = 1;
};

std::vector<PromptPart> parse_prompts(std::string_view text);

class ClipTokenizer {
 public:
  explicit ClipTokenizer(const std::filesystem::path& directory);

  std::vector<std::int32_t> encode(std::string_view text) const;
  static std::vector<std::int32_t> attention_mask(const std::vector<std::int32_t>& ids);

 private:
  std::unordered_map<std::string, std::int32_t> vocab_;
  std::unordered_map<std::string, int> ranks_;
  std::vector<std::string> byte_chars_;
};

}  // namespace tela::models::sam3
