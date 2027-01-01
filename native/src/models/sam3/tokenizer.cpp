#include "models/sam3/tokenizer.h"

#include "text/unicode.h"
#include "utf8proc/utf8proc.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::sam3 {
namespace {

using seppia::text::unicode::CodepointSpan;
using seppia::text::unicode::utf8_codepoints;

constexpr const char* k_word_suffix = "</w>";

std::string trim_py(std::string_view sv) {
  return std::string(seppia::text::unicode::py_strip(sv));
}

bool is_letter(std::int32_t cp) {
  const utf8proc_property_t* p = utf8proc_get_property(cp);
  return p->category == UTF8PROC_CATEGORY_LU || p->category == UTF8PROC_CATEGORY_LL ||
         p->category == UTF8PROC_CATEGORY_LT || p->category == UTF8PROC_CATEGORY_LM ||
         p->category == UTF8PROC_CATEGORY_LO;
}

bool is_number(std::int32_t cp) {
  const utf8proc_property_t* p = utf8proc_get_property(cp);
  return p->category == UTF8PROC_CATEGORY_ND || p->category == UTF8PROC_CATEGORY_NL ||
         p->category == UTF8PROC_CATEGORY_NO;
}

bool is_space(std::int32_t cp) {
  return seppia::text::unicode::is_regex_space(cp);
}

std::string normalize_clip(std::string_view raw) {
  std::string s = seppia::text::unicode::normalize_nfc(raw);
  std::string collapsed;
  collapsed.reserve(s.size());
  bool in_space = false;
  for (const CodepointSpan& cp : utf8_codepoints(s, "sam3 tokenizer")) {
    if (is_space(cp.value)) {
      if (!in_space) collapsed.push_back(' ');
      in_space = true;
    } else {
      collapsed.append(s, cp.offset, cp.length);
      in_space = false;
    }
  }
  return seppia::text::unicode::py_lower(collapsed);
}

std::array<std::string, 256> make_byte_chars() {
  std::array<std::string, 256> out;
  std::vector<int> bs;
  for (int b = int('!'); b <= int('~'); ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  std::array<bool, 256> seen{};
  for (int b : bs) seen[std::size_t(b)] = true;
  for (int b = 0; b < 256; ++b) {
    if (seen[std::size_t(b)]) continue;
    bs.push_back(b);
    cs.push_back(256 + n);
    ++n;
  }
  for (std::size_t i = 0; i < bs.size(); ++i) {
    out[std::size_t(bs[i])] = seppia::text::unicode::codepoint_to_utf8(cs[i]);
  }
  return out;
}

std::string byte_encode(std::string_view piece, const std::vector<std::string>& byte_chars) {
  std::string out;
  out.reserve(piece.size() * 2);
  for (unsigned char b : piece) out += byte_chars[std::size_t(b)];
  return out;
}

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

}  // namespace

std::vector<PromptPart> parse_prompts(std::string_view raw) {
  std::string text(raw);
  text.erase(std::remove(text.begin(), text.end(), '('), text.end());
  text.erase(std::remove(text.begin(), text.end(), ')'), text.end());
  std::vector<PromptPart> result;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t comma = text.find(',', start);
    const std::size_t end = comma == std::string::npos ? text.size() : comma;
    std::string part = trim_py(std::string_view(text).substr(start, end - start));
    if (!part.empty()) {
      bool matched = false;
      for (std::size_t colon = part.find(':'); colon != std::string::npos;
           colon = part.find(':', colon + 1)) {
        const std::string left = trim_py(std::string_view(part).substr(0, colon));
        if (left.empty()) continue;
        const std::string right = trim_py(std::string_view(part).substr(colon + 1));
        if (right.empty()) continue;
        bool digits_only = true;
        for (char c : right) {
          if (!((c >= '0' && c <= '9') || c == '.')) {
            digits_only = false;
            break;
          }
        }
        if (!digits_only) continue;
        double value = 0.0;
        try {
          std::size_t used = 0;
          value = std::stod(right, &used);
          if (used != right.size() || !std::isfinite(value)) continue;
        } catch (const std::exception&) {
          continue;
        }
        const double rounded = std::nearbyint(value);
        const int max_det = rounded >= double(std::numeric_limits<int>::max())
                                ? std::numeric_limits<int>::max()
                                : int(rounded);
        result.push_back({left, std::max(1, max_det)});
        matched = true;
        break;
      }
      if (!matched) result.push_back({part, 1});
    }
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return result;
}

ClipTokenizer::ClipTokenizer(const std::filesystem::path& directory) {
  const auto vocab_path = directory / "vocab.json";
  const auto merges_path = directory / "merges.txt";
  std::ifstream vf(vocab_path, std::ios::binary);
  if (!vf) throw std::runtime_error("sam3 tokenizer: cannot open " + vocab_path.string());
  nlohmann::json json;
  vf >> json;
  if (!json.is_object()) throw std::runtime_error("sam3 tokenizer: invalid vocab.json");
  vocab_.reserve(json.size() * 2);
  for (auto it = json.begin(); it != json.end(); ++it) vocab_.emplace(it.key(), it.value().get<std::int32_t>());

  std::ifstream mf(merges_path, std::ios::binary);
  if (!mf) throw std::runtime_error("sam3 tokenizer: cannot open " + merges_path.string());
  std::string line;
  int rank = 0;
  while (std::getline(mf, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    ranks_.emplace(line, rank++);
  }
  const auto table = make_byte_chars();
  byte_chars_.assign(table.begin(), table.end());
}

std::vector<std::int32_t> ClipTokenizer::encode(std::string_view text) const {
  const std::string normalized = normalize_clip(text);
  const auto cps = utf8_codepoints(normalized, "sam3 tokenizer");
  std::vector<std::int32_t> content;
  auto add_piece = [&](std::string_view piece) {
    const std::string encoded = byte_encode(piece, byte_chars_);
    std::vector<std::string> symbols;
    for (const CodepointSpan& cp : utf8_codepoints(encoded, "sam3 byte bpe")) {
      symbols.emplace_back(encoded.substr(cp.offset, cp.length));
    }
    if (symbols.empty()) return;
    symbols.back() += k_word_suffix;
    while (symbols.size() > 1) {
      int best_rank = std::numeric_limits<int>::max();
      std::size_t best_index = std::string::npos;
      for (std::size_t k = 0; k + 1 < symbols.size(); ++k) {
        const std::string key = symbols[k] + " " + symbols[k + 1];
        const auto it = ranks_.find(key);
        if (it != ranks_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_index = k;
        }
      }
      if (best_index == std::string::npos) break;
      symbols[best_index] += symbols[best_index + 1];
      symbols.erase(symbols.begin() + std::ptrdiff_t(best_index) + 1);
    }
    for (const std::string& s : symbols) {
      const auto it = vocab_.find(s);
      content.push_back(it == vocab_.end() ? k_clip_end_token : it->second);
    }
  };

  std::size_t i = 0;
  while (i < cps.size()) {
    const CodepointSpan& cp = cps[i];
    if (is_space(cp.value)) {
      ++i;
      continue;
    }
    const std::string_view rest = std::string_view(normalized).substr(cp.offset);
    if (starts_with(rest, "<|startoftext|>")) {
      content.push_back(k_clip_start_token);
      i += 15;
      continue;
    }
    if (starts_with(rest, "<|endoftext|>")) {
      content.push_back(k_clip_end_token);
      i += 13;
      continue;
    }
    bool contraction = false;
    if (cp.length == 1 && cp.value == '\'') {
      static constexpr std::string_view k_contractions[] = {"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"};
      for (std::string_view c : k_contractions) {
        if (starts_with(rest, c)) {
          add_piece(rest.substr(0, c.size()));
          i += c.size();
          contraction = true;
          break;
        }
      }
    }
    if (contraction) continue;

    const std::size_t begin = cp.offset;
    std::size_t end = begin;
    if (is_letter(cp.value)) {
      std::size_t j = i;
      while (j < cps.size() && is_letter(cps[j].value)) {
        end = cps[j].offset + cps[j].length;
        ++j;
      }
      i = j;
    } else if (is_number(cp.value)) {
      end = cp.offset + cp.length;
      ++i;
    } else {
      std::size_t j = i;
      while (j < cps.size() && !is_space(cps[j].value) && !is_letter(cps[j].value) &&
             !is_number(cps[j].value)) {
        end = cps[j].offset + cps[j].length;
        ++j;
      }
      i = j;
    }
    add_piece(std::string_view(normalized).substr(begin, end - begin));
  }

  std::vector<std::int32_t> ids(std::size_t(k_clip_max_length), k_clip_pad_token);
  ids[0] = k_clip_start_token;
  const int max_content = k_clip_max_length - 2;
  const int n = std::min<int>(int(content.size()), max_content);
  for (int k = 0; k < n; ++k) ids[std::size_t(k + 1)] = content[std::size_t(k)];
  ids[std::size_t(n + 1)] = k_clip_end_token;
  return ids;
}

std::vector<std::int32_t> ClipTokenizer::attention_mask(const std::vector<std::int32_t>& ids) {
  std::vector<std::int32_t> mask(ids.size(), 0);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    mask[i] = 1;
    if (ids[i] == k_clip_end_token) break;
  }
  return mask;
}

}  // namespace tela::models::sam3
