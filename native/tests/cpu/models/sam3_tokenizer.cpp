#include "models/sam3/tokenizer.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using tela::models::sam3::ClipTokenizer;
using tela::models::sam3::parse_prompts;

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void check_ids(const ClipTokenizer& tok, const char* text, const std::vector<int>& expected) {
  const auto ids = tok.encode(text);
  check(ids.size() == 32, "ids size");
  const auto mask = ClipTokenizer::attention_mask(ids);
  std::size_t valid = 0;
  while (valid < mask.size() && mask[valid]) ++valid;
  for (std::size_t i = 0; i < valid; ++i) {
    if (i >= expected.size() || ids[i] != expected[i]) {
      std::cerr << "text=" << text << " pos=" << i << " got=" << ids[i] << " want="
                << (i < expected.size() ? expected[i] : -1) << "\n";
      throw std::runtime_error("token id mismatch");
    }
  }
  check(valid == expected.size(), "valid token count");
  for (std::size_t i = valid; i < ids.size(); ++i) {
    if (ids[i] != 0) {
      std::cerr << "pad mismatch text=" << text << " pos=" << i << " got=" << ids[i] << "\n";
      throw std::runtime_error("pad mismatch");
    }
  }
}

}  // namespace

int main() {
  const auto parsed = parse_prompts("human head, hair, human face");
  check(parsed.size() == 3, "three prompts");
  check(parsed[0].text == "human head" && parsed[0].max_detections == 1, "part0");
  check(parsed[1].text == "hair" && parsed[1].max_detections == 1, "part1");
  check(parsed[2].text == "human face" && parsed[2].max_detections == 1, "part2");
  const auto hand = parse_prompts("hand:2");
  check(hand.size() == 1 && hand[0].text == "hand" && hand[0].max_detections == 2, "hand:2");
  const auto parens = parse_prompts(" (hair) ");
  check(parens.size() == 1 && parens[0].text == "hair", "parens");
  const auto trailing = parse_prompts("a:1");
  check(trailing.size() == 1 && trailing[0].text == "a" && trailing[0].max_detections == 1, "a:1");
  const auto empty = parse_prompts(" , ");
  check(empty.empty(), "empty prompts");

  std::filesystem::path dir;
  if (const char* env = std::getenv("TELA_SAM3_TOKENIZER_DIR")) {
    dir = env;
  } else {
    dir = "K:/comfyui/comfy/sd1_tokenizer";
  }
  if (!std::filesystem::exists(dir / "vocab.json") || !std::filesystem::exists(dir / "merges.txt")) {
    std::cout << "sam3_tokenizer skip: tokenizer dir missing\n";
    return 77;
  }
  const ClipTokenizer tok(dir);
  check_ids(tok, "hair", {49406, 2225, 49407});
  check_ids(tok, "face", {49406, 1710, 49407});
  check_ids(tok, "human head", {49406, 2751, 1375, 49407});
  check_ids(tok, "hand", {49406, 2463, 49407});
  check_ids(tok, "hand:2", {49406, 2463, 281, 273, 49407});
  check_ids(tok, "the white socks of the woman on the right",
            {49406, 518, 1579, 8774, 539, 518, 2308, 525, 518, 1155, 49407});
  check_ids(tok, "two woman", {49406, 1237, 2308, 49407});
  check_ids(tok, "  Human   HEAD!", {49406, 2751, 1375, 256, 49407});
  check_ids(tok, "don't", {49406, 847, 713, 49407});
  check_ids(tok, "a  b\nc", {49406, 320, 321, 322, 49407});
  std::cout << "sam3_tokenizer ok\n";
  return 0;
}
