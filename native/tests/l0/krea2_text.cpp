#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/krea2/config.h"
#include "models/krea2/text.h"
#include "models/common/tokenizer_io.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using namespace tela;

namespace {

#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)

const char* env_or(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v && *v ? v : fallback;
}

std::string krea2_format(std::string_view prompt) {
  std::string out =
      "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
      "relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
  out.append(prompt);
  out.append("<|im_end|>\n<|im_start|>assistant\n");
  return out;
}

}

int main() {
  return check::run("krea2_text", [] {
    const std::filesystem::path assets = env_or("TELA_KREA2_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_KREA2_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("krea2_text: skip (set TELA_KREA2_ASSETS and TELA_KREA2_STAGES)\n");
      return;
    }
    const std::string prompt =
        "A single cobalt-blue ceramic teacup on a wooden windowsill after rain, soft natural window light, a sharply "
        "defined rim, blurred green foliage behind the glass. A quiet editorial still life, realistic photography.";
    auto checkpoint = std::make_shared<Safetensors>(
        assets / "text_encoders/krea2/qwen3vl_4b_uncensored_int8_convrot.safetensors");
    tela::models::krea2::TextEncoder enc(checkpoint, nullptr);
    const seppia::text::Tokenizer tok = tokenizer_io::load("K:/comfyui/comfy/text_encoders/qwen25_tokenizer");

    const std::string formatted = krea2_format(prompt);
    const std::vector<std::int32_t> ids = tok.encode(formatted, true);

    Safetensors stages{stages_path};
    std::vector<std::int64_t> want_ids;
    const auto& tv = stages.at("tokens.positive");
    CHECK(tv.dtype == Dtype::i64);
    want_ids.resize(tv.bytes / sizeof(std::int64_t));
    std::memcpy(want_ids.data(), tv.data, tv.bytes);
    std::printf("krea2_text ids: got %zu want %zu\n", ids.size(), want_ids.size());
    CHECK(ids.size() == want_ids.size());
    int mismatches = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] != static_cast<std::int32_t>(want_ids[i])) {
        if (mismatches < 5) std::printf("  id[%zu]=%d want=%lld\n", i, ids[i], (long long)want_ids[i]);
        ++mismatches;
      }
    }
    CHECK(mismatches == 0);

    int seen = 0, cut = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == 151644 && seen < 2) {
        ++seen;
        if (seen == 2) cut = static_cast<int>(i) + 3;
      }
    }
    CHECK(cut > 3 && cut < static_cast<int>(ids.size()));
    CHECK(ids[cut - 3] == 151644 && ids[cut - 2] == 872 && ids[cut - 1] == 198);
    const auto& cut_tv = stages.at("token_cut");
    CHECK(cut_tv.dtype == Dtype::i64);
    const std::int64_t want_cut = *reinterpret_cast<const std::int64_t*>(cut_tv.data);
    CHECK(cut == want_cut);

    const std::vector<std::int32_t> body(ids.begin() + cut, ids.end());
    const int rows = static_cast<int>(body.size());
    std::printf("krea2_text rows=%d cut=%d\n", rows, cut);
    CHECK(rows == 48);

    const std::vector<__nv_bfloat16> out = enc.encode(ids, cut, nullptr);

    const auto& want = stages.at("encoder.positive");
    const std::vector<__nv_bfloat16> expected = check::read<__nv_bfloat16>(stages, "encoder.positive");
    CHECK(want.shape.size() == 4 && want.shape[1] == 48 && want.shape[2] == 12 && want.shape[3] == 2560);
    CHECK(out.size() == expected.size());
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r) {
      for (int t = 0; t < 12; ++t) {
        for (int k = 0; k < 2560; ++k) {
          const double a = __bfloat162float(out[(std::size_t(r) * 12 + t) * 2560 + k]);
          const double b = __bfloat162float(expected[(std::size_t(r) * 12 + t) * 2560 + k]);
          num += (a - b) * (a - b);
          den += b * b;
        }
      }
    }
    const double err = std::sqrt(num / (den + 1e-30));
    std::printf("krea2_text taps relative L2: %.6f\n", err);
    CHECK(err < 0.08);
  });
}
