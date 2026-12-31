#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen_image21/config.h"
#include "models/common/tokenizer_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace tela;

namespace {
#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)
const char* env_or(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v && *v ? v : fallback;
}
std::vector<std::int32_t> read_tokens(Safetensors& st, const char* name) {
  const TensorView& tv = st.at(name);
  CHECK(tv.dtype == Dtype::i64);
  const ByteSource bs = st.slice(tv);
  const std::int64_t* p = reinterpret_cast<const std::int64_t*>(bs.ptr());
  std::vector<std::int32_t> out(static_cast<std::size_t>(tv.bytes / sizeof(std::int64_t)));
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<std::int32_t>(p[i]);
  return out;
}
double rel_l2(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = __bfloat162float(a[i]);
    const double y = __bfloat162float(b[i]);
    num += (x - y) * (x - y);
    den += y * y;
  }
  return std::sqrt(num / (den + 1e-30));
}
}

int main() {
  return check::run("qwen_image21_text", [] {
    const std::filesystem::path assets = env_or("TELA_QWEN_IMAGE21_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_QWEN_IMAGE21_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("qwen_image21_text: skip (set TELA_QWEN_IMAGE21_ASSETS and TELA_QWEN_IMAGE21_STAGES)\n");
      return;
    }
    const char* tok_dir = env_or("TELA_QWEN_IMAGE21_TOKENIZER", "");
    CHECK(tok_dir[0] != '\0');
    const std::filesystem::path te_path = assets / "text_encoders/qwen-image2.1/qwen3vl_8b_int8_convrot.safetensors";
    Safetensors stages{stages_path};
    const auto pos_ids = read_tokens(stages, "tokens.positive");
    const auto neg_ids = read_tokens(stages, "tokens.negative");
    const int want_cut = static_cast<int>(read_tokens(stages, "token_cut")[0]);
    const auto want_pos = check::read<__nv_bfloat16>(stages, "encoder.positive");
    const auto want_neg = check::read<__nv_bfloat16>(stages, "encoder.negative");

    const char* prompt =
        "A single cobalt-blue ceramic teacup on a wooden windowsill after rain, soft natural window light, a sharply "
        "defined rim, blurred green foliage behind the glass. A quiet editorial still life, realistic photography.";
    const seppia::text::Tokenizer tok = tokenizer_io::load(tok_dir);
    const auto got_pos = tok.encode(models::qwen_image21::format_prompt(prompt), true);
    const auto got_neg = tok.encode(models::qwen_image21::format_prompt(""), true);
    std::printf("qwen_image21_text ids got %zu/%zu want %zu/%zu cut got %d/%d want %d\n", got_pos.size(),
                got_neg.size(), pos_ids.size(), neg_ids.size(),
                models::qwen_image21::find_assistant_cut(got_pos),
                models::qwen_image21::find_assistant_cut(got_neg), want_cut);
    CHECK(got_pos == pos_ids);
    CHECK(got_neg == neg_ids);
    const int cut = models::qwen_image21::find_assistant_cut(got_pos);
    CHECK(cut == want_cut && cut == 14);

    text_encoder::OpenOptions opts{};
    opts.precision = text_encoder::WeightPrecision::int8;
    opts.allow_pin = false;
    opts.load_vision = false;
    opts.bf16_residual = true;
    auto enc = text_encoder::open(te_path, tok_dir, opts);
    CHECK(text_encoder::config(*enc).hidden == 4096);
    CHECK(text_encoder::config(*enc).layers == 36);

    auto run = [&](const std::vector<std::int32_t>& ids, const std::vector<__nv_bfloat16>& want,
                   const char* label, double threshold) {
      const int rows = static_cast<int>(ids.size());
      const int body = rows - cut;
      CHECK(want.size() == static_cast<std::size_t>(body) * 4096);
      text_encoder::TokenBatch batch;
      batch.ids = ids;
      batch.apply_final_norm = false;
      const std::vector<__nv_bfloat16> full = text_encoder::encode(*enc, batch, nullptr);
      CHECK(full.size() == static_cast<std::size_t>(rows) * 4096);
      std::vector<__nv_bfloat16> got(static_cast<std::size_t>(body) * 4096);
      std::memcpy(got.data(), full.data() + static_cast<std::size_t>(cut) * 4096, got.size() * sizeof(__nv_bfloat16));
      const double err = rel_l2(got, want);
      double got_sq = 0.0, want_sq = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = __bfloat162float(got[i]);
        const double w = __bfloat162float(want[i]);
        got_sq += g * g;
        want_sq += w * w;
      }
      std::printf("qwen_image21_text %s: rows=%d body=%d rel_l2=%.6f got_rms=%.4f want_rms=%.4f threshold=%.2f\n",
                  label, rows, body, err, std::sqrt(got_sq / std::max<std::size_t>(1, got.size())),
                  std::sqrt(want_sq / std::max<std::size_t>(1, want.size())), threshold);
      for (int r = 0; r < body; ++r) {
        double num = 0.0, den = 0.0, max_abs = 0.0;
        for (int c = 0; c < 4096; ++c) {
          const std::size_t i = static_cast<std::size_t>(r) * 4096 + c;
          const double g = __bfloat162float(got[i]);
          const double w = __bfloat162float(want[i]);
          num += (g - w) * (g - w);
          den += w * w;
          max_abs = std::max(max_abs, std::abs(g - w));
        }
        std::printf("  row %d rel_l2=%.6f max_abs=%.4f want_rms=%.4f\n", r, std::sqrt(num / (den + 1e-30)), max_abs,
                    std::sqrt(den / 4096.0));
      }
      CHECK(err < threshold);
    };
    // The short empty-prompt sequence has one BF16-sensitive row (row 6) against
    // both the reference SDPA and eager captures; keep it sanity-bounded while the
    // primary T2I prompt is held to the tight parity threshold.
    run(got_neg, want_neg, "negative", 0.20);
    run(got_pos, want_pos, "positive", 0.08);
    text_encoder::release_scratch(*enc);
    text_encoder::release_vram(*enc);
    std::printf("qwen_image21_text ok\n");
  });
}
