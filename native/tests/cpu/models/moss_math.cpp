#include "common/test_support.h"

#include "core/check.h"
#include "models/moss_image/config.h"
#include "models/moss_image/math.h"
#include "models/moss_image/text.h"
#include "models/common/tokenizer_io.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

using namespace tela;

namespace {

#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)

}

int main() {
  return check::run("moss_math", [] {
    const std::string prompt = " test prompt ";
    CHECK(models::moss_image::format_moss_prompt(prompt) ==
          "<|im_start|>user\ntest prompt<|im_end|>\n<|im_start|>assistant\n<think>\n");

    const std::vector<double> sigmas = models::moss_image::moss_schedule(30);
    CHECK(sigmas.size() == 31);
    const double expected_head[] = {1.0, 0.9929999709129333, 0.9850000143051147, 0.9779999852180481,
                                    0.968999981880188, 0.9599999785423279, 0.9509999752044678, 0.9409999847412109};
    for (std::size_t i = 0; i < 8; ++i) CHECK(sigmas[i] == expected_head[i]);
    const double expected_tail[] = {0.37700000405311584, 0.2840000092983246, 0.17000000178813934,
                                    0.024000000208616257, 0.0};
    for (std::size_t i = 0; i < 5; ++i) CHECK(sigmas[26 + i] == expected_tail[i]);

    float time[256] = {};
    models::moss_image::moss_time_features(1.0, time);
    CHECK(std::fabs(time[0] - static_cast<float>(std::cos(1000.0))) < 1e-5f);
    CHECK(std::fabs(time[128] - static_cast<float>(std::sin(1000.0))) < 1e-5f);
    const double f_last = std::pow(10000.0, -127.0 / 128.0);
    CHECK(std::fabs(time[127] - static_cast<float>(std::cos(1000.0 * f_last))) < 1e-5f);
    CHECK(std::fabs(time[255] - static_cast<float>(std::sin(1000.0 * f_last))) < 1e-5f);

    float pos[4 * models::moss_image::k_rope_axes] = {};
    for (int t = 0; t < 4; ++t)
      for (int axis = 0; axis < 4; ++axis)
        pos[t * 4 + axis] = static_cast<float>(t + 1) + 0.25f * static_cast<float>(axis);
    std::vector<float> cos_out(64 * models::moss_image::k_dit_head_dim);
    std::vector<float> sin_out(64 * models::moss_image::k_dit_head_dim);
    models::moss_image::moss_rope_features(pos, 4, cos_out.data(), sin_out.data());
    for (int t = 0; t < 4; ++t) {
      for (int d = 0; d < 64; ++d) {
        const float axis_pos = pos[t * 4 + d / 16];
        const float want_sin = std::sin(axis_pos *
                                        std::pow(10000.0, -static_cast<double>(d % 16) / 16.0));
        const float want_cos = std::cos(axis_pos *
                                        std::pow(10000.0, -static_cast<double>(d % 16) / 16.0));
        CHECK(std::fabs(sin_out[static_cast<std::size_t>(t) * 128 + d] - want_sin) < 1e-5f);
        CHECK(std::fabs(sin_out[static_cast<std::size_t>(t) * 128 + 64 + d] - want_sin) < 1e-5f);
        CHECK(std::fabs(cos_out[static_cast<std::size_t>(t) * 128 + d] - want_cos) < 1e-5f);
        CHECK(std::fabs(cos_out[static_cast<std::size_t>(t) * 128 + 64 + d] - want_cos) < 1e-5f);
      }
    }

    const char* tok_dir = std::getenv("TELA_MOSS_TOKENIZER");
    if (tok_dir && *tok_dir) {
      const seppia::text::Tokenizer tok = tokenizer_io::load(tok_dir);
      const std::vector<std::int32_t> want_pos = {
          248045, 846,   198,   2014,  88585, 31687, 69862, 38787, 383,  264,  17024,
          9506,   539,   264,   15822, 21128, 11,    61665, 8337,  3294, 279,  2919,
          11,     24164, 9994,  13,    248046, 198,   248045, 74455, 198,  248068, 198};
      const std::vector<std::int32_t> want_neg = {248045, 846, 198, 248046, 198,
                                                  248045, 74455, 198, 248068, 198};
      const char* p =
          "An enamel camping kettle resting on a gray stone by a mountain lake, sunrise mist above the water, "
          "documentary photograph.";
      const auto got_pos = tok.encode(models::moss_image::format_moss_prompt(p), true);
      const auto got_neg = tok.encode(models::moss_image::format_moss_prompt(""), true);
      if (got_pos != want_pos) {
        std::printf("moss_math positive ids: got %zu want %zu\n  got:", got_pos.size(), want_pos.size());
        for (std::int32_t x : got_pos) std::printf(" %d", x);
        std::printf("\n  want:");
        for (std::int32_t x : want_pos) std::printf(" %d", x);
        std::printf("\n");
      }
      if (got_neg != want_neg) {
        std::printf("moss_math negative ids: got %zu want %zu\n  got:", got_neg.size(), want_neg.size());
        for (std::int32_t x : got_neg) std::printf(" %d", x);
        std::printf("\n  want:");
        for (std::int32_t x : want_neg) std::printf(" %d", x);
        std::printf("\n");
      }
      CHECK(got_pos == want_pos);
      CHECK(got_neg == want_neg);
      std::printf("moss_math tokenizer: positive=%zu negative=%zu\n", got_pos.size(), got_neg.size());
    } else {
      std::printf("moss_math tokenizer: skipped (set TELA_MOSS_TOKENIZER)\n");
    }
  });
}
