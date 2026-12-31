#include "common/bf16_support.h"
#include "common/test_support.h"

#include "core/check.h"
#include "core/safetensors.h"
#include "models/moss_image/text.h"
#include "models/common/tokenizer_io.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace tela;

namespace {

#define CHECK(...) TELA_CHECK((__VA_ARGS__), #__VA_ARGS__)

const char* env_or(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v && *v ? v : fallback;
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

std::vector<std::int32_t> read_tokens(Safetensors& st, const char* name) {
  const TensorView& tv = st.at(name);
  CHECK(tv.dtype == Dtype::i64);
  const ByteSource bs = st.slice(tv);
  std::vector<std::int64_t> v(bs.bytes / sizeof(std::int64_t));
  std::memcpy(v.data(), bs.ptr(), bs.bytes);
  std::vector<std::int32_t> out;
  out.reserve(v.size());
  for (std::int64_t x : v) out.push_back(static_cast<std::int32_t>(x));
  return out;
}

}

int main() {
  return check::run("moss_text", [] {
    const std::filesystem::path assets = env_or("TELA_MOSS_ASSETS", "");
    const std::filesystem::path stages_path = env_or("TELA_MOSS_STAGES", "");
    if (assets.empty() || stages_path.empty()) {
      std::printf("moss_text: skip (set TELA_MOSS_ASSETS and TELA_MOSS_STAGES)\n");
      return;
    }
    auto ckpt = std::make_shared<Safetensors>(
        assets / "text_encoders/moss/qwen3.5_9b_int8_convrot.safetensors");
    Safetensors stages{stages_path};
    std::vector<std::int32_t> pos_ids = read_tokens(stages, "tokens.positive");
    std::vector<std::int32_t> neg_ids = read_tokens(stages, "tokens.negative");
    const auto want_pos = check::read<__nv_bfloat16>(stages, "encoder.positive");
    const auto want_neg = check::read<__nv_bfloat16>(stages, "encoder.negative");
    CHECK(pos_ids.size() == 33 && neg_ids.size() == 10);
    CHECK(want_pos.size() == pos_ids.size() * 4096);
    CHECK(want_neg.size() == neg_ids.size() * 4096);

    const char* tok_dir = std::getenv("TELA_MOSS_TOKENIZER");
    if (tok_dir && *tok_dir) {
      const seppia::text::Tokenizer tok = tokenizer_io::load(tok_dir);
      const char* prompt =
          "An enamel camping kettle resting on a gray stone by a mountain lake, sunrise mist above the water, "
          "documentary photograph.";
      const auto got_pos = tok.encode(models::moss_image::format_moss_prompt(prompt), true);
      const auto got_neg = tok.encode(models::moss_image::format_moss_prompt(""), true);
      CHECK(got_pos == pos_ids);
      CHECK(got_neg == neg_ids);
      std::printf("moss_text tokenizer ids match reference (%zu + %zu)\n", pos_ids.size(), neg_ids.size());
    }

    __nv_bfloat16* pos_d = nullptr;
    __nv_bfloat16* neg_d = nullptr;
    CHECK(cudaMalloc(&pos_d, want_pos.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&neg_d, want_neg.size() * sizeof(__nv_bfloat16)) == cudaSuccess);

    models::moss_image::TextEncoder enc(ckpt);
    enc.encode(pos_ids, pos_d, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    enc.encode(neg_ids, neg_d, nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    enc.release_vram();

    std::vector<__nv_bfloat16> got_pos(want_pos.size()), got_neg(want_neg.size());
    CHECK(cudaMemcpy(got_pos.data(), pos_d, got_pos.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    CHECK(cudaMemcpy(got_neg.data(), neg_d, got_neg.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    const double pos_err = rel_l2(got_pos, want_pos);
    const double neg_err = rel_l2(got_neg, want_neg);
    std::printf("moss_text positive relative L2: %.6f, negative relative L2: %.6f\n", pos_err, neg_err);
    CHECK(pos_err < 0.10);
    CHECK(neg_err < 0.10);
    cudaFree(pos_d);
    cudaFree(neg_d);
    std::printf("moss_text ok (positive relative L2: %.6f)\n", pos_err);
  });
}
