#include "common/test_support.h"
#include "engine/media.h"
#include "models/wevisone/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

const char* env_or(const char* name, const char* fallback) {
  const char* value = std::getenv(name);
  return value && *value ? value : fallback;
}

void test_kv_rejection(const models::wevisone::PipelineOptions& pipeline_options,
                       const engine::Picture& picture, const models::wevisone::DetectOptions& options) {
  for (const bool use_env_budget : {false, true}) {
    check::EnvGuard budget("TELA_VRAM_BUDGET", use_env_budget ? "1" : "");
    auto bounded = pipeline_options;
    bounded.vram_budget_bytes = use_env_budget ? 0 : 1;
    models::wevisone::WeVisOneDetector detector(bounded);
    auto request = options;
    request.max_length = 1;
    for (int attempt = 0; attempt < 2; ++attempt) {
      const std::string error = check::error_of([&] {
        (void)detector.detect(picture.rgb.data(), picture.width, picture.height, request);
      });
      require(error.find("KV cache exceeds available VRAM budget") != std::string::npos,
              "KV budget must reject before generation: " + error);
    }
    request.max_length = std::numeric_limits<int>::max();
    bool overflow = false;
    try {
      (void)detector.detect(picture.rgb.data(), picture.width, picture.height, request);
    } catch (const std::overflow_error&) {
      overflow = true;
    }
    require(overflow, "KV row capacity must reject integer overflow before allocation");
  }
}

}  // namespace

int main() {
  return check::run("wevisone_pipeline_probe", [] {
    const char* checkpoint = std::getenv("WEVISONE_CHECKPOINT");
    const char* tokenizer = std::getenv("WEVISONE_TOKENIZER");
    const char* image = std::getenv("WEVISONE_IMAGE");
    if (!checkpoint || !tokenizer || !image) {
      std::printf("wevisone_pipeline_probe: missing env\n");
      std::exit(77);
    }
    const std::string task = env_or("WEVISONE_TASK", "segmentation");
    const std::string query = env_or("WEVISONE_QUERY", "the rabbit police officer");
    const int max_length = std::stoi(env_or("WEVISONE_MAX_LENGTH", "128"));
    const bool individual = std::string(env_or("WEVISONE_INDIVIDUAL", "0")) == "1";

    models::wevisone::PipelineOptions pipeline_options;
    pipeline_options.checkpoint = checkpoint;
    pipeline_options.tokenizer = tokenizer;

    const engine::Picture picture = engine::read_picture(image);
    models::wevisone::DetectOptions options;
    options.task = task;
    options.query = query;
    options.max_length = max_length;
    options.individual_masks = individual;
    test_kv_rejection(pipeline_options, picture, options);
    models::wevisone::WeVisOneDetector detector(pipeline_options);
    const models::wevisone::DetectOutput result =
        detector.detect(picture.rgb.data(), picture.width, picture.height, options);

    require(result.width == picture.width && result.height == picture.height, "output dimensions");
    require(!result.text.empty(), "empty text");
    require(!result.generated_ids.empty(), "empty generated ids");
    require(result.generated_ids.size() <= std::size_t(max_length), "max length exceeded");
    require(result.vision_count > 0, "vision count");
    require(result.prompt_rows == int(result.prompt_ids.size()), "prompt rows mismatch");
    require(result.positions.size() == result.prompt_ids.size() * 3, "position rows mismatch");

    const int expect_masks = individual ? std::max(1, int(result.boxes.size())) : 1;
    require(result.mask_count == expect_masks, "mask count rules");
    require(result.masks.size() == std::size_t(result.mask_count) * std::size_t(picture.width) *
                                      std::size_t(picture.height),
            "mask buffer size");
    float max_value = 0.0f;
    for (float v : result.masks) {
      require(std::isfinite(v), "non-finite mask value");
      require(v >= 0.0f && v <= 1.0f, "mask value outside [0,1]");
      max_value = std::max(max_value, v);
    }
    if (!individual && task == "segmentation" && !result.boxes.empty())
      require(max_value > 0.01f, "empty segmentation mask");
    const auto repeated = detector.detect(picture.rgb.data(), picture.width, picture.height, options);
    require(repeated.prompt_ids == result.prompt_ids, "repeated request prompt changed");
    require(repeated.generated_ids == result.generated_ids, "repeated request generation changed");
    require(repeated.width == result.width && repeated.height == result.height, "repeated request dimensions");
    require(repeated.mask_count == result.mask_count && repeated.masks.size() == result.masks.size(),
            "repeated request mask layout");
    std::printf("wevisone_pipeline_probe: task=%s text=%zu boxes=%zu points=%zu masks=%d max=%.4f okay\n",
                task.c_str(), result.text.size(), result.boxes.size(), result.points.size(), result.mask_count,
                max_value);
  });
}
