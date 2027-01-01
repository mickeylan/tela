#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::sam3 {

struct Sam3PipelineOptions {
  std::filesystem::path checkpoint;
  std::filesystem::path tokenizer;
  int device = 0;
};

struct Sam3PromptOptions {
  std::string prompt;  // comma-separated categories, optional :N max detections
  float threshold = 0.5f;
  int refine_iterations = 2;
  bool individual_masks = false;
  std::vector<std::array<float, 4>> boxes;  // x, y, width, height in original pixels
  std::vector<std::pair<float, float>> positive_points;  // x, y in original pixels
  std::vector<std::pair<float, float>> negative_points;  // x, y in original pixels
  int detection_limit = 0;  // 0: prompt limits; -1: all above threshold; >0: per-category override
};

struct Sam3Box {
  float x = 0.f;
  float y = 0.f;
  float width = 0.f;
  float height = 0.f;
  float score = 0.f;
  std::string label;
};

struct Sam3Result {
  int width = 0;
  int height = 0;
  int mask_count = 0;
  std::vector<float> masks;  // mask_count * height * width, binary 0/1
  std::vector<Sam3Box> boxes;
};

class Sam3Pipeline {
 public:
  explicit Sam3Pipeline(const Sam3PipelineOptions& options);
  ~Sam3Pipeline();
  Sam3Pipeline(const Sam3Pipeline&) = delete;
  Sam3Pipeline& operator=(const Sam3Pipeline&) = delete;

  Sam3Result predict(const std::uint8_t* rgb, int width, int height, const Sam3PromptOptions& options);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::models::sam3
