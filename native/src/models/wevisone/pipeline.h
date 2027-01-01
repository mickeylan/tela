#pragma once

#include "models/wevisone/prompt.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tela::models::wevisone {

struct PipelineOptions {
  std::filesystem::path checkpoint;
  std::filesystem::path tokenizer;
  int device = 0;
  std::size_t vram_budget_bytes = 0;
  bool allow_vram_cache = true;
};

struct DetectOptions {
  std::string task = "segmentation";
  std::string query;
  std::vector<RefBox> ref_boxes;
  bool individual_masks = false;
  int max_length = 4096;
};

struct DetectOutput {
  int width = 0;
  int height = 0;
  std::string text;
  std::vector<Box> boxes;
  std::vector<Point> points;
  int mask_count = 0;
  std::vector<float> masks;

  std::vector<std::int32_t> prompt_ids;
  std::vector<float> positions;
  std::vector<std::int32_t> generated_ids;
  int vision_start = 0;
  int vision_count = 0;
  int prompt_rows = 0;
  std::vector<float> t_seg;
  std::vector<float> boxes_norm;
};

class WeVisOneDetector {
 public:
  explicit WeVisOneDetector(const PipelineOptions& options);
  ~WeVisOneDetector();
  WeVisOneDetector(const WeVisOneDetector&) = delete;
  WeVisOneDetector& operator=(const WeVisOneDetector&) = delete;

  DetectOutput detect(const std::uint8_t* rgb, int width, int height, const DetectOptions& options);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::models::wevisone
