#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::moss_image {

std::string trim_prompt_whitespace(std::string_view prompt);
std::string format_moss_prompt(std::string_view prompt);

class TextEncoder {
 public:
  explicit TextEncoder(std::shared_ptr<const Safetensors> checkpoint);
  ~TextEncoder();
  TextEncoder(const TextEncoder&) = delete;
  TextEncoder& operator=(const TextEncoder&) = delete;

  void encode(const std::vector<std::int32_t>& ids, __nv_bfloat16* out, cudaStream_t stream);
  void release_vram() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::models::moss_image
