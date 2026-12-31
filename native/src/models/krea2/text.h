#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace tela::models::krea2 {

// Qwen3-VL 4B text encoder stored as mixed BF16 (layer 0, norms, embedding) and
// INT8 ConvRot-256 matrices (layers 1..35). Emits the 12 Krea2 layer taps in
// DiT layout [rows, 12, 2560] BF16.
class TextEncoder {
 public:
  explicit TextEncoder(std::shared_ptr<const Safetensors> checkpoint, cudaStream_t stream);
  ~TextEncoder();
  TextEncoder(const TextEncoder&) = delete;
  TextEncoder& operator=(const TextEncoder&) = delete;

  // Encodes the full prompt token sequence (including the stripped system/user prefix) and
  // returns the 12 layer taps for rows [cut, ids.size()) in DiT layout [rows, 12, 2560].
  std::vector<__nv_bfloat16> encode(std::span<const std::int32_t> ids, int cut, cudaStream_t stream);
  void free_vram(cudaStream_t stream) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
