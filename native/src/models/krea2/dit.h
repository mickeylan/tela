#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <memory>

namespace tela::models::krea2 {

class Dit {
 public:
  Dit();
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;

  void load(std::shared_ptr<const Safetensors> checkpoint);
  bool loaded() const noexcept;

  void forward(const __nv_bfloat16* text_taps, int text_rows, const __nv_bfloat16* packed_noise, int grid_h,
               int grid_w, float timestep, __nv_bfloat16* velocity, cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
