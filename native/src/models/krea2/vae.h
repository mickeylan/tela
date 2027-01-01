#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <variant>
#include <vector>

namespace tela::models::krea2 {

class VaeDecoder {
 public:
  explicit VaeDecoder(std::shared_ptr<const Safetensors> checkpoint, cudaStream_t stream);
  ~VaeDecoder();
  VaeDecoder(const VaeDecoder&) = delete;
  VaeDecoder& operator=(const VaeDecoder&) = delete;

  using Latent = std::variant<const float*, const __nv_bfloat16*>;
  std::vector<std::uint8_t> decode(Latent latent, int h, int w, cudaStream_t stream,
                                   std::vector<float>* out_float = nullptr);

  void free_vram(cudaStream_t stream) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
