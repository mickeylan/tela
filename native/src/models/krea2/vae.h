#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace tela::models::krea2 {

// Qwen-Image style 16-channel spatial-8 VAE decoder (post_quant_conv + decoder) run in float32.
// Single frame only: temporal convolutions collapse to their causal last-frame slice.
class VaeDecoder {
 public:
  explicit VaeDecoder(std::shared_ptr<const Safetensors> checkpoint, cudaStream_t stream);
  ~VaeDecoder();
  VaeDecoder(const VaeDecoder&) = delete;
  VaeDecoder& operator=(const VaeDecoder&) = delete;

  // latent_nhwc_host: [hlat*wlat, 16] float32 already scaled/shifted by latents_std/mean.
  // Returns RGB8 [hlat*8 * wlat*8 * 3] row-major top-left origin.
  std::vector<std::uint8_t> decode_nhwc(const float* latent_nhwc_host, int hlat, int wlat, cudaStream_t stream,
                                        std::vector<float>* out_float = nullptr);

  // packed: DiT latent [grid_h*grid_w, 64] BF16 on device; output is (grid_h*16)*(grid_w*16) RGB8.
  std::vector<std::uint8_t> decode_packed(const __nv_bfloat16* packed_device, int grid_h, int grid_w,
                                          cudaStream_t stream, std::vector<float>* out_float = nullptr);

  void free_vram(cudaStream_t stream) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
