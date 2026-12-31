#pragma once

#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <memory>
#include <vector>

namespace tela::models::qwen_image21 {

class VaeDecoder {
 public:
  VaeDecoder();
  ~VaeDecoder();
  VaeDecoder(const VaeDecoder&) = delete;
  VaeDecoder& operator=(const VaeDecoder&) = delete;

  void load(const Safetensors& checkpoint, cudaStream_t stream);
  bool loaded() const noexcept;

  // latent_chw_f32 is the denormalized [64, h, w] F32 latent (CHW).
  // rgba_chw_f32 receives [4, h*16, w*16] postprocessed RGBA in [0,1].
  void decode_rgba_f32(const float* latent_chw_f32, int h, int w, std::vector<float>& rgba_chw_f32,
                       cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class VaeEncoder {
 public:
  VaeEncoder();
  ~VaeEncoder();
  VaeEncoder(const VaeEncoder&) = delete;
  VaeEncoder& operator=(const VaeEncoder&) = delete;

  void load(const Safetensors& checkpoint, cudaStream_t stream);
  bool loaded() const noexcept;

  // rgb_nhwc_f32 is [h, w, 3] float32 in [0,1]. mu_chw_f32 receives the raw
  // [64, h/16, w/16] float32 encoder mu (CHW), matching Comfy VAE.encode.
  void encode_mu_f32(const float* rgb_nhwc_f32, int h, int w, std::vector<float>& mu_chw_f32,
                     cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::models::qwen_image21
