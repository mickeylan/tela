#pragma once

#include "core/safetensors.h"
#include "models/moss_image/device.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <memory>

namespace tela::models::moss_image {

class PreparedContext {
 public:
  PreparedContext() = default;
  PreparedContext(PreparedContext&&) noexcept = default;
  PreparedContext& operator=(PreparedContext&&) noexcept = default;
  PreparedContext(const PreparedContext&) = delete;
  PreparedContext& operator=(const PreparedContext&) = delete;

  int n_text = 0;
  int image_tokens = 0;
  int tokens = 0;
  int h = 0;
  int w = 0;
  const __nv_bfloat16* text() const noexcept { return text_.data<__nv_bfloat16>(); }
  const __nv_bfloat16* cos() const noexcept { return cos_.data<__nv_bfloat16>(); }
  const __nv_bfloat16* sin() const noexcept { return sin_.data<__nv_bfloat16>(); }

 private:
  friend class Dit;
  DevBuffer text_;
  DevBuffer cos_;
  DevBuffer sin_;
};

class Dit {
 public:
  Dit();
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;

  void load(const Safetensors& checkpoint, cudaStream_t stream);
  bool loaded() const noexcept;

  void prepare(const __nv_bfloat16* context, int n_text, int h, int w, PreparedContext& out, cudaStream_t stream);
  void predict(const float* latent, double sigma, const PreparedContext& prep, int skip_layer, float* velocity,
               cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::models::moss_image
