#pragma once

#include "core/safetensors.h"
#include "models/qwen_image21/device.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <memory>
#include <span>
#include <vector>

namespace tela::models::qwen_image21 {

// Normalized [64, h, w] float32 latent (CHW), matching Comfy's
// latent_format.process_in output. h/w are the latent grid dimensions.
struct RefLatent {
  int h = 0;
  int w = 0;
  std::vector<float> normalized_chw;
};

struct Segment {
  int q_start = 0;
  int q_len = 0;
  int kv_start = 0;
  int kv_len = 0;
  bool causal = false;
};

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
  const float* cos() const noexcept { return cos_.data<float>(); }
  const float* sin() const noexcept { return sin_.data<float>(); }
  void reset() noexcept {
    text_.reset();
    cos_.reset();
    sin_.reset();
    segments_.clear();
    n_text = image_tokens = tokens = h = w = 0;
  }

 private:
  friend class Dit;
  DevBuffer text_;
  DevBuffer cos_;
  DevBuffer sin_;
  std::vector<Segment> segments_;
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
  // Edit preparation: context is the filtered [n_text, 4096] Qwen3VL state,
  // refs are normalized VAE latents, and image_slots are offsets into the
  // filtered context where each reference is spliced. Target rows are the
  // trailing target_h * target_w rows.
  void prepare_edit(const __nv_bfloat16* context, int n_text, std::span<const RefLatent> refs,
                    std::span<const int> image_slots, int target_h, int target_w, PreparedContext& out,
                    cudaStream_t stream);
  void predict(const float* latent_norm_f32, double sigma, const PreparedContext& prep, int skip_layer, float* velocity,
               cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::models::qwen_image21
