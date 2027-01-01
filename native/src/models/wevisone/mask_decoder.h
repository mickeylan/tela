#pragma once

#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace tela::models::wevisone {

class MaskDecoder {
 public:
  MaskDecoder(const Safetensors& st, cudaStream_t stream);
  ~MaskDecoder();
  MaskDecoder(const MaskDecoder&) = delete;
  MaskDecoder& operator=(const MaskDecoder&) = delete;

  std::vector<float> forward(const float* canvas_device, const float* const* premerge_device, int grid_h, int grid_w,
                             const float* t_seg_host, const float* boxes_host, int Q, int out_h, int out_w,
                             cudaStream_t stream);

  enum class Output { masks, logits };
  std::vector<float> forward(const float* canvas_device, const float* const* premerge_device, int grid_h, int grid_w,
                             const float* t_seg_host, const float* boxes_host, int Q, int out_h, int out_w,
                             cudaStream_t stream, Output output);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::vector<float> decode_impl(const float* canvas_device, const float* const* premerge_device, int grid_h,
                                 int grid_w, const float* t_seg_host, const float* boxes_host, int Q, int out_h,
                                 int out_w, bool logits_mode, cudaStream_t stream);
};

}  // namespace tela::models::wevisone
