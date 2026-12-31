#pragma once

#include "core/safetensors.h"
#include "kernels/linear/blas.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::models::qwen_image21 {

inline void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("qwen_image21: ") + what + ": " + cudaGetErrorString(err));
}

inline std::size_t align_up(std::size_t bytes, std::size_t align = 256) noexcept {
  return (bytes + align - 1) / align * align;
}

class DevBuffer {
 public:
  DevBuffer() = default;
  ~DevBuffer() noexcept { reset(); }
  DevBuffer(const DevBuffer&) = delete;
  DevBuffer& operator=(const DevBuffer&) = delete;
  DevBuffer(DevBuffer&& other) noexcept : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }
  DevBuffer& operator=(DevBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      bytes_ = other.bytes_;
      other.ptr_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  void allocate(std::size_t bytes, const char* what = "allocation") {
    if (bytes_ == bytes && ptr_) return;
    reset();
    if (bytes == 0) return;
    check_cuda(cudaMalloc(&ptr_, bytes), what);
    bytes_ = bytes;
  }
  void reset() noexcept {
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
  }
  template <class T>
  T* data() const noexcept {
    return static_cast<T*>(ptr_);
  }
  void* raw() const noexcept { return ptr_; }
  std::size_t bytes() const noexcept { return bytes_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

class BumpArena {
 public:
  void reset(std::byte* base, std::size_t capacity) noexcept {
    base_ = base;
    capacity_ = capacity;
    used_ = 0;
  }
  void clear() noexcept { used_ = 0; }
  template <class T>
  T* alloc(std::size_t count, std::size_t align = 256) {
    if (count == 0) return nullptr;
    const std::size_t start = align_up(used_, align);
    const std::size_t bytes = count * sizeof(T);
    if (!base_ || start > capacity_ || bytes > capacity_ - start)
      throw std::runtime_error("qwen_image21: resident GPU arena exhausted");
    used_ = start + bytes;
    return reinterpret_cast<T*>(base_ + start);
  }
  std::size_t used() const noexcept { return used_; }

 private:
  std::byte* base_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t used_ = 0;
};

inline void upload_tensor(const Safetensors& st, std::string_view name, void* dst, cudaStream_t stream) {
  const TensorView& v = st.at(name);
  if (v.bytes == 0) return;
  check_cuda(cudaMemcpyAsync(dst, v.data, v.bytes, cudaMemcpyHostToDevice, stream), "weight upload");
}

inline void bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias,
                        __nv_bfloat16* y, int m, int n, int k, cudaStream_t stream) {
  linear::DenseGemm g;
  g.w = w;
  g.x = x;
  g.y = y;
  g.bias = bias;
  g.m = m;
  g.n = n;
  g.k = k;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_16BF;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = true;
  linear::dense_gemm(g, stream);
}

inline __nv_bfloat16 to_bf16(float v) { return __float2bfloat16(v); }

}  // namespace tela::models::qwen_image21
