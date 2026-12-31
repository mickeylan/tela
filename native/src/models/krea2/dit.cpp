#include "models/krea2/dit.h"

#include "kernels/linear/linear.h"
#include "models/krea2/checkpoint.h"
#include "models/krea2/config.h"
#include "models/krea2/kernels/krea2_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tela::models::krea2 {
namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("krea2 DiT: ") + what + ": " + cudaGetErrorString(err));
}

template <class T>
void alloc_buf(T*& ptr, std::size_t count) {
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)), "allocation");
}

template <class T>
void free_buf(T*& ptr) noexcept {
  if (ptr) cudaFree(ptr);
  ptr = nullptr;
}

constexpr int D = k_dit_width;
constexpr int FF = k_dit_ffn;
constexpr int TW = k_text_width;
constexpr int TA = k_text_heads * k_head_dim;
constexpr int TFF = k_text_ffn;
constexpr int H = k_dit_heads * k_head_dim;
constexpr int KV = k_dit_kv_heads * k_head_dim;
constexpr int k_layers = k_text_layers;

}

struct Dit::Impl {
  struct CachedWeight {
    void* host_codes_alloc = nullptr;
    void* host_scales_alloc = nullptr;
    bool host_codes_pinned = false;
    bool host_scales_pinned = false;
    std::int8_t* host_codes = nullptr;
    float* host_scales = nullptr;
    std::int8_t* dev_codes = nullptr;
    float* dev_scales = nullptr;
    std::size_t code_bytes = 0;
    std::size_t scale_bytes = 0;
    int rows = 0;
    int cols = 0;
  };
  struct WeightPointers {
    const std::int8_t* codes = nullptr;
    const float* scales = nullptr;
  };

  struct UploadStage {
    void* host = nullptr;
    bool pinned = false;
    std::size_t cap = 0;
    cudaEvent_t ev = nullptr;
    bool pending = false;
  };
  static constexpr int k_stage_slots = 4;
  std::array<UploadStage, k_stage_slots> upload_stages_{};
  int upload_stage_next_ = 0;

  std::shared_ptr<const Safetensors> st;
  std::vector<std::byte> host_scratch;
  std::unordered_map<std::string, CachedWeight> cache_;
  std::size_t resident_budget_ = 0;
  void* resident_pool_ = nullptr;
  std::size_t resident_pool_bytes_ = 0;
  std::size_t resident_pool_used_ = 0;
  bool budget_initialized_ = false;

  void* codes = nullptr;
  float* scales = nullptr;
  float* scales_in = nullptr;
  float* bias = nullptr;
  void* qws = nullptr;

  __nv_bfloat16* x = nullptr;
  __nv_bfloat16* q = nullptr;
  __nv_bfloat16* k = nullptr;
  __nv_bfloat16* v = nullptr;
  __nv_bfloat16* gate = nullptr;
  __nv_bfloat16* mlpg = nullptr;
  __nv_bfloat16* temb = nullptr;
  __nv_bfloat16* tbg = nullptr;
  __nv_bfloat16* temod = nullptr;
  __nv_bfloat16* modb = nullptr;
  __nv_bfloat16* modf = nullptr;
  __nv_bfloat16* emb = nullptr;
  __nv_bfloat16* normw = nullptr;
  __nv_bfloat16* tf = nullptr;
  __nv_bfloat16* tfn = nullptr;
  __nv_bfloat16* twork = nullptr;
  __nv_bfloat16* tq = nullptr;
  __nv_bfloat16* tk = nullptr;
  __nv_bfloat16* tv = nullptr;
  __nv_bfloat16* tg = nullptr;
  __nv_bfloat16* tmg = nullptr;
  __nv_bfloat16* tmu = nullptr;
  __nv_bfloat16* txtp = nullptr;
  void* fusion_arena = nullptr;
  bool fusion_aliased = false;
  __nv_bfloat16* txt_emb = nullptr;
  const void* text_taps_key = nullptr;
  int text_rows_cached = 0;
  bool text_cached = false;
  float* cos_tbl = nullptr;
  float* sin_tbl = nullptr;
  float* ncos = nullptr;
  float* nsin = nullptr;

  std::unordered_map<std::string, void*> small_cache_;

  int cap_l = 0;
  int cap_lt = 0;
  int rope_l = 0;
  int rope_lt = 0;
  int rope_h = 0;
  int rope_w = 0;

  void release() noexcept {
    drop_resident();
    if (codes) cudaFree(codes);
    codes = nullptr;
    if (qws) cudaFree(qws);
    qws = nullptr;
    free_buf(scales);
    free_buf(scales_in);
    free_buf(bias);
    free_buf(x);
    q = nullptr;
    k = nullptr;
    v = nullptr;
    gate = nullptr;
    free_buf(mlpg);

    free_buf(temb);
    free_buf(tbg);
    free_buf(temod);
    free_buf(modb);
    free_buf(modf);
    free_buf(emb);
    free_buf(normw);
    if (fusion_aliased) {
      fusion_aliased = false;
      tf = nullptr;
      tfn = nullptr;
      txtp = nullptr;
      fusion_arena = nullptr;
      twork = nullptr; tq = nullptr; tk = nullptr; tv = nullptr; tg = nullptr; tmg = nullptr; tmu = nullptr;
    } else {
      free_buf(tf);
      free_buf(tfn);
      if (fusion_arena) cudaFree(fusion_arena);
      fusion_arena = nullptr;
      twork = nullptr; tq = nullptr; tk = nullptr; tv = nullptr; tg = nullptr; tmg = nullptr; tmu = nullptr;
      free_buf(txtp);
    }
    free_buf(txt_emb);
    text_taps_key = nullptr;
    text_rows_cached = 0;
    text_cached = false;
    free_buf(cos_tbl);
    free_buf(sin_tbl);
    free_buf(ncos);
    free_buf(nsin);
    cap_l = 0;
    cap_lt = 0;
  }

  void ensure(int L, int Lt) {
    if (L <= cap_l && Lt <= cap_lt) return;
    release();
    const std::size_t l = static_cast<std::size_t>(L);
    const std::size_t lt = static_cast<std::size_t>(Lt);
    const std::size_t n = lt * k_layers;
    const std::size_t rows = std::max(l, n);
    constexpr std::size_t max_out = 6 * D;
    check_cuda(cudaMalloc(&codes, max_out * D), "allocation");
    check_cuda(cudaMalloc(&qws, linear::int8::coded_bytes(linear::Input::plain, static_cast<int>(rows), FF)),
               "allocation");
    alloc_buf(scales, max_out);
    alloc_buf(scales_in, max_out);
    alloc_buf(bias, max_out);
    alloc_buf(x, l * D);
    alloc_buf(mlpg, l * FF);
    gate = mlpg;
    q = mlpg + l * H;
    k = q + l * H;
    v = k + l * KV;
    static_assert(2 * H + 2 * KV <= FF, "attention scratch must fit inside the MLP buffer");
    alloc_buf(temb, D);
    alloc_buf(tbg, D);
    alloc_buf(temod, 6 * D);
    alloc_buf(modb, 6 * D);
    alloc_buf(modf, 2 * D);
    alloc_buf(emb, k_timestep_dim);
    alloc_buf(normw, D);
    {
      const std::size_t arena_elems = std::max(4 * n * TA + n * TW, 2 * n * TFF);
      const std::size_t fusion_elems = 2 * n * TW + arena_elems + lt * TW;
      __nv_bfloat16* base = mlpg;
      if (fusion_elems <= l * FF) {
        fusion_aliased = true;
        tf = base;
        tfn = tf + n * TW;
        fusion_arena = static_cast<void*>(tfn + n * TW);
        txtp = tfn + n * TW + arena_elems;
      } else {
        alloc_buf(tf, n * TW);
        alloc_buf(tfn, n * TW);
        check_cuda(cudaMalloc(&fusion_arena, arena_elems * sizeof(__nv_bfloat16)), "allocation");
        alloc_buf(txtp, lt * TW);
      }
      auto* fb = static_cast<__nv_bfloat16*>(fusion_arena);
      tq = fb;
      tk = fb + n * TA;
      tv = fb + 2 * n * TA;
      tg = fb + 3 * n * TA;
      twork = fb + 4 * n * TA;
      tmg = fb;
      tmu = fb + n * TFF;
    }
    alloc_buf(txt_emb, lt * D);
    alloc_buf(cos_tbl, rows * k_head_dim);
    alloc_buf(sin_tbl, rows * k_head_dim);
    alloc_buf(ncos, rows * k_head_dim);
    alloc_buf(nsin, rows * k_head_dim);
    {
      std::vector<float> tmp(rows * k_head_dim, 1.0f);
      check_cuda(cudaMemcpy(ncos, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), "neutral cos");
      std::fill(tmp.begin(), tmp.end(), 0.0f);
      check_cuda(cudaMemcpy(nsin, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), "neutral sin");
    }
    rope_l = 0;
    rope_lt = 0;
    rope_h = 0;
    rope_w = 0;
    cap_l = L;
    cap_lt = Lt;
  }

  static void* alloc_host_buffer(std::size_t bytes, bool& pinned) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess) {
      pinned = true;
      return p;
    }
    cudaGetLastError();
    pinned = false;
    return new std::byte[bytes];
  }

  static void free_host_buffer(void* p, bool pinned) noexcept {
    if (!p) return;
    if (pinned) cudaFreeHost(p);
    else delete[] static_cast<std::byte*>(p);
  }

  void drop_resident() noexcept {
    if (resident_pool_) cudaFree(resident_pool_);
    resident_pool_ = nullptr;
    resident_pool_bytes_ = 0;
    resident_pool_used_ = 0;
    for (auto& kv : cache_) {
      kv.second.dev_codes = nullptr;
      kv.second.dev_scales = nullptr;
    }
    resident_budget_ = 0;
    budget_initialized_ = false;
  }

  void release_cache() noexcept {
    for (UploadStage& s : upload_stages_) {
      if (s.pending && s.ev) cudaEventSynchronize(s.ev);
      s.pending = false;
      if (s.ev) cudaEventDestroy(s.ev);
      s.ev = nullptr;
      free_host_buffer(s.host, s.pinned);
      s.host = nullptr;
      s.pinned = false;
      s.cap = 0;
    }
    for (auto& kv : cache_) {
      CachedWeight& e = kv.second;
      free_host_buffer(e.host_codes_alloc, e.host_codes_pinned);
      free_host_buffer(e.host_scales_alloc, e.host_scales_pinned);
    }
    cache_.clear();
    for (auto& kv : small_cache_) cudaFree(kv.second);
    small_cache_.clear();
    if (resident_pool_) cudaFree(resident_pool_);
    resident_pool_ = nullptr;
    resident_pool_bytes_ = 0;
    resident_pool_used_ = 0;
    resident_budget_ = 0;
    budget_initialized_ = false;
  }

  void ensure_budget() {
    if (budget_initialized_) return;
    budget_initialized_ = true;
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
      const std::size_t kReserve = std::max<std::size_t>(std::size_t(1024) << 20, total_bytes / 10);
      resident_budget_ = free_bytes > kReserve ? free_bytes - kReserve : 0;
      std::size_t want = resident_budget_;
      for (int attempt = 0; attempt < 8 && want >= (std::size_t(256) << 20); ++attempt) {
        void* pool = nullptr;
        if (cudaMalloc(&pool, want) == cudaSuccess) {
          resident_pool_ = pool;
          resident_pool_bytes_ = want;
          resident_pool_used_ = 0;
          break;
        }
        cudaGetLastError();
        want = want > (std::size_t(512) << 20) ? want - (std::size_t(512) << 20) : 0;
      }
      resident_budget_ = resident_pool_bytes_;
    } else {
      cudaGetLastError();
      resident_budget_ = 0;
    }
  }

  bool try_alloc_resident(CachedWeight& e, std::size_t code_bytes, std::size_t scale_bytes) {
    ensure_budget();
    if (!resident_pool_ || code_bytes + scale_bytes > resident_budget_) return false;
    constexpr std::size_t kAlign = 256;
    const std::size_t off = (resident_pool_used_ + kAlign - 1) & ~(kAlign - 1);
    const std::size_t soff = (off + code_bytes + kAlign - 1) & ~(kAlign - 1);
    const std::size_t end = soff + scale_bytes;
    if (end > resident_pool_bytes_) return false;
    e.dev_codes = reinterpret_cast<std::int8_t*>(static_cast<std::byte*>(resident_pool_) + off);
    e.dev_scales = reinterpret_cast<float*>(static_cast<std::byte*>(resident_pool_) + soff);
    resident_pool_used_ = end;
    resident_budget_ = resident_pool_bytes_ - resident_pool_used_;
    return true;
  }

  WeightPointers prepare_weight(std::string_view base, const TensorView& wv, const TensorView& sv, int out_rows,
                                int cols, cudaStream_t stream) {
    const std::string key(base);
    const std::size_t code_bytes = std::size_t(out_rows) * std::size_t(cols);
    const std::size_t scale_bytes = std::size_t(out_rows) * sizeof(float);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      CachedWeight& e = it->second;
      if (e.rows != out_rows || e.cols != cols)
        throw std::runtime_error("krea2 DiT: cached weight shape mismatch " + key);
      if (e.dev_codes) return {e.dev_codes, e.dev_scales};
      if (!e.host_codes) {
        cache_.erase(it);
      } else {
        check_cuda(cudaMemcpyAsync(codes, e.host_codes, code_bytes, cudaMemcpyHostToDevice, stream), "weight upload");
        check_cuda(cudaMemcpyAsync(scales, e.host_scales, scale_bytes, cudaMemcpyHostToDevice, stream),
                   "scale upload");
        return {static_cast<const std::int8_t*>(codes), scales};
      }
    }
    CachedWeight e;
    e.rows = out_rows;
    e.cols = cols;
    e.code_bytes = code_bytes;
    e.scale_bytes = scale_bytes;
    const bool resident = try_alloc_resident(e, code_bytes, scale_bytes);
    if (!resident) {
      e.host_codes_alloc = alloc_host_buffer(code_bytes, e.host_codes_pinned);
      e.host_scales_alloc = alloc_host_buffer(scale_bytes, e.host_scales_pinned);
      e.host_codes = static_cast<std::int8_t*>(e.host_codes_alloc);
      e.host_scales = static_cast<float*>(e.host_scales_alloc);
    }
    upload_async(wv, codes, stream);
    upload_async(sv, scales_in, stream);
    WeightPointers out{};
    if (resident) {
      kern::rotate_requant_weight(static_cast<const std::int8_t*>(codes), scales_in, e.dev_codes, e.dev_scales,
                                  out_rows, cols, stream);
      out = {e.dev_codes, e.dev_scales};
    } else {
      kern::rotate_requant_weight(static_cast<const std::int8_t*>(codes), scales_in,
                                  static_cast<std::int8_t*>(codes), scales, out_rows, cols, stream);
      if (e.host_codes_pinned && e.host_scales_pinned) {
        check_cuda(cudaMemcpyAsync(e.host_codes, codes, code_bytes, cudaMemcpyDeviceToHost, stream),
                   "cache codes download");
        check_cuda(cudaMemcpyAsync(e.host_scales, scales, scale_bytes, cudaMemcpyDeviceToHost, stream),
                   "cache scales download");
      } else {
        check_cuda(cudaStreamSynchronize(stream), "cache sync");
        check_cuda(cudaMemcpy(e.host_codes, codes, code_bytes, cudaMemcpyDeviceToHost), "cache codes download");
        check_cuda(cudaMemcpy(e.host_scales, scales, scale_bytes, cudaMemcpyDeviceToHost),
                   "cache scales download");
      }
      out = {static_cast<const std::int8_t*>(codes), scales};
    }
    cache_.emplace(std::move(key), e);
    return out;
  }

  WeightPointers prepare_swiglu_weight(std::string_view gate_base, std::string_view up_base,
                                        const TensorView& gate_wv, const TensorView& gate_sv,
                                        const TensorView& up_wv, const TensorView& up_sv,
                                        int out_rows, int cols, cudaStream_t stream) {
    const std::string key = std::string(gate_base) + ".swiglu+" + std::string(up_base);
    const std::size_t half_codes = std::size_t(out_rows) * std::size_t(cols);
    const std::size_t code_bytes = 2 * half_codes;
    const std::size_t half_scale = std::size_t(out_rows) * sizeof(float);
    const std::size_t scale_bytes = 2 * half_scale;
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      CachedWeight& e = it->second;
      if (e.rows != out_rows || e.cols != cols)
        throw std::runtime_error("krea2 DiT: cached swiglu weight shape mismatch " + key);
      if (e.dev_codes) return {e.dev_codes, e.dev_scales};
      if (!e.host_codes) {
        cache_.erase(it);
      } else {
        check_cuda(cudaMemcpyAsync(codes, e.host_codes, code_bytes, cudaMemcpyHostToDevice, stream),
                   "weight upload");
        check_cuda(cudaMemcpyAsync(scales, e.host_scales, scale_bytes, cudaMemcpyHostToDevice, stream),
                   "scale upload");
        return {static_cast<const std::int8_t*>(codes), scales};
      }
    }
    CachedWeight e;
    e.rows = out_rows;
    e.cols = cols;
    e.code_bytes = code_bytes;
    e.scale_bytes = scale_bytes;
    const bool resident = try_alloc_resident(e, code_bytes, scale_bytes);
    if (!resident) {
      e.host_codes_alloc = alloc_host_buffer(code_bytes, e.host_codes_pinned);
      e.host_scales_alloc = alloc_host_buffer(scale_bytes, e.host_scales_pinned);
      e.host_codes = static_cast<std::int8_t*>(e.host_codes_alloc);
      e.host_scales = static_cast<float*>(e.host_scales_alloc);
    }
    WeightPointers out{};
    if (resident) {
      upload_async(gate_wv, codes, stream);
      upload_async(gate_sv, scales_in, stream);
      kern::rotate_requant_weight(static_cast<const std::int8_t*>(codes), scales_in, e.dev_codes, e.dev_scales,
                                  out_rows, cols, stream);
      upload_async(up_wv, codes, stream);
      upload_async(up_sv, scales_in, stream);
      kern::rotate_requant_weight(static_cast<const std::int8_t*>(codes), scales_in,
                                  e.dev_codes + half_codes, e.dev_scales + out_rows, out_rows, cols, stream);
      out = {e.dev_codes, e.dev_scales};
    } else {
      upload_async(gate_wv, codes, stream);
      upload_async(gate_sv, scales_in, stream);
      kern::rotate_requant_weight(static_cast<const std::int8_t*>(codes), scales_in,
                                  static_cast<std::int8_t*>(codes), scales, out_rows, cols, stream);
      upload_async(up_wv, static_cast<std::int8_t*>(codes) + half_codes, stream);
      upload_async(up_sv, scales_in + out_rows, stream);
      kern::rotate_requant_weight(static_cast<const std::int8_t*>(codes) + half_codes, scales_in + out_rows,
                                  static_cast<std::int8_t*>(codes) + half_codes, scales + out_rows, out_rows, cols,
                                  stream);
      if (e.host_codes_pinned && e.host_scales_pinned) {
        check_cuda(cudaMemcpyAsync(e.host_codes, codes, code_bytes, cudaMemcpyDeviceToHost, stream),
                   "cache codes download");
        check_cuda(cudaMemcpyAsync(e.host_scales, scales, scale_bytes, cudaMemcpyDeviceToHost, stream),
                   "cache scales download");
      } else {
        check_cuda(cudaStreamSynchronize(stream), "cache sync");
        check_cuda(cudaMemcpy(e.host_codes, codes, code_bytes, cudaMemcpyDeviceToHost), "cache codes download");
        check_cuda(cudaMemcpy(e.host_scales, scales, scale_bytes, cudaMemcpyDeviceToHost),
                   "cache scales download");
      }
      out = {static_cast<const std::int8_t*>(codes), scales};
    }
    cache_.emplace(std::move(key), e);
    return out;
  }

  void swiglu_apply(std::string_view gate_base, std::string_view up_base, const linear::Coded& coded,
                    __nv_bfloat16* yout, int out_rows, int cols, cudaStream_t stream) {
    const auto& gw = st->at(std::string(gate_base) + ".weight");
    const auto& gs = st->at(std::string(gate_base) + ".weight_scale");
    if (gw.dtype != Dtype::i8 || gw.shape.size() != 2 || gw.shape[0] != out_rows || gw.shape[1] != cols ||
        gw.bytes != std::size_t(out_rows) * std::size_t(cols))
      throw std::runtime_error("krea2 DiT: incompatible weight " + std::string(gate_base) + ".weight");
    if (gs.dtype != Dtype::f32 || gs.bytes > std::size_t(out_rows) * sizeof(float))
      throw std::runtime_error("krea2 DiT: incompatible scale " + std::string(gate_base) + ".weight_scale");
    const auto& uw = st->at(std::string(up_base) + ".weight");
    const auto& us = st->at(std::string(up_base) + ".weight_scale");
    if (uw.dtype != Dtype::i8 || uw.shape.size() != 2 || uw.shape[0] != out_rows || uw.shape[1] != cols ||
        uw.bytes != std::size_t(out_rows) * std::size_t(cols))
      throw std::runtime_error("krea2 DiT: incompatible weight " + std::string(up_base) + ".weight");
    if (us.dtype != Dtype::f32 || us.bytes > std::size_t(out_rows) * sizeof(float))
      throw std::runtime_error("krea2 DiT: incompatible scale " + std::string(up_base) + ".weight_scale");
    const WeightPointers wp = prepare_swiglu_weight(gate_base, up_base, gw, gs, uw, us, out_rows, cols, stream);
    linear::Weight w{};
    w.codes = const_cast<std::int8_t*>(wp.codes);
    w.scale = const_cast<float*>(wp.scales);
    w.rows = 2 * out_rows;
    w.cols = cols;
    linear::int8::multiply_swiglu(coded, w, yout, stream);
  }

  void* acquire_stage(std::size_t bytes, UploadStage*& out) {
    UploadStage& s = upload_stages_[upload_stage_next_];
    upload_stage_next_ = (upload_stage_next_ + 1) % k_stage_slots;
    if (s.pending) {
      check_cuda(cudaEventSynchronize(s.ev), "stage sync");
      s.pending = false;
    }
    if (s.cap < bytes) {
      const std::size_t want = std::max(bytes, std::size_t(16) << 20);
      if (s.host) free_host_buffer(s.host, s.pinned);
      s.host = alloc_host_buffer(want, s.pinned);
      s.cap = want;
    }
    if (!s.ev) check_cuda(cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming), "stage event");
    out = &s;
    return s.host;
  }

  void upload_async(const TensorView& view, void* dst, cudaStream_t stream) {
    if (view.bytes == 0) return;
    const ByteSource src = st->slice(view);
    if (view.bytes < (std::size_t(1) << 20)) {
      if (const std::byte* p = src.ptr()) {
        check_cuda(cudaMemcpyAsync(dst, p, view.bytes, cudaMemcpyHostToDevice, stream), "async upload");
        return;
      }
    }
    UploadStage* s = nullptr;
    void* stage = acquire_stage(view.bytes, s);
    if (src.file) {
      src.file->read_cached(src.offset_bytes, stage, view.bytes);
    } else if (const std::byte* p = src.ptr()) {
      std::memcpy(stage, p, view.bytes);
    } else {
      upload(view, dst, stream);
      return;
    }
    check_cuda(cudaMemcpyAsync(dst, stage, view.bytes, cudaMemcpyHostToDevice, stream), "staged upload");
    check_cuda(cudaEventRecord(s->ev, stream), "stage record");
    s->pending = true;
  }

  void upload(const TensorView& view, void* dst, cudaStream_t stream) {
    if (view.bytes == 0) return;
    const ByteSource src = st->slice(view);
    if (const std::byte* p = src.ptr()) {
      const cudaError_t e = cudaMemcpy(dst, p, view.bytes, cudaMemcpyHostToDevice);
      if (e != cudaSuccess)
        throw std::runtime_error(std::string("krea2 DiT: upload failed bytes=") + std::to_string(view.bytes) +
                                 " src=" + std::to_string(reinterpret_cast<std::uintptr_t>(p)) +
                                 " dst=" + std::to_string(reinterpret_cast<std::uintptr_t>(dst)) + " " +
                                 cudaGetErrorString(e));
      return;
    }
    host_scratch.resize(view.bytes);
    src.file->read_cached(src.offset_bytes, host_scratch.data(), view.bytes);
    check_cuda(cudaMemcpy(dst, host_scratch.data(), view.bytes, cudaMemcpyHostToDevice), "upload");
  }

  void upload_key(std::string_view key, void* dst, cudaStream_t stream) { upload(st->at(key), dst, stream); }

  const __nv_bfloat16* small_key(std::string_view key, cudaStream_t stream) {
    const std::string k(key);
    auto it = small_cache_.find(k);
    if (it != small_cache_.end()) return static_cast<const __nv_bfloat16*>(it->second);
    const TensorView& v = st->at(k);
    void* dev = nullptr;
    check_cuda(cudaMalloc(&dev, std::max<std::size_t>(v.bytes, 1)), "small key alloc");
    upload_async(v, dev, stream);
    small_cache_.emplace(k, dev);
    return static_cast<const __nv_bfloat16*>(dev);
  }

  void linear_apply(std::string_view base, const linear::Coded& coded, __nv_bfloat16* yout, int out_rows, int cols,
                    bool add_bias, cudaStream_t stream) {
    const int rows = coded.rows;
    const std::string wkey = std::string(base) + ".weight";
    const TensorView& wv = st->at(wkey);
    if (wv.dtype != Dtype::i8 || wv.shape.size() != 2 || wv.shape[0] != out_rows || wv.shape[1] != cols ||
        wv.bytes != std::size_t(out_rows) * std::size_t(cols))
      throw std::runtime_error("krea2 DiT: incompatible weight " + wkey);
    const std::string skey = std::string(base) + ".weight_scale";
    const TensorView& sv = st->at(skey);
    if (sv.dtype != Dtype::f32 || sv.bytes > std::size_t(out_rows) * sizeof(float))
      throw std::runtime_error("krea2 DiT: incompatible scale " + skey);
    const WeightPointers wp = prepare_weight(base, wv, sv, out_rows, cols, stream);
    linear::Weight w{};
    w.codes = const_cast<std::int8_t*>(wp.codes);
    w.scale = const_cast<float*>(wp.scales);
    w.rows = out_rows;
    w.cols = cols;
    linear::int8::multiply(coded, w, yout, stream);
    if (add_bias) {
      const std::string bkey = std::string(base) + ".bias";
      const TensorView& bv = st->at(bkey);
      if (bv.dtype != Dtype::f32 || bv.bytes != std::size_t(out_rows) * sizeof(float))
        throw std::runtime_error("krea2 DiT: incompatible bias " + bkey);
      upload_async(bv, bias, stream);
      kern::bias_add(yout, bias, rows, out_rows, stream);
    }
  }

  void linear_to(std::string_view base, const __nv_bfloat16* xin, __nv_bfloat16* yout, int rows, int out_rows, int cols,
                 bool add_bias, cudaStream_t stream) {
    const linear::Coded coded = linear::int8::quantize(linear::Input::plain, xin, rows, cols, qws, stream);
    linear_apply(base, coded, yout, out_rows, cols, add_bias, stream);
  }

  void linear_small64(std::string_view base, const __nv_bfloat16* xin, __nv_bfloat16* yout, int rows, int out_rows,
                      int cols, cudaStream_t stream) {
    const std::string wkey = std::string(base) + ".weight";
    const TensorView& wv = st->at(wkey);
    if (wv.dtype != Dtype::i8 || wv.bytes != std::size_t(out_rows) * std::size_t(cols))
      throw std::runtime_error("krea2 DiT: incompatible weight " + wkey);
    upload_async(wv, codes, stream);
    const std::string skey = std::string(base) + ".weight_scale";
    const TensorView& sv = st->at(skey);
    if (sv.dtype != Dtype::f32 || sv.bytes != std::size_t(out_rows) * sizeof(float))
      throw std::runtime_error("krea2 DiT: incompatible scale " + skey);
    upload_async(sv, scales, stream);
    const std::string bkey = std::string(base) + ".bias";
    const TensorView& bv = st->at(bkey);
    if (bv.dtype != Dtype::f32 || bv.bytes != std::size_t(out_rows) * sizeof(float))
      throw std::runtime_error("krea2 DiT: incompatible bias " + bkey);
    upload_async(bv, bias, stream);
    kern::int8_linear_small(xin, static_cast<const std::int8_t*>(codes), scales, bias, yout, rows, out_rows, cols,
                            stream);
  }

  void text_block(__nv_bfloat16* h, int rows, int batch, int seq, const std::string& p, cudaStream_t stream) {
    kern::modulate_norm(h, small_key(p + ".prenorm.scale", stream), nullptr, nullptr, tfn, rows, TW, k_rms_eps, stream);
    linear_to(p + ".attn.wq", tfn, tq, rows, TA, TW, false, stream);
    linear_to(p + ".attn.wk", tfn, tk, rows, TA, TW, false, stream);
    linear_to(p + ".attn.wv", tfn, tv, rows, TA, TW, false, stream);
    linear_to(p + ".attn.gate", tfn, tg, rows, TA, TW, false, stream);
    kern::qk_norm_rope(tq, small_key(p + ".attn.qknorm.qnorm.scale", stream), ncos, nsin, rows, k_text_heads, k_head_dim, stream);
    kern::qk_norm_rope(tk, small_key(p + ".attn.qknorm.knorm.scale", stream), ncos, nsin, rows, k_text_heads, k_head_dim, stream);
    kern::attention(tq, tk, tv, tfn, batch, seq, k_text_heads, k_text_heads, k_head_dim, tg, false, stream);
    linear_to(p + ".attn.wo", tfn, twork, rows, TW, TA, false, stream);
    kern::residual_add(h, twork, std::size_t(rows) * TW, stream);
    kern::modulate_norm(h, small_key(p + ".postnorm.scale", stream), nullptr, nullptr, tfn, rows, TW, k_rms_eps, stream);
    linear_to(p + ".mlp.gate", tfn, tmg, rows, TFF, TW, false, stream);
    linear_to(p + ".mlp.up", tfn, tmu, rows, TFF, TW, false, stream);
    kern::silu_mul(tmg, tmu, tmg, std::size_t(rows) * TFF, stream);
    linear_to(p + ".mlp.down", tmg, twork, rows, TW, TFF, false, stream);
    kern::residual_add(h, twork, std::size_t(rows) * TW, stream);
  }

  linear::Coded modulate_norm_quantize(const __nv_bfloat16* xin, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                                       const __nv_bfloat16* shift, int rows, cudaStream_t stream) {
    const linear::int8::CodedBuf out = linear::int8::coded_at(qws, rows, D);
    kern::modulate_norm_quantize(xin, w, scale, shift, out.codes, out.scale, rows, D, k_rms_eps, stream);
    return linear::Coded{out.codes, out.scale, rows, D};
  }

  void block(int bi, int L, cudaStream_t stream) {
    const std::string p = "model.diffusion_model.blocks." + std::to_string(bi);
    const __nv_bfloat16* modlin = small_key(p + ".mod.lin", stream);
    kern::add_tensors(temod, modlin, modb, std::size_t(6) * D, stream);
    const __nv_bfloat16* prenorm = small_key(p + ".prenorm.scale", stream);
    const linear::Coded qkv = modulate_norm_quantize(x, prenorm, modb, modb + D, L, stream);
    linear_apply(p + ".attn.wq", qkv, q, H, D, false, stream);
    linear_apply(p + ".attn.wk", qkv, k, KV, D, false, stream);
    linear_apply(p + ".attn.wv", qkv, v, KV, D, false, stream);
    linear_apply(p + ".attn.gate", qkv, gate, H, D, false, stream);
    kern::qk_norm_rope(q, small_key(p + ".attn.qknorm.qnorm.scale", stream), cos_tbl, sin_tbl, L, k_dit_heads,
                       k_head_dim, stream);
    kern::qk_norm_rope(k, small_key(p + ".attn.qknorm.knorm.scale", stream), cos_tbl, sin_tbl, L, k_dit_kv_heads,
                       k_head_dim, stream);
    kern::attention(q, k, v, q, 1, L, k_dit_heads, k_dit_kv_heads, k_head_dim, gate, false, stream);
    linear_to(p + ".attn.wo", q, q, L, D, D, false, stream);
    kern::gated_residual_add(x, q, modb + 2 * D, L, D, stream);
    const __nv_bfloat16* postnorm = small_key(p + ".postnorm.scale", stream);
    const linear::Coded mlp = modulate_norm_quantize(x, postnorm, modb + 3 * D, modb + 4 * D, L, stream);
    swiglu_apply(p + ".mlp.gate", p + ".mlp.up", mlp, mlpg, FF, D, stream);
    linear_to(p + ".mlp.down", mlpg, q, L, D, FF, false, stream);
    kern::gated_residual_add(x, q, modb + 5 * D, L, D, stream);
  }
};

Dit::Dit() : impl_(std::make_unique<Impl>()) {}
Dit::~Dit() {
  if (impl_) {
    impl_->release();
    impl_->release_cache();
  }
}

void Dit::load(std::shared_ptr<const Safetensors> checkpoint) {
  if (!checkpoint) throw std::invalid_argument("krea2 DiT: null checkpoint");
  impl_->st = std::move(checkpoint);
}

bool Dit::loaded() const noexcept {
  return impl_ && impl_->st != nullptr;
}


void Dit::forward(const __nv_bfloat16* text_taps, int text_rows, const __nv_bfloat16* packed_noise, int grid_h,
                  int grid_w, float timestep, __nv_bfloat16* velocity, cudaStream_t stream) {
  if (!loaded()) throw std::runtime_error("krea2 DiT: not loaded");
  if (text_rows <= 0 || grid_h <= 0 || grid_w <= 0 || !text_taps || !packed_noise || !velocity)
    throw std::invalid_argument("krea2 DiT: invalid forward arguments");
  Impl& d = *impl_;
  const int Lt = text_rows;
  const int Li = grid_h * grid_w;
  const int L = Lt + Li;
  const int N = Lt * k_layers;
  d.ensure(L, Lt);

  if (d.rope_l != L || d.rope_lt != Lt || d.rope_h != grid_h || d.rope_w != grid_w) {
    std::vector<float> host(static_cast<std::size_t>(L) * k_head_dim, 0.0f);
    const int axes[3] = {k_rope_axes[0], k_rope_axes[1], k_rope_axes[2]};
    for (int r = 0; r < L; ++r) {
      int pos[3] = {0, 0, 0};
      if (r >= Lt) {
        const int idx = r - Lt;
        pos[1] = idx / grid_w;
        pos[2] = idx % grid_w;
      }
      int off = 0;
      for (int a = 0; a < 3; ++a) {
        const int dim = axes[a];
        for (int j = 0; j < dim / 2; ++j) {
          const double inv = 1.0 / std::pow(static_cast<double>(k_rope_theta), double(2 * j) / double(dim));
          const double ang = static_cast<double>(pos[a]) * inv;
          host[static_cast<std::size_t>(r) * k_head_dim + off + j] = static_cast<float>(std::cos(ang));
        }
        off += dim / 2;
      }
    }
    check_cuda(cudaMemcpy(d.cos_tbl, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "rope cos");
    std::fill(host.begin(), host.end(), 0.0f);
    for (int r = 0; r < L; ++r) {
      int pos[3] = {0, 0, 0};
      if (r >= Lt) {
        const int idx = r - Lt;
        pos[1] = idx / grid_w;
        pos[2] = idx % grid_w;
      }
      int off = 0;
      for (int a = 0; a < 3; ++a) {
        const int dim = axes[a];
        for (int j = 0; j < dim / 2; ++j) {
          const double inv = 1.0 / std::pow(static_cast<double>(k_rope_theta), double(2 * j) / double(dim));
          const double ang = static_cast<double>(pos[a]) * inv;
          host[static_cast<std::size_t>(r) * k_head_dim + off + j] = static_cast<float>(std::sin(ang));
        }
        off += dim / 2;
      }
    }
    check_cuda(cudaMemcpy(d.sin_tbl, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "rope sin");
    d.rope_l = L;
    d.rope_lt = Lt;
    d.rope_h = grid_h;
    d.rope_w = grid_w;
  }

  std::vector<__nv_bfloat16> emb_host(k_timestep_dim);
  {
    const int half = k_timestep_dim / 2;
    for (int j = 0; j < half; ++j) {
      const double freq = std::exp(-std::log(1e4) * static_cast<double>(j) / static_cast<double>(half));
      const double arg = static_cast<double>(timestep) * 1e3 * freq;
      emb_host[static_cast<std::size_t>(j)] = __float2bfloat16(static_cast<float>(std::cos(arg)));
      emb_host[static_cast<std::size_t>(half + j)] = __float2bfloat16(static_cast<float>(std::sin(arg)));
    }
    check_cuda(cudaMemcpy(d.emb, emb_host.data(), emb_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
               "time embedding");
  }

  if (!d.text_cached || d.text_taps_key != static_cast<const void*>(text_taps) || d.text_rows_cached != Lt) {
    check_cuda(cudaMemcpyAsync(d.tf, text_taps, std::size_t(N) * TW * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                               stream),
               "text copy");
    for (int i = 0; i < k_fusion_layerwise; ++i)
      d.text_block(d.tf, N, Lt, k_layers, "model.diffusion_model.txtfusion.layerwise_blocks." + std::to_string(i), stream);
    {
      const TensorView& pw = d.st->at("model.diffusion_model.txtfusion.projector.weight");
      if (pw.dtype != Dtype::i8 || pw.bytes != std::size_t(k_layers))
        throw std::runtime_error("krea2 DiT: incompatible projector weight");
      d.upload(pw, d.codes, stream);
      const float pscale = static_cast<float>(read_scalar_f64(*d.st, "model.diffusion_model.txtfusion.projector.weight_scale"));
      kern::project_layers(d.tf, static_cast<const std::int8_t*>(d.codes), pscale, d.txtp, Lt, TW, k_layers, stream);
    }
    for (int i = 0; i < k_fusion_refiner; ++i)
      d.text_block(d.txtp, Lt, 1, Lt, "model.diffusion_model.txtfusion.refiner_blocks." + std::to_string(i), stream);

    const __nv_bfloat16* txtmlp_norm = d.small_key("model.diffusion_model.txtmlp.0.scale", stream);
    kern::modulate_norm(d.txtp, txtmlp_norm, nullptr, nullptr, d.tfn, Lt, TW, k_rms_eps, stream);
    d.linear_to("model.diffusion_model.txtmlp.1", d.tfn, d.x, Lt, D, TW, true, stream);
    kern::gelu_tanh_inplace(d.x, std::size_t(Lt) * D, stream);
    d.linear_to("model.diffusion_model.txtmlp.3", d.x, d.txt_emb, Lt, D, D, true, stream);
    d.text_taps_key = static_cast<const void*>(text_taps);
    d.text_rows_cached = Lt;
    d.text_cached = true;
  }
  kern::copy_rows(d.x, d.txt_emb, std::size_t(Lt) * D, stream);
  d.linear_small64("model.diffusion_model.first", packed_noise, d.x + std::size_t(Lt) * D, Li, D,
                   k_patch_size * k_patch_size * k_latent_channels, stream);

  d.linear_to("model.diffusion_model.tmlp.0", d.emb, d.tbg, 1, D, k_timestep_dim, true, stream);
  kern::gelu_tanh_inplace(d.tbg, D, stream);
  d.linear_to("model.diffusion_model.tmlp.2", d.tbg, d.temb, 1, D, D, true, stream);
  kern::copy_rows(d.tbg, d.temb, D, stream);
  kern::gelu_tanh_inplace(d.tbg, D, stream);
  d.linear_to("model.diffusion_model.tproj.1", d.tbg, d.temod, 1, 6 * D, D, true, stream);

  for (int i = 0; i < k_dit_layers; ++i) {
    d.block(i, L, stream);
  }

  const __nv_bfloat16* last_modlin = d.small_key("model.diffusion_model.last.modulation.lin", stream);
  kern::add_modulation(d.temb, last_modlin, d.modf, 2, D, stream);
  const __nv_bfloat16* last_norm = d.small_key("model.diffusion_model.last.norm.scale", stream);
  kern::modulate_norm(d.x + std::size_t(Lt) * D, last_norm, d.modf, d.modf + D, d.mlpg, Li, D, k_rms_eps, stream);
  d.linear_to("model.diffusion_model.last.linear", d.mlpg, velocity, Li, k_patch_size * k_patch_size * k_latent_channels, D,
              true, stream);
}

}
