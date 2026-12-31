#include "models/krea2/text.h"

#include "kernels/linear/linear.h"
#include "models/common/quantize.h"
#include "models/krea2/checkpoint.h"
#include "models/krea2/config.h"
#include "models/krea2/kernels/krea2_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::krea2 {
namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("krea2 text encoder: ") + what + ": " + cudaGetErrorString(err));
}

constexpr int EH = k_encoder_hidden;
constexpr int EQ = k_encoder_heads * k_head_dim;
constexpr int EKV = k_encoder_kv_heads * k_head_dim;
constexpr int EFF = k_encoder_ffn;
constexpr int k_norm_stride = 2 * EH + 2 * k_head_dim;
constexpr int k_linears = 7;
enum LinearIdx { kQ = 0, kK, kV, kO, kGate, kUp, kDown };
constexpr std::array<int, k_linears> k_lin_rows = {EQ, EKV, EKV, EH, EFF, EFF, EH};
constexpr std::array<int, k_linears> k_lin_cols = {EH, EH, EH, EQ, EH, EH, EFF};
constexpr std::array<const char*, k_linears> k_lin_names = {"self_attn.q_proj", "self_attn.k_proj",
                                                            "self_attn.v_proj", "self_attn.o_proj",
                                                            "mlp.gate_proj",    "mlp.up_proj",
                                                            "mlp.down_proj"};
constexpr std::size_t k_i8_stage_bytes = std::size_t(EFF) * EH;
constexpr std::size_t k_bf16_stage_bytes = std::size_t(EFF) * EH;

template <class T>
void alloc_buf(T*& ptr, std::size_t count) {
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)), "allocation");
}

template <class T>
void free_buf(T*& ptr) noexcept {
  if (ptr) cudaFree(ptr);
  ptr = nullptr;
}

}

struct TextEncoder::Impl {
  struct UploadStage {
    void* host = nullptr;
    bool pinned = false;
    std::size_t cap = 0;
    cudaEvent_t ev = nullptr;
    bool pending = false;
  };
  static constexpr int kUploadSlots = 8;
  std::array<UploadStage, kUploadSlots> upload_stages{};
  int upload_next = 0;

  std::shared_ptr<const Safetensors> st;
  ByteSource embed{};
  std::vector<std::byte> host_scratch;

  // Per-layer weights: layer 0 is BF16, layers 1..35 are INT8 ConvRot-256.
  std::array<ByteSource, k_linears> bf16_w0{};
  std::vector<std::array<ByteSource, k_linears>> i8_w;
  std::vector<std::array<float*, k_linears>> layer_scales;

  __nv_bfloat16* norm_dev = nullptr;
  float* scales_dev = nullptr;
  std::int8_t* i8_stage = nullptr;
  __nv_bfloat16* bf16_stage = nullptr;

  __nv_bfloat16* h = nullptr;
  __nv_bfloat16* nrm = nullptr;
  __nv_bfloat16* q = nullptr;
  __nv_bfloat16* k = nullptr;
  __nv_bfloat16* v = nullptr;
  __nv_bfloat16* ao = nullptr;
  __nv_bfloat16* mg = nullptr;
  __nv_bfloat16* mu = nullptr;
  __nv_bfloat16* ma = nullptr;
  __nv_bfloat16* delta = nullptr;
  __nv_bfloat16* taps_dev = nullptr;
  void* qws = nullptr;
  float* cos_dev = nullptr;
  float* sin_dev = nullptr;
  int cap_rows = 0;

  const __nv_bfloat16* norm(int layer, int offset) const noexcept {
    return norm_dev + std::size_t(layer) * k_norm_stride + offset;
  }

  void release() noexcept {
    free_buf(h);
    free_buf(nrm);
    free_buf(q);
    free_buf(k);
    free_buf(v);
    free_buf(ao);
    free_buf(mg);
    free_buf(mu);
    free_buf(ma);
    free_buf(delta);
    free_buf(taps_dev);
    if (qws) cudaFree(qws);
    qws = nullptr;
    free_buf(cos_dev);
    free_buf(sin_dev);
    cap_rows = 0;
  }

  void ensure(int rows) {
    if (rows <= cap_rows) return;
    release();
    const std::size_t r = std::size_t(rows);
    alloc_buf(h, r * EH);
    alloc_buf(nrm, r * EH);
    alloc_buf(q, r * EQ);
    alloc_buf(k, r * EKV);
    alloc_buf(v, r * EKV);
    alloc_buf(ao, r * EQ);
    alloc_buf(mg, r * EFF);
    alloc_buf(mu, r * EFF);
    alloc_buf(ma, r * EFF);
    alloc_buf(delta, r * EH);
    alloc_buf(taps_dev, r * EH * k_text_layers);
    const std::size_t qbytes = linear::int8::coded_bytes(linear::Input::plain, rows, EFF);
    check_cuda(cudaMalloc(&qws, qbytes), "linear workspace");
    alloc_buf(cos_dev, r * (k_head_dim / 2));
    alloc_buf(sin_dev, r * (k_head_dim / 2));
    cap_rows = rows;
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

  UploadStage& acquire_stage(std::size_t bytes) {
    UploadStage& s = upload_stages[static_cast<std::size_t>(upload_next)];
    upload_next = (upload_next + 1) % kUploadSlots;
    if (s.pending) {
      check_cuda(cudaEventSynchronize(s.ev), "stage sync");
      s.pending = false;
    }
    if (s.cap < bytes) {
      if (s.host) free_host_buffer(s.host, s.pinned);
      s.host = alloc_host_buffer(bytes, s.pinned);
      s.cap = bytes;
    }
    if (!s.ev) check_cuda(cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming), "stage event");
    return s;
  }

  void release_stages() noexcept {
    for (UploadStage& s : upload_stages) {
      if (s.host) free_host_buffer(s.host, s.pinned);
      s.host = nullptr;
      s.cap = 0;
      if (s.ev) cudaEventDestroy(s.ev);
      s.ev = nullptr;
      s.pending = false;
    }
  }

  void upload(const ByteSource& src, void* dst, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return;
    UploadStage& s = acquire_stage(bytes);
    if (src.file) {
      src.file->read_cached(src.offset_bytes, s.host, bytes);
    } else if (const std::byte* p = src.ptr()) {
      std::memcpy(s.host, p, bytes);
    }
    check_cuda(cudaMemcpyAsync(dst, s.host, bytes, cudaMemcpyHostToDevice, stream), "weight upload");
    check_cuda(cudaEventRecord(s.ev, stream), "stage record");
    s.pending = true;
  }

  void linear_coded(int layer, int which, const linear::Coded& xc, __nv_bfloat16* y, cudaStream_t stream) {
    const int out_rows = k_lin_rows[std::size_t(which)];
    const int cols = k_lin_cols[std::size_t(which)];
    const std::size_t bytes = std::size_t(out_rows) * cols;
    upload(i8_w[std::size_t(layer - 1)][std::size_t(which)], i8_stage, bytes, stream);
    const linear::Weight w{.codes = i8_stage,
                           .scale = layer_scales[std::size_t(layer - 1)][std::size_t(which)],
                           .rows = out_rows,
                           .cols = cols};
    linear::int8::multiply(xc, w, y, stream);
  }

  void linear_to(int layer, int which, const __nv_bfloat16* x, __nv_bfloat16* y, int rows, cudaStream_t stream) {
    const int out_rows = k_lin_rows[std::size_t(which)];
    const int cols = k_lin_cols[std::size_t(which)];
    if (layer == 0) {
      const std::size_t bytes = std::size_t(out_rows) * cols * sizeof(__nv_bfloat16);
      upload(bf16_w0[std::size_t(which)], bf16_stage, bytes, stream);
      const linear::Coded xc{x, nullptr, rows, cols};
      const linear::Weight w{.codes = bf16_stage, .scale = nullptr, .rows = out_rows, .cols = cols};
      linear::bf16::multiply(xc, w, y, stream);
    } else {
      const std::size_t bytes = std::size_t(out_rows) * cols;
      upload(i8_w[std::size_t(layer - 1)][std::size_t(which)], i8_stage, bytes, stream);
      const linear::Coded xc = linear::int8::quantize(linear::Input::plain, x, rows, cols, qws, stream);
      const linear::Weight w{.codes = i8_stage,
                             .scale = layer_scales[std::size_t(layer - 1)][std::size_t(which)],
                             .rows = out_rows,
                             .cols = cols};
      linear::int8::multiply(xc, w, y, stream);
    }
  }
};

TextEncoder::TextEncoder(std::shared_ptr<const Safetensors> checkpoint, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) {
  Impl& im = *impl_;
  im.st = std::move(checkpoint);
  const Safetensors& ck = *im.st;
  validate_text_encoder(ck);

  const std::string p(k_encoder_prefix);
  {
    const TensorView& tv = ck.at(p + "embed_tokens.weight");
    if (tv.dtype != Dtype::bf16 || tv.shape.size() != 2 || tv.shape[0] != k_encoder_vocab ||
        tv.shape[1] != EH) {
      throw std::runtime_error("krea2 text encoder: unexpected embed_tokens.weight shape/dtype");
    }
    im.embed = ck.slice(tv);
  }

  std::vector<__nv_bfloat16> norm_host(std::size_t(k_encoder_layers) * k_norm_stride);
  std::vector<float> scales_host;
  scales_host.reserve(std::size_t(k_encoder_layers - 1) * 30720);

  for (int layer = 0; layer < k_encoder_layers; ++layer) {
    const std::string lp = p + "layers." + std::to_string(layer) + ".";
    const auto copy_norm = [&](const std::string& key, int offset, int count) {
      const TensorView& tv = ck.at(lp + key);
      if (tv.dtype != Dtype::bf16 || tv.bytes != std::size_t(count) * sizeof(__nv_bfloat16)) {
        throw std::runtime_error("krea2 text encoder: unexpected norm " + lp + key);
      }
      __nv_bfloat16* dst = norm_host.data() + std::size_t(layer) * k_norm_stride + offset;
      const ByteSource src = ck.slice(tv);
      if (const std::byte* sp = src.ptr()) {
        std::memcpy(dst, sp, tv.bytes);
      } else {
        src.file->read_cached(src.offset_bytes, dst, tv.bytes);
      }
    };
    copy_norm("input_layernorm.weight", 0, EH);
    copy_norm("post_attention_layernorm.weight", EH, EH);
    copy_norm("self_attn.q_norm.weight", 2 * EH, k_head_dim);
    copy_norm("self_attn.k_norm.weight", 2 * EH + k_head_dim, k_head_dim);

    if (layer > 0) im.i8_w.resize(std::size_t(layer));
    for (int which = 0; which < k_linears; ++which) {
      const std::string stem = lp + k_lin_names[std::size_t(which)];
      const TensorView& wv = ck.at(stem + ".weight");
      const int rows = k_lin_rows[std::size_t(which)];
      const int cols = k_lin_cols[std::size_t(which)];
      if (wv.shape.size() != 2 || wv.shape[0] != rows || wv.shape[1] != cols) {
        throw std::runtime_error("krea2 text encoder: unexpected shape for " + stem + ".weight");
      }
      if (layer == 0) {
        if (wv.dtype != Dtype::bf16) throw std::runtime_error("krea2 text encoder: layer 0 must be BF16");
        im.bf16_w0[std::size_t(which)] = ck.slice(wv);
      } else {
        if (wv.dtype != Dtype::i8) throw std::runtime_error("krea2 text encoder: layers 1+ must be I8");
        im.i8_w[std::size_t(layer - 1)][std::size_t(which)] = ck.slice(wv);
      }
    }
    if (layer > 0) {
      for (int which = 0; which < k_linears; ++which) {
        const std::string stem = lp + k_lin_names[std::size_t(which)];
        const int rows = k_lin_rows[std::size_t(which)];
        scales_host.resize(scales_host.size() + std::size_t(rows));
        quant::read_int8_row_scales(ck, stem, rows, scales_host.data() + scales_host.size() - std::size_t(rows));
      }
    }
  }

  alloc_buf(im.norm_dev, norm_host.size());
  check_cuda(cudaMemcpy(im.norm_dev, norm_host.data(), norm_host.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice),
             "norm upload");
  alloc_buf(im.scales_dev, scales_host.size());
  check_cuda(cudaMemcpy(im.scales_dev, scales_host.data(), scales_host.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "scale upload");
  std::size_t scale_cursor = 0;
  im.layer_scales.resize(k_encoder_layers - 1);
  for (int layer = 1; layer < k_encoder_layers; ++layer) {
    for (int which = 0; which < k_linears; ++which) {
      im.layer_scales[std::size_t(layer - 1)][std::size_t(which)] = im.scales_dev + scale_cursor;
      scale_cursor += std::size_t(k_lin_rows[std::size_t(which)]);
    }
  }
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.i8_stage), k_i8_stage_bytes), "i8 stage");
  alloc_buf(im.bf16_stage, k_bf16_stage_bytes);
  {
    const std::size_t i8 = k_i8_stage_bytes;
    const std::size_t bf = 2 * k_bf16_stage_bytes;
    const std::size_t caps[Impl::kUploadSlots] = {i8, i8, i8, i8, bf, bf, bf, i8};
    for (int i = 0; i < Impl::kUploadSlots; ++i) {
      Impl::UploadStage& s = im.upload_stages[std::size_t(i)];
      s.host = Impl::alloc_host_buffer(caps[i], s.pinned);
      s.cap = caps[i];
      check_cuda(cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming), "stage event");
    }
  }
  (void)stream;
}

TextEncoder::~TextEncoder() {
  if (!impl_) return;
  Impl& im = *impl_;
  im.release();
  im.release_stages();
  free_buf(im.norm_dev);
  free_buf(im.scales_dev);
  free_buf(im.i8_stage);
  free_buf(im.bf16_stage);
}

void TextEncoder::free_vram(cudaStream_t stream) noexcept {
  if (!impl_) return;
  impl_->release();
  if (stream) cudaStreamSynchronize(stream);
}

std::vector<__nv_bfloat16> TextEncoder::encode(std::span<const std::int32_t> ids, int cut,
                                              cudaStream_t stream) {
  Impl& im = *impl_;
  const int rows = static_cast<int>(ids.size());
  if (rows <= 0) throw std::invalid_argument("krea2 text encoder: empty token sequence");
  if (cut < 0 || cut >= rows) throw std::invalid_argument("krea2 text encoder: cut out of range");
  const int out_rows = rows - cut;
  im.ensure(rows);
  const std::size_t r = std::size_t(rows);

  std::vector<__nv_bfloat16> embed_host(r * EH);
  const std::byte* embed_base = im.embed.ptr();
  const std::size_t row_bytes = std::size_t(EH) * sizeof(__nv_bfloat16);
  for (int i = 0; i < rows; ++i) {
    const std::int32_t id = ids[std::size_t(i)];
    if (id < 0 || id >= k_encoder_vocab) throw std::invalid_argument("krea2 text encoder: token id out of range");
    __nv_bfloat16* dst = embed_host.data() + std::size_t(i) * EH;
    if (embed_base) {
      std::memcpy(dst, embed_base + std::size_t(id) * row_bytes, row_bytes);
    } else {
      im.embed.file->read_cached(im.embed.offset_bytes + std::size_t(id) * row_bytes, dst, row_bytes);
    }
  }
  check_cuda(cudaMemcpy(im.h, embed_host.data(), embed_host.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice),
             "embed upload");

  const int half = k_head_dim / 2;
  std::vector<float> cos_host(r * half), sin_host(r * half);
  const double theta = double(k_encoder_rope_theta);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < half; ++j) {
      const double inv = std::pow(theta, -2.0 * double(j) / double(k_head_dim));
      const double ang = double(i) * inv;
      cos_host[std::size_t(i) * half + j] = static_cast<float>(std::cos(ang));
      sin_host[std::size_t(i) * half + j] = static_cast<float>(std::sin(ang));
    }
  }
  check_cuda(cudaMemcpy(im.cos_dev, cos_host.data(), cos_host.size() * sizeof(float), cudaMemcpyHostToDevice),
             "rope cos upload");
  check_cuda(cudaMemcpy(im.sin_dev, sin_host.data(), sin_host.size() * sizeof(float), cudaMemcpyHostToDevice),
             "rope sin upload");

  std::vector<__nv_bfloat16> out(std::size_t(out_rows) * k_text_layers * k_text_width);
  int tap_index = 0;
  for (int layer = 0; layer < k_encoder_layers; ++layer) {
    const __nv_bfloat16* ln1 = im.norm(layer, 0);
    const __nv_bfloat16* ln2 = im.norm(layer, EH);
    const __nv_bfloat16* qn = im.norm(layer, 2 * EH);
    const __nv_bfloat16* kn = im.norm(layer, 2 * EH + k_head_dim);

    kern::norm_bf16(im.h, ln1, im.nrm, rows, EH, k_encoder_rms_eps, stream);
    if (layer == 0) {
      im.linear_to(layer, kQ, im.nrm, im.q, rows, stream);
      im.linear_to(layer, kK, im.nrm, im.k, rows, stream);
      im.linear_to(layer, kV, im.nrm, im.v, rows, stream);
    } else {
      const linear::Coded xc = linear::int8::quantize(linear::Input::plain, im.nrm, rows, EH, im.qws, stream);
      im.linear_coded(layer, kQ, xc, im.q, stream);
      im.linear_coded(layer, kK, xc, im.k, stream);
      im.linear_coded(layer, kV, xc, im.v, stream);
    }
    kern::text_qk_norm_rope(im.q, im.k, qn, kn, im.cos_dev, im.sin_dev, rows, k_encoder_heads,
                            k_encoder_kv_heads, k_head_dim, k_encoder_rms_eps, stream);
    kern::attention(im.q, im.k, im.v, im.ao, 1, rows, k_encoder_heads, k_encoder_kv_heads, k_head_dim, nullptr,
                    true, stream);
    im.linear_to(layer, kO, im.ao, im.delta, rows, stream);
    kern::residual_add(im.h, im.delta, r * EH, stream);

    kern::norm_bf16(im.h, ln2, im.nrm, rows, EH, k_encoder_rms_eps, stream);
    if (layer == 0) {
      im.linear_to(layer, kGate, im.nrm, im.mg, rows, stream);
      im.linear_to(layer, kUp, im.nrm, im.mu, rows, stream);
    } else {
      const linear::Coded xc = linear::int8::quantize(linear::Input::plain, im.nrm, rows, EH, im.qws, stream);
      im.linear_coded(layer, kGate, xc, im.mg, stream);
      im.linear_coded(layer, kUp, xc, im.mu, stream);
    }
    kern::silu_mul(im.mg, im.mu, im.ma, r * EFF, stream);
    im.linear_to(layer, kDown, im.ma, im.delta, rows, stream);
    kern::residual_add(im.h, im.delta, r * EH, stream);

    if (tap_index < k_text_layers && k_text_tap_layers[std::size_t(tap_index)] == layer) {
      check_cuda(cudaMemcpyAsync(im.taps_dev + std::size_t(tap_index) * r * EH, im.h,
                                 r * EH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream),
                 "tap copy");
      ++tap_index;
    }
  }
  if (tap_index != k_text_layers) throw std::runtime_error("krea2 text encoder: not all taps were captured");
  std::vector<__nv_bfloat16> taps_all(r * EH * k_text_layers);
  check_cuda(cudaStreamSynchronize(stream), "taps sync");
  check_cuda(cudaMemcpy(taps_all.data(), im.taps_dev, taps_all.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToHost),
             "taps download");
  for (int t = 0; t < k_text_layers; ++t) {
    const __nv_bfloat16* src = taps_all.data() + (std::size_t(t) * r + std::size_t(cut)) * EH;
    for (int i = 0; i < out_rows; ++i) {
      std::memcpy(out.data() + (std::size_t(i) * k_text_layers + std::size_t(t)) * k_text_width,
                  src + std::size_t(i) * EH, row_bytes);
    }
  }
  return out;
}

}
