#pragma once

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/sam3/kernels/sam3_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::sam3 {

inline void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("sam3: ") + what + ": " + cudaGetErrorString(err));
  }
}

struct DevBuf {
  void* ptr = nullptr;
  std::size_t bytes = 0;
  DevBuf() = default;
  explicit DevBuf(std::size_t n) { alloc(n); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes), storage_(std::move(o.storage_)) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      storage_ = std::move(o.storage_);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  void alloc(std::size_t n) {
    if (n == 0) {
      storage_.release();
      ptr = nullptr;
      bytes = 0;
      return;
    }
    if (storage_.capacity() < n) {
      ptr = nullptr;
      bytes = 0;
      storage_.ensure(n);
    }
    ptr = storage_.at(0);
    bytes = n;
  }
  template <class T>
  T* as() const {
    return reinterpret_cast<T*>(ptr);
  }

 private:
  ::tela::Arena storage_;
};

struct Arena {
  struct Slab {
    ::tela::Arena storage;
    std::size_t used = 0;
  };
  std::vector<Slab> slabs;
  PinnedUploader uploader{"sam3_workspace"};
  void reset() {
    for (auto& s : slabs) s.used = 0;
  }
  void* alloc_bytes(std::size_t n) {
    if (n == 0) n = 256;
    n = (n + 255u) & ~std::size_t(255u);
    for (auto& s : slabs) {
      if (n <= s.storage.capacity() - s.used) {
        void* p = s.storage.at(s.used);
        s.used += n;
        return p;
      }
    }
    const std::size_t cap = n > (64u << 20) ? n : (64u << 20);
    Slab& s = slabs.emplace_back();
    s.storage.ensure(cap);
    s.used = n;
    return s.storage.at(0);
  }
  template <class T>
  T* alloc(std::size_t count) {
    return reinterpret_cast<T*>(alloc_bytes(count * sizeof(T)));
  }
  std::size_t total_bytes() const {
    std::size_t t = 0;
    for (const auto& s : slabs) t += s.storage.capacity();
    return t;
  }
};

struct TensorStore {
  std::vector<std::unique_ptr<DevBuf>> keep;
  PinnedUploader uploader{"sam3_weights"};
  __half* alloc_f16(std::size_t count);
  float* alloc_f32(std::size_t count);
  __half* load_f16(const Safetensors& st, const std::string& name, std::initializer_list<std::int64_t> shape);
  float* load_f32(const Safetensors& st, const std::string& name, std::initializer_list<std::int64_t> shape);
  __half* load_transpose2x2_packed(const Safetensors& st, const std::string& name, int cin, int cout);
};

struct LinearH {
  const __half* w = nullptr;
  const __half* b = nullptr;
  int out = 0;
  int in = 0;
};

struct NormW {
  const __half* w = nullptr;
  const __half* b = nullptr;
};

struct MhaW {
  LinearH q, k, v, out;
  int heads = 8;
};

struct ClipLayerW {
  const float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;
  const float *qkv_w = nullptr, *qkv_b = nullptr;
  const float *out_w = nullptr, *out_b = nullptr;
  const float *fc1_w = nullptr, *fc1_b = nullptr;
  const float *fc2_w = nullptr, *fc2_b = nullptr;
};

struct ClipW {
  const float* token_embed = nullptr;
  const float* pos_embed = nullptr;
  const float* lnf_w = nullptr;
  const float* lnf_b = nullptr;
  std::array<ClipLayerW, 24> layers;
  const __half* resizer_w = nullptr;
  const __half* resizer_b = nullptr;
};

struct VitBlockW {
  NormW norm1, norm2;
  LinearH qkv, proj, fc1, fc2;
};

struct VitW {
  const __half* patch_w = nullptr;
  const __half* pos_embed = nullptr;
  NormW ln_pre;
  std::array<VitBlockW, 32> blocks;
};

struct FpnScaleW {
  bool has_dconv0 = false, has_dconv1 = false;
  LinearH dconv0, dconv1;  // packed [4*cout, cin] weights, bias [cout]
  LinearH conv1, conv3;
};

struct FpnW {
  std::array<FpnScaleW, 3> scales;  // 4x, 2x, 1x
};

struct EncLayerW {
  MhaW self, cross;
  LinearH fc1, fc2;
  NormW n1, n2, n3;
};

struct DecLayerW {
  MhaW self, cross, ca_text;
  LinearH fc1, fc2;
  NormW n1, n2, n3, catext;
};

struct DecoderW {
  std::array<DecLayerW, 6> layers;
  NormW norm;
  const __half* query_embed = nullptr;
  const __half* reference_points = nullptr;
  const __half* presence_token = nullptr;
  LinearH ref_head0, ref_head1;
  LinearH bbox0, bbox1, bbox2;
  LinearH rpbx0, rpbx1, rpby0, rpby1;
};

struct SegW {
  NormW cross_norm;
  MhaW cross_prompt;
  LinearH conv0, conv1;
  NormW norm0, norm1;
  LinearH instance;
  LinearH mask0, mask1, mask2;
};

struct ScoreW {
  LinearH hs_proj, prompt_proj;
  LinearH pml0, pml1;
  NormW out_norm;
};

struct GeoEncW {
  MhaW self, cross;
  LinearH fc1, fc2;
  NormW n1, n2, n3;
};

struct GeoW {
  NormW norm, img_pre_norm, encode_norm;
  LinearH final_proj, box_direct, box_pool, box_pos;
  const __half* label_embed = nullptr;
  const __half* cls_embed = nullptr;
  std::array<GeoEncW, 3> layers;
};

struct SamDecoderLayerW {
  MhaW self;
  MhaW token_to_image;
  MhaW image_to_token;
  LinearH mlp1, mlp2;
  NormW n1, n2, n3, n4;
};

struct SamMaskDecoderW {
  const __half *obj_score_token = nullptr, *iou_token = nullptr, *mask_tokens = nullptr;
  LinearH conv_s0, conv_s1;
  LinearH dc1, dc2;  // packed transpose weights, b = ConvTranspose bias
  const __half *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr;
  LinearH hyper[4][3];
  LinearH iou_head[3];
  LinearH obj_head[3];
  std::array<SamDecoderLayerW, 2> layers;
  MhaW final_attn;
  NormW norm_final;
};

struct PromptEncW {
  const __half* mask_down_0_w = nullptr;  // [4,1,2,2]
  const __half* mask_down_0_b = nullptr;
  const __half *md1_w = nullptr, *md1_b = nullptr;
  const __half* mask_down_3_w = nullptr;  // [16,4,2,2]
  const __half* mask_down_3_b = nullptr;
  const __half *md4_w = nullptr, *md4_b = nullptr;
  LinearH mask_down_6;  // 1x1 16->256
  const __half* no_mask_embed = nullptr;
  const __half* not_a_point_embed = nullptr;
  const __half* point_embed[4] = {};
  const __half* gaussian_matrix = nullptr;  // [2,128]
  const __half* no_mem_embed = nullptr;    // [256]
};

struct Sam3Weights {
  TensorStore store;
  ClipW clip;
  VitW vit;
  FpnW fpn_det;
  FpnW fpn_int;
  std::array<EncLayerW, 6> enc;
  DecoderW dec;
  SegW seg;
  ScoreW score;
  GeoW geo;
  SamMaskDecoderW sam;
  PromptEncW prompt;
};

void load_sam3_weights(const std::filesystem::path& path, Sam3Weights& w);

// Generic ops.
void linear_f16(const LinearH& lin, const __half* x, __half* y, int rows, cudaStream_t stream);
void linear_f32(const float* w, const float* b, const float* x, float* y, int rows, int in, int out,
                cudaStream_t stream);
void mha_f16(const MhaW& w, const __half* q_in, const __half* k_in, const __half* v_in, int q_rows, int kv_rows,
             const __half* bias, const std::int32_t* key_mask, __half* out, Arena& arena, cudaStream_t stream);
void conv3x3_f16(const LinearH& w, const __half* x, __half* y, int H, int W, Arena& arena, cudaStream_t stream);
void conv_transpose2x2_f16(const LinearH& w, const __half* x, __half* y, int H, int W, Arena& arena,
                           cudaStream_t stream);
void add_norm_f16(const __half* a, const __half* b, const NormW& ln, __half* out, int rows, int cols,
                  Arena& arena, cudaStream_t stream);

void clip_encode_f32(const ClipW& w, const std::int32_t* ids_dev, float* out_cond, Arena& arena, cudaStream_t stream);

struct TrunkFeatures {
  DevBuf trunk_buf, fpn_buf[3];
  const __half* trunk = nullptr;  // [72*72,1024] NHWC
  const __half* fpn[3] = {};      // 288,144,72 each NHWC x256
  int fpn_hw[3] = {288, 144, 72};
};

void run_trunk_fpn(const Sam3Weights& w, const __half* frame_chw, TrunkFeatures& out, Arena& arena,
                   cudaStream_t stream, bool detector_fpn = true);

struct DetectTextResult {
  std::vector<float> boxes;        // kept boxes xyxy in original pixels (F16-rounded values as float)
  std::vector<float> scores;       // kept sigmoid probabilities (F16-rounded as float)
  std::vector<int> kept_indices;   // query index of each kept detection
  int kept = 0;
  std::vector<uint16_t> masks;     // kept masks upsampled to original H,W, each [H*W] F16 bits
  std::vector<float> all_boxes;    // all 200 boxes xyxy in original pixels
  std::vector<float> all_scores;   // all 200 raw clamped scores F16->float
  std::vector<float> all_probs;    // all 200 sigmoid F16->float
};

void detect_text(const Sam3Weights& w, const TrunkFeatures& feat, const __half* text_emb_f16, int text_len,
                 const std::int32_t* text_mask_dev, int orig_w, int orig_h, float threshold, int max_det,
                 DetectTextResult& out, Arena& arena, cudaStream_t stream,
                 const std::vector<std::array<float, 4>>& boxes = {});


struct SamInteractiveOutputs {
  DevBuf high_res;   // [1008*1008] F16 selected high-resolution mask logits
  DevBuf low_res;    // [288*288] F16 selected low-resolution mask logits
  std::vector<float> iou_pred;  // all 4 F16-rounded IoU predictions
  float object_score_logits = 0.f;
  int selected = 0;
};

void segment_interactive(const Sam3Weights& w, const TrunkFeatures& int_feat,
                         const std::vector<float>& point_coords_1008,
                         const std::vector<std::int32_t>& point_labels,
                         const std::vector<float>& box_xyxy_1008, const __half* mask_input_1008,
                         SamInteractiveOutputs& out, Arena& arena, cudaStream_t stream);

}  // namespace tela::models::sam3
