#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/wevisone/mask_decoder.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;

std::vector<float> read_tensor_f32(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  require(v.dtype == Dtype::f32, name + " not f32");
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<float> out(count);
  std::memcpy(out.data(), v.data, count * sizeof(float));
  return out;
}

}  // namespace

int main() {
  return check::run("wevisone_mask_probe", [] {
    const char* ckpt = std::getenv("WEVISONE_CHECKPOINT");
    const char* ref_path = std::getenv("WEVISONE_MASK_REF");
    if (!ckpt || !ref_path) {
      std::printf("wevisone_mask_probe: missing env\n");
      std::exit(77);
    }
    const Safetensors st(ckpt);
    const Safetensors ref(ref_path);
    const auto canvas = read_tensor_f32(ref, "canvas");
    const auto t_seg = read_tensor_f32(ref, "t_seg");
    const auto boxes = read_tensor_f32(ref, "boxes");
    const auto logits_ref = read_tensor_f32(ref, "logits");
    const TensorView& gv = ref.at("grid");
    const std::int32_t* gp = reinterpret_cast<const std::int32_t*>(gv.data);
    const int gh = gp[0], gw = gp[1];
    const int P = gh * gw;
    const int Q = int(boxes.size() / 4);

    std::vector<std::vector<float>> premerge(4);
    for (int l = 0; l < 4; ++l) premerge[l] = read_tensor_f32(ref, "premerge_" + std::to_string(l));

    DeviceBuf<float> d_canvas(canvas);
    std::vector<DeviceBuf<float>> d_pre;
    const float* pre_ptrs[4];
    for (int l = 0; l < 4; ++l) {
      d_pre.emplace_back(premerge[l]);
      pre_ptrs[l] = d_pre.back().ptr;
    }
    (void)P;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    models::wevisone::MaskDecoder decoder(st, stream);
    const auto logits = decoder.forward(d_canvas.ptr, pre_ptrs, gh, gw, t_seg.data(), boxes.data(), Q, 0, 0,
                                        stream, models::wevisone::MaskDecoder::Output::logits);
    // A 64x64 token grid bypasses both FPN pooling and resize, so projection reads fpn_map directly.
    constexpr int k_square_grid = 64;
    DeviceBuf<float> square(std::size_t(k_square_grid) * k_square_grid * 1024);
    CUDA_CHECK(cudaMemsetAsync(square.ptr, 0, square.count * sizeof(float), stream));
    const float* square_taps[] = {square.ptr, square.ptr, square.ptr, square.ptr};
    const auto square_logits = decoder.forward(d_canvas.ptr, square_taps, k_square_grid, k_square_grid,
                                               t_seg.data(), boxes.data(), 1, 0, 0, stream,
                                               models::wevisone::MaskDecoder::Output::logits);
    CUDA_CHECK(cudaStreamDestroy(stream));
    require(square_logits.size() == 1024u * 1024u, "square grid logits size");
    for (float value : square_logits) require(std::isfinite(value), "square grid logits must be finite");

    require(logits.size() == logits_ref.size(), "logits size");
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double sum_ref2 = 0.0;
    double sum_err2 = 0.0;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const double d = double(logits[i]) - double(logits_ref[i]);
      const double ad = std::abs(d);
      if (ad > max_abs) {
        max_abs = ad;
        worst = i;
      }
      sum_abs += ad;
      sum_ref2 += double(logits_ref[i]) * double(logits_ref[i]);
      sum_err2 += d * d;
    }
    const double mean_abs = sum_abs / double(logits.size());
    const double rel_l2 = std::sqrt(sum_err2 / std::max(1e-30, sum_ref2));
    std::printf("wevisone_mask_probe: Q=%d grid=%dx%d max_abs=%.6g mean_abs=%.6g rel_l2=%.6g worst=%zu got=%.6f ref=%.6f\n",
                Q, gh, gw, max_abs, mean_abs, rel_l2, worst, logits[worst], logits_ref[worst]);
    require(rel_l2 < 2e-3, "rel_l2 too high");
  });
}
