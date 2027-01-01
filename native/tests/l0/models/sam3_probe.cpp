#include "common/test_support.h"
#include "models/sam3/sam3.h"
#include "models/sam3/sam3_common.h"
#include "models/sam3/kernels/sam3_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
using namespace tela;
using namespace tela::models::sam3;
using check::require;

std::vector<float> read_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  require(f.good(), "open " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  f.seekg(0);
  std::vector<float> v(std::size_t(n) / 4);
  f.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

struct RefFile {
  Safetensors st;
  explicit RefFile(const std::string& path) : st(std::filesystem::path(path)) {}
  std::vector<float> f32(const std::string& name) const {
    const TensorView& v = st.at(name);
    size_t count = 1;
    for (auto d : v.shape) count *= size_t(d);
    if (v.dtype == Dtype::f32) {
      std::vector<float> out(count);
      std::memcpy(out.data(), v.data, count * 4);
      return out;
    }
    require(v.dtype == Dtype::f16, name + " dtype");
    std::vector<uint16_t> bits(count);
    read_f16_bits_into(st, name, bits.data(), count);
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
      __half h;
      std::memcpy(&h, &bits[i], sizeof(h));
      out[i] = __half2float(h);
    }
    return out;
  }
  std::vector<uint16_t> u16(const std::string& name) const {
    const TensorView& v = st.at(name);
    size_t count = 1;
    for (auto d : v.shape) count *= size_t(d);
    std::vector<uint16_t> bits(count);
    read_f16_bits_into(st, name, bits.data(), count);
    return bits;
  }
};

double g_last_rel = 0;
double compare(const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
  require(a.size() == b.size(), std::string(tag) + " size");
  double max_abs = 0, sum_abs = 0, sr2 = 0, se2 = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = double(a[i]) - double(b[i]);
    max_abs = std::max(max_abs, std::abs(d));
    sum_abs += std::abs(d);
    sr2 += double(b[i]) * b[i];
    se2 += d * d;
  }
  double rel = std::sqrt(se2 / std::max(sr2, 1e-12));
  g_last_rel = rel;
  double ref_max = 0, rms_ref = 0, rms_err = 0;
  size_t big = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    ref_max = std::max(ref_max, double(std::abs(b[i])));
    rms_ref += double(b[i]) * b[i];
    double d = double(a[i]) - double(b[i]);
    rms_err += d * d;
    if (std::abs(d) > 0.05) ++big;
  }
  rms_ref = std::sqrt(rms_ref / a.size());
  rms_err = std::sqrt(rms_err / a.size());
  std::printf("%s max_abs=%.6g mean_abs=%.6g rel_l2=%.6g rms_ref=%.6g rms_err=%.6g ref_max=%.6g >0.05=%zu\n",
              tag, max_abs, sum_abs / a.size(), rel, rms_ref, rms_err, ref_max, big);
  return max_abs;
}

void run_frame(Sam3Weights&, const RefFile& ref) {
  cudaStream_t stream = nullptr;
  cuda_check(cudaStreamCreate(&stream), "stream");
  const std::vector<float> img = ref.f32("image");
  float* d_img = nullptr;
  __half* d_frame = nullptr;
  cuda_check(cudaMalloc(&d_img, img.size() * 4), "img");
  cuda_check(cudaMalloc(&d_frame, 3 * 1008 * 1008 * 2), "frame");
  cuda_check(cudaMemcpy(d_img, img.data(), img.size() * 4, cudaMemcpyHostToDevice), "copy img");
  kernels::resize_rgb_f32_to_chw_f16(d_img, 1152, 2048, 0, 0, 2048, 1152, d_frame, 1008, 1008, stream);
  cuda_check(cudaStreamSynchronize(stream), "sync");
  std::vector<uint16_t> bits(3 * 1008 * 1008);
  cuda_check(cudaMemcpy(bits.data(), d_frame, bits.size() * 2, cudaMemcpyDeviceToHost), "copy frame");
  std::vector<float> got(bits.size());
  for (size_t i = 0; i < bits.size(); ++i) {
    __half h;
    std::memcpy(&h, &bits[i], 2);
    got[i] = __half2float(h);
  }
  const double ma = compare(got, ref.f32("frame"), "frame");
  require(ma < 1e-3, "frame mismatch");
  cudaFree(d_img);
  cudaFree(d_frame);
  cuda_check(cudaStreamDestroy(stream), "destroy");
}

void run_trunk(Sam3Weights& w, const RefFile& ref) {
  cudaStream_t stream = nullptr;
  cuda_check(cudaStreamCreate(&stream), "stream");
  // Restore frame from ref (exact F16 values).
  std::vector<uint16_t> frame_bits = ref.u16("frame");
  __half* d_frame = nullptr;
  cuda_check(cudaMalloc(&d_frame, frame_bits.size() * 2), "frame");
  cuda_check(cudaMemcpy(d_frame, frame_bits.data(), frame_bits.size() * 2, cudaMemcpyHostToDevice), "copy frame");
  TrunkFeatures feat;
  models::sam3::Arena arena;
  run_trunk_fpn(w, d_frame, feat, arena, stream, true);
  cuda_check(cudaStreamSynchronize(stream), "sync");
  auto read_half = [&](const __half* ptr, size_t n) {
    std::vector<uint16_t> bits(n);
    cuda_check(cudaMemcpy(bits.data(), ptr, n * 2, cudaMemcpyDeviceToHost), "read");
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
      __half h;
      std::memcpy(&h, &bits[i], 2);
      v[i] = __half2float(h);
    }
    return v;
  };
  // trunk compare (ours token-major, ref channel-major)
  {
    auto got_tok = read_half(feat.trunk, 72 * 72 * 1024);
    auto ref_ch = ref.f32("trunk");
    std::vector<float> got(ref_ch.size()), ref_tok(ref_ch.size());
    for (int t = 0; t < 72 * 72; ++t)
      for (int c = 0; c < 1024; ++c) {
        got[c * 72 * 72 + t] = got_tok[t * 1024 + c];
        ref_tok[t * 1024 + c] = ref_ch[c * 72 * 72 + t];
      }
    compare(got, ref_ch, "trunk");
    require(g_last_rel < 0.01, "trunk mismatch");
  }
  const char* names[3] = {"fpn0", "fpn1", "fpn2"};
  for (int s = 0; s < 3; ++s) {
    int hw = feat.fpn_hw[s];
    auto got_tok = read_half(feat.fpn[s], size_t(hw) * hw * 256);
    auto ref_ch = ref.f32(names[s]);
    std::vector<float> got(ref_ch.size());
    for (int t = 0; t < hw * hw; ++t)
      for (int c = 0; c < 256; ++c) got[c * hw * hw + t] = got_tok[size_t(t) * 256 + c];
    compare(got, ref_ch, names[s]);
    require(g_last_rel < 0.01, std::string(names[s]) + " mismatch");
  }
  cudaFree(d_frame);
  cuda_check(cudaStreamDestroy(stream), "destroy");
}

void run_clip(Sam3Weights& w) {
  cudaStream_t stream = nullptr;
  cuda_check(cudaStreamCreate(&stream), "stream");
  const std::int32_t ids[32] = {49406, 2225, 49407};
  std::int32_t* d_ids = nullptr;
  float* d_out = nullptr;
  cuda_check(cudaMalloc(&d_ids, sizeof(ids)), "malloc ids");
  cuda_check(cudaMalloc(&d_out, 32 * 1024 * sizeof(float)), "malloc out");
  cuda_check(cudaMemcpy(d_ids, ids, sizeof(ids), cudaMemcpyHostToDevice), "copy ids");
  models::sam3::Arena arena;
  clip_encode_f32(w.clip, d_ids, d_out, arena, stream);
  cuda_check(cudaStreamSynchronize(stream), "sync");
  std::vector<float> out(32 * 1024);
  cuda_check(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out");
  const std::string ref_path = std::getenv("SAM3_CLIP_REF") ? std::getenv("SAM3_CLIP_REF")
                                                             : "build/sam3_ref/clip_hair_cond.bin";
  const std::vector<float> ref = read_bin(ref_path);
  require(out.size() == ref.size(), "clip size");
  double max_abs = 0, sum_abs = 0, sum_r2 = 0, sum_e2 = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    const double d = double(out[i]) - double(ref[i]);
    max_abs = std::max(max_abs, std::abs(d));
    sum_abs += std::abs(d);
    sum_r2 += double(ref[i]) * ref[i];
    sum_e2 += d * d;
  }
  const double rel = std::sqrt(sum_e2 / std::max(sum_r2, 1e-12));
  std::printf("clip max_abs=%.6g mean_abs=%.6g rel_l2=%.6g out0=%.6f ref0=%.6f\n", max_abs,
              sum_abs / out.size(), rel, out[0], ref[0]);
  require(max_abs < 5e-2 && rel < 5e-3, "clip mismatch");
  cudaFree(d_ids);
  cudaFree(d_out);
  cuda_check(cudaStreamDestroy(stream), "destroy");
}
void run_detect(Sam3Weights& w, const RefFile& ref) {
  cudaStream_t stream = nullptr;
  cuda_check(cudaStreamCreate(&stream), "stream");
  std::vector<uint16_t> frame_bits = ref.u16("frame");
  __half* d_frame = nullptr;
  cuda_check(cudaMalloc(&d_frame, frame_bits.size() * 2), "frame");
  cuda_check(cudaMemcpy(d_frame, frame_bits.data(), frame_bits.size() * 2, cudaMemcpyHostToDevice), "copy frame");
  TrunkFeatures feat;
  models::sam3::Arena arena;
  run_trunk_fpn(w, d_frame, feat, arena, stream, true);

  // Text: ref emb_in is the CLIP cond F16 [1,32,1024] before the resizer.
  std::vector<uint16_t> emb_bits = ref.u16("emb_in");
  __half* d_emb = nullptr;
  cuda_check(cudaMalloc(&d_emb, emb_bits.size() * 2), "emb");
  cuda_check(cudaMemcpy(d_emb, emb_bits.data(), emb_bits.size() * 2, cudaMemcpyHostToDevice), "copy emb");
  __half* d_text = nullptr;
  cuda_check(cudaMalloc(&d_text, 32 * 256 * 2), "text");
  LinearH resizer{};
  resizer.w = w.clip.resizer_w;
  resizer.b = w.clip.resizer_b;
  resizer.out = 256;
  resizer.in = 1024;
  linear_f16(resizer, d_emb, d_text, 32, stream);

  const TensorView& mv = ref.st.at("mask_in");
  require(mv.dtype == Dtype::i64 && mv.bytes == 32 * 8, "mask_in dtype");
  std::int32_t mask[32];
  const std::int64_t* m64 = reinterpret_cast<const std::int64_t*>(mv.data);
  for (int i = 0; i < 32; ++i) mask[i] = std::int32_t(m64[i]);
  std::int32_t* d_mask = nullptr;
  cuda_check(cudaMalloc(&d_mask, sizeof(mask)), "mask");
  cuda_check(cudaMemcpy(d_mask, mask, sizeof(mask), cudaMemcpyHostToDevice), "copy mask");

  constexpr int ow = 2048, oh = 1152;
  DetectTextResult res;
  detect_text(w, feat, d_text, 32, d_mask, ow, oh, 0.5f, 200, res, arena, stream);
  cuda_check(cudaStreamSynchronize(stream), "sync");

  compare(res.all_scores, ref.f32("scores"), "scores");
  require(g_last_rel < 0.02, "scores mismatch");
  compare(res.all_boxes, ref.f32("boxes_orig"), "boxes_orig");
  require(g_last_rel < 0.02, "boxes mismatch");

  // Reference kept indices per Comfy semantics.
  std::vector<int> ref_keep;
  const std::vector<float> ref_scores = ref.f32("scores");
  for (int q = 0; q < 200; ++q) {
    const float p = 1.f / (1.f + std::exp(-ref_scores[q]));
    if (p > 0.5f) ref_keep.push_back(q);
  }
  std::stable_sort(ref_keep.begin(), ref_keep.end(),
                   [&](int a, int b) { return ref_scores[a] > ref_scores[b]; });
  std::printf("kept ours=%d ref=%zu\n", res.kept, ref_keep.size());
  require(res.kept == int(ref_keep.size()), "kept count mismatch");
  require(res.kept_indices == ref_keep, "kept indices mismatch");

  const TensorView& rv = ref.st.at("res_masks_sample");
  require(rv.dtype == Dtype::f16 && rv.shape.size() == 4, "res_masks_sample shape");
  const size_t pixels = size_t(oh) * ow;
  for (int k = 0; k < res.kept; ++k) {
    const int q = res.kept_indices[k];
    const uint16_t* ref_row = reinterpret_cast<const uint16_t*>(rv.data) + size_t(q) * pixels;
    std::vector<float> got(pixels);
    for (size_t i = 0; i < pixels; ++i) {
      __half h;
      std::memcpy(&h, &res.masks[size_t(k) * pixels + i], 2);
      got[i] = __half2float(h);
    }
    std::vector<float> ref_f(pixels);
    for (size_t i = 0; i < pixels; ++i) {
      __half h;
      std::memcpy(&h, &ref_row[i], 2);
      ref_f[i] = __half2float(h);
    }
    char tag[64];
    std::snprintf(tag, sizeof(tag), "mask_kept_%d_q%d", k, q);
    compare(got, ref_f, tag);
    require(g_last_rel < 0.02, "mask mismatch");
  }
  cudaFree(d_frame);
  cudaFree(d_emb);
  cudaFree(d_text);
  cudaFree(d_mask);
  cuda_check(cudaStreamDestroy(stream), "destroy");
}
void run_interactive(Sam3Weights& w, const RefFile& ref, const RefFile& ir) {
  cudaStream_t stream = nullptr;
  cuda_check(cudaStreamCreate(&stream), "stream");
  models::sam3::Arena arena;
  auto read_half_ptr = [&](const RefFile& f, const std::string& name) {
    std::vector<uint16_t> b = f.u16(name);
    std::vector<float> v(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
      __half h;
      std::memcpy(&h, &b[i], 2);
      v[i] = __half2float(h);
    }
    return v;
  };
  auto as_device = [&](const std::vector<uint16_t>& bits) {
    __half* p = nullptr;
    cuda_check(cudaMalloc(&p, bits.size() * 2), "dev half");
    cuda_check(cudaMemcpy(p, bits.data(), bits.size() * 2, cudaMemcpyHostToDevice), "copy half");
    return p;
  };

  // Full-frame point/box tests.
  {
    std::vector<uint16_t> frame_bits = ref.u16("frame");
    __half* d_frame = as_device(frame_bits);
    TrunkFeatures feat;
    run_trunk_fpn(w, d_frame, feat, arena, stream, false);
    // point 1
    {
      std::vector<float> pc = read_half_ptr(ir, "point_coords");  // [1,1,2]
      const TensorView& lv = ir.st.at("point_labels");
      std::vector<int32_t> labs;
      if (lv.dtype == Dtype::i32) {
        const int32_t* p = reinterpret_cast<const int32_t*>(lv.data);
        labs.assign(p, p + lv.bytes / 4);
      } else {
        const int64_t* p = reinterpret_cast<const int64_t*>(lv.data);
        for (size_t i = 0; i < lv.bytes / 8; ++i) labs.push_back(int32_t(p[i]));
      }
      SamInteractiveOutputs out;
      segment_interactive(w, feat, pc, labs, {}, nullptr, out, arena, stream);
      cuda_check(cudaStreamSynchronize(stream), "sync");
      std::vector<uint16_t> bits(1008 * 1008);
      cuda_check(cudaMemcpy(bits.data(), out.high_res.ptr, bits.size() * 2, cudaMemcpyDeviceToHost), "read");
      std::vector<float> got(bits.size());
      for (size_t i = 0; i < bits.size(); ++i) {
        __half h;
        std::memcpy(&h, &bits[i], 2);
        got[i] = __half2float(h);
      }
      compare(got, read_half_ptr(ir, "point_out"), "point_out");
      require(g_last_rel < 0.02, "point mismatch");
    }
    // point 2
    {
      std::vector<float> pc = read_half_ptr(ir, "point2_coords");
      const TensorView& lv = ir.st.at("point2_labels");
      std::vector<int32_t> labs;
      if (lv.dtype == Dtype::i32) {
        const int32_t* p = reinterpret_cast<const int32_t*>(lv.data);
        labs.assign(p, p + lv.bytes / 4);
      } else {
        const int64_t* p = reinterpret_cast<const int64_t*>(lv.data);
        for (size_t i = 0; i < lv.bytes / 8; ++i) labs.push_back(int32_t(p[i]));
      }
      SamInteractiveOutputs out;
      segment_interactive(w, feat, pc, labs, {}, nullptr, out, arena, stream);
      cuda_check(cudaStreamSynchronize(stream), "sync");
      std::vector<uint16_t> bits(1008 * 1008);
      cuda_check(cudaMemcpy(bits.data(), out.high_res.ptr, bits.size() * 2, cudaMemcpyDeviceToHost), "read");
      std::vector<float> got(bits.size());
      for (size_t i = 0; i < bits.size(); ++i) {
        __half h;
        std::memcpy(&h, &bits[i], 2);
        got[i] = __half2float(h);
      }
      compare(got, read_half_ptr(ir, "point2_out"), "point2_out");
      require(g_last_rel < 0.02, "point2 mismatch");
    }
    // box
    {
      std::vector<float> bv = read_half_ptr(ir, "box");  // [1,2,2]
      std::vector<float> box = {bv[0], bv[1], bv[2], bv[3]};
      SamInteractiveOutputs out;
      segment_interactive(w, feat, {}, {}, box, nullptr, out, arena, stream);
      cuda_check(cudaStreamSynchronize(stream), "sync");
      std::vector<uint16_t> bits(1008 * 1008);
      cuda_check(cudaMemcpy(bits.data(), out.high_res.ptr, bits.size() * 2, cudaMemcpyDeviceToHost), "read");
      std::vector<float> got(bits.size());
      for (size_t i = 0; i < bits.size(); ++i) {
        __half h;
        std::memcpy(&h, &bits[i], 2);
        got[i] = __half2float(h);
      }
      compare(got, read_half_ptr(ir, "box_out"), "box_out");
      require(g_last_rel < 0.02, "box mismatch");
    }
    cudaFree(d_frame);
  }
  // mask input test on crop frame
  {
    std::vector<uint16_t> crop_bits = ir.u16("crop_frame");
    __half* d_crop = as_device(crop_bits);
    std::vector<uint16_t> mask_bits = ir.u16("coarse_input");
    __half* d_mask = as_device(mask_bits);
    TrunkFeatures feat;
    run_trunk_fpn(w, d_crop, feat, arena, stream, false);
    SamInteractiveOutputs out;
    segment_interactive(w, feat, {}, {}, {}, d_mask, out, arena, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");
    std::vector<uint16_t> bits(1008 * 1008);
    cuda_check(cudaMemcpy(bits.data(), out.high_res.ptr, bits.size() * 2, cudaMemcpyDeviceToHost), "read");
    std::vector<float> got(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) {
      __half h;
      std::memcpy(&h, &bits[i], 2);
      got[i] = __half2float(h);
    }
    compare(got, read_half_ptr(ir, "seg_mask_out"), "seg_mask_out");
    require(g_last_rel < 0.02, "mask input mismatch");
    cudaFree(d_crop);
    cudaFree(d_mask);
  }
  cuda_check(cudaStreamDestroy(stream), "destroy");
}

void run_pipeline(const char* ckpt, const char* tokenizer, const RefFile& ir) {
  const std::vector<float> image = ir.f32("image");
  require(image.size() == std::size_t(1152) * 2048 * 3, "image size");
  std::vector<std::uint8_t> rgb(image.size());
  for (std::size_t i = 0; i < image.size(); ++i) {
    const float v = std::min(1.0f, std::max(0.0f, image[i]));
    rgb[i] = static_cast<std::uint8_t>(std::lround(double(v) * 255.0));
  }
  models::sam3::Sam3PipelineOptions popts;
  popts.checkpoint = std::filesystem::path(ckpt);
  popts.tokenizer = std::filesystem::path(tokenizer);
  models::sam3::Sam3Pipeline pipeline(popts);
  models::sam3::Sam3PromptOptions qopts;
  qopts.prompt = "hair";
  qopts.threshold = 0.5f;
  qopts.refine_iterations = 2;
  qopts.individual_masks = true;
  const models::sam3::Sam3Result result = pipeline.predict(rgb.data(), 2048, 1152, qopts);
  require(result.width == 2048 && result.height == 1152, "result size");
  require(result.mask_count == 1 && result.boxes.size() == 1, "result count");
  const std::vector<float> ref_bits = ir.f32("refine_out");
  require(ref_bits.size() == result.masks.size(), "refine_out size");
  std::size_t inter = 0, uni = 0, diff = 0, ours_sum = 0, ref_sum = 0;
  for (std::size_t i = 0; i < result.masks.size(); ++i) {
    const bool a = result.masks[i] > 0.f;
    const bool b = ref_bits[i] > 0.5f;
    inter += (a && b) ? 1 : 0;
    uni += (a || b) ? 1 : 0;
    diff += (a != b) ? 1 : 0;
    ours_sum += a ? 1 : 0;
    ref_sum += b ? 1 : 0;
  }
  const double iou = uni ? double(inter) / double(uni) : 1.0;
  const auto& box = result.boxes.front();
  std::printf("pipeline iou=%.6f diff=%zu ours_sum=%zu ref_sum=%zu box=(%.3f,%.3f,%.3f,%.3f,%.6f)\n",
              iou, diff, ours_sum, ref_sum, box.x, box.y, box.width, box.height, box.score);
  require(iou > 0.99, "pipeline mask mismatch");
  require(std::abs(box.score - 0.94873046875f) < 0.02f, "pipeline score mismatch");
  require(std::abs(box.x - 441.0f) < 5.0f && std::abs(box.y - 211.25f) < 5.0f &&
              std::abs(box.width - 278.0f) < 5.0f && std::abs(box.height - 263.25f) < 5.0f,
          "pipeline box mismatch");

  qopts.detection_limit = -1;
  qopts.refine_iterations = 0;
  const auto all = pipeline.predict(rgb.data(), 2048, 1152, qopts);
  require(all.mask_count == 2 && all.boxes.size() == 2, "pipeline unlimited detection count");
  require(all.boxes[0].score >= all.boxes[1].score, "pipeline unlimited score order");

  qopts.boxes.push_back({420.f, 200.f, 320.f, 290.f});
  qopts.detection_limit = 1;
  const auto joint = pipeline.predict(rgb.data(), 2048, 1152, qopts);
  require(joint.mask_count == 1 && joint.boxes.size() == 1, "joint detection count");
  require(std::abs(joint.boxes.front().score - 0.95263671875f) < 0.003f, "joint Comfy score");
  require(std::abs(joint.boxes.front().score - all.boxes.front().score) > 0.002f, "box must affect detector score");
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("sam3_probe", [&] {
    const char* ckpt = std::getenv("SAM3_CHECKPOINT");
    if (!ckpt) {
      std::printf("sam3_probe: missing SAM3_CHECKPOINT\n");
      std::exit(77);
    }
    Sam3Weights w;
    load_sam3_weights(ckpt, w);
    const std::string mode = argc > 1 ? argv[1] : "clip";
    const char* ref_env = std::getenv("SAM3_REF_SAFETENSORS");
    const std::string ref_path = ref_env ? ref_env : "build/sam3_ref/ref_hair.safetensors";
    if (mode == "clip") run_clip(w);
    else {
      RefFile ref(ref_path);
      if (mode == "frame") run_frame(w, ref);
      else if (mode == "trunk") run_trunk(w, ref);
      else if (mode == "detect") run_detect(w, ref);
      else if (mode == "interactive") {
        const char* ienv = std::getenv("SAM3_INTERACTIVE_REF");
        const std::string ipath = ienv ? ienv : "build/sam3_ref/ref_interactive.safetensors";
        RefFile ir(ipath);
        run_interactive(w, ref, ir);
      }
      else if (mode == "pipeline") {
        const char* tok = std::getenv("SAM3_TOKENIZER");
        if (!tok) {
          std::printf("sam3_probe: missing SAM3_TOKENIZER\n");
          std::exit(77);
        }
        const char* ienv = std::getenv("SAM3_INTERACTIVE_REF");
        const std::string ipath = ienv ? ienv : "build/sam3_ref/ref_interactive.safetensors";
        RefFile ir(ipath);
        run_pipeline(ckpt, tok, ir);
      }
      else require(false, "unknown mode " + mode);
    }
  });
}
