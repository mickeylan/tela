#include "models/sam3/sam3.h"

#include "core/pinned_uploader.h"
#include "models/sam3/kernels/sam3_kernels.h"
#include "models/sam3/sam3_common.h"
#include "models/sam3/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tela::models::sam3 {
namespace {

inline std::uint16_t host_half_bits(float v) {
  __half h = __float2half_rn(v);
  std::uint16_t b = 0;
  std::memcpy(&b, &h, sizeof(b));
  return b;
}

inline float host_half_value(std::uint16_t b) {
  __half h;
  std::memcpy(&h, &b, sizeof(h));
  return __half2float(h);
}

inline bool half_bits_positive(std::uint16_t b) {
  return (b & 0x8000u) == 0 && (b & 0x7fffu) != 0;
}

std::vector<float> downsample_binary_mask(const __half* high_res_1008, int h, int w,
                                          PinnedUploader& uploader, cudaStream_t stream) {
  DevBuf low(std::size_t(h) * w * sizeof(__half));
  kernels::bilinear_resize_f16(high_res_1008, low.as<__half>(), 1, 1008, 1008, h, w, false, stream);
  std::vector<std::uint16_t> bits(std::size_t(h) * w);
  uploader.download(bits.data(), low.ptr, bits.size() * sizeof(std::uint16_t), stream);
  std::vector<float> out(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) out[i] = half_bits_positive(bits[i]) ? 1.f : 0.f;
  return out;
}

std::vector<float> coarse_binary_mask(const std::uint16_t* bits, std::size_t count) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = half_bits_positive(bits[i]) ? 1.f : 0.f;
  return out;
}

std::vector<float> refine_text_mask(const Sam3Weights& w, const float* d_image_f32, int h, int w_px,
                                    const std::uint16_t* coarse_bits, const float* box, int iterations,
                                    PinnedUploader& uploader, cudaStream_t stream, Arena& arena) {
  const std::size_t plane = std::size_t(h) * w_px;
  if (iterations <= 0 || box == nullptr) return coarse_binary_mask(coarse_bits, plane);

  const double x1 = box[0];
  const double y1 = box[1];
  const double x2 = box[2];
  const double y2 = box[3];
  const double bw = x2 - x1;
  const double bh = y2 - y1;
  const double pad = 0.1;
  int cx1 = static_cast<int>(x1 - bw * pad);
  int cy1 = static_cast<int>(y1 - bh * pad);
  int cx2 = static_cast<int>(x2 + bw * pad);
  int cy2 = static_cast<int>(y2 + bh * pad);
  if (cx1 < 0) cx1 = 0;
  if (cy1 < 0) cy1 = 0;
  if (cx2 > w_px) cx2 = w_px;
  if (cy2 > h) cy2 = h;
  if (cx2 <= cx1 || cy2 <= cy1) return coarse_binary_mask(coarse_bits, plane);

  const int ch = cy2 - cy1;
  const int cw = cx2 - cx1;
  const int mx1 = cx1;
  const int my1 = cy1;
  const int mx2 = cx2;
  const int my2 = cy2;
  if (mx2 <= mx1 || my2 <= my1) return coarse_binary_mask(coarse_bits, plane);

  std::vector<std::uint16_t> crop_bits(std::size_t(ch) * cw);
  for (int y = 0; y < ch; ++y) {
    std::memcpy(crop_bits.data() + std::size_t(y) * cw,
                coarse_bits + std::size_t(my1 + y) * w_px + mx1, std::size_t(cw) * sizeof(std::uint16_t));
  }
  DevBuf d_crop_mask(crop_bits.size() * sizeof(std::uint16_t));
  uploader.upload(d_crop_mask.ptr, crop_bits.data(), d_crop_mask.bytes, stream);

  DevBuf d_crop_frame(std::size_t(3) * 1008 * 1008 * sizeof(__half));
  kernels::resize_rgb_f32_to_chw_f16(d_image_f32, h, w_px, cx1, cy1, cw, ch, d_crop_frame.as<__half>(), 1008,
                                     1008, stream);
  TrunkFeatures crop_feat;
  run_trunk_fpn(w, d_crop_frame.as<__half>(), crop_feat, arena, stream, false);

  DevBuf d_coarse_input(std::size_t(1008) * 1008 * sizeof(__half));
  kernels::bilinear_resize_f16(d_crop_mask.as<__half>(), d_coarse_input.as<__half>(), 1, ch, cw, 1008, 1008,
                                false, stream);
  const std::vector<float> no_points;
  const std::vector<std::int32_t> no_labels;
  const std::vector<float> no_box;
  SamInteractiveOutputs a;
  SamInteractiveOutputs b;
  SamInteractiveOutputs* cur = &a;
  SamInteractiveOutputs* nxt = &b;
  segment_interactive(w, crop_feat, no_points, no_labels, no_box, d_coarse_input.as<__half>(), *cur, arena,
                      stream);
  for (int it = 1; it < iterations; ++it) {
    segment_interactive(w, crop_feat, no_points, no_labels, no_box, cur->high_res.as<__half>(), *nxt, arena,
                        stream);
    std::swap(cur, nxt);
  }
  DevBuf d_refined(std::size_t(ch) * cw * sizeof(__half));
  kernels::bilinear_resize_f16(cur->high_res.as<__half>(), d_refined.as<__half>(), 1, 1008, 1008, ch, cw, false,
                                stream);
  std::vector<std::uint16_t> refined_bits(std::size_t(ch) * cw);
  uploader.download(refined_bits.data(), d_refined.ptr, refined_bits.size() * sizeof(std::uint16_t), stream);

  std::vector<float> full(plane, 0.f);
  for (int y = 0; y < ch; ++y) {
    for (int x = 0; x < cw; ++x) {
      const std::uint16_t rb = refined_bits[std::size_t(y) * cw + x];
      const std::uint16_t cb = coarse_bits[std::size_t(cy1 + y) * w_px + (cx1 + x)];
      full[std::size_t(cy1 + y) * w_px + (cx1 + x)] =
          (half_bits_positive(rb) || half_bits_positive(cb)) ? 1.f : 0.f;
    }
  }
  return full;
}

}  // namespace

struct Sam3Pipeline::Impl {
  int device = 0;
  Sam3Weights weights;
  std::unique_ptr<ClipTokenizer> tokenizer;
  cudaStream_t stream = nullptr;
  Arena arena;

  explicit Impl(const Sam3PipelineOptions& options) : device(options.device) {
    cuda_check(cudaSetDevice(device), "sam3 cudaSetDevice");
    if (options.checkpoint.empty()) throw std::invalid_argument("sam3: checkpoint path is required");
    load_sam3_weights(options.checkpoint, weights);
    if (!options.tokenizer.empty()) tokenizer = std::make_unique<ClipTokenizer>(options.tokenizer);
    cuda_check(cudaStreamCreate(&stream), "sam3 stream");
  }
  ~Impl() {
    arena.uploader.release_staging();
    if (stream) cudaStreamDestroy(stream);
  }
};

Sam3Pipeline::Sam3Pipeline(const Sam3PipelineOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Sam3Pipeline::~Sam3Pipeline() = default;

Sam3Result Sam3Pipeline::predict(const std::uint8_t* rgb, int width, int height,
                                 const Sam3PromptOptions& options) {
  if (!rgb || width <= 0 || height <= 0) throw std::invalid_argument("sam3: invalid image buffer or dimensions");
  if (!std::isfinite(options.threshold) || options.threshold < 0.f || options.threshold > 1.f)
    throw std::invalid_argument("sam3: threshold must be in [0, 1]");
  if (options.detection_limit < -1 || options.refine_iterations < 0)
    throw std::invalid_argument("sam3: invalid detection limit or refinement count");
  const bool has_boxes = !options.boxes.empty();
  std::vector<PromptPart> parts = parse_prompts(options.prompt);
  const bool has_text = !parts.empty();
  if (options.boxes.size() > 64) throw std::invalid_argument("sam3: at most 64 box prompts are supported");
  for (const auto& box : options.boxes) {
    if (!std::all_of(box.begin(), box.end(), [](float x) { return std::isfinite(x); }) ||
        box[2] <= 0.f || box[3] <= 0.f || (has_text &&
        (box[0] < 0.f || box[1] < 0.f || double(box[0]) + box[2] > width || double(box[1]) + box[3] > height)))
      throw std::invalid_argument("sam3: invalid box; joint prompts require boxes within the image");
  }
  if (has_text && !impl_->tokenizer)
    throw std::invalid_argument("sam3: tokenizer directory is required for text prompts");
  if (parts.size() == 1 && parts.front().max_detections == 1) parts.front().text = options.prompt;
  Impl& s = *impl_;
  cuda_check(cudaSetDevice(s.device), "sam3 cudaSetDevice");
  cudaStream_t stream = s.stream;
  Arena& arena = s.arena;
  arena.reset();

  const std::size_t npix = std::size_t(width) * height;
  DevBuf d_rgb_u8(npix * 3);
  DevBuf d_image_f32(npix * 3 * sizeof(float));
  arena.uploader.upload(d_rgb_u8.ptr, rgb, d_rgb_u8.bytes, stream);
  kernels::u8_to_f32_div(d_rgb_u8.as<std::uint8_t>(), d_image_f32.as<float>(), static_cast<long long>(npix * 3),
                         255.f, stream);
  DevBuf d_frame(std::size_t(3) * 1008 * 1008 * sizeof(__half));
  kernels::resize_rgb_f32_to_chw_f16(d_image_f32.as<float>(), height, width, 0, 0, width, height,
                                     d_frame.as<__half>(), 1008, 1008, stream);

  const bool has_points = !options.positive_points.empty() || !options.negative_points.empty();

  TrunkFeatures det_feat;
  if (has_text) run_trunk_fpn(s.weights, d_frame.as<__half>(), det_feat, arena, stream, true);
  TrunkFeatures int_feat;
  bool int_ready = false;
  auto ensure_int = [&]() {
    if (!int_ready) {
      run_trunk_fpn(s.weights, d_frame.as<__half>(), int_feat, arena, stream, false);
      int_ready = true;
    }
  };

  std::vector<std::vector<float>> frame_masks;
  std::vector<Sam3Box> out_boxes;

  if (has_points) {
    ensure_int();
    std::vector<float> coords;
    std::vector<std::int32_t> labels;
    coords.reserve((options.positive_points.size() + options.negative_points.size()) * 2);
    labels.reserve(options.positive_points.size() + options.negative_points.size());
    for (const auto& p : options.positive_points) {
      coords.push_back(static_cast<float>(double(p.first) / double(width) * 1008.0));
      coords.push_back(static_cast<float>(double(p.second) / double(height) * 1008.0));
      labels.push_back(1);
    }
    for (const auto& p : options.negative_points) {
      coords.push_back(static_cast<float>(double(p.first) / double(width) * 1008.0));
      coords.push_back(static_cast<float>(double(p.second) / double(height) * 1008.0));
      labels.push_back(0);
    }
    const std::vector<float> no_box;
    SamInteractiveOutputs a;
    SamInteractiveOutputs b;
    SamInteractiveOutputs* cur = &a;
    SamInteractiveOutputs* nxt = &b;
    segment_interactive(s.weights, int_feat, coords, labels, no_box, nullptr, *cur, arena, stream);
    for (int it = 0; it < std::max(0, options.refine_iterations - 1); ++it) {
      segment_interactive(s.weights, int_feat, {}, {}, no_box, cur->high_res.as<__half>(), *nxt, arena, stream);
      std::swap(cur, nxt);
    }
    frame_masks.push_back(downsample_binary_mask(cur->high_res.as<__half>(), height, width, arena.uploader, stream));
  }

  if (has_boxes && !has_text) {
    ensure_int();
    const std::vector<float> no_points;
    const std::vector<std::int32_t> no_labels;
    for (const auto& b : options.boxes) {
      const double x = b[0], y = b[1], bw = b[2], bh = b[3];
      if (bw <= 0.0 || bh <= 0.0) throw std::invalid_argument("sam3: box width and height must be positive");
      const float cx32 = static_cast<float>((x + bw / 2.0) / double(width));
      const float cy32 = static_cast<float>((y + bh / 2.0) / double(height));
      const float bw32 = static_cast<float>(bw / double(width));
      const float bh32 = static_cast<float>(bh / double(height));
      const float cx = host_half_value(host_half_bits(cx32));
      const float cy = host_half_value(host_half_bits(cy32));
      const float nw = host_half_value(host_half_bits(bw32));
      const float nh = host_half_value(host_half_bits(bh32));
      const double fx1 = (double(cx) - double(nw) / 2.0) * 1008.0;
      const double fy1 = (double(cy) - double(nh) / 2.0) * 1008.0;
      const double fx2 = (double(cx) + double(nw) / 2.0) * 1008.0;
      const double fy2 = (double(cy) + double(nh) / 2.0) * 1008.0;
      std::vector<float> box = {static_cast<float>(fx1), static_cast<float>(fy1), static_cast<float>(fx2),
                                static_cast<float>(fy2)};
      SamInteractiveOutputs a;
      SamInteractiveOutputs b;
      SamInteractiveOutputs* cur = &a;
      SamInteractiveOutputs* nxt = &b;
      segment_interactive(s.weights, int_feat, no_points, no_labels, box, nullptr, *cur, arena, stream);
      for (int it = 0; it < std::max(0, options.refine_iterations - 1); ++it) {
        segment_interactive(s.weights, int_feat, no_points, no_labels, {}, cur->high_res.as<__half>(), *nxt, arena,
                            stream);
        std::swap(cur, nxt);
      }
      frame_masks.push_back(downsample_binary_mask(cur->high_res.as<__half>(), height, width, arena.uploader, stream));
    }
  }

  if (has_text) {
    for (const PromptPart& part : parts) {
      const std::vector<std::int32_t> ids = s.tokenizer->encode(part.text);
      const std::vector<std::int32_t> mask = ClipTokenizer::attention_mask(ids);
      DevBuf d_ids(ids.size() * sizeof(std::int32_t));
      DevBuf d_mask(mask.size() * sizeof(std::int32_t));
      arena.uploader.upload(d_ids.ptr, ids.data(), d_ids.bytes, stream);
      arena.uploader.upload(d_mask.ptr, mask.data(), d_mask.bytes, stream);
      DevBuf d_cond_f32(std::size_t(32) * 1024 * sizeof(float));
      clip_encode_f32(s.weights.clip, d_ids.as<std::int32_t>(), d_cond_f32.as<float>(), arena, stream);
      DevBuf d_cond_f16(std::size_t(32) * 1024 * sizeof(__half));
      kernels::cast_f32_to_f16(d_cond_f32.as<float>(), d_cond_f16.as<__half>(), 32LL * 1024, stream);
      DevBuf d_text(std::size_t(32) * 256 * sizeof(__half));
      LinearH resizer{};
      resizer.w = s.weights.clip.resizer_w;
      resizer.b = s.weights.clip.resizer_b;
      resizer.out = 256;
      resizer.in = 1024;
      linear_f16(resizer, d_cond_f16.as<__half>(), d_text.as<__half>(), 32, stream);
      DetectTextResult det;
      const int limit = options.detection_limit == -1 ? std::numeric_limits<int>::max()
                        : options.detection_limit > 0 ? options.detection_limit : part.max_detections;
      detect_text(s.weights, det_feat, d_text.as<__half>(), 32, d_mask.as<std::int32_t>(), width, height,
                  options.threshold, limit, det, arena, stream, options.boxes);
      for (int k = 0; k < det.kept; ++k) {
        const float* bx = det.boxes.data() + std::size_t(k) * 4;
        Sam3Box b;
        b.x = bx[0];
        b.y = bx[1];
        b.width = bx[2] - bx[0];
        b.height = bx[3] - bx[1];
        b.score = det.scores[std::size_t(k)];
        b.label = part.text;
        out_boxes.push_back(b);
        const std::uint16_t* coarse = det.masks.data() + std::size_t(k) * npix;
        frame_masks.push_back(refine_text_mask(s.weights, d_image_f32.as<float>(), height, width, coarse, bx,
                                               options.refine_iterations, arena.uploader, stream, arena));
      }
    }
  }

  Sam3Result result;
  result.width = width;
  result.height = height;
  result.boxes = std::move(out_boxes);
  if (options.individual_masks) {
    result.mask_count = static_cast<int>(frame_masks.size());
    result.masks.reserve(npix * frame_masks.size());
    for (const auto& m : frame_masks) result.masks.insert(result.masks.end(), m.begin(), m.end());
  } else {
    result.mask_count = 1;
    result.masks.assign(npix, 0.f);
    for (const auto& m : frame_masks) {
      for (std::size_t i = 0; i < npix; ++i) {
        if (m[i] > 0.f) result.masks[i] = 1.f;
      }
    }
  }
  if (!has_text && !has_points && !has_boxes) gpu::sync_setup(stream);
  return result;
}

}  // namespace tela::models::sam3
