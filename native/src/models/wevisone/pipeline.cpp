#include "models/wevisone/pipeline.h"

#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/checked.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "models/wevisone/mask_decoder.h"
#include "models/wevisone/preprocess.h"
#include "text/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::wevisone {
namespace {

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

Arena prepare_kv(text_encoder::Encoder& encoder, std::size_t bytes, int device, std::size_t budget_bytes) {
  if (budget_bytes && bytes >= budget_bytes)
    throw std::runtime_error("wevisone: KV cache exceeds available VRAM budget");
  if (bytes > vram::usable_bytes(device, 0, budget_bytes)) {
    text_encoder::release_scratch(encoder);
    text_encoder::release_vram(encoder);
    if (bytes > vram::usable_bytes(device, 0, budget_bytes))
      throw std::runtime_error("wevisone: KV cache exceeds available VRAM budget");
  }
  Arena kv;
  kv.resize(bytes);
  check_cuda(cudaMemsetAsync(kv.at(0), 0, bytes, nullptr), "wevisone cudaMemsetAsync kv");
  return kv;
}

std::string decode_answer(const seppia::text::Tokenizer& tokenizer, const std::vector<std::int32_t>& ids) {
  std::vector<std::int32_t> visible;
  visible.reserve(ids.size());
  for (std::int32_t id : ids)
    if (id != k_stop_a && id != k_stop_b) visible.push_back(id);
  std::string text = tokenizer.decode_lossy(visible);
  std::size_t a = 0;
  std::size_t b = text.size();
  while (a < b && std::isspace(static_cast<unsigned char>(text[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(text[b - 1]))) --b;
  return text.substr(a, b - a);
}

int argmax_first(const std::vector<float>& logits) {
  if (logits.empty()) throw std::runtime_error("wevisone: empty logits");
  int best = 0;
  float value = logits[0];
  for (int i = 1; i < int(logits.size()); ++i) {
    if (logits[std::size_t(i)] > value) {
      value = logits[std::size_t(i)];
      best = i;
    }
  }
  return best;
}

void apply_repetition_penalty(std::vector<float>& logits, const std::vector<std::uint8_t>& penalized,
                              float penalty) {
  const std::size_t n = std::min(logits.size(), penalized.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (!penalized[i]) continue;
    const float v = logits[i];
    logits[i] = v < 0.0f ? v * penalty : v / penalty;
  }
}

}  // namespace

struct WeVisOneDetector::Impl {
  PipelineOptions options;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> encoder;

  explicit Impl(PipelineOptions opts) : options(std::move(opts)) { ensure_encoder(); }

  void ensure_encoder() {
    if (encoder) return;
    if (options.checkpoint.empty()) throw std::invalid_argument("wevisone: checkpoint path is required");
    if (options.tokenizer.empty()) throw std::invalid_argument("wevisone: tokenizer path is required");
    const auto added = added_tokens();
    std::vector<std::pair<std::string_view, std::int32_t>> spans;
    spans.reserve(added.size());
    for (const auto& entry : added) spans.emplace_back(entry.first, entry.second);
    text_encoder::OpenOptions open_opts;
    open_opts.precision = text_encoder::WeightPrecision::int8;
    open_opts.allow_pin = true;
    open_opts.load_vision = true;
    open_opts.added_tokens = spans;
    open_opts.allow_vram_cache = options.allow_vram_cache;
    open_opts.vram_budget_bytes = options.vram_budget_bytes;
    encoder = text_encoder::open(options.checkpoint, options.tokenizer, open_opts);
  }
};

WeVisOneDetector::WeVisOneDetector(const PipelineOptions& options) : impl_(std::make_unique<Impl>(options)) {}

WeVisOneDetector::~WeVisOneDetector() = default;

DetectOutput WeVisOneDetector::detect(const std::uint8_t* rgb, int width, int height, const DetectOptions& options) {
  Impl& s = *impl_;
  if (rgb == nullptr || width <= 0 || height <= 0)
    throw std::invalid_argument("wevisone: invalid image buffer or dimensions");
  if (!valid_task(options.task)) throw std::invalid_argument("wevisone: unknown task '" + options.task + "'");
  if (options.max_length < 1) throw std::invalid_argument("wevisone: max_length must be positive");
  check_cuda(cudaSetDevice(s.options.device), "wevisone cudaSetDevice");
  s.ensure_encoder();

  const auto [h_bar, w_bar] = smart_resize_grid(height, width);
  const text_encoder::Grid grid{h_bar / 16, w_bar / 16};
  const int vision_count = (grid.h / 2) * (grid.w / 2);
  const std::vector<float> grid_rgb = resize_8bit_rgb(rgb, height, width, h_bar, w_bar);

  const std::string body = build_prompt(options.task, options.query, options.ref_boxes, width, height);
  const bool skip_template = body.rfind("<|im_start|>", 0) == 0;
  const std::string prompt_text =
      skip_template ? body : template_text("<|vision_start|><|image_pad|><|vision_end|>" + body);

  const seppia::text::Tokenizer& tok = text_encoder::tokenizer(*s.encoder);
  const std::vector<std::int32_t> raw_ids = tok.encode(prompt_text, true);
  std::size_t image_index = raw_ids.size();
  for (std::size_t i = 0; i < raw_ids.size(); ++i) {
    if (raw_ids[i] == k_image_pad_token) {
      image_index = i;
      break;
    }
  }
  if (image_index == raw_ids.size())
    throw std::runtime_error("wevisone: prompt does not contain an image token");

  std::vector<std::int32_t> prompt_ids;
  prompt_ids.reserve(raw_ids.size() - 1 + std::size_t(vision_count));
  prompt_ids.insert(prompt_ids.end(), raw_ids.begin(), raw_ids.begin() + std::ptrdiff_t(image_index));
  const int vision_start = int(prompt_ids.size());
  prompt_ids.insert(prompt_ids.end(), std::size_t(vision_count), k_image_pad_token);
  prompt_ids.insert(prompt_ids.end(), raw_ids.begin() + std::ptrdiff_t(image_index + 1), raw_ids.end());

  text_encoder::Tokens prompt_tokens;
  prompt_tokens.ids = prompt_ids;
  prompt_tokens.grids = {grid};
  prompt_tokens.tags.assign(prompt_ids.size(), 1);
  for (int i = 0; i < vision_count; ++i) prompt_tokens.tags[std::size_t(vision_start + i)] = 0;
  const std::pair<int, int> vision_span{vision_start, vision_count};
  fill_positions(prompt_tokens, std::span<const std::pair<int, int>>(&vision_span, 1), 0, 0.0f, 2);
  const int prompt_rows = int(prompt_ids.size());

  text_encoder::Picture picture;
  picture.rgb_f32 = grid_rgb.data();
  picture.h = h_bar;
  picture.w = w_bar;
  const std::span<const text_encoder::Picture> pictures(&picture, 1);
  const std::span<const text_encoder::Grid> grids(&grid, 1);
  const std::span<const std::pair<int, int>> vision_spans(&vision_span, 1);

  const text_encoder::Config& cfg = text_encoder::config(*s.encoder);
  if (cfg.vision_hidden != 1024 || cfg.spatial_merge != 2)
    throw std::runtime_error("wevisone: unsupported vision tower configuration");

  const int kv_capacity = checked::narrow<int>(checked::add(prompt_rows, options.max_length));
  const std::size_t kv_per_row = checked::mul(
      checked::mul(cfg.layers, 2), checked::mul(cfg.kv_heads, checked::mul(cfg.head_dim, sizeof(__nv_bfloat16))));
  const std::size_t kv_bytes = checked::mul(kv_capacity, kv_per_row);
  const std::size_t budget = s.options.vram_budget_bytes ? s.options.vram_budget_bytes
                                                        : parse::default_vram_budget_bytes();
  Arena kv = prepare_kv(*s.encoder, kv_bytes, s.options.device, budget);
  struct RestoreBudget {
    text_encoder::Encoder& encoder;
    std::size_t bytes;
    ~RestoreBudget() { text_encoder::set_vram_budget(encoder, bytes); }
  } restore{*s.encoder, s.options.vram_budget_bytes};
  if (budget) {
    if (kv.capacity() >= budget) throw std::runtime_error("wevisone: KV cache exceeds available VRAM budget");
    text_encoder::release_vram(*s.encoder);
    text_encoder::set_vram_budget(*s.encoder, budget - kv.capacity());
  }
  text_encoder::ensure_vram_cache(*s.encoder, nullptr);
  auto* const kv_cache = reinterpret_cast<__nv_bfloat16*>(kv.at(0));

  text_encoder::PrefillBatch prefill;
  prefill.ids = prompt_ids;
  prefill.positions = std::span<const float>(prompt_tokens.positions.data(), prompt_tokens.positions.size());
  prefill.pictures = pictures;
  prefill.grids = grids;
  prefill.vision_spans = vision_spans;
  prefill.kv_cache = kv_cache;
  prefill.kv_capacity_rows = kv_capacity;
  prefill.apply_final_norm = true;
  text_encoder::PrefillResult first = text_encoder::prefill(*s.encoder, prefill, nullptr);

  std::vector<float> logits = text_encoder::logits(*s.encoder, first.last, 1, nullptr);
  std::vector<std::uint8_t> penalized(logits.size(), 0);
  auto mark_penalty = [&](std::int32_t id) {
    if (id >= 0 && std::size_t(id) < penalized.size()) penalized[std::size_t(id)] = 1;
  };
  for (std::size_t i = 0; i < raw_ids.size(); ++i)
    if (i != image_index) mark_penalty(raw_ids[i]);

  std::vector<std::int32_t> generated;
  generated.reserve(std::size_t(std::min(options.max_length, 1024)));
  constexpr float k_repetition_penalty = 1.05f;
  for (int step = 0; step < options.max_length; ++step) {
    apply_repetition_penalty(logits, penalized, k_repetition_penalty);
    const int next = argmax_first(logits);
    generated.push_back(std::int32_t(next));
    mark_penalty(next);
    if (next == k_stop_a || next == k_stop_b) break;
    if (step + 1 >= options.max_length) break;
    text_encoder::DecodeBatch decode;
    decode.token_id = std::int32_t(next);
    decode.position = prompt_tokens.next + float(step);
    decode.kv_cache = kv_cache;
    decode.kv_capacity_rows = kv_capacity;
    decode.cached_rows = prompt_rows + step;
    decode.apply_final_norm = true;
    text_encoder::DecodeResult decoded = text_encoder::decode(*s.encoder, decode, nullptr);
    logits = text_encoder::logits(*s.encoder, decoded.normalized, 1, nullptr);
  }
  kv.release();
  text_encoder::set_vram_budget(*s.encoder, restore.bytes);

  DetectOutput out;
  out.width = width;
  out.height = height;
  out.prompt_ids = prompt_ids;
  out.positions = prompt_tokens.positions;
  out.generated_ids = generated;
  out.vision_start = vision_start;
  out.vision_count = vision_count;
  out.prompt_rows = prompt_rows;

  const std::string answer = decode_answer(tok, generated);
  out.text = answer;
  const ParsedShapes parsed = parse_shapes(answer, width, height);
  out.boxes = parsed.boxes;
  out.points = parsed.points;

  if (parsed.objects.empty()) {
    int mask_count = options.individual_masks ? int(parsed.boxes.size()) : 1;
    if (mask_count == 0) mask_count = 1;
    out.mask_count = mask_count;
    out.masks.assign(std::size_t(mask_count) * std::size_t(height) * std::size_t(width), 0.0f);
    return out;
  }

  const int Q = int(parsed.objects.size());
  const std::vector<std::int32_t> full_ids = [&] {
    std::vector<std::int32_t> ids = prompt_ids;
    ids.insert(ids.end(), generated.begin(), generated.end());
    return ids;
  }();
  text_encoder::Tokens full_tokens;
  full_tokens.ids = full_ids;
  full_tokens.grids = {grid};
  full_tokens.tags.assign(full_ids.size(), 1);
  for (int i = 0; i < vision_count; ++i) full_tokens.tags[std::size_t(vision_start + i)] = 0;
  fill_positions(full_tokens, std::span<const std::pair<int, int>>(&vision_span, 1), 0, 0.0f, 2);

  const std::size_t patches = std::size_t(grid.h) * std::size_t(grid.w);
  const std::size_t premerge_bytes = patches * std::size_t(cfg.vision_hidden) * sizeof(float);
  constexpr std::array<int, 4> k_tap_blocks = {5, 11, 17, 23};
  std::array<text_encoder::VisionTap, k_tap_blocks.size()> taps;
  std::array<const float*, k_tap_blocks.size()> pre_ptrs;
  Arena premerge;
  premerge.ensure(premerge_bytes * taps.size());
  for (std::size_t i = 0; i < taps.size(); ++i) {
    auto* data = reinterpret_cast<float*>(premerge.at(i * premerge_bytes));
    taps[i] = {k_tap_blocks[i], data};
    pre_ptrs[i] = data;
  }

  text_encoder::PrefillBatch teacher;
  teacher.ids = full_ids;
  teacher.positions = std::span<const float>(full_tokens.positions.data(), full_tokens.positions.size());
  teacher.pictures = pictures;
  teacher.grids = grids;
  teacher.vision_spans = vision_spans;
  teacher.premerge_taps = taps.data();
  teacher.premerge_count = int(taps.size());
  teacher.apply_final_norm = false;
  teacher.return_raw_all = true;
  text_encoder::PrefillResult forced = text_encoder::prefill(*s.encoder, teacher, nullptr);

  std::vector<int> obj_token_positions;
  for (int i = 0; i < int(generated.size()); ++i)
    if (generated[std::size_t(i)] == k_obj_token) obj_token_positions.push_back(i);

  std::vector<float> t_seg(std::size_t(Q) * std::size_t(cfg.hidden));
  std::vector<float> boxes_norm(std::size_t(Q) * 4);
  std::vector<int> box_indices;
  box_indices.reserve(std::size_t(Q));
  int qi = 0;
  for (const auto& entry : parsed.objects) {
    const int ordinal = entry.second.ordinal;
    if (ordinal < 0 || std::size_t(ordinal) >= obj_token_positions.size())
      throw std::runtime_error("wevisone: object ordinal out of range");
    const int absolute = prompt_rows + obj_token_positions[std::size_t(ordinal)];
    if (absolute < 0 || std::size_t(absolute) >= full_ids.size()) {
      throw std::runtime_error("wevisone: teacher-forced object row out of range");
    }
    if (forced.raw_all.size() < full_ids.size() * std::size_t(cfg.hidden))
      throw std::runtime_error("wevisone: teacher-forced hidden shorter than expected");
    const __nv_bfloat16* row = forced.raw_all.data() + std::size_t(absolute) * std::size_t(cfg.hidden);
    for (int d = 0; d < cfg.hidden; ++d)
      t_seg[std::size_t(qi) * std::size_t(cfg.hidden) + std::size_t(d)] = bf16::to_f32(row[d]);
    boxes_norm[std::size_t(qi) * 4 + 0] = entry.second.x1;
    boxes_norm[std::size_t(qi) * 4 + 1] = entry.second.y1;
    boxes_norm[std::size_t(qi) * 4 + 2] = entry.second.x2;
    boxes_norm[std::size_t(qi) * 4 + 3] = entry.second.y2;
    box_indices.push_back(entry.first);
    ++qi;
  }
  out.t_seg = t_seg;
  out.boxes_norm = boxes_norm;

  text_encoder::release_vram(*s.encoder);
  text_encoder::release_scratch(*s.encoder);
  s.encoder.reset();

  const std::vector<float> canvas = resize_8bit_rgb(rgb, height, width, k_canvas_size, k_canvas_size);
  const std::size_t canvas_bytes = canvas.size() * sizeof(float);
  Arena canvas_dev;
  canvas_dev.ensure(canvas_bytes);
  PinnedUploader uploader{"wevisone_canvas"};
  uploader.upload(canvas_dev.at(0), canvas.data(), canvas_bytes, nullptr);

  std::vector<float> decoded_masks;
  {
    Safetensors checkpoint(s.options.checkpoint);
    MaskDecoder decoder(checkpoint, nullptr);
    decoded_masks = decoder.forward(reinterpret_cast<float*>(canvas_dev.at(0)), pre_ptrs.data(), grid.h,
                                    grid.w, t_seg.data(),
                                    boxes_norm.data(), Q, height, width, nullptr);
  }

  int mask_count = int(parsed.boxes.size());
  std::vector<float> masks(std::size_t(mask_count) * std::size_t(height) * std::size_t(width), 0.0f);
  const std::size_t plane = std::size_t(height) * std::size_t(width);
  for (int i = 0; i < Q; ++i) {
    const int box_idx = box_indices[std::size_t(i)];
    if (box_idx < 0 || box_idx >= mask_count) continue;
    std::memcpy(masks.data() + std::size_t(box_idx) * plane,
                decoded_masks.data() + std::size_t(i) * plane, plane * sizeof(float));
  }
  if (!options.individual_masks) {
    std::vector<float> united(plane, 0.0f);
    for (int m = 0; m < mask_count; ++m) {
      const float* row = masks.data() + std::size_t(m) * plane;
      for (std::size_t p = 0; p < plane; ++p) united[p] = std::max(united[p], row[p]);
    }
    masks = std::move(united);
    mask_count = 1;
  }
  if (mask_count == 0) {
    mask_count = 1;
    masks.assign(plane, 0.0f);
  }
  out.mask_count = mask_count;
  out.masks = std::move(masks);
  return out;
}

}  // namespace tela::models::wevisone
