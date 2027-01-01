#include "cli.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/sam3/sam3.h"
#include "models/wevisone/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli {
namespace {

void write_result(const std::filesystem::path& path, std::string_view text) {
  std::FILE* file = os::open_file_write(path);
  if (!file) throw std::runtime_error("detect: cannot open result.json for writing");
  const std::size_t written = std::fwrite(text.data(), 1, text.size(), file);
  if (std::fclose(file) != 0 || written != text.size())
    throw std::runtime_error("detect: failed to write result.json");
}

struct DetectCli {
  std::filesystem::path checkpoint;
  std::filesystem::path tokenizer;
  std::filesystem::path image;
  std::filesystem::path output;
  std::string task = "segmentation";
  std::string query;
  std::vector<models::wevisone::RefBox> ref_boxes;
  bool individual_masks = false;
  bool emit_tokens = false;
  int max_length = 4096;
  float threshold = 0.5f;
  int refine_iterations = 2;
  int detection_limit = 0;
  bool sam3_flags = false;
  bool wevisone_flags = false;
  std::string positive_coords;
  std::string negative_coords;
  int device = 0;
  std::size_t vram_budget = 0;
  bool allow_vram_cache = true;
};

std::string json_escape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8);
  constexpr char kHex[] = "0123456789abcdef";
  for (unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0xF]);
        } else {
          out.push_back(char(c));
        }
    }
  }
  return out;
}

std::string json_number(double v) {
  if (!std::isfinite(v)) return "null";
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream << std::setprecision(9) << v;
  return stream.str();
}

void append_number_array(std::ostringstream& out, const std::vector<std::int32_t>& values) {
  out << '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ',';
    out << values[i];
  }
  out << ']';
}

std::vector<models::wevisone::RefBox> parse_ref_box(std::string_view value) {
  std::vector<float> parts;
  std::size_t start = 0;
  while (start <= value.size()) {
    const std::size_t comma = value.find(',', start);
    const std::string_view part = value.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                                                     : comma - start);
    parts.push_back(parse_flag_float("ref-box", part));
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  if (parts.size() != 4) usage("detect: --ref-box expects x,y,w,h");
  if (parts[2] <= 0.0f || parts[3] <= 0.0f) usage("detect: --ref-box width and height must be positive");
  return {{parts[0], parts[1], parts[2], parts[3]}};
}

DetectCli parse_args(const std::vector<std::string>& args) {
  DetectCli d;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    d.sam3_flags |= key == "threshold" || key == "refine-iterations" || key == "detection-limit" ||
                    key == "positive-coords" || key == "negative-coords";
    d.wevisone_flags |= key == "emit-tokens" || key == "max-length" || key == "vram-budget" || key == "no-vram-cache";
    if (key == "checkpoint") d.checkpoint = cur.need(key, eq);
    else if (key == "tokenizer") d.tokenizer = cur.need(key, eq);
    else if (key == "image" || key == "input") d.image = cur.need(key, eq);
    else if (key == "output") d.output = cur.need(key, eq);
    else if (key == "task") d.task = ascii_lower(cur.need(key, eq));
    else if (key == "query" || key == "prompt") d.query = cur.need(key, eq);
    else if (key == "ref-box" || key == "box") {
      const auto box = parse_ref_box(cur.need(key, eq));
      d.ref_boxes.push_back(box.front());
    } else if (key == "individual-masks") {
      d.individual_masks = eq ? parse::toggle(key, *eq) : true;
    } else if (key == "threshold") {
      d.threshold = parse_flag_float(key, cur.need(key, eq));
    } else if (key == "refine-iterations") {
      d.refine_iterations = parse_flag_int<int>(key, cur.need(key, eq));
    } else if (key == "detection-limit") {
      d.detection_limit = parse_flag_int<int>(key, cur.need(key, eq));
      if (d.detection_limit < -1) usage("detect: --detection-limit must be -1, 0, or positive");
    } else if (key == "positive-coords") {
      d.positive_coords = cur.need(key, eq);
    } else if (key == "negative-coords") {
      d.negative_coords = cur.need(key, eq);
    } else if (key == "emit-tokens") {
      d.emit_tokens = eq ? parse::toggle(key, *eq) : true;
    } else if (key == "max-length") d.max_length = parse_flag_int<int>(key, cur.need(key, eq));
    else if (key == "device") d.device = parse_flag_int<int>(key, cur.need(key, eq));
    else if (key == "vram-budget") {
      const long long bytes = parse_flag_int<long long>(key, cur.need(key, eq));
      if (bytes < 0) usage("detect: --vram-budget must be non-negative");
      d.vram_budget = std::size_t(bytes);
    }
    else if (key == "no-vram-cache") d.allow_vram_cache = !(eq ? parse::toggle(key, *eq) : true);
    else if (key == "help" || key == "h") usage("detect: use `tela detect --help` via `tela --help`");
    else usage("detect: unknown option --" + key);
  }
  if (d.checkpoint.empty()) usage("detect: --checkpoint <file> is missing");
  if (d.image.empty()) usage("detect: --image <path> is missing");
  if (d.output.empty()) usage("detect: -o <dir> is missing");
  if (d.max_length < 1) usage("detect: --max-length must be positive");
  if (d.device < 0) usage("detect: --device must be non-negative");
  if (!std::isfinite(d.threshold) || d.threshold < 0.f || d.threshold > 1.f)
    usage("detect: --threshold must be in [0, 1]");
  if (d.refine_iterations < 0) usage("detect: --refine-iterations must be non-negative");
  return d;
}

bool is_sam3_checkpoint(const std::filesystem::path& checkpoint) {
  try {
    tela::Safetensors st(checkpoint);
    return st.has("detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight");
  } catch (const std::exception&) {
    return false;
  }
}

std::vector<std::pair<float, float>> parse_points_arg(std::string_view raw, const char* flag) {
  std::vector<std::pair<float, float>> points;
  const auto first = raw.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return points;
  raw.remove_prefix(first);
  const std::string error = std::string("detect: --") + flag + " expects finite x,y pairs";
  if (raw.front() == '[') {
    const auto list = nlohmann::json::parse(raw, nullptr, false);
    if (!list.is_array()) usage(error);
    for (const auto& point : list) {
      if (!point.is_object() || !point.contains("x") || !point.contains("y") ||
          !point["x"].is_number() || !point["y"].is_number()) usage(error);
      const float x = point["x"].get<float>();
      const float y = point["y"].get<float>();
      if (!std::isfinite(x) || !std::isfinite(y)) usage(error);
      points.emplace_back(x, y);
    }
    return points;
  }
  for (;;) {
    const auto separator = raw.find(';');
    const auto pair = raw.substr(0, separator);
    const auto comma = pair.find(',');
    if (comma == std::string_view::npos) usage(error);
    const float x = parse_flag_float(flag, pair.substr(0, comma));
    const float y = parse_flag_float(flag, pair.substr(comma + 1));
    if (!std::isfinite(x) || !std::isfinite(y)) usage(error);
    points.emplace_back(x, y);
    if (separator == std::string_view::npos) break;
    raw.remove_prefix(separator + 1);
  }
  return points;
}

void write_mask_png(const std::vector<float>& masks, int index, int width, int height,
                    const std::filesystem::path& path) {
  const std::size_t plane = std::size_t(width) * std::size_t(height);
  const float* src = masks.data() + std::size_t(index) * plane;
  std::vector<std::uint8_t> rgb(plane * 3);
  for (std::size_t p = 0; p < plane; ++p) {
    const float v = std::max(0.0f, std::min(1.0f, src[p]));
    const std::uint8_t g = static_cast<std::uint8_t>(std::lround(double(v) * 255.0));
    rgb[p * 3 + 0] = g;
    rgb[p * 3 + 1] = g;
    rgb[p * 3 + 2] = g;
  }
  engine::write_png(rgb.data(), width, height, path);
}

}  // namespace

namespace detect {

int run(const std::vector<std::string>& args) {
  const DetectCli cli = parse_args(args);
  if (is_sam3_checkpoint(cli.checkpoint)) {
    if (cli.wevisone_flags || cli.task != "segmentation")
      usage("detect: SAM3 does not support WeVisOne task, token, length, or VRAM options");
    if (cli.query.find_first_not_of(" \t\r\n") != std::string::npos) {
      if (cli.tokenizer.empty()) usage("detect: --tokenizer <dir> is required for SAM3 text prompts");
    }
    const engine::Picture picture = engine::read_picture(cli.image);
    models::sam3::Sam3PromptOptions options;
    options.prompt = cli.query;
    options.threshold = cli.threshold;
    options.refine_iterations = cli.refine_iterations;
    options.detection_limit = cli.detection_limit;
    options.individual_masks = cli.individual_masks;
    for (const auto& b : cli.ref_boxes) options.boxes.push_back({b.x, b.y, b.width, b.height});
    options.positive_points = parse_points_arg(cli.positive_coords, "positive-coords");
    options.negative_points = parse_points_arg(cli.negative_coords, "negative-coords");
    models::sam3::Sam3PipelineOptions pipeline_options;
    pipeline_options.checkpoint = cli.checkpoint;
    pipeline_options.tokenizer = cli.tokenizer;
    pipeline_options.device = cli.device;
    models::sam3::Sam3Pipeline pipeline{pipeline_options};
    const models::sam3::Sam3Result result =
        pipeline.predict(picture.rgb.data(), picture.width, picture.height, options);
    std::filesystem::create_directories(cli.output);
    std::vector<std::string> mask_files;
    mask_files.reserve(std::size_t(result.mask_count));
    for (int i = 0; i < result.mask_count; ++i) {
      const std::string name = "mask_" + std::to_string(i) + ".png";
      write_mask_png(result.masks, i, result.width, result.height, cli.output / name);
      mask_files.push_back(name);
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\n";
    out << "  \"width\": " << result.width << ",\n";
    out << "  \"height\": " << result.height << ",\n";
    out << "  \"boxes\": [";
    for (std::size_t i = 0; i < result.boxes.size(); ++i) {
      const auto& b = result.boxes[i];
      if (i) out << ',';
      out << "\n    {\"x\": " << json_number(b.x) << ", \"y\": " << json_number(b.y)
          << ", \"width\": " << json_number(b.width) << ", \"height\": " << json_number(b.height)
          << ", \"score\": " << json_number(b.score) << ", \"label\": \"" << json_escape(b.label)
          << "\"}";
    }
    if (!result.boxes.empty()) out << "\n  ";
    out << "],\n";
    out << "  \"mask_count\": " << result.mask_count << ",\n";
    out << "  \"mask_files\": [";
    for (std::size_t i = 0; i < mask_files.size(); ++i) {
      if (i) out << ", ";
      out << "\"" << json_escape(mask_files[i]) << "\"";
    }
    out << "]\n}\n";
    write_result(cli.output / "result.json", out.str());
    std::printf("tela detect: %dx%d masks=%d boxes=%zu -> %s\n", result.width, result.height, result.mask_count,
                result.boxes.size(), cli.output.string().c_str());
    return 0;
  }
  if (cli.sam3_flags) usage("detect: threshold, refinement, detection limit, and coordinate options require SAM3");
  if (cli.tokenizer.empty()) usage("detect: --tokenizer <dir> is missing");
  if (!models::wevisone::valid_task(cli.task)) usage("detect: unknown task '" + cli.task + "'");
  const engine::Picture picture = engine::read_picture(cli.image);
  models::wevisone::PipelineOptions pipeline_options;
  pipeline_options.checkpoint = cli.checkpoint;
  pipeline_options.tokenizer = cli.tokenizer;
  pipeline_options.device = cli.device;
  pipeline_options.vram_budget_bytes = cli.vram_budget;
  pipeline_options.allow_vram_cache = cli.allow_vram_cache;
  models::wevisone::WeVisOneDetector detector(pipeline_options);

  models::wevisone::DetectOptions options;
  options.task = cli.task;
  options.query = cli.query;
  options.ref_boxes = cli.ref_boxes;
  options.individual_masks = cli.individual_masks;
  options.max_length = cli.max_length;
  const models::wevisone::DetectOutput result =
      detector.detect(picture.rgb.data(), picture.width, picture.height, options);

  std::filesystem::create_directories(cli.output);
  std::vector<std::string> mask_files;
  mask_files.reserve(std::size_t(result.mask_count));
  for (int i = 0; i < result.mask_count; ++i) {
    const std::string name = "mask_" + std::to_string(i) + ".png";
    write_mask_png(result.masks, i, result.width, result.height, cli.output / name);
    mask_files.push_back(name);
  }

  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "{\n";
  out << "  \"width\": " << result.width << ",\n";
  out << "  \"height\": " << result.height << ",\n";
  out << "  \"text\": \"" << json_escape(result.text) << "\",\n";
  out << "  \"boxes\": [";
  for (std::size_t i = 0; i < result.boxes.size(); ++i) {
    const auto& b = result.boxes[i];
    if (i) out << ',';
    out << "\n    {\"x\": " << json_number(b.x) << ", \"y\": " << json_number(b.y)
        << ", \"width\": " << json_number(b.width) << ", \"height\": " << json_number(b.height)
        << ", \"label\": \"" << json_escape(b.label) << "\"}";
  }
  if (!result.boxes.empty()) out << "\n  ";
  out << "],\n";
  out << "  \"points\": [";
  for (std::size_t i = 0; i < result.points.size(); ++i) {
    const auto& p = result.points[i];
    if (i) out << ',';
    out << "\n    {\"x\": " << json_number(p.x) << ", \"y\": " << json_number(p.y) << ", \"label\": \""
        << json_escape(p.label) << "\", \"frame\": 0}";
  }
  if (!result.points.empty()) out << "\n  ";
  out << "],\n";
  out << "  \"mask_count\": " << result.mask_count << ",\n";
  out << "  \"mask_files\": [";
  for (std::size_t i = 0; i < mask_files.size(); ++i) {
    if (i) out << ", ";
    out << "\"" << json_escape(mask_files[i]) << "\"";
  }
  out << "]";
  if (cli.emit_tokens) {
    out << ",\n  \"prompt_ids\": ";
    append_number_array(out, result.prompt_ids);
    out << ",\n  \"positions\": [";
    for (std::size_t i = 0; i < result.positions.size(); ++i) {
      if (i) out << ',';
      out << json_number(result.positions[i]);
    }
    out << "],\n  \"generated_ids\": ";
    append_number_array(out, result.generated_ids);
    out << ",\n  \"vision_start\": " << result.vision_start;
    out << ",\n  \"vision_count\": " << result.vision_count;
    out << ",\n  \"prompt_rows\": " << result.prompt_rows;
  }
  out << "\n}\n";
  write_result(cli.output / "result.json", out.str());
  std::printf("tela detect: %dx%d masks=%d text=%s -> %s\n", result.width, result.height, result.mask_count,
              result.text.c_str(), cli.output.string().c_str());
  return 0;
}

}  // namespace detect
}  // namespace tela::cli
