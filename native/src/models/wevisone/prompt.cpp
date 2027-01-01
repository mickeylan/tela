#include "models/wevisone/prompt.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::models::wevisone {
namespace {

std::string trim(std::string_view s) {
  std::size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return std::string(s.substr(a, b - a));
}

struct Item {
  bool is_obj = false;
  int value = 0;
  std::size_t pos = 0;
};

std::vector<Item> find_items(std::string_view segment, std::size_t base) {
  std::vector<Item> out;
  for (std::size_t i = 0; i < segment.size();) {
    if (segment[i] != '<') {
      ++i;
      continue;
    }
    if (segment.compare(i, 5, "<OBJ>") == 0) {
      out.push_back({true, 0, base + i});
      i += 5;
      continue;
    }
    std::size_t j = i + 1;
    while (j < segment.size() && j - i - 1 < 4 && segment[j] >= '0' && segment[j] <= '9') ++j;
    const std::size_t digits = j - i - 1;
    if (digits > 0 && j < segment.size() && segment[j] == '>') {
      int value = 0;
      for (std::size_t k = i + 1; k < j; ++k) value = value * 10 + (segment[k] - '0');
      out.push_back({false, value, base + i});
      i = j + 1;
      continue;
    }
    ++i;
  }
  return out;
}

struct ShapeMatch {
  std::size_t label_begin = 0, label_end = 0;
  std::string shape;
  std::size_t content_begin = 0, content_end = 0;
};

std::vector<ShapeMatch> find_shapes(std::string_view text) {
  std::vector<ShapeMatch> out;
  std::size_t scan = 0;
  while (scan < text.size()) {
    const std::size_t ref = text.find("<ref>", scan);
    if (ref == std::string_view::npos) break;
    const std::size_t label_begin = ref + 5;
    const std::size_t label_end = text.find("</ref>", label_begin);
    if (label_end == std::string_view::npos) {
      scan = ref + 5;
      continue;
    }
    std::size_t p = label_end + 6;
    while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) ++p;
    std::string shape;
    std::size_t content_begin = 0;
    for (std::string_view name : {"box", "point", "polygon"}) {
      const std::string open = "<" + std::string(name) + ">";
      if (text.compare(p, open.size(), open) == 0) {
        shape = std::string(name);
        content_begin = p + open.size();
        break;
      }
    }
    if (shape.empty()) {
      scan = ref + 5;
      continue;
    }
    std::size_t stop = content_begin;
    bool consumed_close = false;
    bool saw_ref = false;
    while (stop < text.size()) {
      if (text.compare(stop, 5, "<ref>") == 0) {
        saw_ref = true;
        break;
      }
      const bool box_close = text.compare(stop, 6, "</box>") == 0;
      const bool point_close = text.compare(stop, 8, "</point>") == 0;
      const bool polygon_close = text.compare(stop, 10, "</polygon>") == 0;
      if (box_close || point_close || polygon_close) {
        const std::size_t close_len = box_close ? 6 : (point_close ? 8 : 10);
        out.push_back({label_begin, label_end, shape, content_begin, stop});
        stop += close_len;
        consumed_close = true;
        break;
      }
      ++stop;
    }
    if (!consumed_close) {
      out.push_back({label_begin, label_end, shape, content_begin, stop});
      if (!saw_ref) stop = text.size();
    }
    scan = stop;
  }
  return out;
}

std::vector<std::size_t> obj_occurrences(std::string_view text) {
  std::vector<std::size_t> out;
  for (std::size_t p = 0; (p = text.find("<OBJ>", p)) != std::string_view::npos; p += 5) out.push_back(p);
  return out;
}

}  // namespace

const std::vector<std::string>& task_names() {
  static const std::vector<std::string> names = {"segmentation", "detection", "referring", "point",
                                                 "count_box", "count_point", "ocr", "ocr_grounding",
                                                 "visual_prompt", "freeform"};
  return names;
}

bool valid_task(std::string_view task) {
  const auto& names = task_names();
  return std::find(names.begin(), names.end(), task) != names.end();
}

std::vector<std::pair<std::string, std::int32_t>> added_tokens() {
  std::vector<std::pair<std::string, std::int32_t>> out;
  out.reserve(1010);
  std::int32_t id = 151669;
  for (int i = 0; i <= 1000; ++i) out.emplace_back("<" + std::to_string(i) + ">", id++);
  static const char* tags[] = {"<ref>", "</ref>", "<box>", "</box>", "<point>", "</point>",
                               "<polygon>", "</polygon>", "<OBJ>"};
  for (const char* tag : tags) out.emplace_back(tag, id++);
  return out;
}

std::string template_text(std::string_view body) {
  return "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + std::string(body) +
         "<|im_end|>\n<|im_start|>assistant\n";
}

std::string build_prompt(std::string_view task, std::string_view query, const std::vector<RefBox>& boxes,
                         int width, int height) {
  const std::string text = trim(query);
  if (task == "visual_prompt") {
    std::string coords;
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      if (i) coords.push_back(',');
      const RefBox& b = boxes[i];
      const double vals[4] = {double(b.x) / double(width), double(b.y) / double(height),
                              (double(b.x) + double(b.width)) / double(width),
                              (double(b.y) + double(b.height)) / double(height)};
      for (double v : vals) {
        int iv = int(v * 1000.0);
        iv = std::max(0, std::min(1000, iv));
        coords += "<" + std::to_string(iv) + ">";
      }
    }
    return "Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box>" + coords +
           "</box>";
  }
  if (task == "freeform") return text;
  std::string labels;
  bool first = true;
  std::size_t pos = 0;
  while (pos <= query.size()) {
    const std::size_t nl = query.find('\n', pos);
    const std::string_view line = query.substr(pos, nl == std::string_view::npos ? query.size() - pos : nl - pos);
    const std::string t = trim(line);
    if (!t.empty()) {
      if (!first) labels += ". ";
      labels += t;
      first = false;
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  std::string phrase = text;
  if (!phrase.empty() && phrase.back() != '.' && phrase.back() != '?' && phrase.back() != '!') phrase.push_back('.');
  const std::string subject = text.empty() ? "objects" : text;
  if (task == "segmentation")
    return "Locate the instances that match the following description and provide the alpha mattes: " + phrase;
  if (task == "detection") return "Locate all the instances that match the following description: " + labels + ".";
  if (task == "referring") return "Locate the instances that match the following description: " + phrase;
  if (task == "point") return "point to: " + labels;
  if (task == "count_box") return "How many " + subject + " in the image? Please count them with boxes.";
  if (task == "count_point") return "How many " + subject + " in the image?";
  if (task == "ocr") return "detect all the word in the box format";
  if (task == "ocr_grounding") return "Locate the following text in the image: " + text;
  throw std::invalid_argument("wevisone: unknown task '" + std::string(task) + "'");
}

ParsedShapes parse_shapes(std::string_view text, int width, int height) {
  ParsedShapes out;
  const std::vector<std::size_t> obj_pos = obj_occurrences(text);
  for (const ShapeMatch& m : find_shapes(text)) {
    const std::string label = trim(text.substr(m.label_begin, m.label_end - m.label_begin));
    const std::string eff_label = label.empty() ? "object" : label;
    const std::string_view content = text.substr(m.content_begin, m.content_end - m.content_begin);
    std::size_t seg = 0;
    while (seg < content.size()) {
      while (seg < content.size() && content[seg] == ',') ++seg;
      if (seg >= content.size()) break;
      std::size_t seg_end = content.find(',', seg);
      if (seg_end == std::string_view::npos) seg_end = content.size();
      const std::string_view segment = content.substr(seg, seg_end - seg);
      std::vector<int> values;
      std::map<int, int> paired;
      for (const Item& item : find_items(segment, m.content_begin + seg)) {
        if (item.is_obj) {
          const auto it = std::find(obj_pos.begin(), obj_pos.end(), item.pos);
          if (it == obj_pos.end()) continue;
          paired[int(values.size()) / 4 - 1] = int(it - obj_pos.begin());
        } else {
          values.push_back(item.value);
        }
      }
      if (m.shape == "point") {
        for (std::size_t k = 0; k + 1 < values.size(); k += 2) {
          Point p;
          p.x = float(std::nearbyint(double(values[k]) / 1000.0 * width));
          p.y = float(std::nearbyint(double(values[k + 1]) / 1000.0 * height));
          p.label = eff_label;
          out.points.push_back(std::move(p));
        }
      } else if (m.shape == "box") {
        for (std::size_t k = 0; k + 3 < values.size(); k += 4) {
          const float x1 = float(values[k]) / 1000.0f * width;
          const float y1 = float(values[k + 1]) / 1000.0f * height;
          const float x2 = float(values[k + 2]) / 1000.0f * width;
          const float y2 = float(values[k + 3]) / 1000.0f * height;
          if (x2 > x1 && y2 > y1) {
            const int box_idx = int(out.boxes.size());
            const int key = int(k / 4);
            const auto pit = paired.find(key);
            if (pit != paired.end()) {
              out.objects[box_idx] = ObjectRef{pit->second, float(values[k]) / 1000.0f,
                                               float(values[k + 1]) / 1000.0f, float(values[k + 2]) / 1000.0f,
                                               float(values[k + 3]) / 1000.0f};
            }
            out.boxes.push_back(Box{x1, y1, x2 - x1, y2 - y1, eff_label});
          }
        }
      }
      seg = seg_end + 1;
    }
  }
  return out;
}

}  // namespace tela::models::wevisone
