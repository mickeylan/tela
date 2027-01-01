#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::wevisone {

inline constexpr int k_vocab_size = 152680;
inline constexpr int k_obj_token = 152678;
inline constexpr int k_image_pad_token = 151655;
inline constexpr int k_stop_a = 151643;
inline constexpr int k_stop_b = 151645;

struct RefBox {
  float x = 0, y = 0, width = 0, height = 0;
};

struct Box {
  float x = 0, y = 0, width = 0, height = 0;
  std::string label;
};

struct Point {
  float x = 0, y = 0;
  std::string label;
};

struct ObjectRef {
  int ordinal = 0;
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

struct ParsedShapes {
  std::vector<Box> boxes;
  std::vector<Point> points;
  std::map<int, ObjectRef> objects;
};

std::vector<std::pair<std::string, std::int32_t>> added_tokens();
std::string template_text(std::string_view body);

std::string build_prompt(std::string_view task, std::string_view query, const std::vector<RefBox>& boxes,
                         int width, int height);
ParsedShapes parse_shapes(std::string_view text, int width, int height);

const std::vector<std::string>& task_names();
bool valid_task(std::string_view task);

}  // namespace tela::models::wevisone
