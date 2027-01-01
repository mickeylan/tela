#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace tela::models::wevisone {

inline constexpr int k_grid_factor = 32;
inline constexpr int k_min_pixels = 16 * 32 * 32;
inline constexpr int k_max_pixels = 2025 * 32 * 32;
inline constexpr int k_canvas_size = 1024;

std::pair<int, int> smart_resize_grid(int height, int width);

std::vector<float> resize_8bit_rgb(const std::uint8_t* rgb, int height, int width, int out_height, int out_width);

std::vector<std::uint8_t> resize_bicubic_u8(const std::uint8_t* rgb, int height, int width, int out_height,
                                            int out_width);

}  // namespace tela::models::wevisone
