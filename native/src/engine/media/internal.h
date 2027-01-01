#pragma once

#include "engine/media.h"
#include "gpu/memory_plan.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::engine::media_detail {

std::string unique_tmp_tag();
std::string format_fps_arg(double fps, int fps_num, int fps_den);
std::pair<int, int> parse_picture_probe(std::string_view raw, std::string_view label);
ClipProbe parse_clip_probe(std::string_view raw, std::string_view label);
bool probe_png_rgba_dimensions(const std::filesystem::path& src, int& width, int& height);
int png_stripe_begin(int height, int stripes, int index);
std::vector<std::uint8_t> encode_png(const std::uint8_t* rgb, int width, int height,
                                   std::string_view metadata_json, std::span<const std::uint8_t> straight_alpha,
                                   int stripes);
std::vector<int> pick_clip_frames(int source_frames, double src_fps, double target_fps);
bool resample_clip_frames(std::vector<std::uint8_t>& source, int source_frames, std::size_t frame_bytes,
                          std::span<const int> picked, std::vector<std::uint8_t>& out,
                          gpu::HostFitCredit credit = {});

}
