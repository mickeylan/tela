#include "models/wevisone/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tela::models::wevisone {
namespace {

struct Tap {
  std::vector<int> idx;
  std::vector<float> w;
};

float cubic_aa(float x) {
  constexpr float a = -0.5f;
  const float ax = std::fabs(x);
  if (ax <= 1.0f) return (a + 2.0f) * ax * ax * ax - (a + 3.0f) * ax * ax + 1.0f;
  if (ax < 2.0f) return a * ax * ax * ax - 5.0f * a * ax * ax + 8.0f * a * ax - 4.0f * a;
  return 0.0f;
}

std::vector<Tap> make_taps(int in, int out) {
  const float scale = float(in) / float(out);
  const float inv = scale > 1.0f ? 1.0f / scale : 1.0f;
  std::vector<Tap> taps(static_cast<std::size_t>(out));
  for (int o = 0; o < out; ++o) {
    const float src = (float(o) + 0.5f) * scale - 0.5f;
    const float support = 2.0f * (scale > 1.0f ? scale : 1.0f);
    const int lo = std::max(0, int(std::floor(src - support)) - 1);
    const int hi = std::min(in - 1, int(std::ceil(src + support)) + 1);
    Tap& t = taps[std::size_t(o)];
    float sum = 0.0f;
    for (int j = lo; j <= hi; ++j) {
      const float x = (src - float(j)) * inv;
      const float w = cubic_aa(x);
      if (std::fabs(w) < 1e-8f) continue;
      t.idx.push_back(j);
      t.w.push_back(w);
      sum += w;
    }
    if (sum != 0.0f) {
      for (float& w : t.w) w /= sum;
    }
  }
  return taps;
}

}  // namespace

std::pair<int, int> smart_resize_grid(int height, int width) {
  if (height <= 0 || width <= 0) throw std::runtime_error("wevisone: image dimensions must be positive");
  const double factor = double(k_grid_factor);
  int h_bar = int(std::nearbyint(double(height) / factor)) * k_grid_factor;
  int w_bar = int(std::nearbyint(double(width) / factor)) * k_grid_factor;
  if (double(h_bar) * double(w_bar) > double(k_max_pixels)) {
    const double beta = std::sqrt((double(height) * double(width)) / double(k_max_pixels));
    h_bar = std::max(k_grid_factor, int(std::floor(double(height) / beta / factor)) * k_grid_factor);
    w_bar = std::max(k_grid_factor, int(std::floor(double(width) / beta / factor)) * k_grid_factor);
  } else if (double(h_bar) * double(w_bar) < double(k_min_pixels)) {
    const double beta = std::sqrt(double(k_min_pixels) / (double(height) * double(width)));
    h_bar = int(std::ceil(double(height) * beta / factor)) * k_grid_factor;
    w_bar = int(std::ceil(double(width) * beta / factor)) * k_grid_factor;
  }
  return {h_bar, w_bar};
}

std::vector<std::uint8_t> resize_bicubic_u8(const std::uint8_t* rgb, int height, int width, int out_height,
                                            int out_width) {
  if (height <= 0 || width <= 0 || out_height <= 0 || out_width <= 0 || rgb == nullptr)
    throw std::invalid_argument("wevisone resize: invalid dimensions");
  if (height == out_height && width == out_width)
    return std::vector<std::uint8_t>(rgb, rgb + std::size_t(height) * width * 3);
  const auto tx = make_taps(width, out_width);
  const auto ty = make_taps(height, out_height);
  auto quant = [](float v) {
    const float c = std::min(255.0f, std::max(0.0f, v));
    return std::uint8_t(std::nearbyint(c));
  };
  std::vector<std::uint8_t> tmp(std::size_t(height) * out_width * 3);
  for (int y = 0; y < height; ++y) {
    const std::uint8_t* src = rgb + std::size_t(y) * width * 3;
    std::uint8_t* dst = tmp.data() + std::size_t(y) * out_width * 3;
    for (int x = 0; x < out_width; ++x) {
      const Tap& t = tx[std::size_t(x)];
      float r = 0, g = 0, b = 0;
      for (std::size_t k = 0; k < t.idx.size(); ++k) {
        const std::uint8_t* p = src + std::size_t(t.idx[k]) * 3;
        const float w = t.w[k];
        r += float(p[0]) * w;
        g += float(p[1]) * w;
        b += float(p[2]) * w;
      }
      dst[std::size_t(x) * 3 + 0] = quant(r);
      dst[std::size_t(x) * 3 + 1] = quant(g);
      dst[std::size_t(x) * 3 + 2] = quant(b);
    }
  }
  std::vector<std::uint8_t> out(std::size_t(out_height) * out_width * 3);
  for (int y = 0; y < out_height; ++y) {
    const Tap& t = ty[std::size_t(y)];
    std::uint8_t* dst = out.data() + std::size_t(y) * out_width * 3;
    for (int x = 0; x < out_width; ++x) {
      float r = 0, g = 0, b = 0;
      for (std::size_t k = 0; k < t.idx.size(); ++k) {
        const std::uint8_t* p = tmp.data() + (std::size_t(t.idx[k]) * out_width + x) * 3;
        const float w = t.w[k];
        r += float(p[0]) * w;
        g += float(p[1]) * w;
        b += float(p[2]) * w;
      }
      dst[std::size_t(x) * 3 + 0] = quant(r);
      dst[std::size_t(x) * 3 + 1] = quant(g);
      dst[std::size_t(x) * 3 + 2] = quant(b);
    }
  }
  return out;
}

std::vector<float> resize_8bit_rgb(const std::uint8_t* rgb, int height, int width, int out_height, int out_width) {
  const std::vector<std::uint8_t> q = resize_bicubic_u8(rgb, height, width, out_height, out_width);
  std::vector<float> out(q.size());
  for (std::size_t i = 0; i < q.size(); ++i) out[i] = float(q[i]) / 255.0f;
  return out;
}

}  // namespace tela::models::wevisone
