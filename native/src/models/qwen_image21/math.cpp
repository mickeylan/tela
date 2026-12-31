#include "models/qwen_image21/math.h"

#include "models/qwen_image21/config.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tela::models::qwen_image21 {
namespace {

double axis_omega(int axis, int pair) {
  const int dims[3] = {k_rope_axes[0], k_rope_axes[1], k_rope_axes[2]};
  const int d = dims[axis];
  const int pairs = d / 2;
  // torch.linspace(0, (dim-2)/dim, steps=dim//2, dtype=float64)
  const double scale = pair == pairs - 1
                           ? static_cast<double>(d - 2) / static_cast<double>(d)
                           : (static_cast<double>(d - 2) / static_cast<double>(d)) *
                                 (static_cast<double>(pair) / static_cast<double>(pairs - 1));
  return 1.0 / std::pow(static_cast<double>(k_rope_theta), scale);
}

}

float bf16_round_value(float v) {
  // Round float32 to nearest-even BF16, then return as float.
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(float));
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return v;  // preserve NaN payload-ish
  const std::uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  bits &= 0xffff0000u;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::vector<float> simple_flux_sigmas(int steps, double shift) {
  if (steps <= 0) throw std::invalid_argument("simple_flux_sigmas: steps must be positive");
  if (!std::isfinite(shift)) throw std::invalid_argument("simple_flux_sigmas: shift must be finite");
  const float e = static_cast<float>(std::exp(shift));
  std::vector<float> full(k_sigma_grid);
  // Comfy: t = arange(1, timesteps+1) / timesteps in float32, then flux shift.
  for (int i = 0; i < k_sigma_grid; ++i) {
    const float t = static_cast<float>(i + 1) / static_cast<float>(k_sigma_grid);
    const float shifted = 1.0f / t - 1.0f;
    full[static_cast<std::size_t>(i)] = e / (e + shifted);
  }
  const double ss = static_cast<double>(k_sigma_grid) / static_cast<double>(steps);
  std::vector<float> out(static_cast<std::size_t>(steps) + 1);
  for (int x = 0; x < steps; ++x) {
    const int idx = -(1 + static_cast<int>(x * ss));
    out[static_cast<std::size_t>(x)] = full[static_cast<std::size_t>(k_sigma_grid + idx)];
  }
  out[static_cast<std::size_t>(steps)] = 0.0f;
  return out;
}

float flux_sigma_to_timestep(float sigma) {
  const float scaled = bf16_round_value(sigma * 1000.0f);
  const float divided = scaled / 1000.0f;
  return bf16_round_value(divided);
}

std::vector<float> flux_timestep_embedding(float timestep_bf16, int dim) {
  if (dim <= 0 || (dim & 31) != 0) throw std::invalid_argument("flux_timestep_embedding: invalid dim");
  std::vector<float> out(static_cast<std::size_t>(dim));
  const int half = dim / 2;
  const float t = 1000.0f * timestep_bf16;
  for (int i = 0; i < half; ++i) {
    const float freq = std::exp((-9.210340371976184f * static_cast<float>(i)) / static_cast<float>(half));
    const float arg = t * freq;
    out[static_cast<std::size_t>(i)] = std::cos(arg);
    out[static_cast<std::size_t>(half + i)] = std::sin(arg);
  }
  return out;
}

void rope_axis_pair(int axis, float pos, double* omega_out) {
  (void)pos;
  const int dims[3] = {k_rope_axes[0], k_rope_axes[1], k_rope_axes[2]};
  const int pairs = dims[axis] / 2;
  for (int p = 0; p < pairs; ++p) omega_out[p] = axis_omega(axis, p);
}

void build_rope_from_coords(const float* t_coord, const float* h_coord, const float* w_coord, int rows,
                            std::vector<float>& cos_out, std::vector<float>& sin_out) {
  if (rows < 0 || (rows > 0 && (!t_coord || !h_coord || !w_coord)))
    throw std::invalid_argument("build_rope_from_coords: invalid arguments");
  constexpr int k_pairs = k_head_dim / 2;
  cos_out.assign(static_cast<std::size_t>(rows) * k_pairs, 0.0f);
  sin_out.assign(static_cast<std::size_t>(rows) * k_pairs, 0.0f);
  double omega[32];
  for (int r = 0; r < rows; ++r) {
    float* c = cos_out.data() + static_cast<std::size_t>(r) * k_pairs;
    float* s = sin_out.data() + static_cast<std::size_t>(r) * k_pairs;
    const float coords[3] = {t_coord[r], h_coord[r], w_coord[r]};
    for (int axis = 0; axis < 3; ++axis) {
      const int axes_pairs = k_rope_axes[axis] / 2;
      rope_axis_pair(axis, coords[axis], omega);
      const int off = axis == 0 ? 0 : (axis == 1 ? k_rope_axes[0] / 2 : (k_rope_axes[0] + k_rope_axes[1]) / 2);
      const double fp = static_cast<double>(coords[axis]);
      for (int p = 0; p < axes_pairs; ++p) {
        const double a = omega[p] * fp;
        c[off + p] = static_cast<float>(std::cos(a));
        s[off + p] = static_cast<float>(std::sin(a));
      }
    }
  }
}

void build_t2i_rope(int text_rows, int lat_h, int lat_w, std::vector<float>& cos_out,
                    std::vector<float>& sin_out) {
  if (text_rows < 0 || lat_h <= 0 || lat_w <= 0) throw std::invalid_argument("build_t2i_rope: invalid shape");
  const int image_rows = lat_h * lat_w;
  const int rows = text_rows + image_rows;
  std::vector<float> ct(static_cast<std::size_t>(rows));
  std::vector<float> ch(static_cast<std::size_t>(rows));
  std::vector<float> cw(static_cast<std::size_t>(rows));
  for (int r = 0; r < text_rows; ++r) {
    const float v = static_cast<float>(r);
    ct[static_cast<std::size_t>(r)] = v;
    ch[static_cast<std::size_t>(r)] = v;
    cw[static_cast<std::size_t>(r)] = v;
  }
  const int pos_time = text_rows;
  // hh = arange(h) - (h - h//2) + 0.5*(h%2 - target_h%2); T2I target_h == h.
  const int h0 = lat_h - lat_h / 2;
  const int w0 = lat_w - lat_w / 2;
  for (int y = 0; y < lat_h; ++y) {
    for (int x = 0; x < lat_w; ++x) {
      const int r = text_rows + y * lat_w + x;
      ct[static_cast<std::size_t>(r)] = static_cast<float>(pos_time);
      ch[static_cast<std::size_t>(r)] = static_cast<float>(y - h0);
      cw[static_cast<std::size_t>(r)] = static_cast<float>(x - w0);
    }
  }
  build_rope_from_coords(ct.data(), ch.data(), cw.data(), rows, cos_out, sin_out);
}

namespace {

struct LanczosTap {
  int index;
  double weight;
};

std::vector<std::vector<LanczosTap>> build_lanczos_taps(int in_size, int out_size) {
  if (in_size <= 0 || out_size <= 0) throw std::invalid_argument("resize_lanczos_rgb_f32: invalid size");
  std::vector<std::vector<LanczosTap>> taps(static_cast<std::size_t>(out_size));
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double aa = std::max(1.0, scale);
  const double support = 3.0 * aa;
  constexpr double k_pi = 3.141592653589793238462643383279502884;
  for (int o = 0; o < out_size; ++o) {
    const double center = (static_cast<double>(o) + 0.5) * scale - 0.5;
    const int first = static_cast<int>(std::floor(center - support)) + 1;
    const int last = static_cast<int>(std::floor(center + support));
    double sum = 0.0;
    std::vector<LanczosTap>& row = taps[static_cast<std::size_t>(o)];
    for (int i = first; i <= last; ++i) {
      if (i < 0 || i >= in_size) continue;
      const double x = (center - static_cast<double>(i)) / aa;
      double l = 0.0;
      if (x == 0.0) {
        l = 1.0;
      } else if (std::abs(x) < 3.0) {
        l = 3.0 * std::sin(k_pi * x) * std::sin(k_pi * x / 3.0) / (k_pi * k_pi * x * x);
      }
      row.push_back({i, l});
      sum += l;
    }
    if (sum == 0.0) throw std::runtime_error("resize_lanczos_rgb_f32: zero weight sum");
    for (LanczosTap& tap : row) tap.weight /= sum;
  }
  return taps;
}

}  // namespace

void resize_lanczos_rgb_f32(const float* in_rgb, int in_h, int in_w, int out_h, int out_w,
                            std::vector<float>& out_rgb) {
  if (!in_rgb || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0)
    throw std::invalid_argument("resize_lanczos_rgb_f32: invalid arguments");
  if (in_h == out_h && in_w == out_w) {
    out_rgb.assign(in_rgb, in_rgb + static_cast<std::size_t>(in_h) * in_w * 3);
    return;
  }
  const auto wt = build_lanczos_taps(in_w, out_w);
  const auto ht = build_lanczos_taps(in_h, out_h);
  std::vector<float> tmp(static_cast<std::size_t>(in_h) * out_w * 3, 0.0f);
  for (int y = 0; y < in_h; ++y) {
    for (int ox = 0; ox < out_w; ++ox) {
      for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        for (const LanczosTap& tap : wt[static_cast<std::size_t>(ox)]) {
          const float v = in_rgb[(static_cast<std::size_t>(y) * in_w + tap.index) * 3 + c];
          acc = static_cast<float>(acc + static_cast<float>(static_cast<double>(v) * tap.weight));
        }
        tmp[(static_cast<std::size_t>(y) * out_w + ox) * 3 + c] = acc;
      }
    }
  }
  out_rgb.assign(static_cast<std::size_t>(out_h) * out_w * 3, 0.0f);
  for (int oy = 0; oy < out_h; ++oy) {
    for (int ox = 0; ox < out_w; ++ox) {
      for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        for (const LanczosTap& tap : ht[static_cast<std::size_t>(oy)]) {
          const float v = tmp[(static_cast<std::size_t>(tap.index) * out_w + ox) * 3 + c];
          acc = static_cast<float>(acc + static_cast<float>(static_cast<double>(v) * tap.weight));
        }
        out_rgb[(static_cast<std::size_t>(oy) * out_w + ox) * 3 + c] = std::min(1.0f, std::max(0.0f, acc));
      }
    }
  }
}

void smart_resize_qwen(int height, int width, int& out_height, int& out_width) {
  if (height <= 0 || width <= 0) throw std::invalid_argument("smart_resize_qwen: invalid size");
  const int factor = k_vision_factor;
  auto round_to = [factor](double v) {
    return static_cast<int>(std::nearbyint(v / static_cast<double>(factor))) * factor;
  };
  int h_bar = round_to(static_cast<double>(height));
  int w_bar = round_to(static_cast<double>(width));
  const double pixels = static_cast<double>(height) * static_cast<double>(width);
  if (static_cast<double>(h_bar) * w_bar > static_cast<double>(k_max_pixels)) {
    const double beta = std::sqrt(pixels / static_cast<double>(k_max_pixels));
    h_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(height) / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(width) / beta / factor)) * factor);
  } else if (static_cast<double>(h_bar) * w_bar < static_cast<double>(k_min_pixels)) {
    const double beta = std::sqrt(static_cast<double>(k_min_pixels) / pixels);
    h_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(height) * beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(width) * beta / factor)) * factor);
  }
  out_height = h_bar;
  out_width = w_bar;
}

std::vector<float> denormalize_latent(const float* normalized, int latent_channels) {
  if (!normalized || latent_channels != k_latent_channels)
    throw std::invalid_argument("denormalize_latent: invalid arguments");
  std::vector<float> out(k_latent_channels);
  for (int c = 0; c < k_latent_channels; ++c) out[static_cast<std::size_t>(c)] =
      normalized[c] * k_latent_std[static_cast<std::size_t>(c)] + k_latent_mean[static_cast<std::size_t>(c)];
  return out;
}

std::vector<float> normalize_latent(const float* denormalized, int latent_channels) {
  if (!denormalized || latent_channels != k_latent_channels)
    throw std::invalid_argument("normalize_latent: invalid arguments");
  std::vector<float> out(k_latent_channels);
  for (int c = 0; c < k_latent_channels; ++c) out[static_cast<std::size_t>(c)] =
      (denormalized[c] - k_latent_mean[static_cast<std::size_t>(c)]) / k_latent_std[static_cast<std::size_t>(c)];
  return out;
}

std::vector<float> euler_step(const float* x, const float* velocity, std::size_t count, float sigma, float next_sigma) {
  if (!x || !velocity) throw std::invalid_argument("euler_step: null buffer");
  std::vector<float> out(count);
  if (sigma == 0.0f) {
    std::copy(x, x + count, out.begin());
    return out;
  }
  const float dt = next_sigma - sigma;
  for (std::size_t i = 0; i < count; ++i) {
    const float denoised = x[i] - velocity[i] * sigma;
    const float d = (x[i] - denoised) / sigma;
    out[i] = x[i] + d * dt;
  }
  return out;
}

}
