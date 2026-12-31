#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::qwen_image21 {

inline constexpr int k_latent_channels = 64;
inline constexpr int k_spatial_patch = 16;
inline constexpr int k_vae_scale = 16;
inline constexpr int k_spatial_multiple = 16;

inline constexpr int k_dit_width = 4096;
inline constexpr int k_dit_layers = 32;
inline constexpr int k_dit_heads = 32;
inline constexpr int k_head_dim = 128;
inline constexpr int k_dit_ffn = 12288;
inline constexpr int k_timestep_dim = 256;
inline constexpr int k_context_dim = 4096;
inline constexpr float k_dit_eps = 1e-6f;
inline constexpr float k_rope_theta = 10000.0f;
inline constexpr std::array<int, 3> k_rope_axes = {16, 56, 56};

inline constexpr int k_text_layers = 36;
inline constexpr int k_text_hidden = 4096;
inline constexpr int k_text_heads = 32;
inline constexpr int k_text_kv_heads = 8;
inline constexpr int k_text_ffn = 12288;
inline constexpr int k_text_vocab = 151936;
inline constexpr float k_text_rms_eps = 1e-6f;
inline constexpr float k_text_rope_theta = 5e6f;

inline constexpr int k_default_steps = 25;
inline constexpr double k_default_shift = 0.69;
inline constexpr int k_sigma_grid = 10000;

inline constexpr float k_vae_dec_dim = 144.f;
inline constexpr int k_vae_z_dim = 64;
inline constexpr int k_vae_dim = 96;
inline constexpr int k_vae_decoder_dim = 144;
inline constexpr int k_vae_channels = 4;

inline constexpr const char* k_system_prompt =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
inline constexpr const char* k_user_prefix = "<|im_start|>user\n";
inline constexpr const char* k_assistant_suffix = "<|im_end|>\n<|im_start|>assistant\n";
inline constexpr const char* k_vision_block = "<|vision_start|><|image_pad|><|vision_end|>";
inline constexpr int k_im_start_id = 151644;
inline constexpr int k_image_pad_id = 151655;
inline constexpr int k_default_resolution = 1024;
inline constexpr int k_min_pixels = 3136;
inline constexpr int k_max_pixels = 12845056;
inline constexpr int k_vision_factor = 32;

inline constexpr std::array<float, k_latent_channels> k_latent_mean = {
    0.5126f,  0.7721f,  -0.0631f, 1.3506f,  -0.7855f, -2.1025f, -0.3458f, 1.3722f,
    1.8873f,  -1.7177f, -0.6510f, 0.2732f,  0.7562f,  -0.6163f, -1.0277f, 3.8363f,
    2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f,  -0.1391f, -1.4249f, 1.8464f,
    -0.5236f, 1.2826f,  3.7046f,  -1.3035f, 2.7286f,  -1.4518f, -1.9036f, -1.9955f,
    -0.0342f, -1.0265f, -0.7636f, 3.0555f,  0.0746f,  -3.0751f, -0.1076f, 1.7376f,
    -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f,  -0.4433f, 0.3764f,  0.5729f,
    -2.0595f, 1.0960f,  -1.3260f, -2.0211f, -5.0179f, 0.5275f,  4.0162f,  1.8505f,
    0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f,  -1.7121f, -0.1562f, 0.0304f,
};
inline constexpr std::array<float, k_latent_channels> k_latent_std = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};

// Comfy QwenImage21 cache node / 2.1 wrapper prompt template. Empty raw prompt is
// replaced by a single space before formatting (prevent_empty_text=True).
inline std::string format_prompt(std::string_view raw_prompt) {
  if (raw_prompt.starts_with("<|im_start|>")) return std::string(raw_prompt);
  std::string body = raw_prompt.empty() ? std::string(" ") : std::string(raw_prompt);
  std::string out;
  out.reserve(std::size_t(96) + body.size());
  out += k_system_prompt;
  out += k_user_prefix;
  out += body;
  out += k_assistant_suffix;
  return out;
}

// Edit prompt template: Comfy QwenImage21Tokenizer inserts one <imageN> vision
// block per reference before the prompt body. A raw prompt beginning with
// <|im_start|> bypasses the template (Comfy skip_template semantics).
inline std::string format_edit_prompt(std::string_view raw_prompt, int n_refs) {
  if (raw_prompt.starts_with("<|im_start|>")) return std::string(raw_prompt);
  std::string body = raw_prompt.empty() ? std::string(" ") : std::string(raw_prompt);
  std::string refs;
  for (int i = 0; i < n_refs; ++i) {
    if (!refs.empty()) refs.push_back(' ');
    refs += "<image" + std::to_string(i + 1) + ">";
    refs += k_vision_block;
  }
  std::string out;
  out.reserve(std::size_t(96) + refs.size() + body.size());
  out += k_system_prompt;
  out += k_user_prefix;
  out += refs;
  out += body;
  out += k_assistant_suffix;
  return out;
}

// Wrapper keeps everything from the second <|im_start|> (the assistant role) onward.
inline int find_assistant_cut(const std::vector<std::int32_t>& ids) {
  int seen = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] == k_im_start_id) {
      ++seen;
      if (seen == 2) return static_cast<int>(i);
    }
  }
  return -1;
}

}
