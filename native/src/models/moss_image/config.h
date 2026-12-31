#pragma once

#include <cstddef>

namespace tela::models::moss_image {

inline constexpr int k_dit_width = 3072;
inline constexpr int k_dit_ffn = 8192;
inline constexpr int k_dit_heads = 24;
inline constexpr int k_dit_head_dim = 128;
inline constexpr int k_dit_layers = 42;
inline constexpr int k_dit_text_width = 4096;
inline constexpr int k_latent_channels = 128;
inline constexpr int k_patch = 16;
inline constexpr int k_rope_axes = 4;
inline constexpr int k_rope_dim = k_dit_head_dim / 2;
inline constexpr int k_skip_layer = 22;
inline constexpr float k_rms_eps = 1e-6f;

inline constexpr int k_text_hidden = 4096;
inline constexpr int k_text_layers = 32;
inline constexpr int k_text_heads = 16;
inline constexpr int k_text_kv_heads = 4;
inline constexpr int k_text_head_dim = 256;
inline constexpr int k_text_ffn = 12288;
inline constexpr int k_text_vocab = 248320;
inline constexpr int k_text_linear_heads = 16;
inline constexpr int k_text_linear_value_heads = 32;
inline constexpr int k_text_linear_key_dim = 128;
inline constexpr int k_text_linear_value_dim = 128;
inline constexpr int k_text_linear_qkv_dim = 8192;
inline constexpr int k_text_rotary_dim = 64;
inline constexpr float k_text_eps = 1e-6f;

inline constexpr int k_vae_latent_channels = 128;
inline constexpr int k_vae_channels = 32;
inline constexpr int k_vae_scale = 8;

inline constexpr double k_default_cfg = 3.0;
inline constexpr int k_default_steps = 30;

}  // namespace tela::models::moss_image
