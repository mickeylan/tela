#pragma once

#include <array>
#include <cstdint>

namespace tela::models::krea2 {

inline constexpr int k_latent_channels = 16;
inline constexpr int k_patch_size = 2;
inline constexpr int k_ae_scale = 8;
inline constexpr int k_spatial_multiple = k_patch_size * k_ae_scale;

inline constexpr int k_dit_width = 6144;
inline constexpr int k_dit_layers = 28;
inline constexpr int k_head_dim = 128;
inline constexpr int k_dit_heads = 48;
inline constexpr int k_dit_kv_heads = 12;
inline constexpr int k_dit_ffn = 16384;

inline constexpr int k_text_width = 2560;
inline constexpr int k_text_layers = 12;
inline constexpr int k_text_heads = 20;
inline constexpr int k_text_ffn = 6912;
inline constexpr int k_text_cond_width = k_text_width * k_text_layers;
inline constexpr int k_fusion_layerwise = 2;
inline constexpr int k_fusion_refiner = 2;
inline constexpr int k_timestep_dim = 256;

inline constexpr std::array<int, 3> k_rope_axes = {32, 48, 48};
inline constexpr float k_rope_theta = 1000.0f;
inline constexpr float k_rms_eps = 1e-5f;

inline constexpr std::array<int, k_text_layers> k_text_tap_layers = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34};

inline constexpr int k_encoder_layers = 36;
inline constexpr int k_encoder_hidden = 2560;
inline constexpr int k_encoder_heads = 32;
inline constexpr int k_encoder_kv_heads = 8;
inline constexpr int k_encoder_ffn = 9728;
inline constexpr int k_encoder_vocab = 151936;
inline constexpr float k_encoder_rope_theta = 5e6f;
inline constexpr float k_encoder_rms_eps = 1e-6f;
inline constexpr const char* k_encoder_prefix = "model.language_model.";
inline constexpr int k_default_steps = 8;
inline constexpr double k_default_shift = 1.15;

inline constexpr std::array<float, k_latent_channels> k_vae_mean = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f};
inline constexpr std::array<float, k_latent_channels> k_vae_std = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};

}
