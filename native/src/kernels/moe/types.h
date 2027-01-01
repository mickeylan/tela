#pragma once

#include <cstddef>
#include <cstdint>

namespace tela::kernels::moe {

enum class Format : std::uint8_t { bf16, w4a8_signmag };
inline constexpr std::size_t k_format_count = static_cast<std::size_t>(Format::w4a8_signmag) + 1;
static_assert(k_format_count == 2 && static_cast<std::size_t>(Format::bf16) == 0);

enum class ActKind : std::uint8_t { gelu_exact, swiglu7 };
inline constexpr std::size_t k_act_kind_count = static_cast<std::size_t>(ActKind::swiglu7) + 1;
static_assert(k_act_kind_count == 2 && static_cast<std::size_t>(ActKind::gelu_exact) == 0);

enum class W4A8TilePath : std::uint8_t { m64_2stage, m128_3stage };
inline constexpr std::size_t k_w4a8_tile_path_count =
    static_cast<std::size_t>(W4A8TilePath::m128_3stage) + 1;
static_assert(k_w4a8_tile_path_count == 2 && static_cast<std::size_t>(W4A8TilePath::m64_2stage) == 0);

inline constexpr std::size_t k_w4a8_m128_3stage_smem_bytes = 49152;
inline constexpr std::size_t k_w4a8_fused_dyn_smem_bytes = 36864;
inline constexpr std::size_t k_w4a8_fused_smem_bytes = 38144;
inline constexpr std::size_t k_w4a8_fused_min_l2_bytes = 32u * 1024u * 1024u;
inline constexpr int k_w4a8_m128_tile_rows = 128;
inline constexpr int k_w4a8_m128_min_k = 512;

enum class W4A8FusedPath : std::uint8_t { none, preunpacked, direct_w4_down };
inline constexpr std::size_t k_w4a8_fused_path_count =
    static_cast<std::size_t>(W4A8FusedPath::direct_w4_down) + 1;
static_assert(k_w4a8_fused_path_count == 3 && static_cast<std::size_t>(W4A8FusedPath::none) == 0);

constexpr W4A8FusedPath pick_w4a8_fused_path(int inter, int cc, std::size_t smem_optin_bytes, std::size_t l2_bytes,
                                             bool is_hoisted_w2, bool w2_is_sym_int4, std::uint8_t w2_bits,
                                             int w2_group_size) noexcept {
  if (cc < 80 || smem_optin_bytes < k_w4a8_fused_smem_bytes || l2_bytes < k_w4a8_fused_min_l2_bytes || inter <= 0 ||
      (inter % 256) != 0) {
    return W4A8FusedPath::none;
  }
  if (!is_hoisted_w2 && !w2_is_sym_int4 && w2_bits == 4 && w2_group_size >= 16 && (w2_group_size % 16) == 0 &&
      (inter % w2_group_size) == 0) {
    return W4A8FusedPath::direct_w4_down;
  }
  return W4A8FusedPath::preunpacked;
}

constexpr W4A8TilePath pick_w4a8_tile_path(int tokens, int top_k, int experts, int k_dim, int cc,
                                           std::size_t smem_optin_bytes,
                                           int route_tile_rows = k_w4a8_m128_tile_rows) noexcept {
  const std::int64_t avg_pairs =
      (tokens > 0 && top_k > 0 && experts > 0) ? (static_cast<std::int64_t>(tokens) * top_k) / experts : 0;
  const int eff_tile_rows = (route_tile_rows > 0) ? route_tile_rows : k_w4a8_m128_tile_rows;
  return (cc >= 86 && smem_optin_bytes >= k_w4a8_m128_3stage_smem_bytes && k_dim >= k_w4a8_m128_min_k &&
          eff_tile_rows >= k_w4a8_m128_tile_rows / 2 && avg_pairs >= k_w4a8_m128_tile_rows / 2)
             ? W4A8TilePath::m128_3stage
             : W4A8TilePath::m64_2stage;
}

}  // namespace tela::kernels::moe
