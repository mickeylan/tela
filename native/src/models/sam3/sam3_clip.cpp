#include "models/sam3/sam3_common.h"

namespace tela::models::sam3 {

void clip_encode_f32(const ClipW& w, const std::int32_t* ids_dev, float* out_cond, Arena& arena,
                     cudaStream_t stream) {
  arena.reset();
  constexpr int kT = 32;
  constexpr int kD = 1024;
  constexpr int kHeads = 16;
  constexpr int kHeadDim = 64;
  constexpr int kFfn = 4096;
  constexpr float kEps = 1e-5f;

  float* x = arena.alloc<float>(std::size_t(kT) * kD);
  float* normed = arena.alloc<float>(std::size_t(kT) * kD);
  float* q = arena.alloc<float>(std::size_t(kT) * kD);
  float* k = arena.alloc<float>(std::size_t(kT) * kD);
  float* v = arena.alloc<float>(std::size_t(kT) * kD);
  float* attn = arena.alloc<float>(std::size_t(kT) * kD);
  float* proj = arena.alloc<float>(std::size_t(kT) * kD);
  float* fc1 = arena.alloc<float>(std::size_t(kT) * kFfn);
  float* fc2 = arena.alloc<float>(std::size_t(kT) * kD);

  kernels::clip_token_embed_f32(w.token_embed, w.pos_embed, ids_dev, x, stream);

  for (int i = 0; i < 24; ++i) {
    const ClipLayerW& l = w.layers[i];
    kernels::layer_norm_f32(x, l.ln1_w, l.ln1_b, normed, kT, kD, kEps, stream);
    const std::size_t seg = std::size_t(kD) * kD;
    linear_f32(l.qkv_w, l.qkv_b, normed, q, kT, kD, kD, stream);
    linear_f32(l.qkv_w + seg, l.qkv_b + kD, normed, k, kT, kD, kD, stream);
    linear_f32(l.qkv_w + 2 * seg, l.qkv_b + 2 * kD, normed, v, kT, kD, kD, stream);
    kernels::attn_f32_clip(q, k, v, attn, kT, kHeads, kHeadDim, ids_dev, stream);
    linear_f32(l.out_w, l.out_b, attn, proj, kT, kD, kD, stream);
    kernels::add_f32(x, proj, x, std::size_t(kT) * kD, stream);

    kernels::layer_norm_f32(x, l.ln2_w, l.ln2_b, normed, kT, kD, kEps, stream);
    linear_f32(l.fc1_w, l.fc1_b, normed, fc1, kT, kD, kFfn, stream);
    kernels::gelu_inplace_f32(fc1, std::size_t(kT) * kFfn, stream);
    linear_f32(l.fc2_w, l.fc2_b, fc1, fc2, kT, kFfn, kD, stream);
    kernels::add_f32(x, fc2, x, std::size_t(kT) * kD, stream);
  }

  kernels::layer_norm_f32(x, w.lnf_w, w.lnf_b, out_cond, kT, kD, kEps, stream);
}

}  // namespace tela::models::sam3
