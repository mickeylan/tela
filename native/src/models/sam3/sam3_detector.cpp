#include "models/sam3/sam3_common.h"

#include "kernels/flash/flash.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace tela::models::sam3 {
namespace {

void vit_attention(flash::Args& args, const __half* qkv, __half* out, int rows, bool windowed,
                   const std::int32_t* segs, cudaStream_t stream) {
  args.q = reinterpret_cast<__nv_bfloat16*>(const_cast<__half*>(qkv));
  args.k = reinterpret_cast<__nv_bfloat16*>(const_cast<__half*>(qkv + 1024));
  args.v = reinterpret_cast<const __nv_bfloat16*>(qkv + 2048);
  args.out = reinterpret_cast<__nv_bfloat16*>(out);
  args.rows = rows;
  args.kv_rows = rows;
  args.q_heads = 16;
  args.kv_heads = 16;
  args.head_dim = 64;
  args.row_stride = 3072;
  args.head_stride = 64;
  args.kv_row_stride = 3072;
  args.kv_head_stride = 64;
  args.dtype = flash::Dtype::fp16;
  args.mask = flash::Mask::full;
  if (windowed) {
    args.segments = segs;
    args.segment_count = 9;
  }
  flash::attend(args, stream);
}

void run_fpn_scale(const FpnScaleW& s, const __half* trunk, __half* dst, int idx, Arena& arena,
                   cudaStream_t stream) {
  arena.reset();
  if (idx == 0) {
    __half* t0 = arena.alloc<__half>(std::size_t(144) * 144 * 512);
    conv_transpose2x2_f16(s.dconv0, trunk, t0, 72, 72, arena, stream);
    kernels::gelu_inplace_f16(t0, 144LL * 144 * 512, stream);
    __half* t1 = arena.alloc<__half>(std::size_t(288) * 288 * 256);
    conv_transpose2x2_f16(s.dconv1, t0, t1, 144, 144, arena, stream);
    __half* t2 = arena.alloc<__half>(std::size_t(288) * 288 * 256);
    linear_f16(s.conv1, t1, t2, 288 * 288, stream);
    conv3x3_f16(s.conv3, t2, dst, 288, 288, arena, stream);
  } else if (idx == 1) {
    __half* t0 = arena.alloc<__half>(std::size_t(144) * 144 * 512);
    conv_transpose2x2_f16(s.dconv0, trunk, t0, 72, 72, arena, stream);
    __half* t1 = arena.alloc<__half>(std::size_t(144) * 144 * 256);
    linear_f16(s.conv1, t0, t1, 144 * 144, stream);
    conv3x3_f16(s.conv3, t1, dst, 144, 144, arena, stream);
  } else {
    __half* t0 = arena.alloc<__half>(std::size_t(72) * 72 * 256);
    linear_f16(s.conv1, trunk, t0, 72 * 72, stream);
    conv3x3_f16(s.conv3, t0, dst, 72, 72, arena, stream);
  }
}

}  // namespace

void run_trunk_fpn(const Sam3Weights& w, const __half* frame_chw, TrunkFeatures& out, Arena& arena,
                   cudaStream_t stream, bool detector_fpn) {
  const FpnW& fpn = detector_fpn ? w.fpn_det : w.fpn_int;
  const int tokens = 72 * 72;
  const int dim = 1024;

  DevBuf a(std::size_t(tokens) * dim * sizeof(__half));
  DevBuf b(std::size_t(tokens) * dim * sizeof(__half));
  arena.reset();

  {
    __half* col = arena.alloc<__half>(std::size_t(tokens) * 588);
    kernels::patch_im2col_f16(frame_chw, col, stream);
    LinearH patch{};
    patch.w = w.vit.patch_w;
    patch.out = dim;
    patch.in = 588;
    linear_f16(patch, col, a.as<__half>(), tokens, stream);
    kernels::vit_add_pos_f16(a.as<__half>(), w.vit.pos_embed, stream);
    kernels::layer_norm_f16(a.as<__half>(), w.vit.ln_pre.w, w.vit.ln_pre.b, a.as<__half>(), tokens, dim, 1e-5f,
                            stream);
  }
  arena.reset();

  DevBuf seg_buf(10 * sizeof(std::int32_t));
  {
    std::int32_t hsegs[10];
    for (int i = 0; i <= 9; ++i) hsegs[i] = i * 576;
    arena.uploader.upload(seg_buf.ptr, hsegs, sizeof(hsegs), stream);
  }

  for (int i = 0; i < 32; ++i) {
    arena.reset();
    const VitBlockW& blk = w.vit.blocks[i];
    __half* x_cur = (i % 2 == 0 ? a : b).as<__half>();
    __half* x_next = (i % 2 == 0 ? b : a).as<__half>();
    const bool windowed = !(i == 7 || i == 15 || i == 23 || i == 31);

    __half* normed = arena.alloc<__half>(std::size_t(tokens) * dim);
    kernels::layer_norm_f16(x_cur, blk.norm1.w, blk.norm1.b, normed, tokens, dim, 1e-5f, stream);

    __half* qkv_in = normed;
    if (windowed) {
      qkv_in = arena.alloc<__half>(std::size_t(tokens) * dim);
      kernels::window_gather_f16(normed, qkv_in, dim, stream);
    }
    __half* qkv = arena.alloc<__half>(std::size_t(tokens) * 3072);
    linear_f16(blk.qkv, qkv_in, qkv, tokens, stream);
    kernels::flux_rope_f16(qkv, tokens, windowed ? 1 : 0, stream);
    __half* attn_out = arena.alloc<__half>(std::size_t(tokens) * dim);
    flash::Args fa{};
    vit_attention(fa, qkv, attn_out, tokens, windowed, seg_buf.as<std::int32_t>(), stream);
    __half* proj = arena.alloc<__half>(std::size_t(tokens) * dim);
    linear_f16(blk.proj, attn_out, proj, tokens, stream);
    if (windowed) {
      cuda_check(cudaMemcpyAsync(x_next, x_cur, std::size_t(tokens) * dim * sizeof(__half),
                                 cudaMemcpyDeviceToDevice, stream),
                 "copy shortcut");
      kernels::window_scatter_add_f16(proj, x_next, dim, stream);
    } else {
      kernels::add_f16(x_cur, proj, x_next, tokens * dim, stream);
    }

    __half* normed2 = arena.alloc<__half>(std::size_t(tokens) * dim);
    kernels::layer_norm_f16(x_next, blk.norm2.w, blk.norm2.b, normed2, tokens, dim, 1e-5f, stream);
    __half* hidden = arena.alloc<__half>(std::size_t(tokens) * 4736);
    linear_f16(blk.fc1, normed2, hidden, tokens, stream);
    kernels::gelu_inplace_f16(hidden, tokens * 4736LL, stream);
    __half* fc2 = arena.alloc<__half>(std::size_t(tokens) * dim);
    linear_f16(blk.fc2, hidden, fc2, tokens, stream);
    kernels::add_inplace_f16(x_next, fc2, tokens * dim, stream);
  }

  out.trunk_buf = std::move(a);
  out.trunk = out.trunk_buf.as<__half>();
  const __half* trunk = out.trunk;
  for (int i = 0; i < 3; ++i) {
    const int hw = out.fpn_hw[i];
    out.fpn_buf[i].alloc(std::size_t(hw) * hw * 256 * sizeof(__half));
    run_fpn_scale(fpn.scales[i], trunk, out.fpn_buf[i].as<__half>(), i, arena, stream);
    out.fpn[i] = out.fpn_buf[i].as<__half>();
  }
  arena.reset();
}

void detect_text(const Sam3Weights& w, const TrunkFeatures& feat, const __half* text_emb_f16, int text_len,
                 const std::int32_t* text_mask_dev, int orig_w, int orig_h, float threshold, int max_det,
                 DetectTextResult& out, Arena& arena, cudaStream_t stream,
                 const std::vector<std::array<float, 4>>& boxes) {
  (void)text_len;
  auto h2f = [](std::uint16_t h) -> float {
    const std::uint32_t sign = (std::uint32_t(h & 0x8000u)) << 16;
    std::uint32_t exp = (h >> 10) & 0x1fu;
    std::uint32_t mant = h & 0x3ffu;
    std::uint32_t bits = 0;
    if (exp == 0) {
      if (mant == 0) {
        bits = sign;
      } else {
        int e = 127 - 15 + 1;
        while ((mant & 0x400u) == 0) {
          mant <<= 1;
          --e;
        }
        mant &= ~0x400u;
        bits = sign | (std::uint32_t(e) << 23) | (mant << 13);
      }
    } else if (exp == 31) {
      bits = sign | 0x7f800000u | (mant << 13);
    } else {
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  constexpr int H = 72;
  constexpr int W = 72;
  constexpr int T = H * W;
  constexpr int P = 32;
  const int nbox = static_cast<int>(boxes.size());
  const int PL = P + nbox + 1;
  constexpr int Q = 200;
  constexpr int D = 256;
  constexpr float EPS = 1e-5f;
  arena.reset();

  DevBuf pos_buf(static_cast<std::size_t>(T) * D * sizeof(__half));
  kernels::position_embedding_sine_f16(H, W, pos_buf.as<__half>(), stream);
  const __half* pos_flat = pos_buf.as<__half>();
  const __half* img_flat = feat.fpn[2];
  DevBuf img_pos_buf(static_cast<std::size_t>(T) * D * sizeof(__half));
  kernels::add_f16(img_flat, pos_flat, img_pos_buf.as<__half>(), std::int64_t(T) * D, stream);
  const __half* img_pos = img_pos_buf.as<__half>();

  DevBuf prompt_buf(static_cast<std::size_t>(PL) * D * sizeof(__half));
  __half* prompt = prompt_buf.as<__half>();
  cuda_check(cudaMemcpyAsync(prompt, text_emb_f16, static_cast<std::size_t>(P) * D * sizeof(__half),
                             cudaMemcpyDeviceToDevice, stream),
             "sam3 prompt copy");
  DevBuf mask_buf(static_cast<std::size_t>(PL) * sizeof(std::int32_t));
  std::int32_t* mask = mask_buf.as<std::int32_t>();
  cuda_check(cudaMemcpyAsync(mask, text_mask_dev, static_cast<std::size_t>(P) * sizeof(std::int32_t),
                             cudaMemcpyDeviceToDevice, stream),
             "sam3 mask copy");
  const std::vector<std::int32_t> valid(nbox + 1, 1);
  arena.uploader.upload(mask + P, valid.data(), valid.size() * sizeof(std::int32_t), stream);
  const GeoW& g = w.geo;
  auto encode_geometry = [&](const __half* input, int rows, const __half* image_keys, __half* dst,
                             bool project_after) {
    const int elements = rows * D;
    auto* x = arena.alloc<__half>(elements);
    auto* norm = arena.alloc<__half>(elements);
    auto* delta = arena.alloc<__half>(elements);
    auto* hid = arena.alloc<__half>(rows * 2048);
    kernels::layer_norm_f16(input, g.norm.w, g.norm.b, x, rows, D, EPS, stream);
    for (const GeoEncW& l : g.layers) {
      kernels::layer_norm_f16(x, l.n1.w, l.n1.b, norm, rows, D, EPS, stream);
      mha_f16(l.self, norm, norm, norm, rows, rows, nullptr, nullptr, delta, arena, stream);
      kernels::add_f16(x, delta, x, elements, stream);
      kernels::layer_norm_f16(x, l.n2.w, l.n2.b, norm, rows, D, EPS, stream);
      mha_f16(l.cross, norm, image_keys, img_flat, rows, T, nullptr, nullptr, delta, arena, stream);
      kernels::add_f16(x, delta, x, elements, stream);
      kernels::layer_norm_f16(x, l.n3.w, l.n3.b, norm, rows, D, EPS, stream);
      linear_f16(l.fc1, norm, hid, rows, stream);
      kernels::relu_inplace_f16(hid, rows * 2048, stream);
      linear_f16(l.fc2, hid, delta, rows, stream);
      kernels::add_f16(x, delta, x, elements, stream);
    }
    kernels::layer_norm_f16(x, g.encode_norm.w, g.encode_norm.b, project_after ? norm : dst, rows, D, EPS, stream);
    if (project_after) linear_f16(g.final_proj, norm, dst, rows, stream);
  };

  std::vector<__half> direct(std::size_t(nbox) * 4), positions(std::size_t(nbox) * 258);
  std::vector<float> corners(std::size_t(nbox) * 4);
  if (nbox > 0) {
    for (int i = 0; i < nbox; ++i) {
      const auto& b = boxes[i];
      auto* coords = direct.data() + i * 4;
      coords[0] = __float2half_rn((b[0] + b[2] * 0.5f) / orig_w);
      coords[1] = __float2half_rn((b[1] + b[3] * 0.5f) / orig_h);
      coords[2] = __float2half_rn(b[2] / orig_w);
      coords[3] = __float2half_rn(b[3] / orig_h);
      const auto round_half = [](float v) { return __half2float(__float2half_rn(v)); };
      const float cx = __half2float(coords[0]), cy = __half2float(coords[1]);
      const float bw = __half2float(coords[2]), bh = __half2float(coords[3]);
      corners[i * 4 + 0] = round_half(round_half(cx - bw * 0.5f) * W);
      corners[i * 4 + 1] = round_half(round_half(cy - bh * 0.5f) * H);
      corners[i * 4 + 2] = round_half(round_half(cx + bw * 0.5f) * W);
      corners[i * 4 + 3] = round_half(round_half(cy + bh * 0.5f) * H);
      constexpr float tau = 6.283185307179586f;
      for (int k = 0; k < 256; ++k) {
        const float axis = k < 128 ? cy : cx;
        const float angle = round_half(axis * tau) / std::pow(10000.f, float((k % 128) / 2) / 64.f);
        positions[i * 258 + k] = __float2half_rn(k % 2 == 0 ? std::sin(angle) : std::cos(angle));
      }
      positions[i * 258 + 256] = coords[3];
      positions[i * 258 + 257] = coords[2];
    }
    auto* coords = arena.alloc<__half>(direct.size());
    auto* pts = arena.alloc<__half>(positions.size());
    auto* roi = arena.alloc<float>(corners.size());
    arena.uploader.upload(coords, direct.data(), direct.size() * sizeof(__half), stream);
    arena.uploader.upload(pts, positions.data(), positions.size() * sizeof(__half), stream);
    arena.uploader.upload(roi, corners.data(), corners.size() * sizeof(float), stream);
    auto* img_norm = arena.alloc<__half>(T * D);
    auto* pooled = arena.alloc<__half>(nbox * D * 49);
    auto* x = arena.alloc<__half>(nbox * D);
    auto* delta = arena.alloc<__half>(nbox * D);
    kernels::layer_norm_f16(img_flat, g.img_pre_norm.w, g.img_pre_norm.b, img_norm, T, D, EPS, stream);
    kernels::box_roi_f16(img_norm, roi, pooled, nbox, stream);
    linear_f16(g.box_direct, coords, x, nbox, stream);
    linear_f16(g.box_pool, pooled, delta, nbox, stream);
    kernels::add_f16(x, delta, x, nbox * D, stream);
    linear_f16(g.box_pos, pts, delta, nbox, stream);
    kernels::add_f16(x, delta, x, nbox * D, stream);
    kernels::add_broadcast_row_f16(x, g.label_embed + D, x, nbox, D, stream);
    encode_geometry(x, nbox, img_flat, prompt + P * D, true);
  }
  auto* cls = arena.alloc<__half>(D);
  linear_f16(g.final_proj, g.cls_embed, cls, 1, stream);
  encode_geometry(cls, 1, img_pos, prompt + (P + nbox) * D, false);

  DevBuf mem_a(static_cast<std::size_t>(T) * D * sizeof(__half));
  DevBuf mem_b(static_cast<std::size_t>(T) * D * sizeof(__half));
  cuda_check(cudaMemcpyAsync(mem_a.ptr, img_flat, static_cast<std::size_t>(T) * D * sizeof(__half),
                             cudaMemcpyDeviceToDevice, stream),
             "sam3 encoder init copy");
  for (int i = 0; i < 6; ++i) {
    arena.reset();
    const EncLayerW& l = w.enc[i];
    const __half* x_cur = (i % 2 == 0) ? mem_a.as<__half>() : mem_b.as<__half>();
    __half* x_next = (i % 2 == 0) ? mem_b.as<__half>() : mem_a.as<__half>();
    __half* normed = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::layer_norm_f16(x_cur, l.n1.w, l.n1.b, normed, T, D, EPS, stream);
    __half* qk = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::add_f16(normed, pos_flat, qk, std::int64_t(T) * D, stream);
    __half* self_out = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    mha_f16(l.self, qk, qk, normed, T, T, nullptr, nullptr, self_out, arena, stream);
    __half* x1 = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::add_f16(x_cur, self_out, x1, std::int64_t(T) * D, stream);
    __half* normed2 = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::layer_norm_f16(x1, l.n2.w, l.n2.b, normed2, T, D, EPS, stream);
    __half* cross_out = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    mha_f16(l.cross, normed2, prompt, prompt, T, PL, nullptr, mask, cross_out, arena, stream);
    __half* x2 = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::add_f16(x1, cross_out, x2, std::int64_t(T) * D, stream);
    __half* normed3 = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::layer_norm_f16(x2, l.n3.w, l.n3.b, normed3, T, D, EPS, stream);
    __half* hid = arena.alloc<__half>(static_cast<std::size_t>(T) * 2048);
    linear_f16(l.fc1, normed3, hid, T, stream);
    kernels::relu_inplace_f16(hid, std::int64_t(T) * 2048, stream);
    __half* fo = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    linear_f16(l.fc2, hid, fo, T, stream);
    kernels::add_f16(x2, fo, x_next, std::int64_t(T) * D, stream);
  }
  const __half* memory = mem_a.as<__half>();
  DevBuf mem_pos_buf(static_cast<std::size_t>(T) * D * sizeof(__half));
  kernels::add_f16(memory, pos_flat, mem_pos_buf.as<__half>(), std::int64_t(T) * D, stream);
  const __half* mem_pos = mem_pos_buf.as<__half>();

  DevBuf x_a(static_cast<std::size_t>(Q + 1) * D * sizeof(__half));
  DevBuf x_b(static_cast<std::size_t>(Q + 1) * D * sizeof(__half));
  cuda_check(cudaMemcpyAsync(x_a.ptr, w.dec.presence_token, static_cast<std::size_t>(D) * sizeof(__half),
                             cudaMemcpyDeviceToDevice, stream),
             "sam3 presence copy");
  cuda_check(cudaMemcpyAsync(x_a.as<__half>() + D, w.dec.query_embed,
                             static_cast<std::size_t>(Q) * D * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
             "sam3 query copy");
  DevBuf ref_a(static_cast<std::size_t>(Q) * 4 * sizeof(__half));
  DevBuf ref_b(static_cast<std::size_t>(Q) * 4 * sizeof(__half));
  kernels::sigmoid_f16(w.dec.reference_points, ref_a.as<__half>(), std::int64_t(Q) * 4, stream);
  DevBuf* x_cur_buf = &x_a;
  DevBuf* x_next_buf = &x_b;
  DevBuf* ref_cur_buf = &ref_a;
  DevBuf* ref_next_buf = &ref_b;
  for (int i = 0; i < 6; ++i) {
    arena.reset();
    const DecLayerW& l = w.dec.layers[i];
    const DecoderW& d = w.dec;
    const __half* x_cur = x_cur_buf->as<__half>();
    __half* x_next = x_next_buf->as<__half>();
    const __half* ref_cur = ref_cur_buf->as<__half>();
    __half* ref_next = ref_next_buf->as<__half>();
    __half* sine = arena.alloc<__half>(static_cast<std::size_t>(Q) * 512);
    kernels::gen_sineembed_ref_f16(ref_cur, sine, Q, stream);
    __half* rh = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(d.ref_head0, sine, rh, Q, stream);
    kernels::relu_inplace_f16(rh, std::int64_t(Q) * D, stream);
    __half* qpos = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(d.ref_head1, rh, qpos, Q, stream);
    __half* pos_full = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    cuda_check(cudaMemsetAsync(pos_full, 0, static_cast<std::size_t>(D) * sizeof(__half), stream),
               "sam3 pos memset");
    cuda_check(cudaMemcpyAsync(pos_full + D, qpos, static_cast<std::size_t>(Q) * D * sizeof(__half),
                               cudaMemcpyDeviceToDevice, stream),
               "sam3 pos copy");
    __half* dx_in = arena.alloc<__half>(static_cast<std::size_t>(Q) * W * 2);
    __half* dy_in = arena.alloc<__half>(static_cast<std::size_t>(Q) * H * 2);
    kernels::box_rpb_delta_inputs_f16(ref_cur, dx_in, dy_in, Q, H, W, stream);
    __half* rpx_h = arena.alloc<__half>(static_cast<std::size_t>(Q) * W * D);
    kernels::gaussian_mlp_hidden_f16(dx_in, d.rpbx0.w, d.rpbx0.b, rpx_h, Q * W, D, stream);
    __half* rpx = arena.alloc<__half>(static_cast<std::size_t>(Q) * W * 8);
    linear_f16(d.rpbx1, rpx_h, rpx, Q * W, stream);
    __half* rpy_h = arena.alloc<__half>(static_cast<std::size_t>(Q) * H * D);
    kernels::gaussian_mlp_hidden_f16(dy_in, d.rpby0.w, d.rpby0.b, rpy_h, Q * H, D, stream);
    __half* rpy = arena.alloc<__half>(static_cast<std::size_t>(Q) * H * 8);
    linear_f16(d.rpby1, rpy_h, rpy, Q * H, stream);
    __half* rpb = arena.alloc<__half>(static_cast<std::size_t>(8) * (Q + 1) * T);
    kernels::box_rpb_combine_f16(rpx, rpy, rpb, stream);

    __half* qk = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    kernels::add_f16(x_cur, pos_full, qk, std::int64_t(Q + 1) * D, stream);
    __half* self_out = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    mha_f16(l.self, qk, qk, x_cur, Q + 1, Q + 1, nullptr, nullptr, self_out, arena, stream);
    __half* x1 = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    add_norm_f16(x_cur, self_out, l.n2, x1, Q + 1, D, arena, stream);

    __half* qt = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    kernels::add_f16(x1, pos_full, qt, std::int64_t(Q + 1) * D, stream);
    __half* ca_out = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    mha_f16(l.ca_text, qt, prompt, prompt, Q + 1, PL, nullptr, mask, ca_out, arena, stream);
    __half* x2 = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    add_norm_f16(x1, ca_out, l.catext, x2, Q + 1, D, arena, stream);

    __half* qc = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    kernels::add_f16(x2, pos_full, qc, std::int64_t(Q + 1) * D, stream);
    __half* cross_out = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    mha_f16(l.cross, qc, mem_pos, memory, Q + 1, T, rpb, nullptr, cross_out, arena, stream);
    __half* x3 = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    add_norm_f16(x2, cross_out, l.n1, x3, Q + 1, D, arena, stream);

    __half* hid = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * 2048);
    linear_f16(l.fc1, x3, hid, Q + 1, stream);
    kernels::relu_inplace_f16(hid, std::int64_t(Q + 1) * 2048, stream);
    __half* fo = arena.alloc<__half>(static_cast<std::size_t>(Q + 1) * D);
    linear_f16(l.fc2, hid, fo, Q + 1, stream);
    add_norm_f16(x3, fo, l.n3, x_next, Q + 1, D, arena, stream);

    if (i < 5) {
      const __half* tgt_next = x_next + D;
      __half* tn = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
      kernels::layer_norm_f16(tgt_next, d.norm.w, d.norm.b, tn, Q, D, EPS, stream);
      __half* b0 = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
      linear_f16(d.bbox0, tn, b0, Q, stream);
      kernels::relu_inplace_f16(b0, std::int64_t(Q) * D, stream);
      __half* b1 = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
      linear_f16(d.bbox1, b0, b1, Q, stream);
      kernels::relu_inplace_f16(b1, std::int64_t(Q) * D, stream);
      __half* delta = arena.alloc<__half>(static_cast<std::size_t>(Q) * 4);
      linear_f16(d.bbox2, b1, delta, Q, stream);
      kernels::inverse_sigmoid_add_bbox_f16(ref_cur, delta, ref_next, Q, stream);
      std::swap(ref_cur_buf, ref_next_buf);
    }
    std::swap(x_cur_buf, x_next_buf);
  }
  const __half* x_final = x_cur_buf->as<__half>();
  DevBuf query_out_buf(static_cast<std::size_t>(Q) * D * sizeof(__half));
  __half* query_out = query_out_buf.as<__half>();
  kernels::layer_norm_f16(x_final + D, w.dec.norm.w, w.dec.norm.b, query_out, Q, D, EPS, stream);

  // Final box predictions.
  DevBuf boxes_cx_buf(static_cast<std::size_t>(Q) * 4 * sizeof(__half));
  DevBuf readback(static_cast<std::size_t>(Q) * 6 * sizeof(__half));
  __half* boxes_xy = readback.as<__half>();
  __half* scores = boxes_xy + Q * 4;
  __half* probs = scores + Q;
  arena.reset();
  {
    const DecoderW& d = w.dec;
    __half* b0 = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(d.bbox0, query_out, b0, Q, stream);
    kernels::relu_inplace_f16(b0, std::int64_t(Q) * D, stream);
    __half* b1 = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(d.bbox1, b0, b1, Q, stream);
    kernels::relu_inplace_f16(b1, std::int64_t(Q) * D, stream);
    __half* delta = arena.alloc<__half>(static_cast<std::size_t>(Q) * 4);
    linear_f16(d.bbox2, b1, delta, Q, stream);
    kernels::inverse_sigmoid_add_bbox_f16(ref_cur_buf->as<__half>(), delta, boxes_cx_buf.as<__half>(), Q, stream);
    kernels::boxes_cxcywh_to_xyxy_scale_f16(boxes_cx_buf.as<__half>(), boxes_xy, Q, orig_w, orig_h,
                                             stream);
  }

  arena.reset();
  {
    const ScoreW& sc = w.score;
    __half* p0 = arena.alloc<__half>(static_cast<std::size_t>(PL) * 2048);
    linear_f16(sc.pml0, prompt, p0, PL, stream);
    kernels::relu_inplace_f16(p0, std::int64_t(PL) * 2048, stream);
    __half* p1 = arena.alloc<__half>(static_cast<std::size_t>(PL) * D);
    linear_f16(sc.pml1, p0, p1, PL, stream);
    __half* psum = arena.alloc<__half>(static_cast<std::size_t>(PL) * D);
    kernels::add_f16(p1, prompt, psum, std::int64_t(PL) * D, stream);
    __half* pnorm = arena.alloc<__half>(static_cast<std::size_t>(PL) * D);
    kernels::layer_norm_f16(psum, sc.out_norm.w, sc.out_norm.b, pnorm, PL, D, EPS, stream);
    __half* pooled = arena.alloc<__half>(D);
    kernels::masked_mean_f16(pnorm, mask, pooled, PL, D, stream);
    __half* hs = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(sc.hs_proj, query_out, hs, Q, stream);
    __half* pp = arena.alloc<__half>(D);
    linear_f16(sc.prompt_proj, pooled, pp, 1, stream);
    kernels::matvec_scale_clamp_f16(hs, pp, scores, Q, D, 0.0625f, stream);
  }
  kernels::sigmoid_f16(scores, probs, Q, stream);

  // Segmentation head.
  DevBuf masks_low_buf(static_cast<std::size_t>(Q) * 288 * 288 * sizeof(__half));
  arena.reset();
  {
    const SegW& sg = w.seg;
    __half* enc_normed = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::layer_norm_f16(memory, sg.cross_norm.w, sg.cross_norm.b, enc_normed, T, D, EPS, stream);
    __half* enc_cross = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    mha_f16(sg.cross_prompt, enc_normed, prompt, prompt, T, PL, nullptr, mask, enc_cross, arena, stream);
    __half* enc_hidden = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::add_f16(enc_cross, memory, enc_hidden, std::int64_t(T) * D, stream);

    __half* up144 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * D);
    kernels::nearest_up2_f16(enc_hidden, up144, 72, 72, D, stream);
    __half* add1 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * D);
    kernels::add_f16(feat.fpn[1], up144, add1, std::int64_t(144) * 144 * D, stream);
    __half* conv1 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * D);
    conv3x3_f16(sg.conv0, add1, conv1, 144, 144, arena, stream);
    __half* gn1 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * D);
    kernels::group_norm_f16(conv1, sg.norm0.w, sg.norm0.b, gn1, 144, 144, D, 8, EPS, stream);
    kernels::relu_inplace_f16(gn1, std::int64_t(144) * 144 * D, stream);

    __half* up288 = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * D);
    kernels::nearest_up2_f16(gn1, up288, 144, 144, D, stream);
    __half* add0 = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * D);
    kernels::add_f16(feat.fpn[0], up288, add0, std::int64_t(288) * 288 * D, stream);
    __half* conv0 = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * D);
    conv3x3_f16(sg.conv1, add0, conv0, 288, 288, arena, stream);
    __half* pix = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * D);
    kernels::group_norm_f16(conv0, sg.norm1.w, sg.norm1.b, pix, 288, 288, D, 8, EPS, stream);
    kernels::relu_inplace_f16(pix, std::int64_t(288) * 288 * D, stream);

    __half* instance = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * D);
    linear_f16(sg.instance, pix, instance, 288 * 288, stream);
    __half* m0 = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(sg.mask0, query_out, m0, Q, stream);
    kernels::relu_inplace_f16(m0, std::int64_t(Q) * D, stream);
    __half* m1 = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(sg.mask1, m0, m1, Q, stream);
    kernels::relu_inplace_f16(m1, std::int64_t(Q) * D, stream);
    __half* me = arena.alloc<__half>(static_cast<std::size_t>(Q) * D);
    linear_f16(sg.mask2, m1, me, Q, stream);
    LinearH mask_lin{};
    mask_lin.w = instance;
    mask_lin.b = nullptr;
    mask_lin.out = 288 * 288;
    mask_lin.in = D;
    linear_f16(mask_lin, me, masks_low_buf.as<__half>(), Q, stream);
  }

  std::vector<std::uint16_t> host(static_cast<std::size_t>(Q) * 6);
  arena.uploader.download(host.data(), readback.ptr, readback.bytes, stream);
  const auto* h_boxes = host.data();
  const auto* h_scores = h_boxes + Q * 4;
  const auto* h_probs = h_scores + Q;

  out.all_boxes.resize(static_cast<std::size_t>(Q) * 4);
  out.all_scores.resize(Q);
  out.all_probs.resize(Q);
  for (int q = 0; q < Q; ++q) {
    for (int j = 0; j < 4; ++j) out.all_boxes[static_cast<std::size_t>(q) * 4 + j] = h2f(h_boxes[q * 4 + j]);
    out.all_scores[q] = h2f(h_scores[q]);
    out.all_probs[q] = h2f(h_probs[q]);
  }
  std::vector<int> keep;
  for (int q = 0; q < Q; ++q) {
    if (out.all_probs[q] > threshold) keep.push_back(q);
  }
  std::stable_sort(keep.begin(), keep.end(),
                   [&](int a, int b) { return out.all_probs[a] > out.all_probs[b]; });
  if (max_det <= 0) {
    keep.clear();
  } else if (static_cast<int>(keep.size()) > max_det) {
    keep.resize(static_cast<std::size_t>(max_det));
  }
  out.kept = static_cast<int>(keep.size());
  out.kept_indices = keep;
  out.boxes.resize(keep.size() * 4);
  out.scores.resize(keep.size());
  out.masks.clear();
  const std::size_t mask_pixels = static_cast<std::size_t>(orig_h) * orig_w;
  if (!keep.empty()) {
    out.masks.resize(keep.size() * mask_pixels);
    DevBuf mask_orig(mask_pixels * sizeof(__half));
    for (std::size_t t = 0; t < keep.size(); ++t) {
      const int q = keep[t];
      kernels::bilinear_resize_f16(masks_low_buf.as<__half>() + static_cast<std::size_t>(q) * 288 * 288,
                                   mask_orig.as<__half>(), 1, 288, 288, orig_h, orig_w, false, stream);
      arena.uploader.download(out.masks.data() + t * mask_pixels, mask_orig.ptr, mask_orig.bytes, stream);
    }
  }
  for (std::size_t t = 0; t < keep.size(); ++t) {
    const int q = keep[t];
    for (int j = 0; j < 4; ++j) out.boxes[t * 4 + j] = out.all_boxes[static_cast<std::size_t>(q) * 4 + j];
    out.scores[t] = out.all_probs[q];
  }
  arena.reset();
}
}  // namespace tela::models::sam3
