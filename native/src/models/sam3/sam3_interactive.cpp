#include "models/sam3/sam3_common.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace tela::models::sam3 {
namespace {

inline std::uint16_t host_half_bits(float v) {
  __half h = __float2half_rn(v);
  std::uint16_t b = 0;
  std::memcpy(&b, &h, sizeof(b));
  return b;
}

inline float host_half_value(std::uint16_t b) {
  __half h;
  std::memcpy(&h, &b, sizeof(h));
  return __half2float(h);
}

}  // namespace

void segment_interactive(const Sam3Weights& w, const TrunkFeatures& int_feat,
                         const std::vector<float>& point_coords_1008,
                         const std::vector<std::int32_t>& point_labels,
                         const std::vector<float>& box_xyxy_1008, const __half* mask_input_1008,
                         SamInteractiveOutputs& out, Arena& arena, cudaStream_t stream) {
  constexpr int H = 72;
  constexpr int W = 72;
  constexpr int T = H * W;
  constexpr int D = 256;
  constexpr float EPS = 1e-5f;
  arena.reset();

  const int user_points = static_cast<int>(point_coords_1008.size() / 2);
  const bool has_points_input = user_points > 0;
  const bool has_box = box_xyxy_1008.size() >= 4;
  const bool multimask_output = has_points_input && user_points <= 1;

  std::vector<float> pts;
  std::vector<std::int32_t> labs;
  if (has_points_input) {
    pts = point_coords_1008;
    labs = point_labels;
  } else {
    pts = {0.f, 0.f};
    labs = {-1};
  }
  if (!has_box) {
    pts.push_back(0.f);
    pts.push_back(0.f);
    labs.push_back(-1);
  }
  const int np = static_cast<int>(labs.size());
  const int sparse_rows = np + (has_box ? 2 : 0);

  std::vector<std::uint16_t> pts_bits(pts.size());
  for (std::size_t i = 0; i < pts.size(); ++i) pts_bits[i] = host_half_bits(pts[i]);
  auto* pts_dev = arena.alloc<__half>(pts_bits.size());
  arena.uploader.upload(pts_dev, pts_bits.data(), pts_bits.size() * sizeof(std::uint16_t), stream);

  __half* sparse = arena.alloc<__half>(static_cast<std::size_t>(sparse_rows) * D);
  kernels::point_pe_f16(pts_dev, w.prompt.gaussian_matrix, sparse, np, 1008.f, 1008.f, stream);
  for (int i = 0; i < np; ++i) {
    const std::int32_t lab = labs[i];
    __half* row = sparse + static_cast<std::size_t>(i) * D;
    if (lab == -1) {
      cuda_check(cudaMemcpyAsync(row, w.prompt.not_a_point_embed, static_cast<std::size_t>(D) * sizeof(__half),
                                 cudaMemcpyDeviceToDevice, stream),
                 "sam3 not_a_point");
    } else if (lab >= 0 && lab < 4) {
      kernels::add_f16(row, w.prompt.point_embed[lab], row, D, stream);
    }
  }
  if (has_box) {
    const float box[4] = {box_xyxy_1008[0], box_xyxy_1008[1], box_xyxy_1008[2], box_xyxy_1008[3]};
    std::uint16_t box_bits[4];
    for (int i = 0; i < 4; ++i) box_bits[i] = host_half_bits(box[i]);
    auto* box_dev = arena.alloc<__half>(4);
    arena.uploader.upload(box_dev, box_bits, sizeof(box_bits), stream);
    __half* corners = sparse + static_cast<std::size_t>(np) * D;
    kernels::point_pe_f16(box_dev, w.prompt.gaussian_matrix, corners, 2, 1008.f, 1008.f, stream);
    kernels::add_f16(corners, w.prompt.point_embed[2], corners, D, stream);
    kernels::add_f16(corners + D, w.prompt.point_embed[3], corners + D, D, stream);
  }

  __half* dense_prompt = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
  if (mask_input_1008) {
    __half* m288 = arena.alloc<__half>(288 * 288);
    kernels::bilinear_resize_antialias_f16(mask_input_1008, m288, 1, 1008, 1008, 288, 288, false, stream);
    __half* c4 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * 4);
    kernels::conv2d_k2s2_f16(m288, w.prompt.mask_down_0_w, w.prompt.mask_down_0_b, c4, 288, 288, 1, 4, stream);
    __half* ln4 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * 4);
    kernels::layer_norm_f16(c4, w.prompt.md1_w, w.prompt.md1_b, ln4, 144 * 144, 4, EPS, stream);
    kernels::gelu_inplace_f16(ln4, 144LL * 144 * 4, stream);
    __half* c16 = arena.alloc<__half>(static_cast<std::size_t>(72) * 72 * 16);
    kernels::conv2d_k2s2_f16(ln4, w.prompt.mask_down_3_w, w.prompt.mask_down_3_b, c16, 144, 144, 4, 16, stream);
    __half* ln16 = arena.alloc<__half>(static_cast<std::size_t>(72) * 72 * 16);
    kernels::layer_norm_f16(c16, w.prompt.md4_w, w.prompt.md4_b, ln16, 72 * 72, 16, EPS, stream);
    kernels::gelu_inplace_f16(ln16, 72LL * 72 * 16, stream);
    linear_f16(w.prompt.mask_down_6, ln16, dense_prompt, T, stream);
  } else {
    kernels::fill_rows_f16(w.prompt.no_mask_embed, dense_prompt, T, D, stream);
  }

  __half* backbone = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
  kernels::add_broadcast_row_f16(int_feat.fpn[2], w.prompt.no_mem_embed, backbone, T, D, stream);
  __half* src = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
  kernels::add_f16(backbone, dense_prompt, src, static_cast<long long>(T) * D, stream);
  __half* image_pe = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
  kernels::dense_pe_random_f16(H, W, w.prompt.gaussian_matrix, image_pe, stream);

  const int ntok = 6 + sparse_rows;
  __half* token_init = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
  cuda_check(cudaMemcpyAsync(token_init, w.sam.obj_score_token, static_cast<std::size_t>(D) * sizeof(__half),
                             cudaMemcpyDeviceToDevice, stream),
             "sam3 obj token");
  cuda_check(cudaMemcpyAsync(token_init + D, w.sam.iou_token, static_cast<std::size_t>(D) * sizeof(__half),
                             cudaMemcpyDeviceToDevice, stream),
             "sam3 iou token");
  cuda_check(cudaMemcpyAsync(token_init + 2 * D, w.sam.mask_tokens,
                             static_cast<std::size_t>(4) * D * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
             "sam3 mask tokens");
  cuda_check(cudaMemcpyAsync(token_init + 6 * D, sparse,
                             static_cast<std::size_t>(sparse_rows) * D * sizeof(__half), cudaMemcpyDeviceToDevice,
                             stream),
             "sam3 sparse tokens");

  __half* queries = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
  __half* keys = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
  cuda_check(cudaMemcpyAsync(queries, token_init, static_cast<std::size_t>(ntok) * D * sizeof(__half),
                             cudaMemcpyDeviceToDevice, stream),
             "sam3 queries init");
  cuda_check(cudaMemcpyAsync(keys, src, static_cast<std::size_t>(T) * D * sizeof(__half), cudaMemcpyDeviceToDevice,
                             stream),
             "sam3 keys init");

  for (int i = 0; i < 2; ++i) {
    const SamDecoderLayerW& l = w.sam.layers[i];
    __half* q1 = nullptr;
    if (i == 0) {
      __half* self_out = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
      mha_f16(l.self, queries, queries, queries, ntok, ntok, nullptr, nullptr, self_out, arena, stream);
      q1 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
      kernels::layer_norm_f16(self_out, l.n1.w, l.n1.b, q1, ntok, D, EPS, stream);
    } else {
      __half* qpe = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
      kernels::add_f16(queries, token_init, qpe, static_cast<long long>(ntok) * D, stream);
      __half* self_out = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
      mha_f16(l.self, qpe, qpe, queries, ntok, ntok, nullptr, nullptr, self_out, arena, stream);
      __half* sum = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
      kernels::add_f16(queries, self_out, sum, static_cast<long long>(ntok) * D, stream);
      q1 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
      kernels::layer_norm_f16(sum, l.n1.w, l.n1.b, q1, ntok, D, EPS, stream);
    }

    __half* qt = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    kernels::add_f16(q1, token_init, qt, static_cast<long long>(ntok) * D, stream);
    __half* ki = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::add_f16(keys, image_pe, ki, static_cast<long long>(T) * D, stream);
    __half* cross1 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    mha_f16(l.token_to_image, qt, ki, keys, ntok, T, nullptr, nullptr, cross1, arena, stream);
    __half* sum1 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    kernels::add_f16(q1, cross1, sum1, static_cast<long long>(ntok) * D, stream);
    __half* q2 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    kernels::layer_norm_f16(sum1, l.n2.w, l.n2.b, q2, ntok, D, EPS, stream);

    __half* mlp_h = arena.alloc<__half>(static_cast<std::size_t>(ntok) * 2048);
    linear_f16(l.mlp1, q2, mlp_h, ntok, stream);
    kernels::relu_inplace_f16(mlp_h, static_cast<long long>(ntok) * 2048, stream);
    __half* mlp_o = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    linear_f16(l.mlp2, mlp_h, mlp_o, ntok, stream);
    __half* sum2 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    kernels::add_f16(q2, mlp_o, sum2, static_cast<long long>(ntok) * D, stream);
    __half* q3 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    kernels::layer_norm_f16(sum2, l.n3.w, l.n3.b, q3, ntok, D, EPS, stream);

    __half* qk2 = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
    kernels::add_f16(q3, token_init, qk2, static_cast<long long>(ntok) * D, stream);
    __half* ki2 = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::add_f16(keys, image_pe, ki2, static_cast<long long>(T) * D, stream);
    __half* cross2 = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    mha_f16(l.image_to_token, ki2, qk2, q3, T, ntok, nullptr, nullptr, cross2, arena, stream);
    __half* sum3 = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::add_f16(keys, cross2, sum3, static_cast<long long>(T) * D, stream);
    __half* keys_new = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
    kernels::layer_norm_f16(sum3, l.n4.w, l.n4.b, keys_new, T, D, EPS, stream);

    queries = q3;
    keys = keys_new;
  }

  __half* qf = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
  kernels::add_f16(queries, token_init, qf, static_cast<long long>(ntok) * D, stream);
  __half* kf = arena.alloc<__half>(static_cast<std::size_t>(T) * D);
  kernels::add_f16(keys, image_pe, kf, static_cast<long long>(T) * D, stream);
  __half* final_out = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
  mha_f16(w.sam.final_attn, qf, kf, keys, ntok, T, nullptr, nullptr, final_out, arena, stream);
  __half* sumf = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
  kernels::add_f16(queries, final_out, sumf, static_cast<long long>(ntok) * D, stream);
  __half* hs = arena.alloc<__half>(static_cast<std::size_t>(ntok) * D);
  kernels::layer_norm_f16(sumf, w.sam.norm_final.w, w.sam.norm_final.b, hs, ntok, D, EPS, stream);

  const SamMaskDecoderW& d = w.sam;
  __half* dc1_out = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * 64);
  conv_transpose2x2_f16(d.dc1, keys, dc1_out, 72, 72, arena, stream);
  __half* s1_out = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * 64);
  linear_f16(d.conv_s1, int_feat.fpn[1], s1_out, 144 * 144, stream);
  __half* add1 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * 64);
  kernels::add_f16(dc1_out, s1_out, add1, 144LL * 144 * 64, stream);
  __half* ln1 = arena.alloc<__half>(static_cast<std::size_t>(144) * 144 * 64);
  kernels::layer_norm_f16(add1, d.ln1_w, d.ln1_b, ln1, 144 * 144, 64, EPS, stream);
  kernels::gelu_inplace_f16(ln1, 144LL * 144 * 64, stream);
  __half* dc2_out = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * 32);
  conv_transpose2x2_f16(d.dc2, ln1, dc2_out, 144, 144, arena, stream);
  __half* s0_out = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * 32);
  linear_f16(d.conv_s0, int_feat.fpn[0], s0_out, 288 * 288, stream);
  __half* add0 = arena.alloc<__half>(static_cast<std::size_t>(288) * 288 * 32);
  kernels::add_f16(dc2_out, s0_out, add0, 288LL * 288 * 32, stream);
  kernels::gelu_inplace_f16(add0, 288LL * 288 * 32, stream);

  __half* hyper = arena.alloc<__half>(4 * 32);
  for (int i = 0; i < 4; ++i) {
    const __half* mt = hs + static_cast<std::size_t>(2 + i) * D;
    __half* h0 = arena.alloc<__half>(256);
    linear_f16(d.hyper[i][0], mt, h0, 1, stream);
    kernels::relu_inplace_f16(h0, 256, stream);
    __half* h1 = arena.alloc<__half>(256);
    linear_f16(d.hyper[i][1], h0, h1, 1, stream);
    kernels::relu_inplace_f16(h1, 256, stream);
    linear_f16(d.hyper[i][2], h1, hyper + i * 32, 1, stream);
  }
  __half* masks = arena.alloc<__half>(static_cast<std::size_t>(4) * 288 * 288);
  LinearH mask_lin{};
  mask_lin.w = add0;
  mask_lin.b = nullptr;
  mask_lin.out = 288 * 288;
  mask_lin.in = 32;
  linear_f16(mask_lin, hyper, masks, 4, stream);

  __half* iou4 = arena.alloc<__half>(5);
  {
    __half* h0 = arena.alloc<__half>(256);
    linear_f16(d.iou_head[0], hs + D, h0, 1, stream);
    kernels::relu_inplace_f16(h0, 256, stream);
    __half* h1 = arena.alloc<__half>(256);
    linear_f16(d.iou_head[1], h0, h1, 1, stream);
    kernels::relu_inplace_f16(h1, 256, stream);
    linear_f16(d.iou_head[2], h1, iou4, 1, stream);
  }
  __half* obj1 = iou4 + 4;
  {
    __half* h0 = arena.alloc<__half>(256);
    linear_f16(d.obj_head[0], hs, h0, 1, stream);
    kernels::relu_inplace_f16(h0, 256, stream);
    __half* h1 = arena.alloc<__half>(256);
    linear_f16(d.obj_head[1], h0, h1, 1, stream);
    kernels::relu_inplace_f16(h1, 256, stream);
    linear_f16(d.obj_head[2], h1, obj1, 1, stream);
  }

  std::uint16_t iou_bits[5];
  arena.uploader.download(iou_bits, iou4, sizeof(iou_bits), stream);

  const float obj_score = host_half_value(iou_bits[4]);
  out.object_score_logits = obj_score;
  out.iou_pred.resize(4);
  for (int i = 0; i < 4; ++i) out.iou_pred[i] = host_half_value(iou_bits[i]);
  const bool is_obj = obj_score > 0.f;
  const int start = multimask_output ? 1 : 0;
  const int end = multimask_output ? 4 : 1;
  int best = start;
  for (int i = start + 1; i < end; ++i) {
    if (out.iou_pred[i] > out.iou_pred[best]) best = i;
  }
  out.selected = best;

  const std::size_t low_bytes = std::size_t(288) * 288 * sizeof(__half);
  const std::size_t high_bytes = std::size_t(1008) * 1008 * sizeof(__half);
  if (out.low_res.bytes != low_bytes) out.low_res.alloc(low_bytes);
  if (out.high_res.bytes != high_bytes) out.high_res.alloc(high_bytes);
  if (is_obj) {
    cuda_check(cudaMemcpyAsync(out.low_res.ptr, masks + static_cast<std::size_t>(best) * 288 * 288, low_bytes,
                               cudaMemcpyDeviceToDevice, stream),
               "sam3 mask select");
  } else {
    kernels::fill_const_f16(out.low_res.as<__half>(), 288 * 288, __float2half_rn(-1024.f), stream);
  }
  kernels::bilinear_resize_f16(out.low_res.as<__half>(), out.high_res.as<__half>(), 1, 288, 288, 1008, 1008, false,
                                stream);
}

}  // namespace tela::models::sam3
