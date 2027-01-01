#include "models/sam3/sam3_common.h"

#include "models/sam3/kernels/sam3_kernels.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace tela::models::sam3 {

__half* TensorStore::alloc_f16(std::size_t count) {
  auto b = std::make_unique<DevBuf>(count * sizeof(__half));
  __half* p = b->as<__half>();
  keep.push_back(std::move(b));
  return p;
}

float* TensorStore::alloc_f32(std::size_t count) {
  auto b = std::make_unique<DevBuf>(count * sizeof(float));
  float* p = b->as<float>();
  keep.push_back(std::move(b));
  return p;
}

__half* TensorStore::load_f16(const Safetensors& st, const std::string& name,
                              std::initializer_list<std::int64_t> shape) {
  const TensorView& v = expect_tensor(st, name, Dtype::f16, shape);
  std::size_t count = 1;
  for (std::int64_t d : shape) count *= std::size_t(d);
  if (v.bytes < count * 2) throw std::runtime_error("sam3: tensor too small: " + name);
  __half* dev = alloc_f16(count);
  uploader.upload(dev, st.slice(v), nullptr);
  return dev;
}

float* TensorStore::load_f32(const Safetensors& st, const std::string& name,
                             std::initializer_list<std::int64_t> shape) {
  const TensorView& v = expect_tensor(st, name, Dtype::f16, shape);
  std::size_t count = 1;
  for (std::int64_t d : shape) count *= std::size_t(d);
  if (v.bytes < count * 2) throw std::runtime_error("sam3: tensor too small: " + name);
  float* dev = alloc_f32(count);
  std::vector<float> host(count);
  std::vector<std::uint16_t> bits(count);
  read_f16_bits_into(st, name, bits.data(), count);
  for (std::size_t i = 0; i < count; ++i) {
    __half h;
    std::memcpy(&h, &bits[i], sizeof(h));
    host[i] = __half2float(h);
  }
  uploader.upload(dev, host.data(), count * sizeof(float), nullptr);
  return dev;
}

__half* TensorStore::load_transpose2x2_packed(const Safetensors& st, const std::string& name, int cin,
                                               int cout) {
  const TensorView& v = st.at(name);
  const std::int64_t expect0 = cin, expect1 = cout;
  if (v.dtype != Dtype::f16 || v.shape.size() != 4 || v.shape[0] != expect0 || v.shape[1] != expect1 ||
      v.shape[2] != 2 || v.shape[3] != 2) {
    throw std::runtime_error("sam3: unexpected transpose weight shape: " + name);
  }
  const std::size_t count = std::size_t(cin) * cout * 4;
  std::vector<std::uint16_t> src(count);
  read_f16_bits_into(st, name, src.data(), count);
  std::vector<std::uint16_t> dst(count);
  for (int ci = 0; ci < cin; ++ci) {
    for (int co = 0; co < cout; ++co) {
      for (int k = 0; k < 4; ++k) {
        const std::size_t s = ((std::size_t(ci) * cout + co) * 4) + k;
        const std::size_t d = ((std::size_t(k) * cout + co) * cin) + ci;
        dst[d] = src[s];
      }
    }
  }
  __half* dev = alloc_f16(count);
  uploader.upload(dev, dst.data(), count * sizeof(std::uint16_t), nullptr);
  return dev;
}

namespace {

LinearH load_linear(const Safetensors& st, TensorStore& S, const std::string& prefix, int out, int in,
                    std::initializer_list<std::int64_t> wshape) {
  LinearH l;
  l.w = S.load_f16(st, prefix + ".weight", wshape);
  l.b = S.load_f16(st, prefix + ".bias", {out});
  l.out = out;
  l.in = in;
  return l;
}

LinearH load_linear_flat(const Safetensors& st, TensorStore& S, const std::string& prefix, int out, int in,
                         std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3) {
  LinearH l;
  l.w = S.load_f16(st, prefix + ".weight", {d0, d1, d2, d3});
  l.b = S.load_f16(st, prefix + ".bias", {out});
  l.out = out;
  l.in = in;
  return l;
}

NormW load_norm(const Safetensors& st, TensorStore& S, const std::string& prefix, int dim) {
  NormW n;
  n.w = S.load_f16(st, prefix + ".weight", {dim});
  n.b = S.load_f16(st, prefix + ".bias", {dim});
  return n;
}

MhaW load_split_mha(const Safetensors& st, TensorStore& S, const std::string& prefix, int d) {
  MhaW m;
  const __half* inw = S.load_f16(st, prefix + ".in_proj_weight", {3 * d, d});
  const __half* inb = S.load_f16(st, prefix + ".in_proj_bias", {3 * d});
  m.q = LinearH{inw, inb, d, d};
  m.k = LinearH{inw + std::size_t(d) * d, inb + d, d, d};
  m.v = LinearH{inw + std::size_t(2) * d * d, inb + 2 * d, d, d};
  m.out = load_linear(st, S, prefix + ".out_proj", d, d, {d, d});
  m.heads = 8;
  return m;
}

MhaW load_separate_mha(const Safetensors& st, TensorStore& S, const std::string& prefix, int out_dim, int in_dim,
                       int d_out, int d_in) {
  MhaW m;
  m.q = load_linear(st, S, prefix + ".q_proj", out_dim, in_dim, {out_dim, in_dim});
  m.k = load_linear(st, S, prefix + ".k_proj", out_dim, in_dim, {out_dim, in_dim});
  m.v = load_linear(st, S, prefix + ".v_proj", out_dim, in_dim, {out_dim, in_dim});
  m.out = load_linear(st, S, prefix + ".out_proj", in_dim, out_dim, {in_dim, out_dim});
  (void)d_out;
  (void)d_in;
  m.heads = 8;
  return m;
}

FpnW load_fpn(const Safetensors& st, TensorStore& S, const std::string& base) {
  FpnW f;
  // scale 4x index 0
  {
    FpnScaleW& s = f.scales[0];
    s.has_dconv0 = s.has_dconv1 = true;
    s.dconv0.w = S.load_transpose2x2_packed(st, base + ".0.dconv_2x2_0.weight", 1024, 512);
    s.dconv0.b = S.load_f16(st, base + ".0.dconv_2x2_0.bias", {512});
    s.dconv0.out = 4 * 512;
    s.dconv0.in = 1024;
    s.dconv1.w = S.load_transpose2x2_packed(st, base + ".0.dconv_2x2_1.weight", 512, 256);
    s.dconv1.b = S.load_f16(st, base + ".0.dconv_2x2_1.bias", {256});
    s.dconv1.out = 4 * 256;
    s.dconv1.in = 512;
    s.conv1 = load_linear_flat(st, S, base + ".0.conv_1x1", 256, 256, 256, 256, 1, 1);
    s.conv3 = load_linear_flat(st, S, base + ".0.conv_3x3", 256, 256, 256, 256, 3, 3);
  }
  // scale 2x index 1
  {
    FpnScaleW& s = f.scales[1];
    s.has_dconv0 = true;
    s.dconv0.w = S.load_transpose2x2_packed(st, base + ".1.dconv_2x2.weight", 1024, 512);
    s.dconv0.b = S.load_f16(st, base + ".1.dconv_2x2.bias", {512});
    s.dconv0.out = 4 * 512;
    s.dconv0.in = 1024;
    s.conv1 = load_linear_flat(st, S, base + ".1.conv_1x1", 256, 512, 256, 512, 1, 1);
    s.conv3 = load_linear_flat(st, S, base + ".1.conv_3x3", 256, 256, 256, 256, 3, 3);
  }
  // scale 1x index 2
  {
    FpnScaleW& s = f.scales[2];
    s.conv1 = load_linear_flat(st, S, base + ".2.conv_1x1", 256, 1024, 256, 1024, 1, 1);
    s.conv3 = load_linear_flat(st, S, base + ".2.conv_3x3", 256, 256, 256, 256, 3, 3);
  }
  return f;
}

}  // namespace

void load_sam3_weights(const std::filesystem::path& path, Sam3Weights& w) {
  Safetensors st{path};
  TensorStore& S = w.store;

  // CLIP F32 weights.
  {
    const std::string p = "detector.backbone.language_backbone.encoder.";
    ClipW& c = w.clip;
    c.token_embed = S.load_f32(st, p + "token_embedding.weight", {49408, 1024});
    c.pos_embed = S.load_f32(st, p + "positional_embedding", {32, 1024});
    c.lnf_w = S.load_f32(st, p + "ln_final.weight", {1024});
    c.lnf_b = S.load_f32(st, p + "ln_final.bias", {1024});
    for (int i = 0; i < 24; ++i) {
      const std::string lp = p + "transformer.resblocks." + std::to_string(i) + ".";
      ClipLayerW& l = c.layers[i];
      l.ln1_w = S.load_f32(st, lp + "ln_1.weight", {1024});
      l.ln1_b = S.load_f32(st, lp + "ln_1.bias", {1024});
      l.ln2_w = S.load_f32(st, lp + "ln_2.weight", {1024});
      l.ln2_b = S.load_f32(st, lp + "ln_2.bias", {1024});
      l.qkv_w = S.load_f32(st, lp + "attn.in_proj_weight", {3072, 1024});
      l.qkv_b = S.load_f32(st, lp + "attn.in_proj_bias", {3072});
      l.out_w = S.load_f32(st, lp + "attn.out_proj.weight", {1024, 1024});
      l.out_b = S.load_f32(st, lp + "attn.out_proj.bias", {1024});
      l.fc1_w = S.load_f32(st, lp + "mlp.c_fc.weight", {4096, 1024});
      l.fc1_b = S.load_f32(st, lp + "mlp.c_fc.bias", {4096});
      l.fc2_w = S.load_f32(st, lp + "mlp.c_proj.weight", {1024, 4096});
      l.fc2_b = S.load_f32(st, lp + "mlp.c_proj.bias", {1024});
    }
    c.resizer_w = S.load_f16(st, "detector.backbone.language_backbone.resizer.weight", {256, 1024});
    c.resizer_b = S.load_f16(st, "detector.backbone.language_backbone.resizer.bias", {256});
  }

  // ViTDet trunk.
  {
    const std::string p = "detector.backbone.vision_backbone.trunk.";
    VitW& v = w.vit;
    v.patch_w = S.load_f16(st, p + "patch_embed.proj.weight", {1024, 3, 14, 14});
    v.pos_embed = S.load_f16(st, p + "pos_embed", {1, 577, 1024});
    v.ln_pre = load_norm(st, S, p + "ln_pre", 1024);
    for (int i = 0; i < 32; ++i) {
      const std::string bp = p + "blocks." + std::to_string(i) + ".";
      VitBlockW& b = v.blocks[i];
      b.norm1 = load_norm(st, S, bp + "norm1", 1024);
      b.norm2 = load_norm(st, S, bp + "norm2", 1024);
      b.qkv = load_linear(st, S, bp + "attn.qkv", 3072, 1024, {3072, 1024});
      b.proj = load_linear(st, S, bp + "attn.proj", 1024, 1024, {1024, 1024});
      b.fc1 = load_linear(st, S, bp + "mlp.fc1", 4736, 1024, {4736, 1024});
      b.fc2 = load_linear(st, S, bp + "mlp.fc2", 1024, 4736, {1024, 4736});
    }
  }

  // FPNs.
  w.fpn_det = load_fpn(st, S, "detector.backbone.vision_backbone.convs");
  w.fpn_int = load_fpn(st, S, "detector.backbone.vision_backbone.interactive_convs");

  // Detector encoder.
  {
    const std::string p = "detector.transformer.encoder.layers.";
    for (int i = 0; i < 6; ++i) {
      const std::string lp = p + std::to_string(i) + ".";
      EncLayerW& l = w.enc[i];
      l.self = load_split_mha(st, S, lp + "self_attn", 256);
      l.cross = load_split_mha(st, S, lp + "cross_attn_image", 256);
      l.fc1 = load_linear(st, S, lp + "linear1", 2048, 256, {2048, 256});
      l.fc2 = load_linear(st, S, lp + "linear2", 256, 2048, {256, 2048});
      l.n1 = load_norm(st, S, lp + "norm1", 256);
      l.n2 = load_norm(st, S, lp + "norm2", 256);
      l.n3 = load_norm(st, S, lp + "norm3", 256);
    }
  }

  // Detector decoder.
  {
    const std::string p = "detector.transformer.decoder.";
    DecoderW& d = w.dec;
    for (int i = 0; i < 6; ++i) {
      const std::string lp = p + "layers." + std::to_string(i) + ".";
      DecLayerW& l = d.layers[i];
      l.self = load_split_mha(st, S, lp + "self_attn", 256);
      l.cross = load_split_mha(st, S, lp + "cross_attn", 256);
      l.ca_text = load_split_mha(st, S, lp + "ca_text", 256);
      l.fc1 = load_linear(st, S, lp + "linear1", 2048, 256, {2048, 256});
      l.fc2 = load_linear(st, S, lp + "linear2", 256, 2048, {256, 2048});
      l.n1 = load_norm(st, S, lp + "norm1", 256);
      l.n2 = load_norm(st, S, lp + "norm2", 256);
      l.n3 = load_norm(st, S, lp + "norm3", 256);
      l.catext = load_norm(st, S, lp + "catext_norm", 256);
    }
    d.norm = load_norm(st, S, p + "norm", 256);
    d.query_embed = S.load_f16(st, p + "query_embed.weight", {200, 256});
    d.reference_points = S.load_f16(st, p + "reference_points.weight", {200, 4});
    d.presence_token = S.load_f16(st, p + "presence_token.weight", {1, 256});
    d.ref_head0 = load_linear(st, S, p + "ref_point_head.layers.0", 256, 512, {256, 512});
    d.ref_head1 = load_linear(st, S, p + "ref_point_head.layers.1", 256, 256, {256, 256});
    d.bbox0 = load_linear(st, S, p + "bbox_embed.layers.0", 256, 256, {256, 256});
    d.bbox1 = load_linear(st, S, p + "bbox_embed.layers.1", 256, 256, {256, 256});
    d.bbox2 = load_linear(st, S, p + "bbox_embed.layers.2", 4, 256, {4, 256});
    d.rpbx0 = load_linear(st, S, p + "boxRPB_embed_x.layers.0", 256, 2, {256, 2});
    d.rpbx1 = load_linear(st, S, p + "boxRPB_embed_x.layers.1", 8, 256, {8, 256});
    d.rpby0 = load_linear(st, S, p + "boxRPB_embed_y.layers.0", 256, 2, {256, 2});
    d.rpby1 = load_linear(st, S, p + "boxRPB_embed_y.layers.1", 8, 256, {8, 256});
  }

  // Segmentation head.
  {
    const std::string p = "detector.segmentation_head.";
    SegW& s = w.seg;
    s.cross_norm = load_norm(st, S, p + "cross_attn_norm", 256);
    s.cross_prompt = load_split_mha(st, S, p + "cross_attend_prompt", 256);
    s.conv0 = load_linear_flat(st, S, p + "pixel_decoder.conv_layers.0", 256, 256, 256, 256, 3, 3);
    s.conv1 = load_linear_flat(st, S, p + "pixel_decoder.conv_layers.1", 256, 256, 256, 256, 3, 3);
    s.norm0 = load_norm(st, S, p + "pixel_decoder.norms.0", 256);
    s.norm1 = load_norm(st, S, p + "pixel_decoder.norms.1", 256);
    s.instance = load_linear_flat(st, S, p + "instance_seg_head", 256, 256, 256, 256, 1, 1);
    s.mask0 = load_linear(st, S, p + "mask_predictor.mask_embed.layers.0", 256, 256, {256, 256});
    s.mask1 = load_linear(st, S, p + "mask_predictor.mask_embed.layers.1", 256, 256, {256, 256});
    s.mask2 = load_linear(st, S, p + "mask_predictor.mask_embed.layers.2", 256, 256, {256, 256});
  }

  // Scoring.
  {
    const std::string p = "detector.dot_prod_scoring.";
    ScoreW& s = w.score;
    s.hs_proj = load_linear(st, S, p + "hs_proj", 256, 256, {256, 256});
    s.prompt_proj = load_linear(st, S, p + "prompt_proj", 256, 256, {256, 256});
    s.pml0 = load_linear(st, S, p + "prompt_mlp.layers.0", 2048, 256, {2048, 256});
    s.pml1 = load_linear(st, S, p + "prompt_mlp.layers.1", 256, 2048, {256, 2048});
    s.out_norm = load_norm(st, S, p + "prompt_mlp.out_norm", 256);
  }

  // Geometry encoder.
  {
    const std::string p = "detector.geometry_encoder.";
    GeoW& g = w.geo;
    g.norm = load_norm(st, S, p + "norm", 256);
    g.img_pre_norm = load_norm(st, S, p + "img_pre_norm", 256);
    g.encode_norm = load_norm(st, S, p + "encode_norm", 256);
    g.final_proj = load_linear(st, S, p + "final_proj", 256, 256, {256, 256});
    g.cls_embed = S.load_f16(st, p + "cls_embed.weight", {1, 256});
    g.label_embed = S.load_f16(st, p + "label_embed.weight", {2, 256});
    g.box_direct = load_linear(st, S, p + "boxes_direct_project", 256, 4, {256, 4});
    g.box_pool = load_linear(st, S, p + "boxes_pool_project", 256, 256 * 49, {256, 256, 7, 7});
    g.box_pos = load_linear(st, S, p + "boxes_pos_enc_project", 256, 258, {256, 258});
    for (int i = 0; i < 3; ++i) {
      const std::string lp = p + "encode." + std::to_string(i) + ".";
      GeoEncW& l = g.layers[i];
      l.self = load_split_mha(st, S, lp + "self_attn", 256);
      l.cross = load_split_mha(st, S, lp + "cross_attn_image", 256);
      l.fc1 = load_linear(st, S, lp + "linear1", 2048, 256, {2048, 256});
      l.fc2 = load_linear(st, S, lp + "linear2", 256, 2048, {256, 2048});
      l.n1 = load_norm(st, S, lp + "norm1", 256);
      l.n2 = load_norm(st, S, lp + "norm2", 256);
      l.n3 = load_norm(st, S, lp + "norm3", 256);
    }
  }

  {
    const std::string pp = "tracker.model.interactive_sam_prompt_encoder.";
    PromptEncW& pe = w.prompt;
    pe.gaussian_matrix = S.load_f16(st, pp + "pe_layer.positional_encoding_gaussian_matrix", {2, 128});
    for (int i = 0; i < 4; ++i) {
      pe.point_embed[i] = S.load_f16(st, pp + "point_embeddings." + std::to_string(i) + ".weight", {1, 256});
    }
    pe.not_a_point_embed = S.load_f16(st, pp + "not_a_point_embed.weight", {1, 256});
    pe.no_mask_embed = S.load_f16(st, pp + "no_mask_embed.weight", {1, 256});
    pe.mask_down_0_w = S.load_f16(st, pp + "mask_downscaling.0.weight", {4, 1, 2, 2});
    pe.mask_down_0_b = S.load_f16(st, pp + "mask_downscaling.0.bias", {4});
    pe.md1_w = S.load_f16(st, pp + "mask_downscaling.1.weight", {4});
    pe.md1_b = S.load_f16(st, pp + "mask_downscaling.1.bias", {4});
    pe.mask_down_3_w = S.load_f16(st, pp + "mask_downscaling.3.weight", {16, 4, 2, 2});
    pe.mask_down_3_b = S.load_f16(st, pp + "mask_downscaling.3.bias", {16});
    pe.md4_w = S.load_f16(st, pp + "mask_downscaling.4.weight", {16});
    pe.md4_b = S.load_f16(st, pp + "mask_downscaling.4.bias", {16});
    pe.mask_down_6 = load_linear_flat(st, S, pp + "mask_downscaling.6", 256, 16, 256, 16, 1, 1);
    pe.no_mem_embed = S.load_f16(st, "tracker.model.interactivity_no_mem_embed", {1, 1, 256});

    const std::string dp = "tracker.model.interactive_sam_mask_decoder.";
    SamMaskDecoderW& d = w.sam;
    d.obj_score_token = S.load_f16(st, dp + "obj_score_token.weight", {1, 256});
    d.iou_token = S.load_f16(st, dp + "iou_token.weight", {1, 256});
    d.mask_tokens = S.load_f16(st, dp + "mask_tokens.weight", {4, 256});
    d.conv_s0 = load_linear_flat(st, S, dp + "conv_s0", 32, 256, 32, 256, 1, 1);
    d.conv_s1 = load_linear_flat(st, S, dp + "conv_s1", 64, 256, 64, 256, 1, 1);
    d.dc1.w = S.load_transpose2x2_packed(st, dp + "output_upscaling.0.weight", 256, 64);
    d.dc1.b = S.load_f16(st, dp + "output_upscaling.0.bias", {64});
    d.dc1.out = 4 * 64;
    d.dc1.in = 256;
    d.ln1_w = S.load_f16(st, dp + "output_upscaling.1.weight", {64});
    d.ln1_b = S.load_f16(st, dp + "output_upscaling.1.bias", {64});
    d.dc2.w = S.load_transpose2x2_packed(st, dp + "output_upscaling.3.weight", 64, 32);
    d.dc2.b = S.load_f16(st, dp + "output_upscaling.3.bias", {32});
    d.dc2.out = 4 * 32;
    d.dc2.in = 64;
    for (int i = 0; i < 4; ++i) {
      const std::string hp = dp + "output_hypernetworks_mlps." + std::to_string(i) + ".layers.";
      d.hyper[i][0] = load_linear(st, S, hp + "0", 256, 256, {256, 256});
      d.hyper[i][1] = load_linear(st, S, hp + "1", 256, 256, {256, 256});
      d.hyper[i][2] = load_linear(st, S, hp + "2", 32, 256, {32, 256});
    }
    for (int i = 0; i < 3; ++i) {
      const std::string iop = dp + "iou_prediction_head.layers." + std::to_string(i);
      d.iou_head[i] = load_linear(st, S, iop, i < 2 ? 256 : 4, i == 0 ? 256 : 256,
                                  i < 2 ? std::initializer_list<std::int64_t>{256, 256}
                                        : std::initializer_list<std::int64_t>{4, 256});
      const std::string oop = dp + "pred_obj_score_head.layers." + std::to_string(i);
      d.obj_head[i] = load_linear(st, S, oop, i < 2 ? 256 : 1, 256,
                                  i < 2 ? std::initializer_list<std::int64_t>{256, 256}
                                        : std::initializer_list<std::int64_t>{1, 256});
    }
    for (int i = 0; i < 2; ++i) {
      const std::string lp = dp + "transformer.layers." + std::to_string(i) + ".";
      SamDecoderLayerW& l = d.layers[i];
      l.self = load_separate_mha(st, S, lp + "self_attn", 256, 256, 256, 256);
      l.token_to_image = load_separate_mha(st, S, lp + "cross_attn_token_to_image", 128, 256, 128, 256);
      l.image_to_token = load_separate_mha(st, S, lp + "cross_attn_image_to_token", 128, 256, 128, 256);
      l.mlp1 = load_linear(st, S, lp + "mlp.lin1", 2048, 256, {2048, 256});
      l.mlp2 = load_linear(st, S, lp + "mlp.lin2", 256, 2048, {256, 2048});
      l.n1 = load_norm(st, S, lp + "norm1", 256);
      l.n2 = load_norm(st, S, lp + "norm2", 256);
      l.n3 = load_norm(st, S, lp + "norm3", 256);
      l.n4 = load_norm(st, S, lp + "norm4", 256);
    }
    d.final_attn = load_separate_mha(st, S, dp + "transformer.final_attn_token_to_image", 128, 256, 128, 256);
    d.norm_final = load_norm(st, S, dp + "transformer.norm_final_attn", 256);
  }
  gpu::sync_setup(nullptr);
  S.uploader.release_staging();
}

void linear_f16(const LinearH& lin, const __half* x, __half* y, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  linear::DenseGemm g{};
  g.w = lin.w;
  g.x = x;
  g.y = y;
  g.bias = lin.b;
  g.m = rows;
  g.n = lin.out;
  g.k = lin.in;
  g.ab_type = CUDA_R_16F;
  g.cd_type = CUDA_R_16F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = true;
  linear::dense_gemm(g, stream);
}

void linear_f32(const float* w, const float* b, const float* x, float* y, int rows, int in, int out,
                cudaStream_t stream) {
  if (rows <= 0) return;
  linear::DenseGemm g{};
  g.w = w;
  g.x = x;
  g.y = y;
  g.bias = b;
  g.m = rows;
  g.n = out;
  g.k = in;
  g.ab_type = CUDA_R_32F;
  g.cd_type = CUDA_R_32F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = true;
  linear::dense_gemm(g, stream);
}

void mha_f16(const MhaW& w, const __half* q_in, const __half* k_in, const __half* v_in, int q_rows, int kv_rows,
             const __half* bias, const std::int32_t* key_mask, __half* out, Arena& arena, cudaStream_t stream) {
  const int internal = w.q.out;
  const int head_dim = internal / w.heads;
  const int q_rows_alloc = std::max(q_rows, kv_rows);
  (void)q_rows_alloc;
  __half* q = arena.alloc<__half>(std::size_t(q_rows) * internal);
  __half* k = arena.alloc<__half>(std::size_t(kv_rows) * internal);
  __half* v = arena.alloc<__half>(std::size_t(kv_rows) * internal);
  __half* attn = arena.alloc<__half>(std::size_t(q_rows) * internal);
  linear_f16(w.q, q_in, q, q_rows, stream);
  linear_f16(w.k, k_in, k, kv_rows, stream);
  linear_f16(w.v, v_in, v, kv_rows, stream);
  kernels::attn_f16(q, k, v, attn, q_rows, kv_rows, w.heads, head_dim, bias, key_mask, stream);
  linear_f16(w.out, attn, out, q_rows, stream);
}

void conv3x3_f16(const LinearH& w, const __half* x, __half* y, int H, int W, Arena& arena, cudaStream_t stream) {
  const int rows_total = H * W;
  const int k = w.in * 9;
  const int chunk = std::min(rows_total, 2048);
  __half* col = arena.alloc<__half>(std::size_t(chunk) * k);
  for (int row0 = 0; row0 < rows_total; row0 += chunk) {
    const int rows = std::min(chunk, rows_total - row0);
    kernels::im2col3x3_chunk_f16(x, col, H, W, w.in, row0, rows, stream);
    linear::DenseGemm g{};
    g.w = w.w;
    g.x = col;
    g.y = y + std::size_t(row0) * w.out;
    g.bias = w.b;
    g.m = rows;
    g.n = w.out;
    g.k = k;
    g.ab_type = CUDA_R_16F;
    g.cd_type = CUDA_R_16F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.trans_w = true;
    linear::dense_gemm(g, stream);
  }
}

void conv_transpose2x2_f16(const LinearH& w, const __half* x, __half* y, int H, int W, Arena& arena,
                           cudaStream_t stream) {
  const int rows = H * W;
  const int cout = w.out / 4;
  __half* yk = arena.alloc<__half>(std::size_t(rows) * w.out);
  linear::DenseGemm g{};
  g.w = w.w;
  g.x = x;
  g.y = yk;
  g.bias = nullptr;
  g.m = rows;
  g.n = w.out;
  g.k = w.in;
  g.ab_type = CUDA_R_16F;
  g.cd_type = CUDA_R_16F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = true;
  linear::dense_gemm(g, stream);
  kernels::conv_transpose_scatter_f16(yk, y, w.b, H, W, cout, stream);
}

void add_norm_f16(const __half* a, const __half* b, const NormW& ln, __half* out, int rows, int cols,
                  Arena& arena, cudaStream_t stream) {
  __half* sum = arena.alloc<__half>(std::size_t(rows) * cols);
  kernels::add_f16(a, b, sum, std::size_t(rows) * cols, stream);
  kernels::layer_norm_f16(sum, ln.w, ln.b, out, rows, cols, 1e-5f, stream);
}

}  // namespace tela::models::sam3
