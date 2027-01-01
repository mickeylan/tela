#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::models::sam3::kernels {

void add_f16(const __half* a, const __half* b, __half* y, long long n, cudaStream_t stream);
void add_f32(const float* a, const float* b, float* y, long long n, cudaStream_t stream);
void add_inplace_f16(__half* a, const __half* b, long long n, cudaStream_t stream);
void relu_inplace_f16(__half* x, long long n, cudaStream_t stream);
void gelu_inplace_f16(__half* x, long long n, cudaStream_t stream);
void gelu_inplace_f32(float* x, long long n, cudaStream_t stream);
void sigmoid_f16(const __half* x, __half* y, long long n, cudaStream_t stream);
void cast_f32_to_f16(const float* x, __half* y, long long n, cudaStream_t stream);

void layer_norm_f16(const __half* x, const __half* w, const __half* b, __half* y, int rows, int cols, float eps,
                    cudaStream_t stream);
void layer_norm_f32(const float* x, const float* w, const float* b, float* y, int rows, int cols, float eps,
                    cudaStream_t stream);
void group_norm_f16(const __half* x, const __half* w, const __half* b, __half* y, int H, int W, int C, int groups,
                    float eps, cudaStream_t stream);

void patch_im2col_f16(const __half* frame_chw, __half* col, cudaStream_t stream);
void vit_add_pos_f16(__half* x, const __half* pos_embed, cudaStream_t stream);
void im2col3x3_chunk_f16(const __half* x, __half* col, int H, int W, int C, int row0, int rows,
                         cudaStream_t stream);
void conv_transpose_scatter_f16(const __half* yk, __half* out, const __half* bias, int H, int W, int Cout,
                                cudaStream_t stream);
void conv2d_k2s2_f16(const __half* x, const __half* w, const __half* b, __half* y, int H, int W, int Cin, int Cout,
                     cudaStream_t stream);

void nearest_up2_f16(const __half* x, __half* y, int H, int W, int C, cudaStream_t stream);
void bilinear_resize_f16(const __half* x, __half* y, int C, int Hin, int Win, int Hout, int Wout, bool channel_last,
                         cudaStream_t stream);
void bilinear_resize_antialias_f16(const __half* x, __half* y, int C, int Hin, int Win, int Hout, int Wout,
                                   bool channel_last, cudaStream_t stream);
void resize_rgb_f32_to_chw_f16(const float* rgb, int src_h, int src_w, int x0, int y0, int crop_w, int crop_h,
                               __half* out_chw, int out_h, int out_w, cudaStream_t stream);

void flux_rope_f16(__half* qkv, int rows, int mode, cudaStream_t stream);
void window_gather_f16(const __half* x, __half* y, int C, cudaStream_t stream);
void window_scatter_add_f16(const __half* win, __half* dst, int C, cudaStream_t stream);

void attn_f16(const __half* q, const __half* k, const __half* v, __half* out, int q_rows, int kv_rows, int heads,
              int head_dim, const __half* bias, const std::int32_t* key_mask, cudaStream_t stream);
void attn_f32_clip(const float* q, const float* k, const float* v, float* out, int rows, int heads, int head_dim,
                   const std::int32_t* key_mask, cudaStream_t stream);

void box_roi_f16(const __half* img, const float* boxes, __half* out, int count, cudaStream_t stream);
void position_embedding_sine_f16(int H, int W, __half* out, cudaStream_t stream);
void dense_pe_random_f16(int H, int W, const __half* matrix, __half* out, cudaStream_t stream);
void point_pe_f16(const __half* coords, const __half* matrix, __half* out, int n, float img_w, float img_h,
                  cudaStream_t stream);
void add_broadcast_row_f16(const __half* x, const __half* row, __half* y, int rows, int cols, cudaStream_t stream);
void fill_rows_f16(const __half* row, __half* y, int rows, int cols, cudaStream_t stream);
void fill_const_f16(__half* y, long long n, __half value, cudaStream_t stream);
void u8_to_f32_div(const std::uint8_t* x, float* y, long long n, float divisor, cudaStream_t stream);
void gen_sineembed_ref_f16(const __half* ref_points, __half* out, int queries, cudaStream_t stream);
void gaussian_mlp_hidden_f16(const __half* in, const __half* w0, const __half* b0, __half* out, int rows,
                             int hidden, cudaStream_t stream);
void box_rpb_delta_inputs_f16(const __half* ref_points, __half* dx_in, __half* dy_in, int queries, int H, int W,
                              cudaStream_t stream);
void box_rpb_combine_f16(const __half* rpb_x, const __half* rpb_y, __half* bias, cudaStream_t stream);
void inverse_sigmoid_add_bbox_f16(const __half* ref, const __half* delta, __half* out, int queries,
                                  cudaStream_t stream);
void boxes_cxcywh_to_xyxy_scale_f16(const __half* boxes, __half* out, int queries, int ow, int oh,
                                    cudaStream_t stream);
void masked_mean_f16(const __half* x, const std::int32_t* mask, __half* out, int rows, int cols,
                     cudaStream_t stream);
void matvec_scale_clamp_f16(const __half* x, const __half* v, __half* out, int rows, int cols, float scale,
                            cudaStream_t stream);
void clip_token_embed_f32(const float* table, const float* pos, const std::int32_t* ids, float* out,
                          cudaStream_t stream);

}  // namespace tela::models::sam3::kernels
