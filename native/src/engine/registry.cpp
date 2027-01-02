#include "engine/engine_internal.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/h3/pipeline.h"
#include "models/ideogram4/pipeline.h"
#include "models/magi2/pipeline.h"
#include "models/krea2/pipeline.h"
#include "models/moss_image/pipeline.h"
#include "models/qwen_image21/pipeline.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/relayvsr/pipeline.h"
#include "models/seedvr2/pipeline.h"

#include <format>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::engine {

DecodeSummary decode_latents(const DecodeBuild& req) {
  if (req.inputs.empty())
    throw ValidationError("decode: at least one latent .safetensors input is required", "inputs");
  if (req.output.empty())
    throw ValidationError("decode: -o <output> is required", "output");

  const DecodeProbe probe = probe_decode_segments(req.inputs, detail::builtin_families(), true, true);
  if (!probe.family || !probe.family->decode_latents) {
    throw ValidationError(std::format("decode: model family '{}' does not support `tela decode`", probe.family_name),
                          "family");
  }
  return probe.family->decode_latents(req);
}

namespace detail {

std::span<const Family> builtin_families() {
  static const Family k_families[] = {
      models::h3::family(),
      models::seedvr2::family(),
      models::relayvsr::family(),
      models::ideogram4::family(),
      models::magi2::family(),
      models::krea2::family(),
      models::moss_image::family(),
      models::qwen_image21::family(),
  };
  return k_families;
}

namespace {

struct EncoderQuantizer {
  bool (*matches)(const checkpoint::Meta& meta) = nullptr;
  void (*run)(const Options& opts, const std::filesystem::path& out_path, cudaStream_t stream,
              tela_progress_fn fn, void* ctx) = nullptr;
};

bool matches_qwen3vl(const checkpoint::Meta& meta) {
  const Safetensors* st = checkpoint::as_safetensors(meta);
  return st != nullptr && text_encoder::is_qwen3vl_checkpoint(*st);
}

void quantize_qwen3vl(const Options& opts, const std::filesystem::path& out_path, cudaStream_t stream,
                      tela_progress_fn, void*) {
  if (opts.quantize_format != linear::Format::int4 && opts.quantize_format != linear::Format::nvfp4)
    throw std::runtime_error("tela quantize: Qwen-VL text encoder supports --format int4 or --format nvfp4");
  if (!opts.loras.empty())
    throw std::runtime_error("tela quantize: --lora is not supported for Qwen-VL text encoders");
  if (opts.quantize_format == linear::Format::nvfp4) {
    const int hadamard = opts.is_nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
    text_encoder::export_nvfp4(opts.checkpoint, out_path, stream, hadamard, true);
  } else {
    text_encoder::W4A8ExportOptions w4a8_opts;
    w4a8_opts.act_scales = opts.act_scales;
    w4a8_opts.hessians_dir = opts.hessians;
    text_encoder::export_w4a8(opts.checkpoint, out_path, stream, w4a8_opts);
  }
}

}  // namespace

bool try_quantize_encoder(const Options& opts, const std::filesystem::path& out_path,
                          cudaStream_t stream, tela_progress_fn fn, void* ctx) {
  static constexpr EncoderQuantizer k_encoders[] = {
      {&matches_qwen3vl, &quantize_qwen3vl},
  };
  const checkpoint::Meta meta = checkpoint::probe(opts.checkpoint);
  for (const EncoderQuantizer& eq : k_encoders) {
    if (eq.matches && eq.matches(meta)) {
      eq.run(opts, out_path, stream, fn, ctx);
      return true;
    }
  }
  return false;
}

}
}
