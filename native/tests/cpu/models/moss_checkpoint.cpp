#include "common/test_support.h"

#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/moss_image/checkpoint.h"
#include "models/moss_image/options.h"

#include <cstdio>
#include <filesystem>
#include <string>

using namespace tela;

int main() {
  return check::run("moss_checkpoint", [] {
    const std::string root_env = os::env_var("TELA_MOSS_ASSETS");
    if (root_env.empty()) {
      std::printf("moss_checkpoint: skip (set TELA_MOSS_ASSETS to the models root)\n");
      return;
    }
    const std::filesystem::path root = root_env;
    const Safetensors dit(root / "diffusion_models/moss/moss_image_sft_int8_convrot.safetensors");
    models::moss_image::validate_dit(dit);
    const auto probed = models::moss_image::probe_model_spec(dit);
    TELA_CHECK(probed.has_value(), "MOSS DiT probe must identify the checkpoint");
    TELA_CHECK(probed->family == std::string("moss_image"), "MOSS DiT probe family");

    const Safetensors te(root / "text_encoders/moss/qwen3.5_9b_int8_convrot.safetensors");
    models::moss_image::validate_text_encoder(te);
    const Safetensors vae(root / "vae/moss/flux2-vae.safetensors");
    models::moss_image::validate_vae(vae);
    std::printf("moss_checkpoint ok\n");
  });
}
