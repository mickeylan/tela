#pragma once

#include "core/safetensors.h"

#include <string>

namespace tela::models::moss_image {

void validate_dit(const Safetensors& st);
void validate_text_encoder(const Safetensors& st);
void validate_vae(const Safetensors& st);

[[noreturn]] void throw_schema_error(const Safetensors& st, const std::string& message);

}  // namespace tela::models::moss_image
