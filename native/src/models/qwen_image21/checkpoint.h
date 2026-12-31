#pragma once

#include "core/safetensors.h"

#include <string>

namespace tela::models::qwen_image21 {

void validate_dit(const Safetensors& st);
void validate_vae(const Safetensors& st);

[[noreturn]] void throw_schema_error(const Safetensors& st, const std::string& message);

}
