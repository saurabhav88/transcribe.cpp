// transcribe-flash-policy.cpp - shared flash-attention policy helpers.
//
// See transcribe-flash-policy.h for rationale.

#include "transcribe-flash-policy.h"

#include <cctype>
#include <string>

#include "transcribe-env.h"

namespace transcribe::flash {

bool default_on(bool is_gpu, const char * device_description) {
    if (!is_gpu || device_description == nullptr) {
        return true;
    }
    std::string name(device_description);
    for (char & c : name) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (const char * off : { "intel", "amd", "radeon" }) {
        if (name.find(off) != std::string::npos) {
            return false;
        }
    }
    return true;
}

void apply_env_overrides(bool & encoder_use_flash, bool & decoder_use_flash) {
    if (transcribe::env::flag("TRANSCRIBE_NO_FLASH")) {
        encoder_use_flash = false;
        decoder_use_flash = false;
    }
    if (transcribe::env::flag("TRANSCRIBE_FORCE_FLASH")) {
        encoder_use_flash = true;
        decoder_use_flash = true;
    }
}

}  // namespace transcribe::flash
