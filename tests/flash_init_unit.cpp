// flash_init_unit.cpp - a Whisper session takes its flash attention setting
// from the device the model was opened on. Goes through init_context with every
// real device this machine has, and with a stand-in for Intel graphics so the
// "off" answer is exercised on machines that have none. Needs no model file.
#include <cstdio>
#include <cstdlib>

#include "arch/whisper/whisper.h"
#include "ggml-backend-impl.h"
#include "transcribe-arch.h"
#include "transcribe-flash-policy.h"
#include "transcribe.h"

namespace transcribe::whisper {
extern const transcribe::Arch arch;
}

static int failures = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

// A graphics device that answers only the two questions session setup may ask.
static void check_stand_in(const char * description, bool expected) {
    ggml_backend_device device{};
    device.iface.get_type = [](ggml_backend_dev_t) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    device.iface.get_description = [](ggml_backend_dev_t dev) {
        return static_cast<const char *>(dev->context);
    };
    device.context = const_cast<char *>(description);

    ggml_backend backend{};
    backend.device     = &device;
    backend.iface.free = [](ggml_backend_t) {};

    transcribe::whisper::WhisperModel model;
    model.arch                = &transcribe::whisper::arch;
    model.plan.primary        = &backend;
    model.plan.scheduler_list = { &backend };

    transcribe_session_params params;
    transcribe_session_params_init(&params);
    transcribe_session * session = nullptr;
    CHECK(transcribe::whisper::arch.init_context(&model, &params, &session) == TRANSCRIBE_OK);
    if (session == nullptr) {
        return;
    }
    const auto * whisper_session = static_cast<transcribe::whisper::WhisperSession *>(session);
    CHECK(whisper_session->encoder_use_flash == expected);
    CHECK(whisper_session->decoder_use_flash == expected);
    transcribe_session_free(session);
}

int main() {
    if (std::getenv("TRANSCRIBE_NO_FLASH") != nullptr || std::getenv("TRANSCRIBE_FORCE_FLASH") != nullptr) {
        std::fprintf(stderr, "flash_init_unit: an override is set in the environment; skipping.\n");
        return 77;
    }
    check_stand_in("Intel(R) Arc(TM) A770 Graphics", false);
    check_stand_in("AMD Radeon RX 7800 XT", false);
    check_stand_in("NVIDIA GeForce RTX 4090", true);

    int checked = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev  = ggml_backend_dev_get(i);
        const auto         type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;  // never the device a model is opened on
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            continue;
        }

        transcribe::whisper::WhisperModel model;
        model.arch                = &transcribe::whisper::arch;
        model.plan.primary        = backend;
        model.plan.scheduler_list = { backend };  // freed by the model

        transcribe_session_params params;
        transcribe_session_params_init(&params);
        transcribe_session * session = nullptr;
        CHECK(transcribe::whisper::arch.init_context(&model, &params, &session) == TRANSCRIBE_OK);
        if (session == nullptr) {
            continue;
        }
        const auto * whisper_session = static_cast<transcribe::whisper::WhisperSession *>(session);
        const bool   expected        = transcribe::flash::default_on(type != GGML_BACKEND_DEVICE_TYPE_CPU,
                                                                     ggml_backend_dev_description(dev));
        std::printf("%s: flash %s\n", ggml_backend_dev_description(dev),
                    whisper_session->decoder_use_flash ? "on" : "off");
        CHECK(whisper_session->encoder_use_flash == expected);
        CHECK(whisper_session->decoder_use_flash == expected);
        transcribe_session_free(session);
        ++checked;
    }
    CHECK(checked > 0);
    return failures == 0 ? 0 : 1;
}
