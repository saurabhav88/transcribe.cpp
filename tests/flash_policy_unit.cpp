// flash_policy_unit.cpp - which opened devices get flash attention by default.
#include <cstdio>

#include "transcribe-flash-policy.h"

static int failures = 0;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                  \
        }                                                                \
    } while (0)

int main() {
    using transcribe::flash::default_on;

    // Intel graphics, integrated and discrete, as Vulkan names them: off.
    CHECK(!default_on(true, "Intel(R) UHD Graphics 770"));
    CHECK(!default_on(true, "Intel(R) Iris(R) Xe Graphics"));
    CHECK(!default_on(true, "Intel(R) Arc(TM) A770 Graphics"));
    CHECK(!default_on(true, "INTEL GRAPHICS"));

    // AMD graphics, not yet run on one: off.
    CHECK(!default_on(true, "AMD Radeon RX 7800 XT"));
    CHECK(!default_on(true, "AMD Radeon(TM) 780M"));
    CHECK(!default_on(true, "Radeon RX 580 Series"));

    // Other graphics: on.
    CHECK(default_on(true, "NVIDIA GeForce RTX 4090"));
    CHECK(default_on(true, "Apple M5 Max"));

    // The processor keeps flash whatever it is called.
    CHECK(default_on(false, "Intel(R) Core(TM) i9-13900K"));

    // A device with no description is not known to be Intel.
    CHECK(default_on(true, nullptr));
    CHECK(default_on(true, ""));

    return failures == 0 ? 0 : 1;
}
