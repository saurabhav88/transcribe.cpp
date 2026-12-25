// Which try is kept when no temperature passed (no model file).
#include <cstdio>
#include <vector>

#include "arch/whisper/fallback_pick.h"

using transcribe::whisper::FailedTry;
using transcribe::whisper::pick_failed_try;

static int failures = 0;

static void check(const char * name, const std::vector<FailedTry> & tries, size_t expected) {
    const size_t got = pick_failed_try(tries);
    if (got != expected) {
        std::fprintf(stderr, "FAIL %s: got %zu, expected %zu\n", name, got, expected);
        ++failures;
    }
}

int main() {
    // The values are one short quiet take: the hottest try was long babble.
    check("the surest, not the last", { { false, -1.3f }, { false, -1.2f }, { false, -3.1f } }, 1);
    check("a repeating try is passed over", { { false, -1.4f }, { true, -0.2f }, { false, -1.1f } }, 2);
    check("the first of two equals", { { false, -1.0f }, { false, -1.0f } }, 0);
    check("all repeating: the first", { { true, -2.0f }, { true, -0.1f } }, 0);
    check("one try", { { false, -5.0f } }, 0);
    check("a lone try that repeats", { { true, -5.0f } }, 0);
    return failures == 0 ? 0 : 1;
}
