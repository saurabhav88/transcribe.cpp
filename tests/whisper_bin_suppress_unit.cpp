// Regression coverage for legacy Whisper .bin suppression metadata.
// The format is whisper.cpp's and carries no generation_config. whisper.cpp
// blocks only its control tokens unless asked for more, so a .bin model can
// write quote marks, "#", ":" and the other symbols that OpenAI's own default
// blocks. Control token ids shift with the vocabulary size.

#include "arch/whisper/bin_load.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

// start of transcript, translate, transcribe, start of lm, previous, no speech
const int32_t k_english_expected[]      = { 50257, 50357, 50358, 50359, 50360, 50361 };
const int32_t k_multilingual_expected[] = { 50258, 50358, 50359, 50360, 50361, 50362 };
const int32_t k_large_v3_expected[]     = { 50258, 50359, 50360, 50361, 50362, 50363 };

template <size_t N> void check_exact(const std::vector<int32_t> & actual, const int32_t (&expected)[N]) {
    CHECK(actual.size() == N);
    if (actual.size() != N) {
        return;
    }
    for (size_t i = 0; i < N; ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "FAIL suppression id %zu: got %d, expected %d\n", i, actual[i], expected[i]);
            ++g_failures;
        }
    }
}

// '"', '#', '/', ':' must stay writable.
void check_symbols_writable(const std::vector<int32_t> & actual) {
    for (const int32_t id : { 1, 2, 14, 25 }) {
        CHECK(std::find(actual.begin(), actual.end(), id) == actual.end());
    }
}

void test_english() {
    const std::vector<int32_t> actual = transcribe::whisper::synthesize_bin_suppress_tokens(51864);
    check_exact(actual, k_english_expected);
    check_symbols_writable(actual);
}

void test_multilingual() {
    const std::vector<int32_t> actual = transcribe::whisper::synthesize_bin_suppress_tokens(51865);
    check_exact(actual, k_multilingual_expected);
    check_symbols_writable(actual);
}

void test_large_v3_special_shift() {
    check_exact(transcribe::whisper::synthesize_bin_suppress_tokens(51866), k_large_v3_expected);
}

}  // namespace

int main() {
    test_english();
    test_multilingual();
    test_large_v3_special_shift();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "OK\n");
    return 0;
}
