// The per-token vocabulary passes against the plain arithmetic they replace.
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "arch/whisper/logit_math.h"

// Without these the test would pass on the plain code alone.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(TRANSCRIBE_LOGITS_SSE2)
#    error "the four-at-a-time path is not compiled for x86-64"
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(TRANSCRIBE_LOGITS_NEON)
#    error "the four-at-a-time path is not compiled for arm64"
#endif

static int failures = 0;

#define CHECK(cond, n)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d n=%d %s\n", __FILE__, __LINE__, n, #cond); \
            ++failures;                                                             \
        }                                                                           \
    } while (0)

static void check(const std::vector<float> & v) {
    const int   n     = static_cast<int>(v.size());
    const float inf   = std::numeric_limits<float>::infinity();
    float       best  = -inf;
    int         index = 0;
    for (int i = 0; i < n; ++i) {
        if (v[i] > best) {
            best  = v[i];
            index = i;
        }
    }
    CHECK(transcribe::whisper::logits_max(v.data(), n) == best, n);
    CHECK(transcribe::whisper::logits_index_of(v.data(), n, best) == index, n);
    if (!std::isfinite(best)) {
        return;
    }
    double reference = 0.0;
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(v[i])) {
            reference += std::exp(static_cast<double>(v[i] - best));
        }
    }
    const double got = transcribe::whisper::logits_sum_exp(v.data(), n, best);
    CHECK(std::fabs(got - reference) <= 2e-7 * reference, n);
}

int main() {
    const float                           inf = std::numeric_limits<float>::infinity();
    std::mt19937                          rng(1);
    std::uniform_real_distribution<float> value(-30.0f, 20.0f);
    std::uniform_int_distribution<int>    kind(0, 9);

    check({});
    check({ -inf, -inf, -inf, -inf, -inf });
    check({ 3.0f });
    check({ -inf, 5.0f, 5.0f, -200.0f, -inf, 5.0f, 1.0f });
    for (int n : { 1, 3, 4, 5, 7, 8, 9, 15, 1501, 51866 }) {
        for (int round = 0; round < 8; ++round) {
            std::vector<float> v(static_cast<size_t>(n));
            for (float & x : v) {
                x = kind(rng) == 0 ? -inf : value(rng);  // suppressed entries are -inf
            }
            check(v);
        }
    }
    // Entries far below the largest, where the fast exponential stops at its floor.
    check({ 20.0f, -200.0f, -66.0f, -67.0f, -68.0f, 19.0f, -1000.0f, 0.0f, 5.0f });
    // NaN beside finite entries is ignored.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    check({ 1.0f, nan, 3.0f, nan, 2.0f, 3.0f, -inf, nan, 0.0f });
    // The largest entry last, in the tail the vector loop does not reach.
    std::vector<float> tail(4099, -10.0f);
    tail.back() = 12.0f;
    check(tail);

    return failures == 0 ? 0 : 1;
}
