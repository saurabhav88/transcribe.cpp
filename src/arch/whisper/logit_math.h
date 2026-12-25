// logit_math.h - the three passes over a row of vocabulary logits that run
// once per decoded token, four values at a time where the CPU allows it.
// SSE2 (every x86-64) and NEON (every arm64); plain C++ elsewhere.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__SSE2__) || defined(_M_X64)
#    include <emmintrin.h>
#    define TRANSCRIBE_LOGITS_SSE2 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#    include <arm_neon.h>
#    define TRANSCRIBE_LOGITS_NEON 1
#endif

namespace transcribe::whisper {

// Largest entry, NaN ignored; -inf for an empty or all -inf row.
inline float logits_max(const float * v, int n) {
    float best = -std::numeric_limits<float>::infinity();
    int   i    = 0;
#if defined(TRANSCRIBE_LOGITS_SSE2)
    __m128 m = _mm_set1_ps(best);
    for (; i + 4 <= n; i += 4) {
        m = _mm_max_ps(_mm_loadu_ps(v + i), m);  // NaN in v keeps m
    }
    float lane[4];
    _mm_storeu_ps(lane, m);
    for (float x : lane) {
        best = x > best ? x : best;
    }
#elif defined(TRANSCRIBE_LOGITS_NEON)
    float32x4_t m = vdupq_n_f32(best);
    for (; i + 4 <= n; i += 4) {
        m = vmaxnmq_f32(vld1q_f32(v + i), m);
    }
    best = vmaxnmvq_f32(m);
#endif
    for (; i < n; ++i) {
        best = v[i] > best ? v[i] : best;
    }
    return best;
}

// Sum of exp(v[i] - max) over a row whose largest finite entry is `max`.
// Entries of -inf add nothing (below about 1e-37 in the vector paths, which a
// sum of at least 1 cannot hold). Single precision per term, double sum.
inline double logits_sum_exp(const float * v, int n, float max) {
    double sum = 0.0;
    int    i   = 0;
#if defined(TRANSCRIBE_LOGITS_SSE2) || defined(TRANSCRIBE_LOGITS_NEON)
    // exp(x) = 2^k * exp(r), k = round(x * log2(e)), |r| <= ln(2) / 2.
    constexpr float kFloor  = -87.0f;  // exp() of it is about the smallest normal float
    constexpr float kLog2e  = 1.44269504f;
    constexpr float kLn2Hi  = 0.693359375f;
    constexpr float kLn2Lo  = -2.12194440e-4f;
    constexpr float kC[]    = { 1.0f / 5040, 1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f };
#endif
#if defined(TRANSCRIBE_LOGITS_SSE2)
    const __m128 vmax = _mm_set1_ps(max);
    __m128d      lo   = _mm_setzero_pd();
    __m128d      hi   = _mm_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        // NaN and -inf both become the floor (max_ps returns its second operand for NaN).
        const __m128  x = _mm_max_ps(_mm_sub_ps(_mm_loadu_ps(v + i), vmax), _mm_set1_ps(kFloor));
        const __m128i k = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(kLog2e)));
        const __m128  f = _mm_cvtepi32_ps(k);
        const __m128  r = _mm_sub_ps(_mm_sub_ps(x, _mm_mul_ps(f, _mm_set1_ps(kLn2Hi))),
                                     _mm_mul_ps(f, _mm_set1_ps(kLn2Lo)));
        __m128        p = _mm_set1_ps(kC[0]);
        for (int c = 1; c < 8; ++c) {
            p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(kC[c]));
        }
        const __m128 e = _mm_mul_ps(p, _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(127)), 23)));
        lo             = _mm_add_pd(lo, _mm_cvtps_pd(e));
        hi             = _mm_add_pd(hi, _mm_cvtps_pd(_mm_movehl_ps(e, e)));
    }
    double lane[2];
    _mm_storeu_pd(lane, _mm_add_pd(lo, hi));
    sum = lane[0] + lane[1];
#elif defined(TRANSCRIBE_LOGITS_NEON)
    const float32x4_t vmax = vdupq_n_f32(max);
    float64x2_t       lo   = vdupq_n_f64(0.0);
    float64x2_t       hi   = vdupq_n_f64(0.0);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vmaxnmq_f32(vsubq_f32(vld1q_f32(v + i), vmax), vdupq_n_f32(kFloor));
        const int32x4_t   k = vcvtnq_s32_f32(vmulq_n_f32(x, kLog2e));
        const float32x4_t f = vcvtq_f32_s32(k);
        const float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(x, f, kLn2Hi), f, kLn2Lo);
        float32x4_t       p = vdupq_n_f32(kC[0]);
        for (int c = 1; c < 8; ++c) {
            p = vfmaq_f32(vdupq_n_f32(kC[c]), p, r);
        }
        const float32x4_t e =
            vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23)));
        lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(e)));
        hi = vaddq_f64(hi, vcvt_high_f64_f32(e));
    }
    sum = vaddvq_f64(vaddq_f64(lo, hi));
#endif
    for (; i < n; ++i) {
        if (std::isfinite(v[i])) {
            sum += std::exp(static_cast<double>(v[i] - max));
        }
    }
    return sum;
}

// Index of the first entry equal to `value`, or 0 when there is none.
inline int logits_index_of(const float * v, int n, float value) {
    int i = 0;
#if defined(TRANSCRIBE_LOGITS_SSE2)
    const __m128 want = _mm_set1_ps(value);
    while (i + 4 <= n && _mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(v + i), want)) == 0) {
        i += 4;
    }
#elif defined(TRANSCRIBE_LOGITS_NEON)
    const float32x4_t want = vdupq_n_f32(value);
    while (i + 4 <= n && vmaxvq_u32(vceqq_f32(vld1q_f32(v + i), want)) == 0) {
        i += 4;
    }
#endif
    for (; i < n; ++i) {
        if (v[i] == value) {
            return i;
        }
    }
    return 0;
}

}  // namespace transcribe::whisper
