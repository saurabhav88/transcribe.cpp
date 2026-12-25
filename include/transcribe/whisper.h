/*
 * include/transcribe/whisper.h - Whisper-family public extension surface.
 *
 * Includes transcribe.h; safe to include in C or C++ TUs. Holds:
 *   - the Whisper-family run extension struct (initial prompt + token
 *     conditioning, temperature fallback tuple, no-speech gate);
 *   - the family telemetry chunk-trace struct;
 *   - the disabled-threshold sentinel macros (+/-INF) and the prompt
 *     composition enum used by the run ext.
 *
 * Whisper exposes substantial real model-specific knobs (13 fields).
 * The PNC/ITN toggles that other families share via transcribe_run_params
 * do not apply: transcribe_model_supports(model, TRANSCRIBE_FEATURE_PNC)
 * and (..., TRANSCRIBE_FEATURE_ITN) both return false for whisper, and a
 * non-DEFAULT pnc/itn against a whisper model produces a WARN.
 * Probe via transcribe_model_accepts_ext_kind before pointing
 * transcribe_run_params::family at this struct.
 *
 * FourCC kinds are reserved in docs/extension-kinds.md.
 */

#ifndef TRANSCRIBE_WHISPER_H
#define TRANSCRIBE_WHISPER_H

#include "transcribe.h"

#include <math.h> /* INFINITY (MSVC rejects a constant 1.0/0.0 — error C2124) */

#ifdef __cplusplus
extern "C" {
#endif

/* ----------------------------------------------------------------------- */
/* Whisper run extension                                                   */
/* ----------------------------------------------------------------------- */

/* 'WHRN' little-endian = 0x4E524857 */
#define TRANSCRIBE_EXT_KIND_WHISPER_RUN 0x4E524857u

/*
 * Sentinels for "disabled" on threshold fields. Never rely on 0.0 as a
 * sentinel — it is a legitimate value for logprob_thold and lies in
 * the normal range of the other thresholds.
 *
 *   Check shape "X > thold"  →  disable with +INF (_THOLD_DISABLED).
 *   Check shape "X < thold"  →  disable with -INF (_LOGPROB_DISABLED).
 */
#define TRANSCRIBE_WHISPER_THOLD_DISABLED   ((float) INFINITY)  /* +INF */
#define TRANSCRIBE_WHISPER_LOGPROB_DISABLED ((float) -INFINITY) /* -INF */

/*
 * How an initial prompt composes with condition_on_prev_tokens on
 * long-form runs. Matches HF's prompt_condition_type string knob.
 *
 *   FIRST_SEGMENT (default): the initial prompt sits at the head of
 *     the first chunk's prefix. If condition_on_prev_tokens is true,
 *     subsequent chunks carry the decoded prior-chunk tokens under
 *     <|startofprev|> and the initial prompt is visible only while
 *     it still fits in the sliding 223-token window.
 *
 *   ALL_SEGMENTS: the initial prompt replaces <|startofprev|> as the
 *     persistent BOS of the prev-context window on EVERY chunk.
 *     Requires condition_on_prev_tokens=true; passing this mode
 *     without condition_on_prev_tokens returns
 *     TRANSCRIBE_ERR_INVALID_ARG (mirrors HF's ValueError).
 */
enum transcribe_whisper_prompt_condition {
    TRANSCRIBE_WHISPER_PROMPT_FIRST_SEGMENT = 0,
    TRANSCRIBE_WHISPER_PROMPT_ALL_SEGMENTS  = 1,
};

/*
 * Whisper-family run knobs. Reached via transcribe_run_params::family.
 * NULL family selects transcribe_whisper_run_ext_init() values (Whisper's
 * own shipping recipe: temperature fallback on, compression-ratio /
 * avg-logprob / no-speech safety nets active). Callers that want HF
 * library-wide generate() behavior ("all thresholds disabled") set each
 * _thold field to its _DISABLED sentinel.
 *
 * Pointer lifetime: the library copies referenced data (initial_prompt
 * bytes, prompt_tokens contents) into context state before
 * transcribe_run returns. The caller may free both buffers immediately
 * after the call.
 */
struct transcribe_whisper_run_ext {
    struct transcribe_ext ext;

    /*
     * Initial prompt / prior context.
     *
     *   If prompt_tokens != NULL:
     *       Use prompt_tokens verbatim (caller owns the bytes; they must
     *       NOT include the <|startofprev|> marker — the library prepends
     *       it). initial_prompt is IGNORED.
     *
     *   Else if initial_prompt != NULL:
     *       Tokenize as HF's get_prompt_ids does:
     *           "<|startofprev|>" + " " + initial_prompt.strip()
     *       The leading space is mandatory (matches
     *       transformers tokenization_whisper.py:710-722). Any special
     *       token (<|...|>) found in the tokenized prompt text is
     *       rejected with TRANSCRIBE_ERR_INVALID_ARG, mirroring HF's
     *       own check.
     *
     *   Else: no initial prompt.
     */
    const char *    initial_prompt;
    const int32_t * prompt_tokens;
    size_t          n_prompt_tokens;

    /* See transcribe_whisper_prompt_condition above. Default FIRST_SEGMENT. */
    enum transcribe_whisper_prompt_condition prompt_condition;

    /*
     * Per HF generation_whisper.py:1853-1918. When true and any prior
     * chunk decoded successfully at temperature < 0.5, the tail of the
     * prior chunk's tokens is prepended (under <|startofprev|>) to the
     * next chunk's prefix, capped at max_prev_context_tokens. Auto-
     * disables for the next chunk when the prior chunk was accepted at
     * temperature >= 0.5 (matches HF ":1090-1093").
     */
    bool condition_on_prev_tokens;

    /* Cap for carried prev tokens; default 223 = max_target_positions/2 - 1. */
    int32_t max_prev_context_tokens;

    /*
     * Sampling + temperature fallback. Default behavior matches
     * Whisper's own recipe, not HF generate()'s library-default.
     * Use the _DISABLED sentinels to turn off individual thresholds.
     */
    float temperature;             /* first-tier; default 0.0 */
    float temperature_inc;         /* default 0.2             */
    float compression_ratio_thold; /* default 2.4             */
    float logprob_thold;           /* default -1.0            */
    float no_speech_thold;         /* default 0.6             */

    /*
     * Seed for the sampler at temperature > 0. 0 = nondeterministic
     * (matches the whisper.cpp convention). A nonzero seed produces
     * reproducible output across runs at matching temperatures.
     * Ignored when temperature == 0.0 (greedy decode is deterministic
     * by construction).
     */
    uint32_t seed;

    /* Seconds. Caps the first emitted timestamp; default 1.0. */
    float max_initial_timestamp;
};

/* Fills ext.size/kind and the Whisper decoding recipe defaults. */
TRANSCRIBE_API void transcribe_whisper_run_ext_init(struct transcribe_whisper_run_ext * ext);

/* ----------------------------------------------------------------------- */
/* Whisper decoding trace                                                  */
/* ----------------------------------------------------------------------- */

/*
 * Per-chunk observability: the temperature tier that the fallback loop
 * accepted, the metric values that drove acceptance, and whether the
 * no-speech gate fired. Populated on every successful transcribe_run()
 * call for a Whisper context; one entry per 30-second encoder window
 * that actually decoded (no-speech-skipped chunks still emit an entry).
 *
 * The chunk window `t0_ms .. t1_ms` is the global encoder slice, not a
 * segment boundary. Segments carried in transcribe_n_segments() /
 * transcribe_segment_*() live inside these windows.
 *
 * Output struct: caller initializes via transcribe_whisper_chunk_trace_init()
 * (zero-fill). The library writes only fields that fit within struct_size
 * and never touches tail bytes beyond it; every field is designed so the
 * zero value means "absent / unknown / false."
 */
struct transcribe_whisper_chunk_trace {
    uint64_t struct_size;
    int64_t  t0_ms;
    int64_t  t1_ms;
    float    temperature_used; /* the tier that was accepted */
    float    compression_ratio;
    float    avg_logprob;
    float    no_speech_prob;
    bool     no_speech_triggered; /* chunk output was discarded */
    int32_t  n_fallbacks;         /* tiers tried before accept (0 = tier 0 accepted) */
};

TRANSCRIBE_API void transcribe_whisper_chunk_trace_init(struct transcribe_whisper_chunk_trace * out);

/*
 * Number of chunk traces captured on the most recent successful run.
 * Returns 0 before any run or on non-Whisper contexts.
 */
TRANSCRIBE_API int transcribe_get_whisper_chunk_count(const struct transcribe_session * session);

/*
 * Read the trace at index [0, count) into caller-owned storage.
 * Out-of-range indices and non-Whisper contexts succeed and leave the
 * caller's struct as initialized (zero-filled).
 *
 * Returns:
 *   TRANSCRIBE_ERR_INVALID_ARG     out_trace is NULL.
 *   TRANSCRIBE_ERR_BAD_STRUCT_SIZE out_trace->struct_size is 0 or
 *                                  smaller than the library's minimum.
 *   TRANSCRIBE_OK                  otherwise. The caller's struct is
 *                                  written when session is a Whisper context
 *                                  and i is in range; otherwise it is
 *                                  left as zero-initialized by the init
 *                                  function.
 */
TRANSCRIBE_API transcribe_status transcribe_get_whisper_chunk_trace(const struct transcribe_session *       session,
                                                                    int                                     i,
                                                                    struct transcribe_whisper_chunk_trace * out_trace);

/*
 * Segments window `i` of the last run added, in order: the first window's
 * segments come first in transcribe_segment_*(), then the next one's. Window
 * time ranges overlap (a window can start where the last closed segment of the
 * one before ended), so use this count, not the times, to tell which window a
 * segment came from. The single segment of a run without segment time marks is
 * counted by no window. 0 for a non-Whisper session or an index out of range.
 */
TRANSCRIBE_API int transcribe_get_whisper_chunk_segment_count(const struct transcribe_session * session, int i);

/* ----------------------------------------------------------------------- */
/* EnviousWispr fork additions (#3735)                                     */
/* ----------------------------------------------------------------------- */

/*
 * Language identification with a confidence, for callers that run their own
 * multi-window language policy. Only the first model window of `pcm` is used
 * (input longer than 30 s is trimmed BEFORE preprocessing, shorter input is
 * padded exactly as transcribe_run does); runs the encoder on it, one decoder step from
 * <|sot|>, restricts the logits to the language tokens and returns the
 * argmax code plus its log-softmax over the language tokens. No text is
 * decoded. Same session contract as transcribe_run (single thread at a time,
 * one run in flight per model); the session's previous result is replaced by
 * an empty one.
 * Returns:
 *   TRANSCRIBE_ERR_INVALID_ARG  NULL session/pcm/out pointers, n_samples <= 0,
 *                               out_code_cap < 2, or a non-Whisper session.
 *   TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE  the model has no language tokens.
 *   TRANSCRIBE_ERR_BACKEND      detection ran but produced no finite winner.
 *   any transcribe_run status otherwise (ABORTED via the abort callback).
 *   TRANSCRIBE_OK  out_code holds a NUL-terminated code (truncated to cap),
 *                  *out_logprob <= 0.
 */
TRANSCRIBE_API transcribe_status transcribe_whisper_detect_language(struct transcribe_session * session,
                                                                    const float *               pcm,
                                                                    int64_t                     n_samples,
                                                                    char *                      out_code,
                                                                    size_t                      out_code_cap,
                                                                    float *                     out_logprob);

/*
 * Observation-only seek progress for long-form runs. Called on the running
 * thread after every seek advance (including no-speech skips) with
 * (advanced mel frames, total real mel frames); values are monotonic within
 * a run, stay below total until the run has finished, and the final call of a
 * successful run reports (total, total). Never called for an aborted or failed window, and a
 * failed run never reports completion it did not reach. Install or clear only
 * while no run is in flight; keep `userdata` alive until the session is freed
 * or the callback is cleared. The callback must not call session functions.
 */
typedef void (*transcribe_whisper_progress_callback)(int64_t advanced_frames, int64_t total_frames, void * userdata);

TRANSCRIBE_API transcribe_status transcribe_whisper_set_progress_callback(struct transcribe_session *            session,
                                                                          transcribe_whisper_progress_callback cb,
                                                                          void *                                userdata);

/*
 * Confidence of the language the session's last transcribe_run picked by
 * itself: the log probability over the language tokens, the same quantity
 * transcribe_whisper_detect_language reports, read without a second pass.
 * The code itself is transcribe_detected_language().
 * Returns:
 *   TRANSCRIBE_ERR_INVALID_ARG  NULL pointers or a non-Whisper session.
 *   TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE  no result, or the run was given a
 *                               language (or the model has none to pick).
 *                               After a batch it describes the first
 *                               recording, and there is none when the batched
 *                               decoder ran.
 *   TRANSCRIBE_OK               *out_logprob <= 0.
 */
TRANSCRIBE_API transcribe_status
transcribe_whisper_get_detected_language_logprob(const struct transcribe_session * session, float * out_logprob);

/* ----------------------------------------------------------------------- */
/* EnviousWispr fork additions (#5414): Cohere Transcribe 2 (cohere_v2)    */
/* ----------------------------------------------------------------------- */

/*
 * Observation-only audio progress for cohere_v2 runs started with
 * transcribe_run. Called on the running thread after every finished
 * long-form piece with (audio samples done, total audio samples); values are
 * monotonic within a run and stay below total until the run has finished.
 * The final call (total, total) is made only when every piece was processed
 * (status TRANSCRIBE_OK, TRANSCRIBE_ERR_OUTPUT_TRUNCATED or
 * TRANSCRIBE_ERR_OUTPUT_REPETITION). Nothing is reported for an aborted or
 * failed piece, or after an abort. A short recording (one piece) gets only
 * the final call. transcribe_run_batch does not report. Setting a callback
 * never changes the transcript. Install or clear only while no run is in
 * flight; keep `userdata` alive until the session is freed or the callback
 * is cleared. The callback must not call session functions.
 * Returns:
 *   TRANSCRIBE_ERR_INVALID_ARG  NULL session or a non-cohere_v2 session.
 *   TRANSCRIBE_OK               otherwise.
 */
typedef void (*transcribe_cohere_v2_progress_callback)(int64_t done_samples, int64_t total_samples, void * userdata);

TRANSCRIBE_API transcribe_status transcribe_cohere_v2_set_progress_callback(
    struct transcribe_session * session, transcribe_cohere_v2_progress_callback cb, void * userdata);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TRANSCRIBE_WHISPER_H */
