// arch/whisper/public.cpp - Whisper-family public C entry points.
//
// The run-extension + chunk-trace init and accessor functions live here, not
// in the generic transcribe.cpp, so the central dispatcher stays family-
// agnostic (matching parakeet/moonshine). Public ABI from
// include/transcribe/whisper.h.

#include "transcribe-abi.h"    // check_struct_size, copy_out_prefix
#include "transcribe-arch.h"   // Arch (session->model->arch)
#include "transcribe-model.h"  // transcribe_model (session->model)
#include "whisper.h"           // WhisperSession (+ transcribe/whisper.h, transcribe-session.h)

#include <algorithm>
#include <cstddef>
#include <cstring>

using transcribe::check_struct_size;
using transcribe::copy_out_prefix;

namespace {

// The library relies on the prefix up to and including n_fallbacks (the
// last field). Matches the central dispatcher's TRANSCRIBE_FIELD_END rule.
constexpr size_t k_min_whisper_chunk_trace_size = offsetof(struct transcribe_whisper_chunk_trace, n_fallbacks) +
                                                  sizeof(((struct transcribe_whisper_chunk_trace *) 0)->n_fallbacks);

// Whisper-specific decoding trace storage lives on WhisperSession; we
// downcast via the model's arch name rather than RTTI so non-RTTI builds
// keep working. Non-Whisper sessions and out-of-range indices are defined
// as zeroed/empty returns.
const transcribe::whisper::WhisperSession * maybe_whisper_context(const struct transcribe_session * session) {
    if (session == nullptr) {
        return nullptr;
    }
    if (session->model == nullptr) {
        return nullptr;
    }
    if (session->model->arch == nullptr) {
        return nullptr;
    }
    const char * name = session->model->arch->name;
    if (name == nullptr || std::strcmp(name, "whisper") != 0) {
        return nullptr;
    }
    return static_cast<const transcribe::whisper::WhisperSession *>(session);
}

transcribe::whisper::WhisperSession * maybe_whisper_context_mut(struct transcribe_session * session) {
    return const_cast<transcribe::whisper::WhisperSession *>(
        maybe_whisper_context(static_cast<const struct transcribe_session *>(session)));
}

}  // namespace

// Init functions (single source of truth for Whisper struct defaults).
extern "C" void transcribe_whisper_chunk_trace_init(struct transcribe_whisper_chunk_trace * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

extern "C" void transcribe_whisper_run_ext_init(struct transcribe_whisper_run_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size                = sizeof(*p);
    p->ext.kind                = TRANSCRIBE_EXT_KIND_WHISPER_RUN;
    // Non-zero recipe defaults (zero-valued fields covered by memset:
    // initial_prompt/prompt_tokens NULL, n_prompt_tokens 0,
    // condition_on_prev_tokens false, temperature 0.0, seed 0).
    p->prompt_condition        = TRANSCRIBE_WHISPER_PROMPT_FIRST_SEGMENT;
    p->max_prev_context_tokens = 223;
    p->temperature_inc         = 0.2f;
    p->compression_ratio_thold = 2.4f;
    p->logprob_thold           = -1.0f;
    p->no_speech_thold         = 0.6f;
    p->max_initial_timestamp   = 1.0f;
}

// Chunk-trace accessors.
extern "C" int transcribe_get_whisper_chunk_count(const struct transcribe_session * session) {
    const auto * wc = maybe_whisper_context(session);
    if (wc == nullptr) {
        return 0;
    }
    return static_cast<int>(wc->chunk_traces.size());
}

extern "C" transcribe_status transcribe_get_whisper_chunk_trace(const struct transcribe_session *       session,
                                                                int                                     i,
                                                                struct transcribe_whisper_chunk_trace * out_trace) {
    if (out_trace == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (const auto st = check_struct_size(out_trace->struct_size, k_min_whisper_chunk_trace_size);
        st != TRANSCRIBE_OK) {
        return st;
    }
    const uint64_t                 caller_size = out_trace->struct_size;
    transcribe_whisper_chunk_trace zero{};
    zero.struct_size = caller_size;
    copy_out_prefix(out_trace, &zero, caller_size, sizeof(zero));
    const auto * wc = maybe_whisper_context(session);
    if (wc == nullptr) {
        return TRANSCRIBE_OK;
    }
    if (i < 0 || static_cast<size_t>(i) >= wc->chunk_traces.size()) {
        return TRANSCRIBE_OK;
    }
    transcribe_whisper_chunk_trace staged = wc->chunk_traces[static_cast<size_t>(i)];
    staged.struct_size                    = caller_size;
    copy_out_prefix(out_trace, &staged, caller_size, sizeof(staged));
    return TRANSCRIBE_OK;
}

extern "C" int transcribe_get_whisper_chunk_segment_count(const struct transcribe_session * session, int i) {
    const auto * wc = maybe_whisper_context(session);
    if (wc == nullptr || i < 0 || static_cast<size_t>(i) >= wc->chunk_segment_counts.size()) {
        return 0;
    }
    return wc->chunk_segment_counts[static_cast<size_t>(i)];
}

// EnviousWispr #3735 additions.
extern "C" transcribe_status transcribe_whisper_detect_language(struct transcribe_session * session,
                                                                const float *               pcm,
                                                                int64_t                     n_samples,
                                                                char *                      out_code,
                                                                size_t                      out_code_cap,
                                                                float *                     out_logprob) {
    if (pcm == nullptr || n_samples <= 0 || out_code == nullptr || out_code_cap < 2 || out_logprob == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    out_code[0]  = '\0';
    *out_logprob = 0.0f;
    auto * wc    = maybe_whisper_context_mut(session);
    if (wc == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language            = nullptr;  // force auto-detection
    params.timestamps          = TRANSCRIBE_TIMESTAMPS_NONE;
    // Trim to one model window BEFORE preprocessing, so later audio never enters
    // the mel normalization of the window detection reads.
    const auto * model          = static_cast<const transcribe::whisper::WhisperModel *>(wc->model);
    if (!model->caps.supports_language_detect || model->lang_token_ids.empty()) {
        // English-only (.en) models: refuse before any inference, leaving an
        // empty result rather than a decoded transcript.
        wc->clear_result();
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    const int    window_samples = model->hparams.fe_n_samples > 0 ? model->hparams.fe_n_samples : 480000;
    const int    bounded_samples = static_cast<int>(std::min<int64_t>(n_samples, window_samples));
    wc->ew_detect_language_only = true;
    const transcribe_status st  = transcribe_run(session, pcm, bounded_samples, &params);
    wc->ew_detect_language_only = false;
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    if (!wc->ew_language_detection_ran) {
        // Detection did not run: the model has no language tokens (.en variants).
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    if (wc->detected_language.empty() || !wc->detected_language_logprob) {
        // Detection ran but produced no finite winner (non-finite logits):
        // report a backend failure, never a plausible confidence.
        return TRANSCRIBE_ERR_BACKEND;
    }
    std::strncpy(out_code, wc->detected_language.c_str(), out_code_cap - 1);
    out_code[out_code_cap - 1] = '\0';
    *out_logprob               = *wc->detected_language_logprob;
    return TRANSCRIBE_OK;
}

extern "C" transcribe_status transcribe_whisper_get_detected_language_logprob(const struct transcribe_session * session,
                                                                              float * out_logprob) {
    if (out_logprob == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    *out_logprob    = 0.0f;
    const auto * wc = maybe_whisper_context(session);
    if (wc == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (!wc->has_result || !wc->detected_language_logprob) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    *out_logprob = *wc->detected_language_logprob;
    return TRANSCRIBE_OK;
}

extern "C" transcribe_status transcribe_whisper_set_progress_callback(struct transcribe_session *            session,
                                                                      transcribe_whisper_progress_callback cb,
                                                                      void *                                userdata) {
    auto * wc = maybe_whisper_context_mut(session);
    if (wc == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    wc->ew_progress_cb       = cb;
    wc->ew_progress_userdata = cb != nullptr ? userdata : nullptr;
    return TRANSCRIBE_OK;
}
