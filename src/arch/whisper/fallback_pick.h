// fallback_pick.h - which try to keep when no temperature passed the quality
// checks.
//
// HF keeps the last one, the hottest. On short quiet audio that is often a long
// invented text, and another one for another seed. Kept here instead: the try
// the model was most sure of among those that do not repeat themselves. Tries
// are compared by their mean log probability at temperature 1, because the
// probabilities of different temperatures cannot be compared.

#pragma once

#include <cstddef>
#include <vector>

namespace transcribe::whisper {

struct FailedTry {
    bool  repetitive;    // compression ratio over the threshold
    float mean_logprob;  // at temperature 1
};

// Index of the try to keep. The first one (the lowest temperature) when every
// try repeats. `tries` must not be empty.
inline size_t pick_failed_try(const std::vector<FailedTry> & tries) {
    size_t best  = 0;
    bool   found = false;
    for (size_t i = 0; i < tries.size(); ++i) {
        if (!tries[i].repetitive && (!found || tries[i].mean_logprob > tries[best].mean_logprob)) {
            best  = i;
            found = true;
        }
    }
    return best;
}

}  // namespace transcribe::whisper
