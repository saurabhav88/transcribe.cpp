// arch/parakeet/language_lock.h - keep the decoder in the chosen language's script.
//
// Parakeet's multilingual models write whatever the audio sounds like, so a
// Greek or Russian speaker can get Latin words. With a language chosen, a
// word piece outside that language's script is replaced by the best piece
// inside it. The model still decides alone whether to write a word at all, so
// the lock cannot invent speech on silence or noise. French also blocks a short
// list of common English words.
//
// Special pieces stay as chosen. Above all <unk>: it is how the model marks a
// letter it cannot write (the Greek final sigma), it never reaches the text,
// and replacing it puts a stray space or punctuation inside the word.
//
// Pure host code: no model, no ggml.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace transcribe::parakeet {

struct LanguageLock {
    std::vector<uint8_t> allowed;  // one per token; empty: any token
    std::vector<uint8_t> blocked;  // one per token; empty: none
    std::vector<uint8_t> special;  // one per token; a special choice stays

    bool empty() const { return allowed.empty() && blocked.empty(); }
};

// The lock for a language code over a vocabulary; `pieces[i]` is token i as
// the vocabulary writes it (with the U+2581 word marker). `language` may be
// null. A code with no rule ("auto", "ja", ...) gives an empty lock.
LanguageLock make_language_lock(const std::vector<std::string> & pieces, int blank_id, const char * language);

// `choice` moved inside the lock: the highest scoring piece that is allowed and
// not blocked, never a special one. Blank and special pieces stay, a word never
// becomes blank, and a choice already inside the lock is returned as it is.
int locked_choice(const float * scores, int n_scores, int blank_id, int choice, const LanguageLock & lock);

// The multilingual vocabulary has no Greek final sigma: the model writes <unk>
// where the letter belongs. One flag per emitted piece of a decode, set for the
// <unk> pieces that stand straight after a Greek letter with the word ending
// there: the end of the text, a space or punctuation. `special[i]` says that
// piece i never reaches the text, so the look ahead passes over it.
std::vector<uint8_t> mark_greek_final_sigma(const std::vector<const std::string *> & pieces,
                                            const std::vector<uint8_t> &             special);

}  // namespace transcribe::parakeet
