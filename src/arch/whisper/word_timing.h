// arch/whisper/word_timing.h - word start and end times for Whisper.
//
// Alignment as openai-whisper does it (timing.py): dynamic time warping over
// the decoder's cross-attention weights of the model's alignment heads, then
// two measured corrections (dtw_calibrate). It takes only what a finished
// window produced and does not change decoding.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace transcribe {
class Tokenizer;
}

namespace transcribe::whisper {

struct TimedWord {
    std::string          text;      // as decoded, keeps its leading space
    std::vector<int32_t> tokens;    // text token ids, punctuation included
    double               t0 = 0.0;  // seconds from the start of the audio
    double               t1 = 0.0;
};

// Splits the text tokens of one segment into words: on spaces, or per code point
// for languages written without them. A word never crosses a segment.
std::vector<TimedWord> split_into_words(const transcribe::Tokenizer & tok,
                                        const std::vector<int32_t> &  ids,
                                        const std::string &           language);

// Joins punctuation words onto their neighbour, keeping the neighbour's times.
void merge_punctuation(std::vector<TimedWord> & words);

struct AlignmentHead {
    int layer = 0;
    int head  = 0;
};

// Heads for the models this build knows, by decoder shape. Empty when unknown.
std::vector<AlignmentHead> alignment_heads(int n_dec_layers, int d_model, int n_heads, int64_t vocab_size);

// `qk[h]` holds head h's cross-attention scores before softmax, row per input
// token: qk[h][token * stride + frame]. Rows are the whole alignment prompt:
// sot_len prefix tokens, <|notimestamps|>, the text tokens, <|eot|>.
// Returns the start frame (20 ms each) of every text token plus one for eot.
std::vector<int> dtw_token_frames(const std::vector<std::vector<float>> & qk,
                                  int                                     n_tokens,
                                  int                                     stride,
                                  int                                     n_frames,
                                  int                                     sot_len,
                                  float                                   qk_scale);

// Gives the words of all segments (split, not yet merged) their times from the
// token start frames, applies the reference's long-word limits and merges
// punctuation within each segment. Times are relative to the window. Returns
// the median word duration, capped as the reference caps it.
double dtw_word_times(std::vector<std::vector<TimedWord>> & segments, const std::vector<int> & token_frames);

// The reference splits a word at a mark that has no space in front of it
// ("d" + "'eau", "30" + ".000", "C" + "#"). This puts such words back together,
// first start to last end, so the rows a caller gets are the words as written.
// In a language written without spaces a single mark stays its own row.
// Run it on one segment's words after every time correction, so the corrections
// see the words the reference would.
void join_marks(std::vector<TimedWord> & words, const std::string & language);

struct SegmentBounds {
    double t0 = 0.0;
    double t1 = 0.0;
};

// The reference's per-segment corrections after a pause and at segment edges.
void dtw_segment_fixups(std::vector<TimedWord> & words,
                        SegmentBounds            segment,
                        double                   median_duration,
                        double &                 last_speech_end);

// Which 10 ms frames of the whole audio hold sound, each judged against the
// sound around it.
struct VoiceMap {
    std::vector<float> rms;     // per frame
    std::vector<float> limits;  // per second of audio: louder than this is sound

    bool voiced(long frame) const;
};

VoiceMap voice_map(const float * pcm, int n_samples);

// Two corrections to the aligned times, both measured (#547). The alignment
// runs early, so both edges move later; and it has no notion of silence, so a
// word beside a pause is cut back to the part of its span that holds sound,
// without the tail of the word before it. Times are seconds from the start of
// the audio. A span without any sound keeps its shifted times.
void dtw_calibrate(TimedWord & word, const VoiceMap & voice, double duration_s);

// The segment-edge corrections can move a word into its neighbour (seen up to
// 0.6 s). Starts are the exact part and ends are not: the earlier word's end
// gives way, and a start moves only when the starts themselves are out of
// order. Takes each word with the one before it, across segments and windows.
void keep_in_order(int64_t previous_t0, int64_t & previous_t1, int64_t & t0, int64_t & t1);

}  // namespace transcribe::whisper
