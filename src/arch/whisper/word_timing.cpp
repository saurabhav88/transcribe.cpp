// arch/whisper/word_timing.cpp - see word_timing.h.
//
// probe_token / probe_token_times follow whisper.cpp
// (whisper_exp_compute_token_level_timestamps, MIT). The dtw half follows
// openai-whisper's timing.py (MIT).

#include "word_timing.h"

#include "transcribe-tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace transcribe::whisper {

namespace {

constexpr double kSecondsPerFrame = 0.02;

// True when `s` does not stop inside a UTF-8 sequence.
bool utf8_complete(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const auto c   = static_cast<unsigned char>(s[i]);
        size_t     len = 1;
        if ((c >> 5) == 0x6) {
            len = 2;
        } else if ((c >> 4) == 0xE) {
            len = 3;
        } else if ((c >> 3) == 0x1E) {
            len = 4;
        }
        if (i + len > s.size()) {
            return false;
        }
        i += len;
    }
    return true;
}

std::string strip_spaces(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) {
        return std::string();
    }
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// Substring test, as the reference's `word in "..."`.
bool within(const std::string & needle, const char * haystack) {
    return std::string(haystack).find(needle) != std::string::npos;
}

constexpr const char * kAsciiPunctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

void append_word(TimedWord & into, const TimedWord & from) {
    into.text += from.text;
    into.tokens.insert(into.tokens.end(), from.tokens.begin(), from.tokens.end());
}

}  // namespace

namespace {

bool written_without_spaces(const std::string & language) {
    return language == "zh" || language == "ja" || language == "th" || language == "lo" || language == "my" ||
           language == "yue";
}

}  // namespace

std::vector<TimedWord> split_into_words(const transcribe::Tokenizer & tok,
                                        const std::vector<int32_t> &  ids,
                                        const std::string &           language) {
    // Step 1: one entry per whole code point (a token can hold part of one).
    std::vector<TimedWord> pieces;
    TimedWord              pending;
    for (size_t i = 0; i < ids.size(); ++i) {
        const int id = static_cast<int>(ids[i]);
        pending.text += tok.decode(&id, 1);
        pending.tokens.push_back(ids[i]);
        if (utf8_complete(pending.text)) {
            pieces.push_back(std::move(pending));
            pending = TimedWord{};
        }
    }
    if (!pending.tokens.empty()) {
        pieces.push_back(std::move(pending));
    }

    // Languages written without spaces keep one word per code point.
    if (written_without_spaces(language)) {
        return pieces;
    }

    std::vector<TimedWord> words;
    for (auto & piece : pieces) {
        const bool with_space  = !piece.text.empty() && piece.text[0] == ' ';
        const bool punctuation = within(strip_spaces(piece.text), kAsciiPunctuation);
        if (with_space || punctuation || words.empty()) {
            words.push_back(std::move(piece));
        } else {
            append_word(words.back(), piece);
        }
    }
    return words;
}

void merge_punctuation(std::vector<TimedWord> & words) {
    static const char * const kPrepended = "\"'“¿([{-";
    static const char * const kAppended  = "\"'.。,，!！?？:：”)]}、";

    if (words.size() > 1) {
        size_t j = words.size() - 1;
        for (size_t i = words.size() - 1; i-- > 0;) {
            TimedWord & previous  = words[i];
            TimedWord & following = words[j];
            if (!previous.text.empty() && previous.text[0] == ' ' && within(strip_spaces(previous.text), kPrepended)) {
                following.text = previous.text + following.text;
                following.tokens.insert(following.tokens.begin(), previous.tokens.begin(), previous.tokens.end());
                previous.text.clear();
                previous.tokens.clear();
            } else {
                j = i;
            }
        }

        // An entry the first pass emptied matches here too (the empty string is
        // in every string). Nothing moves, and `previous` stays the last real
        // word, as in the reference.
        size_t i = 0;
        for (size_t k = 1; k < words.size(); ++k) {
            TimedWord & previous  = words[i];
            TimedWord & following = words[k];
            if ((previous.text.empty() || previous.text.back() != ' ') && within(following.text, kAppended)) {
                append_word(previous, following);
                following.text.clear();
                following.tokens.clear();
            } else {
                i = k;
            }
        }
    }

    words.erase(std::remove_if(words.begin(), words.end(), [](const TimedWord & w) { return w.text.empty(); }),
                words.end());
}

// ----- probe -----------------------------------------------------------------

std::vector<AlignmentHead> alignment_heads(int n_dec_layers, int d_model, int n_heads, int64_t vocab_size) {
    // large-v3-turbo.
    if (n_dec_layers == 4 && d_model == 1280 && n_heads == 20 && vocab_size == 51866) {
        return {
            { 2, 4  },
            { 2, 11 },
            { 3, 3  },
            { 3, 6  },
            { 3, 11 },
            { 3, 14 }
        };
    }
    return {};
}

std::vector<int> dtw_token_frames(const std::vector<std::vector<float>> & qk,
                                  int                                     n_tokens,
                                  int                                     stride,
                                  int                                     n_frames,
                                  int                                     sot_len,
                                  float                                   qk_scale) {
    const int n_rows = n_tokens - 1 - sot_len;
    if (qk.empty() || n_rows <= 0 || n_frames <= 0 || stride < n_frames) {
        return {};
    }
    const size_t       cells = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_frames);
    std::vector<float> mean_matrix(cells, 0.0f);
    std::vector<float> w(cells);
    std::vector<float> filtered(cells);

    for (const auto & head : qk) {
        // Softmax over the frames of each token.
        for (int t = 0; t < n_tokens; ++t) {
            const float * row   = head.data() + static_cast<size_t>(t) * static_cast<size_t>(stride);
            float *       out   = w.data() + static_cast<size_t>(t) * static_cast<size_t>(n_frames);
            float         max_v = -std::numeric_limits<float>::infinity();
            for (int f = 0; f < n_frames; ++f) {
                max_v = std::max(max_v, row[f] * qk_scale);
            }
            double sum = 0.0;
            for (int f = 0; f < n_frames; ++f) {
                out[f] = std::exp(row[f] * qk_scale - max_v);
                sum += out[f];
            }
            const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
            for (int f = 0; f < n_frames; ++f) {
                out[f] *= inv;
            }
        }
        // Standardize each frame across the tokens.
        for (int f = 0; f < n_frames; ++f) {
            double mean = 0.0;
            for (int t = 0; t < n_tokens; ++t) {
                mean += w[static_cast<size_t>(t) * static_cast<size_t>(n_frames) + f];
            }
            mean /= n_tokens;
            double var = 0.0;
            for (int t = 0; t < n_tokens; ++t) {
                const double d = w[static_cast<size_t>(t) * static_cast<size_t>(n_frames) + f] - mean;
                var += d * d;
            }
            const double inv = 1.0 / (std::sqrt(var / n_tokens) + 1e-10);
            for (int t = 0; t < n_tokens; ++t) {
                float & v = w[static_cast<size_t>(t) * static_cast<size_t>(n_frames) + f];
                v         = static_cast<float>((v - mean) * inv);
            }
        }
        // Median filter (width 7, reflected edges) along the frames.
        constexpr int half = 3;
        for (int t = 0; t < n_tokens; ++t) {
            const float * row = w.data() + static_cast<size_t>(t) * static_cast<size_t>(n_frames);
            float *       out = filtered.data() + static_cast<size_t>(t) * static_cast<size_t>(n_frames);
            if (n_frames <= half) {
                std::memcpy(out, row, static_cast<size_t>(n_frames) * sizeof(float));
                continue;
            }
            for (int f = 0; f < n_frames; ++f) {
                float window[2 * half + 1];
                for (int k = -half; k <= half; ++k) {
                    int x = f + k;
                    if (x < 0) {
                        x = -x;
                    } else if (x >= n_frames) {
                        x = 2 * (n_frames - 1) - x;
                    }
                    window[k + half] = row[x];
                }
                std::nth_element(window, window + half, window + 2 * half + 1);
                out[f] = window[half];
            }
        }
        for (size_t c = 0; c < cells; ++c) {
            mean_matrix[c] += filtered[c] / static_cast<float>(qk.size());
        }
    }

    // DTW over the rows that predict a text token or eot.
    const int            rows  = n_rows;
    const int            cols  = n_frames;
    const size_t         width = static_cast<size_t>(cols) + 1;
    std::vector<float>   cost((static_cast<size_t>(rows) + 1) * width, std::numeric_limits<float>::infinity());
    std::vector<uint8_t> trace((static_cast<size_t>(rows) + 1) * width, 2);
    cost[0] = 0.0f;
    for (int j = 1; j <= cols; ++j) {
        for (int i = 1; i <= rows; ++i) {
            const float c0 = cost[static_cast<size_t>(i - 1) * width + j - 1];
            const float c1 = cost[static_cast<size_t>(i - 1) * width + j];
            const float c2 = cost[static_cast<size_t>(i) * width + j - 1];
            float       c  = c2;
            uint8_t     tr = 2;
            if (c0 < c1 && c0 < c2) {
                c  = c0;
                tr = 0;
            } else if (c1 < c0 && c1 < c2) {
                c  = c1;
                tr = 1;
            }
            const float x = -mean_matrix[static_cast<size_t>(sot_len + i - 1) * static_cast<size_t>(n_frames) + j - 1];
            cost[static_cast<size_t>(i) * width + j]  = x + c;
            trace[static_cast<size_t>(i) * width + j] = tr;
        }
    }

    // Walk back; the first frame at which the path reaches a row is its start.
    std::vector<int> start(static_cast<size_t>(rows), 0);
    int              i = rows;
    int              j = cols;
    while (i > 0 && j > 0) {
        start[static_cast<size_t>(i - 1)] = j - 1;
        const uint8_t tr                  = trace[static_cast<size_t>(i) * width + j];
        if (tr == 0) {
            --i;
            --j;
        } else if (tr == 1) {
            --i;
        } else {
            --j;
        }
    }
    return start;
}

double dtw_word_times(std::vector<std::vector<TimedWord>> & segments, const std::vector<int> & token_frames) {
    std::vector<TimedWord *> words;  // all segments, in order
    size_t                   n_tokens = 0;
    for (auto & segment : segments) {
        for (auto & w : segment) {
            words.push_back(&w);
            n_tokens += w.tokens.size();
        }
    }
    if (words.empty() || token_frames.size() < n_tokens + 1) {
        for (auto & segment : segments) {
            segment.clear();  // nothing to align against: report no words, not words at zero
        }
        return 0.0;
    }
    size_t at = 0;
    for (TimedWord * w : words) {
        w->t0 = token_frames[at] * kSecondsPerFrame;
        at += w->tokens.size();
        w->t1 = token_frames[at] * kSecondsPerFrame;
    }

    std::vector<double> durations;
    for (const TimedWord * w : words) {
        if (w->t1 - w->t0 != 0.0) {
            durations.push_back(w->t1 - w->t0);
        }
    }
    double median = 0.0;
    if (!durations.empty()) {
        std::sort(durations.begin(), durations.end());
        const size_t m = durations.size();
        median         = m % 2 != 0 ? durations[m / 2] : 0.5 * (durations[m / 2 - 1] + durations[m / 2]);
    }
    median                    = std::min(0.7, median);
    const double max_duration = median * 2.0;

    if (!durations.empty()) {
        static const char * const kSentenceEnd = ".。!！?？";
        for (size_t i = 1; i < words.size(); ++i) {
            if (words[i]->t1 - words[i]->t0 > max_duration) {
                if (within(words[i]->text, kSentenceEnd)) {
                    words[i]->t1 = words[i]->t0 + max_duration;
                } else if (within(words[i - 1]->text, kSentenceEnd)) {
                    words[i]->t0 = words[i]->t1 - max_duration;
                }
            }
        }
    }

    // Per segment, so that a word never takes text from its neighbour segment.
    for (auto & segment : segments) {
        merge_punctuation(segment);
    }
    return median;
}

void join_marks(std::vector<TimedWord> & words, const std::string & language) {
    // Where words are spaced, a mark with no space in front belongs to the word
    // before it, however short. Where they are not, only a longer piece does.
    const size_t shortest = written_without_spaces(language) ? 2 : 1;
    size_t last = 0;
    for (size_t k = 1; k < words.size(); ++k) {
        const std::string & text = words[k].text;
        if (text.size() >= shortest && within(text.substr(0, 1), kAsciiPunctuation)) {
            words[last].t1 = words[k].t1;
            append_word(words[last], words[k]);
        } else if (++last != k) {
            words[last] = std::move(words[k]);
        }
    }
    if (!words.empty()) {
        words.resize(last + 1);
    }
}

void dtw_segment_fixups(std::vector<TimedWord> & words,
                        SegmentBounds            segment,
                        double                   median_duration,
                        double &                 last_speech_end) {
    if (words.empty()) {
        return;
    }
    const double max_duration = median_duration * 2.0;
    TimedWord &  first        = words.front();
    if (first.t1 - last_speech_end > median_duration * 4 &&
        (first.t1 - first.t0 > max_duration || (words.size() > 1 && words[1].t1 - first.t0 > max_duration * 2))) {
        if (words.size() > 1 && words[1].t1 - words[1].t0 > max_duration) {
            const double boundary = std::max(words[1].t1 / 2, words[1].t1 - max_duration);
            first.t1              = boundary;
            words[1].t0           = boundary;
        }
        first.t0 = std::max(0.0, first.t1 - max_duration);
    }

    if (segment.t0 < first.t1 && segment.t0 - 0.5 > first.t0) {
        first.t0 = std::max(0.0, std::min(first.t1 - median_duration, segment.t0));
    } else {
        segment.t0 = first.t0;
    }

    TimedWord & last = words.back();
    if (segment.t1 > last.t0 && segment.t1 + 0.5 < last.t1) {
        last.t1 = std::max(last.t0 + median_duration, segment.t1);
    } else {
        segment.t1 = last.t1;
    }
    last_speech_end = segment.t1;
}

namespace {

// Linear-interpolated percentile of unsorted values.
float percentile(std::vector<float> values, double q) {
    std::sort(values.begin(), values.end());
    const double at = q * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(at);
    const size_t hi = std::min(lo + 1, values.size() - 1);
    return static_cast<float>(values[lo] + (values[hi] - values[lo]) * (at - static_cast<double>(lo)));
}

constexpr int    kVoiceFrame     = 160;   // 10 ms at 16 kHz
constexpr double kAlignShift     = 0.06;  // seconds
constexpr long   kPartingSilence = 15;    // frames
constexpr long   kLeftover       = 25;    // frames
constexpr long   kSpill          = 8;     // frames: the shift above and a little more
constexpr long   kLimitBlock     = 100;   // frames that share one voice limit
constexpr long   kLimitReach     = 300;   // frames on each side that set it
constexpr float  kQuietestVoice  = 1e-4f;  // RMS, about -80 dB: nothing quieter is sound

}  // namespace

VoiceMap voice_map(const float * pcm, int n_samples) {
    VoiceMap  map;
    const int n = n_samples / kVoiceFrame;
    if (n <= 0) {
        return map;
    }
    map.rms.resize(static_cast<size_t>(n));
    for (int f = 0; f < n; ++f) {
        double sum = 0.0;
        for (int i = 0; i < kVoiceFrame; ++i) {
            const double x = pcm[f * kVoiceFrame + i];
            sum += x * x;
        }
        map.rms[static_cast<size_t>(f)] = static_cast<float>(std::sqrt(sum / kVoiceFrame + 1e-12));
    }
    // One limit per second, from the sound around it, so that a quiet speaker is
    // not judged against a loud one. The cap keeps speech without pauses, whose
    // quietest tenth is speech, from counting its own soft sounds as silence.
    // The floor is for digital silence, as between speakers in computer sound:
    // where it fills the reach, every value above is the silence itself.
    for (long block = 0; block * kLimitBlock < n; ++block) {
        const long               mid = block * kLimitBlock + kLimitBlock / 2;
        const std::vector<float> around(map.rms.begin() + std::max(0L, mid - kLimitReach),
                                        map.rms.begin() + std::min<long>(n, mid + kLimitReach));
        const float              loud  = percentile(around, 0.90);
        const float              limit = std::min(std::max(3.0f * percentile(around, 0.10), 0.03f * loud), 0.2f * loud);
        map.limits.push_back(std::max(limit, kQuietestVoice));
    }
    return map;
}

bool VoiceMap::voiced(long frame) const {
    return rms[static_cast<size_t>(frame)] > limits[static_cast<size_t>(frame / kLimitBlock)];
}

void dtw_calibrate(TimedWord & word, const VoiceMap & voice, double duration_s) {
    word.t0 = std::clamp(word.t0 + kAlignShift, 0.0, duration_s);
    word.t1 = std::clamp(word.t1 + kAlignShift, word.t0, duration_s);

    const long n     = static_cast<long>(voice.rms.size());
    const long begin = std::lround(word.t0 * 100.0);
    const long end   = std::min(std::max(std::lround(word.t1 * 100.0), begin + 1), n);

    // Stretches of sound inside the span, parted by silences of kPartingSilence
    // frames or more (longer than a stop consonant's closure).
    std::vector<std::pair<long, long>> runs;  // first and last frame
    for (long f = begin; f < end; ++f) {
        if (!voice.voiced(f)) {
            continue;
        }
        if (runs.empty() || f - runs.back().second > kPartingSilence) {
            runs.emplace_back(f, f);
        } else {
            runs.back().second = f;
        }
    }
    if (runs.empty()) {
        return;
    }
    const auto length = [&runs](size_t i) { return runs[i].second - runs[i].first + 1; };
    // The shift can push the end into the next word's first sound: a last
    // stretch that short, cut off by the span's end and shorter than the one
    // before it, is not this word's. Without this, a short word said before a
    // pause would be taken for the leftover below and jump across the pause.
    if (runs.size() > 1 && end < n && voice.voiced(end) && runs.back().second == end - 1 &&
        length(runs.size() - 1) <= kSpill && length(runs.size() - 1) < length(runs.size() - 2)) {
        runs.pop_back();
    }
    // A word after a pause is aligned from the end of the word before it, so
    // its span can open with that word's tail: drop such short leftovers.
    size_t from = 0;
    while (from + 1 < runs.size() && length(from) <= kLeftover) {
        ++from;
    }
    word.t0 = std::max(word.t0, static_cast<double>(runs[from].first) / 100.0);
    word.t1 = std::max(word.t0, std::min(word.t1, static_cast<double>(runs.back().second + 1) / 100.0));
}

void keep_in_order(int64_t previous_t0, int64_t & previous_t1, int64_t & t0, int64_t & t1) {
    t0          = std::max(t0, previous_t0);
    previous_t1 = std::min(previous_t1, t0);
    t1          = std::max(t1, t0);
}

}  // namespace transcribe::whisper
