// whisper_word_timing_unit.cpp - word-time rules of arch/whisper/word_timing.h.
// Pure host-side: no model. Covers the alignment path, the merge of
// punctuation, the segment-edge corrections and the calibration that cuts a
// word back to the part of its span that holds sound.

#include "arch/whisper/word_timing.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using transcribe::whisper::TimedWord;
using transcribe::whisper::VoiceMap;

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

bool near(double a, double b) {
    return std::fabs(a - b) < 1e-6;
}

TimedWord word(const std::string & text, int n_tokens, double t0 = 0.0, double t1 = 0.0) {
    TimedWord w;
    w.text = text;
    w.tokens.assign(static_cast<size_t>(n_tokens), 7);
    w.t0 = t0;
    w.t1 = t1;
    return w;
}

// Sound in [from_s, to_s) for each pair, silence elsewhere.
std::vector<float> audio(double total_s, const std::vector<std::pair<double, double>> & voiced) {
    std::vector<float> pcm(static_cast<size_t>(total_s * 16000.0), 0.0f);
    for (const auto & v : voiced) {
        for (size_t i = static_cast<size_t>(v.first * 16000.0); i < static_cast<size_t>(v.second * 16000.0); ++i) {
            pcm[i] = i % 2 == 0 ? 0.2f : -0.2f;
        }
    }
    return pcm;
}

// As audio(), with its own loudness for each stretch.
std::vector<float> audio_levels(double total_s, const std::vector<std::vector<double>> & stretches) {
    std::vector<float> pcm(static_cast<size_t>(total_s * 16000.0), 0.0f);
    for (const auto & v : stretches) {
        const auto level = static_cast<float>(v[2]);
        for (size_t i = static_cast<size_t>(v[0] * 16000.0); i < static_cast<size_t>(v[1] * 16000.0); ++i) {
            pcm[i] = i % 2 == 0 ? level : -level;
        }
    }
    return pcm;
}

VoiceMap map_of(const std::vector<float> & pcm) {
    return transcribe::whisper::voice_map(pcm.data(), static_cast<int>(pcm.size()));
}

// A short word said just before a pause: the shift pushes its end into the next
// word's first sound. It stays where it was said and ends before the pause.
void a_short_word_before_a_pause_stays() {
    const VoiceMap map  = map_of(audio(3.0, {
                                                { 0.0, 0.8 },
                                                { 2.0, 2.8 }
    }));
    TimedWord      word_ = word(" I", 1, 0.54, 2.0);
    transcribe::whisper::dtw_calibrate(word_, map, 3.0);
    CHECK(near(word_.t0, 0.60));
    CHECK(near(word_.t1, 0.80));
}

// One loud and one quiet speaker in one recording: the quiet one is judged
// against the sound around them, not against the loud one.
void a_quiet_speaker_is_judged_by_the_sound_around_them() {
    const VoiceMap map   = map_of(audio_levels(15.0, {
                                                       { 0.5,  2.0,  0.2   },
                                                       { 2.5,  4.0,  0.2   },
                                                       { 11.0, 12.0, 0.004 },
                                                       { 12.6, 13.6, 0.004 }
    }));
    TimedWord      quiet = word(" soft", 1, 10.5, 11.9);
    transcribe::whisper::dtw_calibrate(quiet, map, 15.0);
    CHECK(near(quiet.t0, 11.0));
}

// Speech without a single pause: its softer sounds are still speech.
void nonstop_speech_keeps_its_soft_sounds() {
    std::vector<std::vector<double>> stretches;
    for (int i = 0; i < 12; ++i) {
        stretches.push_back({ i * 0.5, (i + 1) * 0.5, i % 2 == 0 ? 0.2 : 0.05 });
    }
    const VoiceMap map  = map_of(audio_levels(6.0, stretches));
    TimedWord      soft = word(" soft", 1, 1.44, 2.24);
    transcribe::whisper::dtw_calibrate(soft, map, 6.0);
    CHECK(near(soft.t0, 1.50));
    CHECK(near(soft.t1, 2.30));
}

// A short word alone in digital silence, as computer sound is between speakers:
// less speech than a tenth of what sets the limit, so every value there is the
// silence itself. The word is still cut back to its sound.
void a_lone_word_in_digital_silence_is_trimmed() {
    const VoiceMap map  = map_of(audio(10.0, {
                                                 { 5.0, 5.4 }
    }));
    TimedWord      lone = word(" Yes.", 1, 2.0, 8.0);
    transcribe::whisper::dtw_calibrate(lone, map, 10.0);
    CHECK(std::fabs(lone.t0 - 5.0) <= 0.05);
    CHECK(std::fabs(lone.t1 - 5.4) <= 0.05);
}

// Speech at about -50 dB is far above the quietest sound that counts.
void quiet_speech_is_cut_like_loud_speech() {
    const VoiceMap map         = map_of(audio_levels(4.0, {
                                                              { 0.5, 1.0, 0.00316 },
                                                              { 2.0, 2.8, 0.00316 }
    }));
    TimedWord      after_pause = word(" b", 1, 1.3, 2.4);
    transcribe::whisper::dtw_calibrate(after_pause, map, 4.0);
    CHECK(near(after_pause.t0, 2.0));
    CHECK(near(after_pause.t1, 2.46));
    TimedWord before_pause = word(" d", 1, 0.6, 1.6);
    transcribe::whisper::dtw_calibrate(before_pause, map, 4.0);
    CHECK(near(before_pause.t0, 0.66));
    CHECK(near(before_pause.t1, 1.0));
}

// An entry emptied by the first pass must not collect or redirect later marks.
void an_emptied_mark_does_not_pull_later_marks() {
    std::vector<TimedWord> words = { word(" Hello", 1), word(" (", 1), word("world", 1), word(")", 1), word(".", 1) };
    transcribe::whisper::merge_punctuation(words);
    CHECK(words.size() == 2);
    if (words.size() == 2) {
        CHECK(words[0].text == " Hello");
        CHECK(words[1].text == " (world).");
        CHECK(words[1].tokens.size() == 4);
    }
}

// A last window with no real audio left: no words, not words at time zero.
void a_window_without_audio_gives_no_words() {
    constexpr int            sot_len  = 1;
    constexpr int            n_tokens = sot_len + 1 + 2 + 1;
    const std::vector<float> head(static_cast<size_t>(n_tokens) * 32, 0.0f);
    const std::vector<int>   starts =
        transcribe::whisper::dtw_token_frames({ head }, n_tokens, 32, /*n_frames=*/0, sot_len, 1.0f);
    CHECK(starts.empty());
    std::vector<std::vector<TimedWord>> segments = { { word(" a", 1), word(" b", 1) } };
    transcribe::whisper::dtw_word_times(segments, starts);
    CHECK(segments[0].empty());
}

// Segment corrections can leave a word starting inside the one before it.
void words_stay_in_order() {
    using transcribe::whisper::keep_in_order;
    // One end far too late: that end alone is shortened.
    int64_t a0 = 1000, a1 = 11000, b0 = 1500, b1 = 1800, c0 = 2000, c1 = 2400;
    keep_in_order(a0, a1, b0, b1);
    keep_in_order(b0, b1, c0, c1);
    CHECK(a1 == 1500);
    CHECK(b0 == 1500 && b1 == 1800);
    CHECK(c0 == 2000 && c1 == 2400);

    // Starts out of order: the later start moves up and the earlier end follows.
    int64_t d0 = 2000, d1 = 2200, e0 = 1000, e1 = 1200;
    keep_in_order(d0, d1, e0, e1);
    CHECK(e0 == 2000 && e1 == 2000);
    CHECK(d1 == 2000);
}

// A prompt of sot, notimestamps, two text tokens and eot. Each row that the
// path walks attends to its own block of frames.
void alignment_follows_the_attention() {
    constexpr int sot_len  = 1;
    constexpr int n_tokens = sot_len + 1 + 2 + 1;  // sot, notimestamps, 2 text, eot
    constexpr int n_frames = 30;
    constexpr int stride   = 32;

    // Row sot_len + i predicts token i of [text, text, eot].
    std::vector<float> head(static_cast<size_t>(n_tokens) * stride, 0.0f);
    const int          peak[3][2] = {
        { 0,  10 },
        { 10, 20 },
        { 20, 30 }
    };
    for (int i = 0; i < 3; ++i) {
        for (int f = peak[i][0]; f < peak[i][1]; ++f) {
            head[static_cast<size_t>(sot_len + i) * stride + f] = 20.0f;
        }
    }
    const std::vector<int> starts =
        transcribe::whisper::dtw_token_frames({ head }, n_tokens, stride, n_frames, sot_len, 1.0f);
    CHECK(starts.size() == 3);
    if (starts.size() == 3) {
        CHECK(starts[0] == 0);
        CHECK(std::abs(starts[1] - 10) <= 1);
        CHECK(std::abs(starts[2] - 20) <= 1);
    }
    CHECK(transcribe::whisper::dtw_token_frames({}, n_tokens, stride, n_frames, sot_len, 1.0f).empty());
}

void word_times_come_from_token_starts() {
    std::vector<std::vector<TimedWord>> segments = {
        { word(" one", 1), word(" two", 2), word(".", 1) }
    };
    // Start frames (20 ms) of the four tokens plus eot.
    transcribe::whisper::dtw_word_times(segments, { 0, 10, 15, 20, 21 });
    const std::vector<TimedWord> & words = segments[0];
    CHECK(words.size() == 2);
    if (words.size() == 2) {
        CHECK(words[0].text == " one");
        CHECK(near(words[0].t0, 0.0));
        CHECK(near(words[0].t1, 0.2));
        // The full stop joins the word before it without moving its times.
        CHECK(words[1].text == " two.");
        CHECK(near(words[1].t0, 0.2));
        CHECK(near(words[1].t1, 0.4));
    }
}

void no_text_crosses_a_segment() {
    // The second segment starts without a space and with a mark: neither may
    // move to the first segment.
    std::vector<std::vector<TimedWord>> segments = {
        { word(" Take", 1), word(" one", 1) },
        { word("Take", 1), word(" two", 1) },
        { word(".", 1) }
    };
    transcribe::whisper::dtw_word_times(segments, { 0, 10, 20, 30, 40, 50 });
    CHECK(segments[0].size() == 2 && segments[0][1].text == " one");
    CHECK(segments[1].size() == 2 && segments[1][0].text == "Take");
    CHECK(segments[1].size() == 2 && near(segments[1][0].t0, 0.4));
    CHECK(segments[2].size() == 1 && segments[2][0].text == ".");
}

std::vector<TimedWord> timed(const std::vector<std::string> & texts, const char * language = "en") {
    std::vector<TimedWord> words;
    for (const auto & t : texts) {
        const double at = static_cast<double>(words.size());
        words.push_back(word(t, 1, at, at + 0.5));
    }
    transcribe::whisper::join_marks(words, language);
    return words;
}

void marks_inside_a_word_join_it_again() {
    const std::vector<TimedWord> joined = timed({ " d", "'eau", " T", "-rex.", " Puis" });
    CHECK(joined.size() == 3);
    if (joined.size() == 3) {
        CHECK(joined[0].text == " d'eau" && near(joined[0].t0, 0.0) && near(joined[0].t1, 1.5));
        CHECK(joined[1].text == " T-rex." && near(joined[1].t0, 2.0) && near(joined[1].t1, 3.5));
        CHECK(joined[2].text == " Puis" && near(joined[2].t0, 4.0));
        CHECK(joined[0].tokens.size() == 2);
    }
    CHECK(timed({ " 30", ".000" }).size() == 1);
    // A lone mark written against a word is part of it, so a caller can join the rows with spaces.
    const std::vector<TimedWord> sharp = timed({ " C", "#", " 50", "%", " well", "-", " then" });
    CHECK(sharp.size() == 4);
    if (sharp.size() == 4) {
        CHECK(sharp[0].text == " C#" && near(sharp[0].t1, 1.5));
        CHECK(sharp[1].text == " 50%" && sharp[2].text == " well-" && sharp[3].text == " then");
    }
    // Not joined: a mark after a space, and the first word.
    CHECK(timed({ " say", " \"no" }).size() == 2);
    CHECK(timed({ " you", " &", " me" }).size() == 3);
    CHECK(timed({ "'em", " all" }).size() == 2);
    CHECK(timed({}).empty());
    // Written without spaces, a mark has no space in front of it by nature, so a lone one stays its own row.
    CHECK(timed({ "\xe3\x81\xaf", "@", "Open" }, "ja").size() == 3);
    CHECK(timed({ "1", "+", "1", "=", "2" }, "ja").size() == 5);
    CHECK(timed({ "30", ".000" }, "zh").size() == 1);
}

void a_long_first_word_after_a_pause_is_shortened() {
    std::vector<TimedWord> words           = { word(" late", 1, 0.0, 5.0), word(" next", 1, 5.0, 5.3) };
    double                 last_speech_end = 0.0;
    transcribe::whisper::dtw_segment_fixups(words, { 4.6, 5.3 }, 0.3, last_speech_end);
    CHECK(words[0].t0 > 4.0);
    CHECK(near(words[0].t1, 5.0));
    CHECK(near(last_speech_end, 5.3));
}

void calibration_moves_later_and_cuts_silence() {
    const std::vector<float> pcm = audio(4.0, {
                                                  { 0.5, 1.0 },
                                                  { 2.0, 2.8 }
    });
    const VoiceMap           map = transcribe::whisper::voice_map(pcm.data(), static_cast<int>(pcm.size()));

    // Inside sound: only the 60 ms shift.
    TimedWord inside = word(" a", 1, 0.6, 0.8);
    transcribe::whisper::dtw_calibrate(inside, map, 4.0);
    CHECK(near(inside.t0, 0.66));
    CHECK(near(inside.t1, 0.86));

    // Span reaching back into the pause: the start moves up to the sound.
    TimedWord after_pause = word(" b", 1, 1.3, 2.4);
    transcribe::whisper::dtw_calibrate(after_pause, map, 4.0);
    CHECK(near(after_pause.t0, 2.0));
    CHECK(near(after_pause.t1, 2.46));

    // Span opening with the tail of the word before: the tail is dropped.
    TimedWord with_tail = word(" c", 1, 0.8, 2.4);
    transcribe::whisper::dtw_calibrate(with_tail, map, 4.0);
    CHECK(near(with_tail.t0, 2.0));

    // Span running into the pause: the end comes back to the sound.
    TimedWord before_pause = word(" d", 1, 0.6, 1.6);
    transcribe::whisper::dtw_calibrate(before_pause, map, 4.0);
    CHECK(near(before_pause.t1, 1.0));

    // No sound in the span, and past the end of the audio: times stay in order.
    TimedWord silent = word(" e", 1, 1.3, 1.6);
    transcribe::whisper::dtw_calibrate(silent, map, 4.0);
    CHECK(near(silent.t0, 1.36));
    TimedWord beyond = word(" f", 1, 3.99, 4.5);
    transcribe::whisper::dtw_calibrate(beyond, map, 4.0);
    CHECK(near(beyond.t0, 4.0));
    CHECK(near(beyond.t1, 4.0));

    // Audio shorter than one frame has no map and keeps the shifted times.
    const std::vector<float> tiny(100, 0.1f);
    const VoiceMap           none = transcribe::whisper::voice_map(tiny.data(), static_cast<int>(tiny.size()));
    TimedWord                w    = word(" g", 1, 0.0, 0.001);
    transcribe::whisper::dtw_calibrate(w, none, 100.0 / 16000.0);
    CHECK(w.t0 <= w.t1);
}

}  // namespace

int main() {
    alignment_follows_the_attention();
    word_times_come_from_token_starts();
    no_text_crosses_a_segment();
    marks_inside_a_word_join_it_again();
    a_long_first_word_after_a_pause_is_shortened();
    calibration_moves_later_and_cuts_silence();
    a_short_word_before_a_pause_stays();
    a_quiet_speaker_is_judged_by_the_sound_around_them();
    nonstop_speech_keeps_its_soft_sounds();
    a_lone_word_in_digital_silence_is_trimmed();
    quiet_speech_is_cut_like_loud_speech();
    an_emptied_mark_does_not_pull_later_marks();
    a_window_without_audio_gives_no_words();
    words_stay_in_order();
    return g_failures == 0 ? 0 : 1;
}
