// The alphabet lock: which pieces each language may write, how a choice moves
// inside it, and that the TDT decoder really uses it. No model file.

#include "arch/parakeet/language_lock.h"
#include "arch/parakeet/parakeet.h"
#include "ggml-backend.h"

#include <cstdio>
#include <string>
#include <vector>

namespace pk = transcribe::parakeet;

namespace {

int g_failures = 0;

void check(const std::string & what, long long got, long long expected) {
    if (got != expected) {
        std::fprintf(stderr, "FAIL %s: got %lld, expected %lld\n", what.c_str(), got, expected);
        ++g_failures;
    }
}

#define M "\xE2\x96\x81"  // the word marker, U+2581

const std::vector<std::string> kPieces = {
    M "the",                                 // 0 English word, blocked in French
    M "le",                                  // 1 Latin
    M "\xD0\xBA\xD0\xBE\xD1\x82",            // 2 Cyrillic
    M "\xCE\xB3\xCE\xAC\xCF\x84\xCE\xB1",    // 3 Greek
    "<unk>",                                 // 4 control
    M,                                       // 5 a bare word marker
    ".",                                     // 6
    "\xE2\x82\xAC",                          // 7 euro sign
    M "The",                                 // 8 blocked in French
    "\xC3\xA9",                              // 9 e acute
    "12",                                    // 10
    M "theme",                               // 11 only the whole word is blocked
};
constexpr int kBlank = 12;

void check_allowed(const char * language, const std::vector<int> & expected) {
    const pk::LanguageLock lock = pk::make_language_lock(kPieces, kBlank, language);
    for (int i = 0; i < static_cast<int>(kPieces.size()); ++i) {
        int want = 0;
        for (int e : expected) {
            want = want != 0 || e == i ? 1 : 0;
        }
        check(std::string(language) + " allows piece " + std::to_string(i),
              i < static_cast<int>(lock.allowed.size()) && lock.allowed[static_cast<size_t>(i)] != 0, want);
    }
}

void rules() {
    check_allowed("de", { 0, 1, 5, 6, 7, 8, 9, 10, 11 });
    check_allowed("FR", { 0, 1, 5, 6, 7, 8, 9, 10, 11 });
    check_allowed("ru", { 2, 5, 6, 7, 10 });
    check_allowed("uk", { 2, 5, 6, 7, 10 });
    check_allowed("el", { 3, 5, 6, 7, 10 });

    for (const char * none : { "", "auto", "ja", "zh" }) {
        check(std::string("no lock for '") + none + "'", pk::make_language_lock(kPieces, kBlank, none).empty(), 1);
    }
    check("no lock for null", pk::make_language_lock(kPieces, kBlank, nullptr).empty(), 1);

    const pk::LanguageLock french = pk::make_language_lock(kPieces, kBlank, "fr");
    for (int i = 0; i < static_cast<int>(kPieces.size()); ++i) {
        check("fr blocks piece " + std::to_string(i), french.blocked[static_cast<size_t>(i)] != 0, i == 0 || i == 8);
    }
    check("de blocks nothing", pk::make_language_lock(kPieces, kBlank, "de").blocked.empty(), 1);
}

void choices() {
    // Scores for the 12 pieces and blank.
    std::vector<float> s(kBlank + 1, 0.0f);
    s[2]      = 9.0f;  // Cyrillic wins on its own
    s[0]      = 8.0f;  // then "the"
    s[1]      = 7.0f;  // then "le"
    s[3]      = 6.0f;  // then Greek
    s[kBlank] = 5.0f;
    const auto pick = [&](const char * language, int choice) {
        return pk::locked_choice(s.data(), static_cast<int>(s.size()), kBlank, choice,
                                 pk::make_language_lock(kPieces, kBlank, language));
    };
    check("no language keeps the choice", pick("auto", 2), 2);
    check("German leaves Cyrillic for the best Latin piece", pick("de", 2), 0);
    check("French leaves the blocked word too", pick("fr", 2), 1);
    check("French blocks an English word the model chose", pick("fr", 0), 1);
    check("a choice inside the lock stays", pick("ru", 2), 2);
    check("Greek takes its best piece", pick("el", 2), 3);
    check("blank stays blank", pick("el", kBlank), kBlank);
    check("<unk> stays", pick("el", 4), 4);
    std::vector<float> loud_unknown = s;
    loud_unknown[4]                 = 20.0f;
    check("<unk> is never the replacement",
          pk::locked_choice(loud_unknown.data(), static_cast<int>(loud_unknown.size()), kBlank, 2,
                            pk::make_language_lock(kPieces, kBlank, "el")),
          3);

    // Blank scores above every allowed piece: the word is still written.
    std::vector<float> loud_blank = s;
    loud_blank[kBlank]            = 100.0f;
    check("a word never becomes blank",
          pk::locked_choice(loud_blank.data(), static_cast<int>(loud_blank.size()), kBlank, 2,
                            pk::make_language_lock(kPieces, kBlank, "el")),
          3);
}

void final_sigma() {
    const std::string nu = "\xCE\xBD", word = M "\xCE\xB1", letters = "\xCE\xB9", question = "\xCD\xBE";
    const std::string unk = "<unk>", tag = "<|en|>", stop = ".", latin = "ok", digit = "2", marker = M;

    // Which piece of `pieces` got marked, as a bit per position.
    const auto marks = [](const std::vector<std::string> & pieces) {
        std::vector<const std::string *> views;
        std::vector<uint8_t>             special;
        for (const std::string & piece : pieces) {
            views.push_back(&piece);
            special.push_back(!piece.empty() && piece.front() == '<' ? 1 : 0);
        }
        long long bits = 0;
        const std::vector<uint8_t> found = pk::mark_greek_final_sigma(views, special);
        for (size_t i = 0; i < found.size(); ++i) {
            bits |= found[i] != 0 ? 1LL << i : 0;
        }
        return bits;
    };
    check("sigma at the end of the text", marks({ nu, unk }), 2);
    check("sigma before a new word", marks({ nu, unk, word }), 2);
    check("sigma before a full stop", marks({ nu, unk, stop }), 2);
    check("sigma before a Greek question mark", marks({ nu, unk, question }), 2);
    check("not inside a Greek word", marks({ nu, unk, letters }), 0);
    check("not before Latin letters", marks({ nu, unk, latin }), 0);
    check("not before a digit", marks({ nu, unk, digit }), 0);
    check("a special piece after it is passed over: the word goes on", marks({ nu, unk, tag, letters }), 0);
    check("a special piece after it is passed over: the word ends", marks({ nu, unk, tag, word }), 2);
    check("a special piece after it is passed over: the text ends", marks({ nu, unk, tag }), 2);
    check("two unknowns give one sigma", marks({ nu, unk, unk, word }), 2);
    check("two unknowns inside a word give none", marks({ nu, unk, unk, letters }), 0);
    check("not at the start", marks({ unk, word }), 0);
    check("not after a Latin word", marks({ latin, unk }), 0);
    check("not after a bare word marker", marks({ marker, unk }), 0);
    check("not after punctuation", marks({ stop, unk }), 0);
    check("an empty decode has no marks", marks({}), 0);
}

// A decoder over two words and blank that wants word 0 on frame 0 and blank
// everywhere else. With word 0 locked out it must write word 1 instead.
void in_the_decoder() {
    constexpr int kVocab = 2, kDurations = 3, kJointN = kVocab + 1 + kDurations, kPred = 2, kFrames = 4;

    ggml_init_params params{ 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context *   ctx     = ggml_init(params);
    ggml_backend_t   backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    pk::ParakeetModel model;
    auto              vec = [&](int n) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); };
    auto              mat = [&](int in, int out) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, out); };

    auto & pred  = model.weights.predictor;
    auto & joint = model.weights.joint;
    pred.embed_w = mat(kPred, kVocab + 1);
    pred.lstm.resize(1);
    pred.lstm[0].Wx = mat(kPred, 4 * kPred);
    pred.lstm[0].Wh = mat(kPred, 4 * kPred);
    pred.lstm[0].b  = vec(4 * kPred);
    joint.enc_w     = mat(1, 1);
    joint.enc_b     = vec(1);
    joint.pred_w    = mat(kPred, 1);
    joint.pred_b    = vec(1);
    joint.out_w     = mat(1, kJointN);
    joint.out_b     = vec(kJointN);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const std::vector<float> zero(static_cast<size_t>(ggml_nelements(t)), 0.0f);
        ggml_backend_tensor_set(t, zero.data(), 0, ggml_nbytes(t));
    }
    // Classes: word 0, word 1, blank, duration 0, duration 1, duration 2.
    const float enc_w[] = { 1.0f };
    const float out_w[] = { 10.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float out_b[] = { 0.0f, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f };
    ggml_backend_tensor_set(joint.enc_w, enc_w, 0, sizeof(enc_w));
    ggml_backend_tensor_set(joint.out_w, out_w, 0, sizeof(out_w));
    ggml_backend_tensor_set(joint.out_b, out_b, 0, sizeof(out_b));

    auto & hp                  = model.hparams;
    hp.head_kind               = pk::HeadKind::TDT;
    hp.enc_d_model             = 1;
    hp.pred_hidden             = kPred;
    hp.pred_n_layers           = 1;
    hp.pred_vocab              = kVocab + 1;
    hp.joint_hidden            = 1;
    hp.joint_activation        = "relu";
    hp.joint_num_extra_outputs = kDurations;
    hp.tdt_durations           = { 0, 1, 2 };
    hp.tdt_max_symbols         = 10;

    {
        pk::HostDecoderWeights weights;
        check("decoder weights", pk::build_host_decoder_weights(model, weights), TRANSCRIBE_OK);
        const std::vector<float> frames = { 1.0f, 0.0f, 0.0f, 0.0f };
        const auto               decode = [&](const pk::LanguageLock * lock) {
            std::vector<pk::TdtToken> tokens;
            check("decode", pk::decode_tdt_greedy(weights, frames.data(), kFrames, 1, 1, tokens, nullptr, lock),
                  TRANSCRIBE_OK);
            return tokens;
        };
        const auto             free_run = decode(nullptr);
        const pk::LanguageLock greek =
            pk::make_language_lock({ M "ok", M "\xCE\xBD\xCE\xB1\xCE\xB9" }, /*blank_id=*/kVocab, "el");
        const auto locked = decode(&greek);
        check("words without a lock", free_run.empty() ? -1 : free_run.front().id, 0);
        check("words with the Greek lock", locked.empty() ? -1 : locked.front().id, 1);
        for (const auto & token : locked) {
            check("every locked word is Greek", token.id, 1);
        }
        check("the lock changes no word count", static_cast<long long>(locked.size()),
              static_cast<long long>(free_run.size()));
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

}  // namespace

int main(void) {
    rules();
    choices();
    final_sigma();
    in_the_decoder();
    return g_failures == 0 ? 0 : 1;
}
