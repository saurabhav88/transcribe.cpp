// A TDT decoder that keeps choosing a word of duration 0 on one encoder frame
// must move on after tdt_max_symbols words, under the global step budget too.
// Without that limit one frame spends the whole budget: the word is written
// hundreds of times, the rest of the audio is never decoded and the run still
// returns OK. No model file: a one-unit joint whose choice follows the frame.

#include "arch/parakeet/parakeet.h"
#include "ggml-backend.h"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace pk = transcribe::parakeet;

namespace {

int g_failures = 0;

void check(const char * what, long long got, long long expected) {
    if (got != expected) {
        std::fprintf(stderr, "FAIL %s: got %lld, expected %lld\n", what, got, expected);
        ++g_failures;
    }
}

constexpr int kVocab      = 2;  // two words; blank is id 2
constexpr int kDurations  = 3;  // 0, 1, 2 frames
constexpr int kJointN     = kVocab + 1 + kDurations;
constexpr int kPred       = 2;
constexpr int kFrames     = 20;
constexpr int kMaxSymbols = 10;

struct Weights {
    ggml_context *        ctx     = nullptr;
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t buffer  = nullptr;
    ~Weights() {
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }
};

void set(ggml_tensor * t, const std::vector<float> & values) {
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
}

// The joint sees one number per frame: 1 on a "stuck" frame, 0 elsewhere.
// On 1 it picks word 0 with duration 0; on 0 it picks blank with duration 1.
bool build(Weights & w, pk::ParakeetModel & model) {
    ggml_init_params params{ 64 * ggml_tensor_overhead(), nullptr, true };
    w.ctx     = ggml_init(params);
    w.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (w.ctx == nullptr || w.backend == nullptr) {
        return false;
    }
    auto vec = [&](int n) { return ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, n); };
    auto mat = [&](int in, int out) { return ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, in, out); };

    auto & pred = model.weights.predictor;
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

    w.buffer = ggml_backend_alloc_ctx_tensors(w.ctx, w.backend);
    if (w.buffer == nullptr) {
        return false;
    }
    for (ggml_tensor * t = ggml_get_first_tensor(w.ctx); t != nullptr; t = ggml_get_next_tensor(w.ctx, t)) {
        set(t, std::vector<float>(static_cast<size_t>(ggml_nelements(t)), 0.0f));
    }

    // Classes: word 0, word 1, blank, duration 0, duration 1, duration 2.
    set(joint.enc_w, { 1.0f });
    set(joint.out_w, { 10.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f });
    set(joint.out_b, { 0.0f, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f });

    auto & hp                    = model.hparams;
    hp.head_kind                 = pk::HeadKind::TDT;
    hp.enc_d_model               = 1;
    hp.pred_hidden               = kPred;
    hp.pred_n_layers             = 1;
    hp.pred_vocab                = kVocab + 1;
    hp.joint_hidden              = 1;
    hp.joint_activation          = "relu";
    hp.joint_num_extra_outputs   = kDurations;
    hp.tdt_durations             = { 0, 1, 2 };
    hp.tdt_max_symbols           = kMaxSymbols;
    hp.tdt_global_symbol_budget  = false;
    return true;
}

void run(const char * name, pk::ParakeetModel & model, bool global_budget, const std::vector<int> & stuck) {
    model.hparams.tdt_global_symbol_budget = global_budget;
    pk::HostDecoderWeights weights;
    if (pk::build_host_decoder_weights(model, weights) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: decoder weights\n", name);
        ++g_failures;
        return;
    }
    std::vector<float> frames(kFrames, 0.0f);
    for (int frame : stuck) {
        frames[static_cast<size_t>(frame)] = 1.0f;
    }
    std::vector<pk::TdtToken> tokens;
    const transcribe_status   status =
        pk::decode_tdt_greedy(weights, frames.data(), kFrames, /*d_enc=*/1, /*n_threads=*/1, tokens);
    check((std::string(name) + " status").c_str(), status, TRANSCRIBE_OK);

    std::map<int, int> per_frame;
    for (const auto & token : tokens) {
        ++per_frame[token.step_at_emit];
    }
    const std::string label(name);
    check((label + " words in all").c_str(), static_cast<long long>(tokens.size()),
          static_cast<long long>(stuck.size()) * kMaxSymbols);
    for (int frame : stuck) {
        check((label + " words at frame " + std::to_string(frame)).c_str(), per_frame[frame], kMaxSymbols);
    }
}

}  // namespace

int main(void) {
    Weights           storage;  // outlives the model that borrows its tensors
    pk::ParakeetModel model;
    if (!build(storage, model)) {
        std::fprintf(stderr, "FAIL: could not build the test weights\n");
        return 1;
    }
    // The second stuck frame is only reached if the first one did not eat the budget.
    run("global budget", model, /*global_budget=*/true, { 0, 5 });
    run("limit per frame", model, /*global_budget=*/false, { 0, 5 });
    return g_failures == 0 ? 0 : 1;
}
