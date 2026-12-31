#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

common_speculative_cuts common_speculative_get_cuts(const common_params_sampling & params) {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_SPEC_DRAFT_CUTS");
        return !env || std::atoi(env) != 0;
    }();

    common_speculative_cuts result;

    // mirostat replaces the sampler chain
    if (!enabled || params.mirostat != 0) {
        return result;
    }

    result.samplers.clear();
    for (const auto type : params.samplers) {
        switch (type) {
            case COMMON_SAMPLER_TYPE_TOP_K:
                result.top_k = std::max(0, params.top_k);
                break;
            case COMMON_SAMPLER_TYPE_TOP_P:
            case COMMON_SAMPLER_TYPE_MIN_P:
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                result.samplers.push_back(type);
                break;
            default:
                break;
        }
    }
    result.top_p    = params.top_p;
    result.min_p    = params.min_p;
    result.min_keep = params.min_keep;

    return result;
}

// what the sampler of a sequence was built with
struct spec_sampling {
    float    temp  = NAN; // no request matches it, so the first one builds the sampler
    uint32_t seed  = 0;
    int32_t  top_k = 0;

    common_speculative_cuts cuts;
};

// Use the request's temperature, seed and cuts with the drafter's top-k (0 = none).
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<spec_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed,
        const common_speculative_cuts & cuts = {},
        int32_t top_k = 10) {
    cfg.resize(smpls.size());

    auto & cur = cfg[seq_id];

    if (cuts.top_k > 0) {
        top_k = top_k > 0 ? std::min(top_k, cuts.top_k) : cuts.top_k;
    }

    if (cur.temp == temp && cur.seed == seed && cur.top_k == top_k && cur.cuts == cuts) {
        return;
    }

    cur = { temp, seed, top_k, cuts };

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = top_k;
    sparams.top_p    = cuts.top_p;
    sparams.min_p    = cuts.min_p;
    sparams.min_keep = cuts.min_keep;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = cuts.samplers;
    if (top_k > 0) {
        sparams.samplers.insert(sparams.samplers.begin(), COMMON_SAMPLER_TYPE_TOP_K);
    }

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

// the same cuts and temperature as a plain chain, for drafters that pick the token themselves
static llama_sampler_ptr spec_cut_chain(float temp, const common_speculative_cuts & cuts) {
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (cuts.top_k > 0) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(cuts.top_k));
    }
    for (const auto type : cuts.samplers) {
        switch (type) {
            case COMMON_SAMPLER_TYPE_TOP_P:       llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(cuts.top_p, cuts.min_keep)); break;
            case COMMON_SAMPLER_TYPE_MIN_P:       llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(cuts.min_p, cuts.min_keep)); break;
            case COMMON_SAMPLER_TYPE_TEMPERATURE: llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(temp));                       break;
            default: GGML_ABORT("unexpected sampler type");
        }
    }
    return chain;
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    // Adaptive draft length.
    //
    // Drafting more tokens than the target will accept is pure waste: the draft
    // pays for every token it proposes, and the target verifies all of them, but
    // everything after the first rejection is discarded. A fixed n_max therefore
    // overshoots on unpredictable content (prose) and undershoots on predictable
    // content (JSON, verbatim quoting) -- which is exactly why MTP measures worse
    // at n=7 than at n=3 on every content class while DFlash2 prefers 7.
    //
    // Track an EMA of how many tokens the target actually accepted per draft and
    // size the next draft just above it. Sizing to ema+1 keeps one token of
    // headroom so the estimate can climb again when content becomes predictable.
    // The action censors the measurement: if every drafted token is accepted we
    // only learn the true acceptance was *at least* n_drafted, never how much
    // further it would have gone. Averaging a censored sample would ratchet the
    // draft length down and strand it there. So the two outcomes are treated as
    // different observations:
    //   partial accept -> uncensored, we saw the exact stopping point: track it
    //   full accept    -> censored, a lower bound only: probe upward instead
    // Backing off is averaged (gentle), probing is additive (faster), so the
    // controller recovers quickly when content turns predictable again.
    std::vector<float>   acc_ema;      // per-seq EMA of accepted tokens per draft
    std::vector<int32_t> n_last_draft; // per-seq size of the draft just issued
    bool adaptive_n = false;           // enabled by --spec-draft-adaptive

    static constexpr float acc_ema_alpha  = 0.25f; // ~4-step memory
    static constexpr float acc_ema_probe  = 1.0f;  // additive growth on a clean draft
    static constexpr float acc_ema_init   = 2.0f;

    // EXPERIMENTAL, OFF BY DEFAULT -- shape bucketing.
    //
    // Enabled only by setting LLAMA_SPEC_ADAPTIVE_BUCKETS. With the variable unset
    // this whole mechanism is bypassed and adaptive drafting behaves exactly as
    // upstream, so nothing below can affect a default build.
    //
    // Motivation: the EMA wants an arbitrary integer draft length, but the draft
    // length sets the batch shape, and some backends key graph reuse on the shape.
    // The meta backend under -sm tensor rebuilds the split state of every node for
    // every device whenever the graph uid changes (ggml_backend_meta_graph_compute).
    // Measured on 4xV100 + MTP, a draft that changes length every step costs ~2.5x
    // the throughput of a fixed-length one: an adaptive draft averaging 5.15 tokens
    // paid 125 ms/step where a fixed 6.77-token draft paid 56. One shape change is
    // worth about 69 ms, i.e. more than a whole decode step.
    //
    // Snapping the length to a short ladder of fixed rungs, with a deadband so a rung
    // has to be wanted repeatedly before it is adopted, recovers most of that: rungs
    // {2,7} with deadband 8 measured 59.4 prose / 84.6 json against raw adaptive's
    // 24.3 / 35.1.
    //
    // It is off by default because it still does not beat simply choosing n_max:
    // fixed n=2 gets 63.3 on prose and fixed n=7 gets 94.9 on json, and the bucketed
    // two-class mean (72.0) merely lands between those of the two fixed settings
    // (71.4 and 73.1). Adaptation speed and shape stability trade directly against
    // each other -- deadband 32 held the shape but sat ~36 drafts on the wrong rung,
    // deadband 8 adapted but thrashed enough to widen prose spread to 13%. Kept in
    // tree because it isolates the cost cleanly and is the starting point if the
    // backend ever makes a shape change cheap.
    std::vector<int32_t> n_buckets;         // ascending ladder of allowed draft lengths
    std::vector<int32_t> bucket_cur;        // per-seq committed rung (-1 = none yet)
    std::vector<int32_t> bucket_want;       // per-seq rung currently being argued for
    std::vector<int32_t> bucket_want_n;     // per-seq consecutive drafts wanting it

    // Deadband, in drafts. The EMA is inherently oscillatory (+1 on every clean
    // accept, averaged back down on a rejection), so it recrosses rung boundaries
    // constantly; the deadband is what turns that into a rare shape change rather
    // than a frequent one. Tunable with LLAMA_SPEC_ADAPTIVE_DEADBAND.
    int32_t bucket_switch_after = [] {
        const char * env = std::getenv("LLAMA_SPEC_ADAPTIVE_DEADBAND");
        const int32_t v = env ? atoi(env) : 0;
        return v > 0 ? v : 8;
    }();

    // Opt-in only: LLAMA_SPEC_ADAPTIVE_BUCKETS=2,7 for an explicit ladder, or
    // LLAMA_SPEC_ADAPTIVE_BUCKETS=auto for powers of two below the ceiling plus the
    // ceiling itself (n_max=7 -> 1,2,4,7). Unset leaves bucketing disabled.
    bool bucket_init = false;

    void init_buckets(int32_t n_cfg) {
        if (bucket_init) {
            return;
        }
        bucket_init = true;

        const char * env = std::getenv("LLAMA_SPEC_ADAPTIVE_BUCKETS");
        if (!env || !*env) {
            return; // disabled: n_buckets stays empty
        }

        if (std::strcmp(env, "auto") == 0) {
            for (int32_t v = 1; v < n_cfg; v *= 2) {
                n_buckets.push_back(v);
            }
            n_buckets.push_back(n_cfg);
        } else {
            std::stringstream ss(env);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const int32_t v = atoi(tok.c_str());
                if (v > 0 && v <= n_cfg) {
                    n_buckets.push_back(v);
                }
            }
            std::sort(n_buckets.begin(), n_buckets.end());
            n_buckets.erase(std::unique(n_buckets.begin(), n_buckets.end()), n_buckets.end());
        }

        if (n_buckets.empty()) {
            SPC_WRN("LLAMA_SPEC_ADAPTIVE_BUCKETS='%s' yielded no usable rung for n_max=%d - "
                    "bucketing stays disabled\n", env, n_cfg);
            return;
        }

        std::string s;
        for (size_t i = 0; i < n_buckets.size(); ++i) {
            s += (i ? "," : "") + std::to_string(n_buckets[i]);
        }
        SPC_INF("EXPERIMENTAL adaptive draft bucketing enabled: rungs [%s], deadband %d drafts\n",
                s.c_str(), bucket_switch_after);
    }

    // nearest rung to n_want, clamped into [n_lo, n_cfg]
    int32_t snap_to_bucket(int32_t n_want, int32_t n_lo, int32_t n_cfg) const {
        const auto dist = [n_want](int32_t v) { return v > n_want ? v - n_want : n_want - v; };

        int32_t best = -1;
        for (const int32_t b : n_buckets) {
            if (b < n_lo || b > n_cfg) {
                continue;
            }
            if (best < 0 || dist(b) < dist(best)) {
                best = b;
            }
        }
        // no rung survives the clamp (e.g. n_min above every rung): fall back to the clamp
        return best < 0 ? std::max(n_lo, std::min(n_cfg, n_want)) : best;
    }

    void update_acc_ema(llama_seq_id seq_id, uint16_t n_accepted) {
        if (seq_id < 0 || (size_t) seq_id >= acc_ema.size()) {
            return;
        }
        const int32_t n_drafted = n_last_draft[seq_id];
        if (n_drafted > 0 && (int32_t) n_accepted >= n_drafted) {
            acc_ema[seq_id] += acc_ema_probe;   // censored: lower bound, probe up
        } else {
            acc_ema[seq_id] = (1.0f - acc_ema_alpha) * acc_ema[seq_id] + acc_ema_alpha * (float) n_accepted;
        }
        n_last_draft[seq_id] = 0;
    }

    // reset on a new prompt / reused server slot; never mid-generation, since
    // tracking content drift within a response is the point of the EMA
    void reset_acc_ema(llama_seq_id seq_id) {
        if (seq_id >= 0 && (size_t) seq_id < acc_ema.size()) {
            acc_ema[seq_id]       = acc_ema_init;
            n_last_draft[seq_id]  = 0;
            bucket_cur[seq_id]    = -1;
            bucket_want[seq_id]   = -1;
            bucket_want_n[seq_id] = 0;
        }
    }

    // effective draft length for this step, never above the configured n_max
    int32_t adaptive_n_draft(llama_seq_id seq_id, int32_t n_cfg, int32_t n_min) {
        if (!adaptive_n || seq_id < 0 || (size_t) seq_id >= acc_ema.size()) {
            return n_cfg;
        }
        init_buckets(n_cfg);

        const int32_t n_want = (int32_t) std::lround(acc_ema[seq_id]);
        acc_ema[seq_id]      = std::min(acc_ema[seq_id], (float) n_cfg); // do not let the probe run away

        if (n_buckets.empty()) {
            // bucketing disabled (the default): behave exactly as upstream
            const int32_t n = std::max(std::max(1, n_min), std::min(n_cfg, n_want));
            n_last_draft[seq_id] = n;
            return n;
        }

        const int32_t want = snap_to_bucket(n_want, std::max(1, n_min), n_cfg);

        // deadband: adopt a new rung only once it has been wanted repeatedly
        if (bucket_cur[seq_id] < 0) {
            bucket_cur[seq_id] = want;   // first draft of the sequence, nothing to debounce
        } else if (want != bucket_cur[seq_id]) {
            if (want == bucket_want[seq_id]) {
                bucket_want_n[seq_id]++;
            } else {
                bucket_want  [seq_id] = want;
                bucket_want_n[seq_id] = 1;
            }
            if (bucket_want_n[seq_id] >= bucket_switch_after) {
                bucket_cur   [seq_id] = want;
                bucket_want_n[seq_id] = 0;
            }
        } else {
            bucket_want_n[seq_id] = 0;   // already there, drop any pending argument
        }

        const int32_t n = bucket_cur[seq_id];
        n_last_draft[seq_id] = n;
        return n;
    }

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {
        // start optimistic so a predictable prefix is not throttled from step one
        acc_ema.assign(n_seq, acc_ema_init);
        n_last_draft.assign(n_seq, 0);
        bucket_cur.assign(n_seq, -1);
        bucket_want.assign(n_seq, -1);
        bucket_want_n.assign(n_seq, 0);
    }

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) put the rows held back for seq_id into the draft context, see common_speculative_flush
    virtual void flush(llama_seq_id /*seq_id*/, llama_pos /*pos_end*/) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, common_state_bytes & /*data*/, llama_state_seq_flags /*flags*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const common_state_bytes & /*data*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<spec_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        adaptive_n = this->params.adaptive;
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                if (same_width && t.source) {
                    batch.add_embd(*t.source, t.source_row, n_embd, t.pos.data(), t.seq_id, output);
                    continue;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed, dp.cuts);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const int32_t n_draft_eff = adaptive_n_draft(seq_id, params.n_max, params.n_min);

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens; in keep mode the first one
                // below the floor is still verified, as the last token of the draft
                const bool below_p_min = cur_p->data[0].p < params.p_min;
                if (below_p_min && !params.p_min_keep) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (below_p_min || (n_draft_eff <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        adaptive_n = this->params.adaptive;
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const int32_t n_draft_eff = adaptive_n_draft(seq_id, params.n_max, params.n_min);

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop);
                // in keep mode the first one below the floor is still verified, as the last token
                const bool below_p_min = cur_p->data[0].p < params.p_min;
                if (below_p_min && !params.p_min_keep) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (below_p_min || n_draft_eff <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, common_state_bytes & data, llama_state_seq_flags /*flags*/) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const common_state_bytes & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch; // noise tokens

    // target features for KV cache injection: each row is copied into the batch straight from the extract layers
    //   (llama_batch_ext_add_embd_parts), so the features are read from memory once
    llama_batch_ext_ptr batch_inject;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // the target features stay on the devices: the inject batches name their rows (llama_set_spec_states_device)
    bool states_dev = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        adaptive_n = this->params.adaptive;
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        // an injected row depends on its own target features alone, so when every layer has the window, no draft reads the
        // rows that the end of the batch has moved out of it
        if (n_swa_dft > 1 && llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft)) {
            swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch = common_batch(ctx_dft);
        batch_inject.reset(llama_batch_ext_init(ctx_dft));

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the hidden state the draft was trained on: the layer input (default) or the input of the layer's first block,
        //   which only the hyper-connection targets expose. Upstream drafts name it in dflash.target_feature_tap, ours
        //   in dflash.target_feature
        {
            int block = -1;
            for (const char * key : { "dflash.target_feature_tap", "dflash.target_feature" }) {
                char buf[32] = {};
                if (llama_model_meta_val_str(model_dft, key, buf, sizeof(buf)) < 0) {
                    continue;
                }
                int b = -1;
                if (std::strcmp(buf, "attn_input") == 0 || std::strcmp(buf, "hc_block_input") == 0) {
                    b = 1;
                } else if (std::strcmp(buf, "layer_input") == 0 || std::strcmp(buf, "hc_mean") == 0) {
                    b = 0;
                } else {
                    throw std::runtime_error(std::string("DFlash: unknown ") + key + ": " + buf);
                }
                if (block >= 0 && b != block) {
                    throw std::runtime_error("DFlash: dflash.target_feature_tap and dflash.target_feature disagree");
                }
                block = b;
                LOG_INF("%s: - %s=%s\n", __func__, key, buf);
            }
            if (block == 1 && !llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                throw std::runtime_error("DFlash: the draft reads the input of the layer's first block, which this target does not expose");
            }
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise

        states_dev = llama_set_spec_states_device(ctx_tgt, ctx_dft);
        LOG_INF("%s: - target features on the devices: %s\n", __func__, states_dev ? "yes" : "no");
    }

    // the context features of the last block_size + 1 positions of each sequence, indexed by position: LiliCorr's
    //   scorer and Inkling 2's DSpark head read them (the committed anchor when verification rejects the end of a block);
    //   kept only after init_context_features
    size_t context_rows = 0;
    std::vector<float> context_embd;
    std::vector<llama_pos> context_pos;

    void init_context_features() {
        context_rows = (size_t) block_size + 1;
        const size_t context_slots = (size_t) n_seq * context_rows;
        context_embd.resize(context_slots * (size_t) n_embd_dec);
        context_pos.assign(context_slots, -1);
    }

    // called after the injection of n_chunk rows at positions pos[0 .. n_chunk - 1], while h_nextn still holds their context features
    void store_context_features(llama_seq_id seq_id, const llama_pos * pos, int32_t n_chunk) {
        if (!context_rows) {
            return;
        }
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * context_rows;
            const llama_pos pos_min = std::max(0, pos[n_chunk - 1] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                if (pos[i] < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos[i] % context_rows;
                std::memcpy(context_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                context_pos[slot] = pos[i];
            }
        }
    }

    // the same for rows row0 .. row0 + n_chunk - 1 of batch_in
    void store_context_features(const common_batch & batch_in, llama_seq_id seq_id, int32_t row0, int32_t n_chunk) {
        if (!context_rows) {
            return;
        }
        std::vector<llama_pos> pos(n_chunk);
        for (int32_t i = 0; i < n_chunk; ++i) {
            pos[i] = batch_in.tokens[row0 + i].pos[0];
        }
        store_context_features(seq_id, pos.data(), n_chunk);
    }

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {

        reset_acc_ema(seq_id);
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // the target features go in chunks of a few hundred rows (a row is 133 KB on a 6656-wide target with 5 extract
        // layers): a whole prompt per decode grows the batch and the draft's host compute buffer to ~1 GB, all copies
        // of it miss the cache, and the GPUs wait for the host the whole time (LLAMA_DFLASH_INJECT_CHUNK=0: n_ubatch)
        static const int32_t n_inject_chunk = [] {
            const char * e = std::getenv("LLAMA_DFLASH_INJECT_CHUNK");
            return e ? atoi(e) : 256;
        }();
        const int32_t n_ubatch = n_inject_chunk > 0 ? std::min(n_inject_chunk, (int32_t) llama_n_ubatch(ctx_dft))
                                                    : (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            // on the devices the rows are only named, see llama_set_spec_states_device
            std::vector<const float *> layers(target_layer_ids_n);
            for (uint32_t k = 0; k < target_layer_ids_n && !states_dev; ++k) {
                layers[k] = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                if (!layers[k]) {
                    GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                }
            }

            llama_batch_ext * bx = batch_inject.get();

            std::vector<const float *> parts(target_layer_ids_n);

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // gather target features per extract layer straight into the batch; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                llama_batch_ext_clear(bx);
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t row = i_batch_beg[seq_id] + offset + i;
                    for (uint32_t k = 0; k < target_layer_ids_n && !states_dev; ++k) {
                        parts[k] = layers[k] + (size_t) row * n_embd_tgt;
                    }

                    const llama_pos p = batch_in.tokens[row].pos[0];
                    const llama_pos pos[4] = { p, p, p, 0 }; // an M-RoPE draft reads all 4, others the first

                    const int32_t idx = states_dev
                        ? llama_batch_ext_add_state_row(bx, seq_id, row)
                        : llama_batch_ext_add_embd_parts(bx, seq_id, parts.data(), target_layer_ids_n, (size_t) n_embd_tgt);
                    if (idx < 0 || !llama_batch_ext_set_pos(bx, idx, pos)) {
                        LOG_ERR("%s: failed to add row %d to the inject batch (idx=%d)\n", __func__, (int) row, (int) idx);
                        return false;
                    }
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, bx);
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(batch_in, seq_id, i_batch_beg[seq_id] + offset, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // DFlash decodes the whole block in one pass, so a shorter block does
            // not save draft time -- but it does shrink the target's verification
            // batch, which is where the cost actually is.
            const int32_t n_draft = adaptive_n_draft(seq_id, params.n_max, params.n_min);
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                const bool below_p_min = cur_p->data[0].p < params.p_min;
                if (below_p_min && !params.p_min_keep) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                if (below_p_min) {
                    break;
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn, a GGUF of b12767's converter;
    //   the PR-format Inkling2 drafts run common_speculative_impl_inkling2_dspark)
    // it comes back from the injection as h_nextn, kept by the DFlash base for the last block_size + 1 positions of each
    //   sequence (init_context_features)
    bool has_markov_context = false;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            init_context_features();
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0 || !context_rows) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * context_rows + (size_t) pos % context_rows;
        return context_pos[slot] == pos ? context_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = adaptive_n_draft(seq_id, params.n_max, params.n_min);
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) draws[(size_t) (beg + i) * n_embd_dec]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                const bool below_p_min = conf && conf[(size_t) idx * n_embd_dec] < params.p_min;
                if (below_p_min && !params.p_min_keep) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                if (below_p_min) {
                    break;
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// softmax probability of id under the raw logits of output i, used as the draft confidence
static float draft_token_prob(llama_context * ctx, int32_t i, llama_token id) {
    const float * logits = llama_get_logits_ith(ctx, i);
    if (logits == nullptr) {
        return 1.0f;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float lmax = *std::max_element(logits, logits + n_vocab);
    double sum = 0.0;
    for (int k = 0; k < n_vocab; ++k) {
        sum += std::exp(logits[k] - lmax);
    }
    return (float) (std::exp(logits[id] - lmax) / sum);
}

struct common_speculative_impl_inkling2_dspark final : public common_speculative_impl_draft_dflash {
    std::vector<spec_sampling> sampler_cfg;
    std::vector<std::mt19937> rng;
    std::vector<int64_t> seeds;

    // adaptive drafting: two states only (full draft or paused), because every change of the
    // verification batch size forces a graph rebuild (~25 ms on a 12k node graph)
    struct adapt_state {
        float   rate   = 0.5f;
        int32_t last_n = 0;
        int32_t n_seen = 0;
        int32_t paused = 0;
    };
    std::vector<adapt_state> adapt;
    bool  adapt_on  = false;
    float adapt_min = 0.33f;

    // Plain decode steps (and verify rounds) hold their target rows, and the next draft injects them in one batch: a step
    // that drafts nothing then runs no draft decode at all (3% of a plain step on 4x V100 -sm tensor). With the target
    // states on the devices the rows stay there, in the states ring (llama_spec_states_ring), else they are copied on the
    // host. Rows are kept in increasing position order, a row at position p drops every held row at p or later (the
    // target rewrote them), and a flush drops the rows at or after the anchor (rejected drafts). LLAMA_DSPARK_HOLD=0
    // injects every batch at once.
    struct held_rows {
        std::vector<llama_pos> pos;
        std::vector<int32_t>   row;  // target states on the devices: the states row (see llama_spec_states_ring)
        std::vector<float>     feat; // target states on the host: target_layer_ids_n extract layers of n_embd_tgt
    };
    std::vector<held_rows> held;
    bool hold_on = false;
    // flushed before the device ring (256 rows) could wrap onto held rows
    static constexpr size_t hold_max = 128;

    void hold_truncate(llama_seq_id seq_id, llama_pos pos_end) {
        auto & h = held[seq_id];
        size_t n = h.pos.size();
        while (n > 0 && h.pos[n - 1] >= pos_end) {
            --n;
        }
        h.pos.resize(n);
        h.row.resize(states_dev ? n : 0);
        h.feat.resize(states_dev ? 0 : n * (size_t) n_embd_enc);
    }

    // inject the held rows of seq_id below pos_end and forget the rest
    bool hold_flush(llama_seq_id seq_id, llama_pos pos_end) {
        if ((size_t) seq_id >= held.size()) {
            return true;
        }
        hold_truncate(seq_id, pos_end);
        auto & h = held[seq_id];
        auto * ctx_dft = params.ctx_dft;
        // rows the draft context already has are stale: its state was replaced (a prompt cache load) while rows were held
        const llama_pos pos_dft = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        const size_t n_old = std::upper_bound(h.pos.begin(), h.pos.end(), pos_dft) - h.pos.begin();
        if (n_old > 0) {
            h.pos.erase(h.pos.begin(), h.pos.begin() + n_old);
            if (states_dev) {
                h.row.erase(h.row.begin(), h.row.begin() + n_old);
            } else {
                h.feat.erase(h.feat.begin(), h.feat.begin() + n_old * (size_t) n_embd_enc);
            }
        }
        const int32_t n_rows = (int32_t) h.pos.size();
        if (n_rows == 0) {
            return true;
        }
        const int32_t n_ubatch = std::min((int32_t) 256, (int32_t) llama_n_ubatch(ctx_dft));
        llama_batch_ext * bx = batch_inject.get();
        std::vector<const float *> parts(target_layer_ids_n);
        bool ok = true;
        for (int32_t offset = 0; ok && offset < n_rows; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);
            llama_batch_ext_clear(bx);
            for (int32_t i = 0; i < n_chunk; ++i) {
                int32_t idx;
                if (states_dev) {
                    idx = llama_batch_ext_add_state_row(bx, seq_id, h.row[offset + i]);
                } else {
                    const float * row = h.feat.data() + (size_t) (offset + i) * n_embd_enc;
                    for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                        parts[k] = row + (size_t) k * n_embd_tgt;
                    }
                    idx = llama_batch_ext_add_embd_parts(bx, seq_id, parts.data(), target_layer_ids_n, (size_t) n_embd_tgt);
                }
                const llama_pos p = h.pos[offset + i];
                const llama_pos pos[4] = { p, p, p, 0 };
                if (idx < 0 || !llama_batch_ext_set_pos(bx, idx, pos)) {
                    LOG_ERR("%s: failed to add held row %d to the inject batch\n", __func__, (int) (offset + i));
                    ok = false;
                    break;
                }
            }
            if (ok && llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, bx) != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed on %d held rows\n", __func__, (int) n_chunk);
                ok = false;
            }
            if (ok) {
                store_context_features(seq_id, h.pos.data() + offset, n_chunk);
            }
        }
        h.pos.clear();
        h.row.clear();
        h.feat.clear();
        return ok;
    }

    bool process(const common_batch & batch_in) override {
        if (!hold_on || batch_in.size() <= 0) {
            return common_speculative_impl_draft_dflash::process(batch_in);
        }
        const int32_t n_tokens = batch_in.size();
        std::vector<int32_t> i_beg(n_seq, -1);
        std::vector<int32_t> i_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_end[seq_id] = k;
            if (i_beg[seq_id] < 0) {
                i_beg[seq_id] = k;
            }
        }
        // decode-sized token batches are held; anything else (a prompt, an image) goes in at once after the held rows
        bool hold = batch_in.has_token() && !batch_in.has_embd();
        for (llama_seq_id seq_id = 0; hold && seq_id < (llama_seq_id) n_seq; ++seq_id) {
            hold = i_beg[seq_id] < 0 || i_end[seq_id] - i_beg[seq_id] + 1 <= block_size + 1;
        }
        bool ok = true;
        if (states_dev) {
            // the rows are named where the target wrote them (a small batch: the ring), so every batch goes through here
            const bool has_embeddings = batch_in.has_embd();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_beg[seq_id] < 0) {
                    continue;
                }
                hold_truncate(seq_id, batch_in.tokens[i_beg[seq_id]].pos[0]);
                const int32_t n_rows = i_end[seq_id] - i_beg[seq_id] + 1;
                // an M-RoPE image pins all its rows to one position: skipped, as in process() of the base
                const bool pos_pinned = batch_in.tokens[i_beg[seq_id]].pos[0] == batch_in.tokens[i_end[seq_id]].pos[0];
                if (has_embeddings && n_rows > 1 && pos_pinned) {
                    continue;
                }
                auto & h = held[seq_id];
                for (int32_t row = i_beg[seq_id]; row <= i_end[seq_id]; ++row) {
                    const int32_t state_row = llama_spec_state_row(params.ctx_tgt, row);
                    if (state_row < 0) {
                        LOG_ERR("%s: no target states row for batch entry %d\n", __func__, (int) row);
                        return false;
                    }
                    h.pos.push_back(batch_in.tokens[row].pos[0]);
                    h.row.push_back(state_row);
                }
                if (!hold || h.pos.size() >= hold_max) {
                    ok = hold_flush(seq_id, std::numeric_limits<llama_pos>::max()) && ok;
                }
            }
            return ok;
        }
        if (!hold) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_beg[seq_id] >= 0) {
                    ok = hold_flush(seq_id, batch_in.tokens[i_beg[seq_id]].pos[0]) && ok;
                }
            }
            return common_speculative_impl_draft_dflash::process(batch_in) && ok;
        }
        std::vector<const float *> layers(target_layer_ids_n);
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            layers[k] = llama_get_embeddings_layer_inp(params.ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layers[k]) {
                GGML_ABORT("DSpark: target layer %d input not extracted.", target_layer_ids[k]);
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_beg[seq_id] < 0) {
                continue;
            }
            hold_truncate(seq_id, batch_in.tokens[i_beg[seq_id]].pos[0]);
            auto & h = held[seq_id];
            for (int32_t row = i_beg[seq_id]; row <= i_end[seq_id]; ++row) {
                h.pos.push_back(batch_in.tokens[row].pos[0]);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * src = layers[k] + (size_t) row * n_embd_tgt;
                    h.feat.insert(h.feat.end(), src, src + n_embd_tgt);
                }
            }
            if (h.pos.size() >= hold_max) {
                ok = hold_flush(seq_id, std::numeric_limits<llama_pos>::max()) && ok;
            }
        }
        return ok;
    }

    int32_t adapt_count(llama_seq_id seq_id, int32_t count) {
        if (!adapt_on || (size_t) seq_id >= adapt.size()) {
            return count;
        }
        auto & a = adapt[seq_id];
        if (a.paused > 0) {
            if (--a.paused == 0) {
                a = {};
            }
            return 0;
        }
        if (a.n_seen >= 8 && a.rate < adapt_min) {
            a.paused = 64;
            return 0;
        }
        return count;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (!adapt_on || (size_t) seq_id >= adapt.size()) {
            return;
        }
        auto & a = adapt[seq_id];
        if (a.last_n > 0) {
            a.rate = 0.85f*a.rate + 0.15f*std::min(1.0f, (float) n_accepted / a.last_n);
            a.n_seen++;
        }
        a.last_n = 0;
    }

    common_speculative_impl_inkling2_dspark(const common_params_speculative & config, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(config, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK), rng(n_seq), seeds(n_seq, -1), adapt(n_seq) {
        if (const char * env_adapt = std::getenv("LLAMA_SPEC_ADAPT")) {
            const float v = (float) std::atof(env_adapt);
            adapt_on  = v > 0.0f;
            adapt_min = v > 0.0f && v < 1.0f ? v : 0.33f;
        }
        const auto * model = llama_get_model(params.ctx_dft);
        char buf[32];
        if (llama_model_meta_val_str(model, "dflash.sample_from_anchor", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "false") != 0 || causal_attn || n_embd_tgt != n_embd_dec ||
                target_layer_ids[target_layer_ids_n - 1] != llama_model_n_layer(llama_get_model(params.ctx_tgt))) {
            throw std::runtime_error("invalid Inkling2 DSpark target or attention configuration");
        }
        if (llama_n_ubatch(params.ctx_dft) < (uint32_t) block_size || llama_n_batch(params.ctx_dft) < (uint32_t) block_size) {
            throw std::runtime_error("Inkling2 DSpark requires a draft batch and ubatch of at least one block");
        }
        init_context_features();
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false, // the block samples on the backend itself (sampled ids), see draft()
            /* .nextn_masked     = */ false,
        });
        const char * env_hold = std::getenv("LLAMA_DSPARK_HOLD");
        hold_on = env_hold == nullptr || std::atoi(env_hold) != 0;
        if (hold_on && states_dev) {
            // batches up to a verify round (anchor + drafts) keep their states rows in the ring until a draft injects them
            hold_on = llama_spec_states_ring(params.ctx_tgt, block_size + 1);
        }
        held.resize(n_seq);
        LOG_INF("%s: - held target rows: %s\n", __func__, hold_on ? "yes" : "no");
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (hold_on) {
            // the held rows are the prompt's last batch and rows of a reused prefix: all below the next position
            hold_flush(seq_id, std::numeric_limits<llama_pos>::max());
        }
        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
        if ((size_t) seq_id < seeds.size()) {
            seeds[seq_id] = -1;
        }
        if ((size_t) seq_id < adapt.size()) {
            adapt[seq_id] = {};
        }
        if ((size_t) seq_id < sampler_cfg.size()) {
            sampler_cfg[seq_id].temp = NAN;
        }
    }

    // a saved draft state without the held rows would restore behind the target
    void flush(llama_seq_id seq_id, llama_pos pos_end) override {
        hold_flush(seq_id, pos_end);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx = params.ctx_dft;
        const size_t width = n_embd_dec;
        struct block_data {
            llama_seq_id seq_id;
            int32_t count;
            std::vector<float> hidden;
            std::vector<float> input; // state, hidden row, committed context
        };
        std::vector<block_data> blocks;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || dp.pos0 < 1 || (uint64_t) dp.pos0 + block_size > llama_n_ctx_seq(ctx)) {
                continue;
            }
            const int32_t count = adapt_count(seq_id, dp.n_max >= 0 ? std::min(params.n_max, dp.n_max) : params.n_max);
            if (count < params.n_min || count == 0) {
                continue;
            }
            if (hold_on && !hold_flush(seq_id, dp.pos0)) {
                continue;
            }
            const size_t slot = (size_t) seq_id*context_rows + (dp.pos0 - 1) % context_rows;
            if (context_pos[slot] != dp.pos0 - 1) {
                continue;
            }
            if ((size_t) seq_id < adapt.size()) {
                adapt[seq_id].last_n = count;
            }
            const bool sample = params.probabilistic && dp.result_q && dp.temp > 0;
            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            const bool backend = params.backend_sampling && params.p_min <= 0.0f && n_vocab > 1 && n_vocab <= (1 << 23) && (size_t) count < 2*width;
            std::mt19937 next_rng;
            std::vector<float> input;
            if (backend) {
                input.resize(3*width);
                std::copy_n(context_embd.data() + slot*width, width, input.data());
                if (sample) {
                    if (seeds[seq_id] != dp.seed) {
                        rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                        seeds[seq_id] = dp.seed;
                    }
                    next_rng = rng[seq_id];
                    input[width] = std::max(dp.temp, std::numeric_limits<float>::min());
                    for (int i = 0; i < count; ++i) {
                        input[width + 1 + i] = float(next_rng() >> 8);
                    }
                }
            }
            batch.clear();
            for (int i = 0; i < block_size; ++i) {
                int row = batch.add(i == 0 ? dp.id_last : mask_token_id, dp.pos0 + i, seq_id, backend && i > 0 && i <= count);
                if (backend) {
                    batch.set_embd_state(row, { input.data(), 1, input.size() });
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_WRN("%s: draft block decode failed for sequence %d\n", __func__, seq_id);
                continue;
            }
            if (backend) {
                bool valid = true;
                for (int i = 1; valid && i <= count; ++i) {
                    const auto id = llama_get_sampled_token_ith(ctx, i);
                    valid = id >= 0 && id < n_vocab;
                    dp.result->push_back(id);
                    if (sample && valid) {
                        const float * probs = llama_get_sampled_probs_ith(ctx, i);
                        if (!probs) {
                            valid = false;
                            break;
                        }
                        auto & row = dp.result_q->emplace_back(n_vocab);
                        double sum = 0;
                        for (int j = 0; j < n_vocab; ++j) {
                            row[j] = { j, 0.0f, probs[j] };
                            valid &= probs[j] >= 0;
                            sum += probs[j];
                        }
                        valid &= sum == 1 && probs[id] > 0;
                    }
                }
                if (!valid) {
                    LOG_WRN("%s: invalid Inkling2 proposal block for sequence %d\n", __func__, seq_id);
                    dp.result->clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                } else if (sample) {
                    rng[seq_id] = next_rng;
                }
                continue;
            }
            const float * rows = llama_get_embeddings_nextn(ctx);
            blocks.push_back({ seq_id, count, {}, {} });
            auto & block = blocks.back();
            block.hidden.assign(rows + width, rows + (count + 1)*width);
            block.input.resize(3*width);
            std::copy_n(context_embd.data() + slot*width, width, block.input.data() + 2*width);
            spec_retune(smpls, sampler_cfg, llama_get_model(ctx), seq_id, sample ? dp.temp : 0.0f, dp.seed, {}, 0);
        }

        for (int step = 0; step < params.n_max; ++step) {
            batch.clear();
            std::vector<block_data *> active;
            for (auto & block : blocks) {
                if (step >= block.count) {
                    continue;
                }
                auto & dp = dparams[block.seq_id];
                const llama_token prev = step ? dp.result->back() : dp.id_last;
                const int row = batch.add(prev, dp.pos0 + block_size, block.seq_id, true);
                std::copy_n(block.hidden.data() + step*width, width, block.input.data() + width);
                batch.set_embd_state(row, { block.input.data(), 1, block.input.size() });
                active.push_back(&block);
            }
            if (active.empty()) {
                break;
            }
            const int32_t capacity = std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
            for (int32_t off = 0; off < batch.size(); off += capacity) {
                const int32_t count = std::min(capacity, batch.size() - off);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get_sub_batch(off, count)) != 0) {
                    LOG_WRN("%s: draft head encode failed\n", __func__);
                    for (int32_t i = 0; i < count; ++i) {
                        active[off + i]->count = step;
                    }
                    continue;
                }
                const float * states = llama_get_embeddings_nextn(ctx);
                for (int32_t i = 0; i < count; ++i) {
                    auto & block = *active[off + i];
                    auto & dp = dparams[block.seq_id];
                    auto * sampler = smpls[block.seq_id].get();
                    const llama_token id = common_sampler_sample(sampler, ctx, i, true);
                    const bool below_p_min = params.p_min > 0.0f && draft_token_prob(ctx, i, id) < params.p_min;
                    if (below_p_min && !params.p_min_keep) {
                        block.count = step;
                        continue;
                    }
                    if (below_p_min) {
                        // keep mode: this token is verified as the last one of the block
                        block.count = step + 1;
                    }
                    dp.result->push_back(id);
                    if (params.probabilistic && dp.result_q && dp.temp > 0) {
                        const auto * q = common_sampler_get_candidates(sampler, false);
                        dp.result_q->emplace_back(q->data, q->data + q->size);
                    }
                    common_sampler_accept(sampler, id, true);
                    std::copy_n(states + i*width, width, block.input.data());
                }
            }
        }
        for (const auto & block : blocks) {
            auto & dp = dparams[block.seq_id];
            if ((int) dp.result->size() < params.n_min) {
                dp.result->clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    // the target's cuts and temperature, applied to the lattice of each step
    std::vector<llama_sampler_ptr> dflash2_chain;
    std::vector<spec_sampling>     dflash2_cfg;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        dflash2_chain.resize(n_seq);
        dflash2_cfg.resize(n_seq);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = adaptive_n_draft(seq_id, params.n_max, params.n_min);
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            if (sample && !(dflash2_cfg[seq_id].temp == dp.temp && dflash2_cfg[seq_id].cuts == dp.cuts)) {
                dflash2_cfg[seq_id]   = { dp.temp, 0, 0, dp.cuts };
                dflash2_chain[seq_id] = spec_cut_chain(dp.temp, dp.cuts);
            }

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                bool below_p_min = false;
                if (params.p_min > 0.0f) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp((scores[k] - scores[predecessor]) / temp);
                    }
                    below_p_min = 1.0f / sum < params.p_min;
                    if (below_p_min && !params.p_min_keep) {
                        break;
                    }
                }
                if (sample) {
                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], 0.0f });
                    }
                    llama_token_data_array cur_p = { q.data(), q.size(), -1, false };
                    llama_sampler_apply(dflash2_chain[seq_id].get(), &cur_p);
                    q.resize(cur_p.size);

                    // the candidates are unordered, so walk them by token id to keep a seed's draft stable
                    std::sort(q.begin(), q.end(), [](const llama_token_data & a, const llama_token_data & b) { return a.id < b.id; });

                    float max_l = -INFINITY;
                    for (const auto & td : q) {
                        max_l = std::max(max_l, td.logit);
                    }
                    double sum = 0.0;
                    for (auto & td : q) {
                        td.p = std::exp(td.logit - max_l);
                        sum += td.p;
                    }
                    for (auto & td : q) {
                        td.p = (float) (td.p / sum);
                    }

                    // a round-off overshoot keeps the argmax, which no cut removes
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const auto & td : q) {
                        u -= td.p;
                        if (u < 0.0) {
                            predecessor = (int32_t) std::distance(row, std::find(row, row + top_k, (float) td.id));
                            break;
                        }
                    }
                }
                result.push_back((llama_token) row[predecessor]);

                if (below_p_min) {
                    break;
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        init_context_features();

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .nextn_masked     = */ false,
        });
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_drafts   (n_seq,  0); // adaptive draft length, see adaptive_n_draft()

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block and walks only n_drafts slots of its lattice
            i_block_beg[seq_id] = batch.size();
            n_drafts   [seq_id] = adaptive_n_draft(seq_id, params.n_max, params.n_min);
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * context_rows + (size_t) pos % context_rows;
                batch.set_embd_state(idx, { context_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_drafts[seq_id] + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                bool below_p_min = false;
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    below_p_min = 1.0f / sum < params.p_min;
                    if (below_p_min && !params.p_min_keep) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
                if (below_p_min) {
                    break;
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<spec_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]
    std::vector<llama_pos>          pending_pos; // [n_seq] target position of pending_h, -1: unknown
    std::vector<float>              zero_h;      // [n_embd] the row before the first position of a sequence

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    // Only the last rows of a long batch are kept, from row verify_h_base.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;
    std::vector<int32_t> verify_h_base;
    std::vector<std::vector<llama_pos>> verify_h_pos; // [n_seq][kept rows] target position of each kept row

    // the target hidden states stay on the devices: the catch-up batches name their rows (llama_set_spec_states_device)
    bool states_dev = false;

    // A prompt batch without outputs leaves its rows there (row >= 0, see llama_spec_state_row): reading one waits for the
    // target, which held the host until the batch was done instead of building the next one meanwhile.
    std::vector<int32_t>              pending_row;   // [n_seq] of pending_h
    std::vector<int64_t>              pending_batch; // [n_seq] the target batch of pending_row and verify_row
    std::vector<std::vector<int32_t>> verify_row;    // [n_seq][kept rows] of verify_h, empty: verify_h has them

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        adaptive_n = this->params.adaptive;
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // only gemma4-assistant shares the target KV; other drafts set ctx_other just to borrow tensors
        char arch[64] = {0};
        llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt && std::strcmp(arch, "gemma4-assistant") == 0;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));
        pending_pos.assign(n_seq, -1);
        zero_h.assign(n_embd, 0.0f);

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);
        verify_h_base.assign(n_seq, 0);
        verify_h_pos.assign(n_seq, {});

        pending_row.assign(n_seq, -1);
        pending_batch.assign(n_seq, -1);
        verify_row.assign(n_seq, {});

        // with a shared KV there is no catch-up batch to read the states
        if (!is_mem_shared) {
            states_dev = llama_set_spec_states_device(ctx_tgt, ctx_dft);
        }
        SPC_TRC("- target hidden states on the devices: %s\n", states_dev ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    // read the pending row to the host if it is still on the devices, zeros if it was overwritten there
    void pending_fetch(llama_seq_id seq_id) {
        if (pending_row[seq_id] < 0) {
            return;
        }
        auto * ctx_tgt = params.ctx_tgt;
        if (!llama_spec_states_kept(ctx_tgt, pending_batch[seq_id]) ||
            !llama_spec_state_get(ctx_tgt, pending_row[seq_id], pending_h[seq_id].data(), LLAMA_STATE_SEQ_FLAGS_NONE)) {
            std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
        }
        pending_row[seq_id] = -1;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        reset_acc_ema(seq_id);

        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        const bool any_output = std::any_of(batch_in.tokens.begin(), batch_in.tokens.end(),
                [](const common_batch::token & token) { return token.output; });

        // whether the row of the position before the batch is known, else zeros as for a fresh context: a new prompt must
        //   not pair its first token with the last row of the previous request
        auto has_prev = [&](llama_seq_id seq_id) {
            return pending_pos[seq_id] >= 0 && pending_pos[seq_id] + 1 == batch_in.tokens[i_batch_beg[seq_id]].pos[0] &&
                (pending_row[seq_id] < 0 || llama_spec_states_kept(ctx_tgt, pending_batch[seq_id]));
        };

        // the rows of a sequence that is not in this batch are overwritten by the next one
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                pending_fetch(seq_id);
                verify_h_rows[seq_id] = verify_row[seq_id].empty() ? verify_h_rows[seq_id] : 0;
            }
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            // on the devices the rows of the target batch are only named, and the target need not be done yet
            const float * h_tgt = states_dev ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            auto add_row = [&](int k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                int32_t idx;
                if (t.id != LLAMA_TOKEN_NULL) {
                    idx = batch.add(t.id, t.pos[0], seq_id, false);
                } else if (t.source) {
                    idx = batch.add_embd(*t.source, t.source_row, t.embd.n_embd, t.pos.data(), seq_id, false);
                } else {
                    idx = batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                }

                if (k == i_batch_beg[seq_id]) {
                    const bool prev = has_prev(seq_id);
                    if (prev && pending_row[seq_id] >= 0) {
                        batch.set_state_row(idx, pending_row[seq_id]);
                    } else {
                        batch.set_embd_state(idx, { prev ? pending_h[seq_id].data() : zero_h.data(), 1, (size_t) n_embd });
                    }
                } else if (states_dev) {
                    batch.set_state_row(idx, llama_spec_state_row(ctx_tgt, k - 1));
                } else {
                    batch.set_embd_state(idx, { h_tgt + (size_t) (k - 1) * n_embd, 1, (size_t) n_embd });
                }
            };

            // the MTP graphs take token ids or embeddings, so an image between text makes several batches
            std::vector<int> run_beg;
            for (int k = 0; k < n_tokens; ++k) {
                if (k == 0 || (batch_in.tokens[k].id == LLAMA_TOKEN_NULL) != (batch_in.tokens[k - 1].id == LLAMA_TOKEN_NULL)) {
                    run_beg.push_back(k);
                }
            }
            run_beg.push_back(n_tokens);
            const size_t n_runs = run_beg.size() - 1;

            auto fill_run = [&](size_t i_run) {
                batch.clear();
                for (int k = run_beg[i_run]; k < run_beg[i_run + 1]; ++k) {
                    add_row(k);
                }
            };
            if (n_runs == 1) {
                fill_run(0);
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                for (size_t i_run = 0; i_run < n_runs && ok; ++i_run) {
                    if (n_runs > 1) {
                        fill_run(i_run);
                    }
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (rc != 0) {
                        SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                head, (int) rc, (int) batch_in.tokens[run_beg[i_run]].pos[0]);
                        ok = false;
                    }
                }
                if (!ok) {
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        const int64_t i_batch_tgt = states_dev && !any_output ? llama_spec_states_batch(ctx_tgt) : 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            // a target that shares its KV with the draft extracts h for the output rows only
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });

            // accept() reads a row of a verify batch (short, its drafts may come from another implementation), a prompt
            //   batch needs its last row only
            const int32_t n_keep = is_mem_shared && !all_rows_output ? 1 : std::min(n_rows, std::max(params.n_max + 1, 256));
            verify_h_rows[seq_id] = n_rows;
            verify_h_base[seq_id] = n_rows - n_keep;
            verify_h_pos[seq_id].resize(n_keep);

            // no output, so the caller does not wait for the target either: leave the rows where they are if they outlast
            //   the next batch, as those of the last batch do now
            if (llama_spec_states_kept(ctx_tgt, i_batch_tgt - 1)) {
                verify_row[seq_id].resize(n_keep);
                for (int32_t i = 0; i < n_keep; ++i) {
                    const int32_t k = i_batch_beg[seq_id] + verify_h_base[seq_id] + i;
                    verify_h_pos[seq_id][i] = batch_in.tokens[k].pos[0];
                    verify_row  [seq_id][i] = llama_spec_state_row(ctx_tgt, k);
                }
                pending_row  [seq_id] = verify_row[seq_id].back();
                pending_batch[seq_id] = i_batch_tgt;
                pending_pos  [seq_id] = verify_h_pos[seq_id].back();
                continue;
            }
            verify_row [seq_id].clear();
            pending_row[seq_id] = -1;

            verify_h[seq_id].resize((size_t) n_keep * n_embd);
            for (int32_t i = 0; i < n_keep; ++i) {
                const int32_t k = i_batch_beg[seq_id] + verify_h_base[seq_id] + i;
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, k);
                verify_h_pos[seq_id][i] = batch_in.tokens[k].pos[0];
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_keep - 1) * n_embd, row_bytes);
            pending_pos[seq_id] = verify_h_pos[seq_id][n_keep - 1];
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed, dp.cuts);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            pending_fetch(seq_id);

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                // MTP drafts sequentially, so a shorter draft saves draft passes
                // as well as target verification work.
                const int32_t n_draft_eff = adaptive_n_draft(seq_id, params.n_max, params.n_min);

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens; in keep mode the first one
                // below the floor is still verified, as the last token of the draft
                const bool below_p_min = cur_p->data[0].p < params.p_min;
                if (below_p_min && !params.p_min_keep) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (below_p_min || n_draft_eff <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::max(std::min<int32_t>(n_accepted, n_rows - 1), verify_h_base[seq_id]) - verify_h_base[seq_id];
        pending_pos[seq_id] = verify_h_pos[seq_id][i_h];
        if (!verify_row[seq_id].empty()) {
            pending_row[seq_id] = verify_row[seq_id][i_h];
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    // the h row of the last position in the target memory: a checkpoint made from a rollback snapshot (the server's
    //   tail checkpoint) ends a few rows before pending_h
    bool get_state(llama_seq_id seq_id, common_state_bytes & data, llama_state_seq_flags flags) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id);

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        const float * h = nullptr;
        int32_t row = -1; // the row is on the devices
        if (pos >= 0 && pos == pending_pos[seq_id]) {
            h   = pending_h  [seq_id].data();
            row = pending_row[seq_id];
        } else if (verify_h_rows[seq_id] > 0) {
            const auto & rows_pos = verify_h_pos[seq_id];
            for (int32_t i = (int32_t) rows_pos.size() - 1; i >= 0; --i) {
                if (rows_pos[i] == pos) {
                    h   = verify_h  [seq_id].data() + (size_t) i * n_embd;
                    row = verify_row[seq_id].empty() ? -1 : verify_row[seq_id][i];
                    break;
                }
            }
        }
        if (row >= 0) {
            data.resize(row_bytes);
            return llama_spec_states_kept(params.ctx_tgt, pending_batch[seq_id]) &&
                llama_spec_state_get(params.ctx_tgt, row, (float *) data.data(), flags);
        }
        if (h == nullptr) {
            return false;
        }

        data.resize(row_bytes);
        std::memcpy(data.data(), h, row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const common_state_bytes & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
        pending_row[seq_id] = -1;
        pending_pos[seq_id] = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    // n-grams of the finished requests, saved with the dynamic cache on destruction
    common_ngram_cache ngram_cache_done;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        common_ngram_cache_merge(dynamic_cache, ngram_cache_done);
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        auto & sinfo = sinfos[seq_id];

        // the previous request's n-grams still go to the dynamic cache file
        if (!params.lookup_cache_dynamic.empty()) {
            common_ngram_cache_merge(ngram_cache_done, sinfo.ngram_cache_context);
        }

        // per-request state - do not carry it over to the next request on this sequence
        sinfo.ngram_cache_context.clear();
        sinfo.cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        // the mapped K/V file is for the target model (and its MTP head)
        result.kv_offload_dir.clear();

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size      = 0;
    result.moe_cache_host_size = 0;
    result.moe_cache_fit       = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                const auto variant = llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft));
                switch (variant) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK_INKLING2:
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        if (variant == LLAMA_DFLASH_VARIANT_DSPARK_INKLING2) {
                            impls.push_back(std::make_unique<common_speculative_impl_inkling2_dspark>(config.params, n_seq));
                        } else {
                            impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        }
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->update_acc_ema(seq_id, n_accepted);
        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

void common_speculative_flush(common_speculative * spec, llama_seq_id seq_id, llama_pos pos_end) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->flush(seq_id, pos_end);
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, common_state_bytes & data, llama_state_seq_flags flags) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data, flags)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const common_state_bytes & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
