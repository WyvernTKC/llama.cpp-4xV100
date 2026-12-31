#include "models.h"

#include "../mtmd-audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

// runs the graphs of mtmd_graph_minicpmo_gen
// ref: MiniCPMTTS.generate_with_buffer / generate_chunk (utils.py), Token2Wav.stream (stepaudio2), BoundedVocoder

using graph_t = mtmd_graph_minicpmo_gen;

static constexpr int voc_mel_hop  = 480;  // samples per mel frame
static constexpr int voice_rate   = 16000;
static constexpr int voice_hop    = 640;  // samples of the clip per speech token

// STFT of the vocoder
static constexpr int voc_n_fft        = 16;
static constexpr int voc_n_bins       = voc_n_fft / 2 + 1;
static constexpr int voc_stft_hop     = 4;
static constexpr int voc_n_harm  = 9;

// largest distance between two frames of the flow encoder
static constexpr int rel_max_dist     = 2 * (graph_t::n_voice_max + graph_t::n_hist_max + graph_t::n_chunk_max);

mtmd_minicpmo_speech::mtmd_minicpmo_speech(mtmd_subcontext * sctx, mtmd_subctx_gen_state * gen_state)
        : sctx(sctx), gen_state(gen_state), preproc(new mtmd_audio_preprocessor_minicpmo_voice(&sctx->model)) {
    preproc->initialize();

    // row r encodes the distance rel_max_dist - r
    rel_pos.resize((size_t) (2 * rel_max_dist + 1) * graph_t::n_flow_embd);
    for (int r = 0; r <= 2 * rel_max_dist; r++) {
        for (int i = 0; i < graph_t::n_flow_embd / 2; i++) {
            const double a = (rel_max_dist - r) * exp(-log(10000.0) * 2 * i / graph_t::n_flow_embd);
            rel_pos[(size_t) r * graph_t::n_flow_embd + 2 * i]     = (float) sin(a);
            rel_pos[(size_t) r * graph_t::n_flow_embd + 2 * i + 1] = (float) cos(a);
        }
    }

    // the noise of a frame depends on its place in the caches only, as in the reference
    std::mt19937 rng(0);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    noise.resize((size_t) rel_max_dist * graph_t::n_flow_mel);
    for (float & v : noise) {
        v = normal(rng);
    }

    const auto & g = sctx->model.mcpo;
    const int n_temb = (int) g.time_1_w->ne[0];
    temb.resize((size_t) graph_t::n_steps * n_temb);
    for (int s = 0; s < graph_t::n_steps; s++) {
        for (int i = 0; i < n_temb / 2; i++) {
            const double a = 1000.0 * graph_t::time_at(s) * exp(-log(10000.0) * i / (n_temb / 2));
            temb[(size_t) s * n_temb + i]              = (float) cos(a);
            temb[(size_t) s * n_temb + n_temb / 2 + i] = (float) sin(a);
        }
    }

    // the scales are used as 1 + scale: the second part of each shift, scale, gate
    ada_one.assign((size_t) g.blocks[0].ada_b->ne[0], 0.0f);
    out_one.assign((size_t) g.out_ada_b->ne[0], 0.0f);
    for (size_t i = 0; i < ada_one.size(); i++) {
        ada_one[i] = (i / graph_t::n_flow_embd) % 3 == 1 ? 1.0f : 0.0f;
    }
    std::fill(out_one.begin() + graph_t::n_flow_embd, out_one.end(), 1.0f);

    static_assert(sizeof(source_w) == voc_n_harm * sizeof(float), "one weight per harmonic");
    sctx->model.cbx_read_tensor("a.gen.hift.m_source.l_linear.weight", source_w, voc_n_harm);
    sctx->model.cbx_read_tensor("a.gen.hift.m_source.l_linear.bias", &source_b, 1);

    reset();
}

mtmd_minicpmo_speech::~mtmd_minicpmo_speech() = default;

void mtmd_minicpmo_speech::reset() {
    lm_pos    = 0;
    lm_feed   = -1;
    lm_left   = 0;
    lm_last   = false;
    lm_logits.clear();
    turn_codes.clear();
    chunk_codes.clear();
    reset_wav();
}

void mtmd_minicpmo_speech::reset_wav() {
    pending.clear();
    n_hist     = 0;
    ring_pos   = 0;
    mel.clear();
    source.clear();
    mel_first    = 0;
    source_first = 0;
    source_end   = 0;
    emitted      = 0;
    std::fill(std::begin(phase), std::end(phase), 0.0);
    unit_turn    = false;
    unit_flushed = false;
    floor_left   = 0;
    unit_samples = 0;
}

bool mtmd_minicpmo_speech::run(mtmd_subctx_minicpmo_io & io, int nx, int ny) {
    // the batch entry has no data, the graphs read their named inputs
    mtmd_image_f32 img;
    img.set_size({ nx, ny }, false, true);
    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(img));

    mtmd_subctx_encode_params params;
    params.imgs      = &batch;
    params.n_threads = n_threads;
    params.gen_state = gen_state;
    params.minicpmo  = &io;
    return sctx->encode(&params);
}

//
// voice
//

bool mtmd_minicpmo_speech::encode_voice(const float * pcm, size_t n, mtmd_gen_ref & ref) {
    // whole tokens, so that each has its two mel frames
    n = std::min(n, (size_t) graph_t::ref_sec_max * voice_rate);
    n = n / voice_hop * voice_hop;
    if (n < voice_rate / 2) {
        LOG_ERR("%s: the clip of the voice is too short\n", __func__);
        return false;
    }
    std::vector<mtmd_audio_mel> feats;
    if (!preproc->process(pcm, n, feats, false)) {
        LOG_ERR("%s: cannot read the clip of the voice\n", __func__);
        return false;
    }
    GGML_ASSERT(feats.size() == 3);
    const mtmd_audio_mel & fbank  = feats[0];
    const mtmd_audio_mel & logmel = feats[1];

    // speaker vector; the pooling of the graph divides by whole segments, the last one can be shorter
    std::vector<float> xvec;
    {
        const int n_ctx  = ((int) fbank.n_len - 1) / 2 + 1;
        const int n_seg  = (n_ctx + 99) / 100;
        std::vector<float> segfix((size_t) n_seg, 1.0f);
        segfix.back() = 100.0f / (float) (n_ctx - (n_seg - 1) * 100);
        mtmd_subctx_minicpmo_io io;
        io.stage   = graph_t::STAGE_XVEC;
        io.inputs  = { { "inp_raw",    fbank.data.data(), fbank.data.size() * sizeof(float) },
                       { "inp_segfix", segfix.data(),     segfix.size() * sizeof(float) } };
        io.outputs = { { "out_xvec", &xvec } };
        if (!run(io, (int) fbank.n_len, (int) fbank.n_mel)) {
            return false;
        }
    }

    std::vector<float> fsq;
    {
        std::vector<int32_t> pos((size_t) (((int) logmel.n_len - 1) / 2) / 2 + 1);
        std::iota(pos.begin(), pos.end(), 0);
        mtmd_subctx_minicpmo_io io;
        io.stage   = graph_t::STAGE_S3TOK;
        io.inputs  = { { "inp_raw", logmel.data.data(), logmel.data.size() * sizeof(float) },
                       { "inp_pos", pos.data(),         pos.size() * sizeof(int32_t) } };
        io.outputs = { { "out_fsq", &fsq } };
        if (!run(io, (int) logmel.n_len, (int) logmel.n_mel)) {
            return false;
        }
    }

    ref.tokens.resize(fsq.size() / 8);
    for (size_t t = 0; t < ref.tokens.size(); t++) {
        int32_t code = 0;
        for (int i = 7; i >= 0; i--) {
            code = code * 3 + (int32_t) roundf(fsq[t * 8 + i] * 0.9990000128746033f) + 1;
        }
        ref.tokens[t] = code;
    }
    ref.feat = std::move(feats[2].data);
    if (ref.tokens.size() != n / voice_hop || ref.feat.size() != 2 * graph_t::n_flow_mel * ref.tokens.size()) {
        LOG_ERR("%s: %zu tokens and %zu mel values for %zu samples\n", __func__, ref.tokens.size(), ref.feat.size(), n);
        return false;
    }

    double norm = 0.0;
    for (float v : xvec) {
        norm += (double) v * v;
    }
    norm = 1.0 / std::max(sqrt(norm), 1e-12);
    for (float & v : xvec) {
        v = (float) (v * norm);
    }
    ref.spk = std::move(xvec);
    return true;
}

bool mtmd_minicpmo_speech::set_voice(const mtmd_gen_ref & ref) {
    reset();
    n_voice = 0;
    spk     = ref.spk;

    // the first tokens come again as the look-ahead of the voice
    std::vector<int32_t> tokens = ref.tokens;
    tokens.insert(tokens.end(), ref.tokens.begin(), ref.tokens.begin() + graph_t::n_ahead);
    std::vector<float> out;
    if (!flow(tokens.data(), (int) tokens.size(), false, ref.feat.data(), out)) {
        return false;
    }
    n_voice = (int) ref.tokens.size();
    n_hist  = 0;
    return true;
}

//
// speech LM
//

bool mtmd_minicpmo_speech::lm_step(const int32_t * tokens, int n_text, const float * hidden, int n_hidden) {
    const int n    = std::max(n_text, 1);
    const int n_kv = GGML_PAD(lm_pos + n, (int) graph_t::n_lm_bucket);
    GGML_ASSERT(n_kv <= graph_t::n_lm_ctx);

    std::vector<int32_t> pos((size_t) n);
    std::iota(pos.begin(), pos.end(), lm_pos);
    std::vector<float> mask((size_t) n * n_kv, -INFINITY);
    for (int i = 0; i < n; i++) {
        std::fill_n(mask.begin() + (size_t) i * n_kv, lm_pos + i + 1, 0.0f);
    }

    mtmd_subctx_minicpmo_io io;
    io.stage    = graph_t::STAGE_LM;
    io.n_text   = n_text;
    io.n_hidden = n_hidden;
    io.n_kv     = n_kv;
    io.keep     = n_text == 0;
    io.inputs   = { { "inp_tokens", tokens,      (size_t) n * sizeof(int32_t) },
                    { "inp_pos",    pos.data(),  pos.size() * sizeof(int32_t) },
                    { "inp_mask",   mask.data(), mask.size() * sizeof(float) } };
    if (n_hidden > 0) {
        io.inputs.push_back({ "inp_hidden", hidden, (size_t) n_hidden * sctx->model.mcpo.proj_1_w->ne[0] * sizeof(float) });
    }
    io.outputs = { { "out_logits", &lm_logits } };
    if (!run(io, 1, 1)) {
        return false;
    }
    lm_pos += n;
    return true;
}

bool mtmd_minicpmo_speech::add_text(const int32_t * tokens, int n, const float * hidden, bool last, bool realtime) {
    if (lm_last) {
        // the turn before is complete
        lm_pos  = 0;
        lm_feed = -1;
        turn_codes.clear();
    }
    lm_last = last;
    // the text before ran out of its budget: its last code is still to be decoded
    if (lm_feed >= 0 && lm_pos > 0 && !lm_step(&lm_feed, 0, nullptr, 0)) {
        return false;
    }
    lm_feed = -1;

    std::vector<int32_t> rows(tokens, tokens + n);
    const int64_t n_vocab = sctx->model.mcpo.token_embd->ne[1];
    for (int32_t t : rows) {
        if (t < 0 || t >= n_vocab) {
            LOG_ERR("%s: text token out of range (%d)\n", __func__, t);
            return false;
        }
    }
    if (last) {
        rows.push_back(token_text_eos);
    }
    rows.push_back(token_audio_bos);

    lm_realtime = realtime;
    lm_left     = realtime ? n_realtime : std::min(500, std::max(75, 30 * n));
    // a turn starts without the lower limit, the last text of a turn can also end early
    lm_free_end = !realtime || last || lm_pos == 0;
    chunk_codes.clear();
    if (lm_pos + (int) rows.size() + lm_left > graph_t::n_lm_ctx) {
        LOG_WRN("%s: the speech model starts again without the text before\n", __func__);
        lm_pos = 0;
    }

    const int64_t n_embd = sctx->model.mcpo.proj_1_w->ne[0];
    for (int off = 0; off < (int) rows.size(); off += graph_t::n_lm_text_max) {
        const int n_cur = std::min((int) graph_t::n_lm_text_max, (int) rows.size() - off);
        const int n_hid = std::max(0, std::min(n_cur, n - off));
        if (!lm_step(rows.data() + off, n_cur, hidden + (size_t) off * n_embd, n_hid)) {
            return false;
        }
    }
    return true;
}

int32_t mtmd_minicpmo_speech::sample(const sampling & sp) {
    std::vector<float> & logits = lm_logits;
    if (lm_realtime && !lm_free_end) {
        logits[token_audio_eos] = -INFINITY;
    }
    if (sp.temp <= 0.0f) {
        return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    for (float & v : logits) {
        v /= sp.temp;
    }

    // real time: the codes of this piece of text; otherwise all codes of the turn, and its first code is not filtered
    const auto & hist = lm_realtime ? chunk_codes : turn_codes;
    if (sp.penalty > 1.0f && !hist.empty()) {
        const size_t first = !lm_realtime && sp.penalty_last_n > 0 && hist.size() > (size_t) sp.penalty_last_n ? hist.size() - sp.penalty_last_n : 0;
        std::map<int32_t, int> freq;
        for (size_t i = first; i < hist.size(); i++) {
            freq[hist[i]]++;
        }
        for (const auto & [code, count] : freq) {
            const float p = powf(sp.penalty, lm_realtime ? 1.0f : (float) count);
            logits[code] = logits[code] < 0.0f ? logits[code] * p : logits[code] / p;
        }
    }

    // probabilities, the most likely first
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    size_t n_keep = order.size();
    const bool filter = !lm_realtime && !hist.empty() && sp.top_k > 0;
    if (filter) {
        n_keep = std::min(n_keep, (size_t) sp.top_k);
    }
    std::partial_sort(order.begin(), order.begin() + n_keep, order.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    const float max = logits[order[0]];
    double sum = 0.0;
    for (float v : logits) {
        sum += exp((double) (v - max));
    }
    if (filter) {
        // top_p over the whole distribution, at least 3 are kept
        double cum = 0.0;
        for (size_t i = 0; i < n_keep; i++) {
            if (i >= 3 && cum >= sp.top_p) {
                n_keep = i;
                break;
            }
            cum += exp((double) (logits[order[i]] - max)) / sum;
        }
        sum = 0.0;
        for (size_t i = 0; i < n_keep; i++) {
            sum += exp((double) (logits[order[i]] - max));
        }
    }
    double r = std::uniform_real_distribution<double>(0.0, sum)(gen_state->rng);
    for (size_t i = 0; i < n_keep; i++) {
        r -= exp((double) (logits[order[i]] - max));
        if (r <= 0.0) {
            return order[i];
        }
    }
    return order[n_keep - 1];
}

bool mtmd_minicpmo_speech::get_codes(int n_max, const sampling & sp, std::vector<int32_t> & codes, bool & done) {
    codes.clear();
    done = lm_left <= 0;
    while (!done && (int) codes.size() < n_max) {
        if (lm_feed >= 0 && !lm_step(&lm_feed, 0, nullptr, 0)) {
            return false;
        }
        lm_feed = -1;
        const int32_t code = sample(sp);
        lm_left--;
        if (code == token_audio_eos) {
            lm_left = 0;
        } else {
            lm_feed = code;
            codes.push_back(code);
            turn_codes.push_back(code);
            chunk_codes.push_back(code);
        }
        done = lm_left <= 0;
    }
    return true;
}

//
// speech tokens -> mel
//

bool mtmd_minicpmo_speech::flow(const int32_t * tokens, int n_tok, bool last, const float * cond, std::vector<float> & out) {
    const int n_out  = n_tok - (last ? 0 : graph_t::n_ahead);
    const int T      = 2 * n_out;
    const int n_past = n_voice + n_hist;
    const int n_rows = graph_t::n_dit_rows;
    GGML_ASSERT(n_out > 0);

    // rows of the estimator's caches: the voice, then a ring
    const int ring_row = 2 * graph_t::n_voice_max;
    const int n_ring   = n_rows - ring_row;
    std::vector<int32_t> rows((size_t) T);
    std::vector<float>   mask((size_t) n_rows * T, -INFINITY);
    std::fill_n(mask.begin(), 2 * n_voice, 0.0f);
    for (int i = 0; i < T; i++) {
        rows[(size_t) i] = cond ? i : ring_row + (int) ((ring_pos + i) % n_ring);
        mask[(size_t) rows[(size_t) i]] = 0.0f;
    }
    for (int i = 1; i <= 2 * n_hist; i++) {
        mask[(size_t) (ring_row + (ring_pos - i) % n_ring)] = 0.0f;
    }
    for (int i = 1; i < T; i++) {
        std::copy_n(mask.begin(), n_rows, mask.begin() + (size_t) i * n_rows);
    }

    const std::vector<float> no_cond(cond ? 0 : (size_t) T * graph_t::n_flow_mel, 0.0f);
    auto pe = [&](const char * name, int rate) {
        const int n_kv = rate * (n_past + n_out);
        return mtmd_subctx_minicpmo_io::input {
            name, rel_pos.data() + (size_t) (rel_max_dist - (n_kv - 1)) * graph_t::n_flow_embd, (size_t) (n_kv + rate * n_out - 1) * graph_t::n_flow_embd * sizeof(float) };
    };

    mtmd_subctx_minicpmo_io io;
    io.stage   = graph_t::STAGE_FLOW;
    io.n_tok   = n_tok;
    io.n_voice = n_voice;
    io.n_hist  = n_hist;
    io.last    = last;
    io.keep    = !cond && !last;
    io.inputs  = {
        { "inp_tokens",  tokens,         (size_t) n_tok * sizeof(int32_t) },
        pe("inp_pe_tok", 1),
        pe("inp_pe_mel", 2),
        { "inp_spk",     spk.data(),     spk.size() * sizeof(float) },
        { "inp_cond",    cond ? cond : no_cond.data(), (size_t) T * graph_t::n_flow_mel * sizeof(float) },
        { "inp_noise",   noise.data() + (size_t) 2 * n_past * graph_t::n_flow_mel, (size_t) T * graph_t::n_flow_mel * sizeof(float) },
        { "inp_rows",    rows.data(),    rows.size() * sizeof(int32_t) },
        { "inp_mask",    mask.data(),    mask.size() * sizeof(float) },
        { "inp_temb",    temb.data(),    temb.size() * sizeof(float) },
        { "inp_ada_one", ada_one.data(), ada_one.size() * sizeof(float) },
        { "inp_out_one", out_one.data(), out_one.size() * sizeof(float) },
    };
    io.outputs = { { "out_mel", &out } };
    if (!run(io, 1, 1)) {
        return false;
    }
    if (!cond) {
        n_hist    = std::min((int) graph_t::n_hist_max, n_hist + n_out);
        ring_pos += T;
    }
    return true;
}

//
// mel -> waveform
//

// uniform in [0, 1), the reference reads a table of random values by the index of the sample
static float source_noise(uint64_t i) {
    i += 0x9e3779b97f4a7c15ull;
    i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ull;
    i = (i ^ (i >> 27)) * 0x94d049bb133111ebull;
    return (float) ((i ^ (i >> 31)) >> 40) * (1.0f / 16777216.0f);
}

void mtmd_minicpmo_speech::add_source(float f0) {
    const float uv        = f0 > 10.0f ? 1.0f : 0.0f;
    const float noise_amp = uv * 0.003f + (1.0f - uv) * 0.1f / 3.0f;
    // the harmonics keep one phase over the frame
    float base = source_b;
    float w[voc_n_harm];
    for (int h = 0; h < voc_n_harm; h++) {
        const double inc = fmod((double) (f0 * (float) (h + 1) / 24000.0f), 1.0);
        phase[h] = fmod(phase[h] + inc * voc_mel_hop, 1.0);
        base += source_w[h] * uv * 0.1f * (float) sin(2.0 * M_PI * phase[h]);
        w[h]  = source_w[h] * noise_amp;
    }
    const uint64_t first = (uint64_t) source_end * voc_mel_hop * voc_n_harm;
    const size_t   off   = source.size();
    source.resize(off + voc_mel_hop);
    for (int i = 0; i < voc_mel_hop; i++) {
        float v = base;
        for (int h = 0; h < voc_n_harm; h++) {
            v += w[h] * source_noise(first + (uint64_t) i * voc_n_harm + h);
        }
        source[off + i] = tanhf(v);
    }
}

namespace {
struct voc_stft_tables {
    float win[voc_n_fft];
    float cos_t[voc_n_bins][voc_n_fft];
    float sin_t[voc_n_bins][voc_n_fft];
    voc_stft_tables() {
        for (int i = 0; i < voc_n_fft; i++) {
            win[i] = (float) (0.5 - 0.5 * cos(2.0 * M_PI * i / voc_n_fft));
            for (int k = 0; k < voc_n_bins; k++) {
                cos_t[k][i] = (float) cos(2.0 * M_PI * k * i / voc_n_fft);
                sin_t[k][i] = (float) sin(2.0 * M_PI * k * i / voc_n_fft);
            }
        }
    }
};
}

static const voc_stft_tables & voc_get_stft() {
    static const voc_stft_tables t;
    return t;
}

// centered STFT, out [n_frames, 18]: the real parts of the bins, then the imaginary parts
static void source_stft(const float * x, int64_t n, int n_frames, std::vector<float> & out) {
    const auto & t = voc_get_stft();
    out.resize((size_t) n_frames * 2 * voc_n_bins);
    for (int f = 0; f < n_frames; f++) {
        float frame[voc_n_fft];
        for (int i = 0; i < voc_n_fft; i++) {
            int64_t j = (int64_t) f * voc_stft_hop - voc_n_fft / 2 + i;
            j = j < 0 ? -j : j >= n ? 2 * (n - 1) - j : j;
            frame[i] = x[j] * t.win[i];
        }
        for (int k = 0; k < voc_n_bins; k++) {
            float re = 0.0f;
            float im = 0.0f;
            for (int i = 0; i < voc_n_fft; i++) {
                re += frame[i] * t.cos_t[k][i];
                im -= frame[i] * t.sin_t[k][i];
            }
            out[(size_t) k * n_frames + f]            = re;
            out[(size_t) (k + voc_n_bins) * n_frames + f] = im;
        }
    }
}

// samples first..last-1 of the inverse STFT of spec [n_frames, 18]: log magnitudes, then the phases before a sine
static void inverse_stft(const std::vector<float> & spec, int64_t first, int64_t last, std::vector<float> & pcm) {
    const auto & t = voc_get_stft();
    const int64_t n_frames = (int64_t) spec.size() / (2 * voc_n_bins);
    const int64_t n        = last - first;
    std::vector<float> acc((size_t) n, 0.0f);
    std::vector<float> sum((size_t) n, 0.0f);
    // frame f covers the samples f * 4 - 8 .. f * 4 + 7
    const int64_t f_first = std::max<int64_t>(0, (first - voc_n_fft / 2) / voc_stft_hop);
    const int64_t f_last  = std::min(n_frames, (last + voc_n_fft / 2) / voc_stft_hop + 1);
    for (int64_t f = f_first; f < f_last; f++) {
        float re[voc_n_bins];
        float im[voc_n_bins];
        for (int k = 0; k < voc_n_bins; k++) {
            const float mag = std::min(expf(spec[(size_t) (k * n_frames + f)]), 100.0f) * (k == 0 || k == voc_n_fft / 2 ? 1.0f : 2.0f) / voc_n_fft;
            const float ph  = sinf(spec[(size_t) ((k + voc_n_bins) * n_frames + f)]);
            re[k] = mag * cosf(ph);
            im[k] = mag * sinf(ph);
        }
        for (int i = 0; i < voc_n_fft; i++) {
            const int64_t j = f * voc_stft_hop - voc_n_fft / 2 + i - first;
            if (j < 0 || j >= n) {
                continue;
            }
            float v = 0.0f;
            for (int k = 0; k < voc_n_bins; k++) {
                v += re[k] * t.cos_t[k][i] - im[k] * t.sin_t[k][i];
            }
            acc[(size_t) j] += v * t.win[i];
            sum[(size_t) j] += t.win[i] * t.win[i];
        }
    }
    const size_t off = pcm.size();
    pcm.resize(off + (size_t) n);
    for (size_t i = 0; i < (size_t) n; i++) {
        pcm[off + i] = std::max(-0.99f, std::min(0.99f, sum[i] > 1e-11f ? acc[i] / sum[i] : 0.0f));
    }
}

// a frame needs f0_ahead + voc_ahead + 1 frames after it, so its samples come with a later call, or with the last one
bool mtmd_minicpmo_speech::vocode(const std::vector<float> & new_mel, bool last, std::vector<float> & pcm) {
    mel.insert(mel.end(), new_mel.begin(), new_mel.end());
    const int64_t received = mel_first + (int64_t) mel.size() / graph_t::n_flow_mel;

    // frames first..end-1, [n, 80] for the graphs
    std::vector<float> feats;
    auto set_feats = [&](int64_t first, int64_t end) {
        const int64_t n = end - first;
        feats.resize((size_t) n * graph_t::n_flow_mel);
        const float * src = mel.data() + (first - mel_first) * graph_t::n_flow_mel;
        for (int64_t i = 0; i < n; i++) {
            for (int j = 0; j < graph_t::n_flow_mel; j++) {
                feats[(size_t) (j * n + i)] = src[i * graph_t::n_flow_mel + j];
            }
        }
    };

    if (received - (last ? 0 : graph_t::f0_ahead) > source_end) {
        const int64_t first = std::max<int64_t>(0, source_end - graph_t::f0_past);
        set_feats(first, received);
        std::vector<float> f0;
        mtmd_subctx_minicpmo_io io;
        io.stage   = graph_t::STAGE_F0;
        io.n_mel   = (int) (received - first);
        io.last    = last;
        io.inputs  = { { "inp_mel", feats.data(), feats.size() * sizeof(float) } };
        io.outputs = { { "out_f0", &f0 } };
        if (!run(io, 1, 1)) {
            return false;
        }
        for (size_t i = (size_t) (source_end - first); i < f0.size(); i++) {
            add_source(f0[i]);
            source_end++;
        }
    }

    // the last frame of the graph lacks samples of its right neighbour in the inverse STFT, it is not used
    const int64_t end = source_end - (last ? 0 : graph_t::voc_ahead + 1);
    if (end > emitted) {
        const int64_t first   = std::max<int64_t>(0, emitted - graph_t::voc_past);
        const int     n       = (int) (source_end - first);
        const int     n_stft  = (n - (last ? 0 : graph_t::voc_ahead)) * graph_t::vocode_stft_per_mel + 1;
        std::vector<float> sstft;
        source_stft(source.data() + (first - source_first) * voc_mel_hop, (int64_t) n * voc_mel_hop, n_stft, sstft);
        set_feats(first, source_end);
        std::vector<float> spec;
        mtmd_subctx_minicpmo_io io;
        io.stage   = graph_t::STAGE_VOC;
        io.n_mel   = n;
        io.last    = last;
        io.keep    = !last;
        io.inputs  = { { "inp_mel",   feats.data(), feats.size() * sizeof(float) },
                       { "inp_sstft", sstft.data(), sstft.size() * sizeof(float) } };
        io.outputs = { { "out_spec", &spec } };
        if (!run(io, 1, 1)) {
            return false;
        }
        inverse_stft(spec, (emitted - first) * voc_mel_hop, (end - first) * voc_mel_hop, pcm);
        emitted = end;
    }

    // what the next call reads
    const int64_t keep_source = std::max<int64_t>(0, emitted - graph_t::voc_past);
    const int64_t keep_mel    = std::max<int64_t>(0, std::min(keep_source, source_end - graph_t::f0_past));
    mel.erase(mel.begin(), mel.begin() + (keep_mel - mel_first) * graph_t::n_flow_mel);
    source.erase(source.begin(), source.begin() + (keep_source - source_first) * voc_mel_hop);
    mel_first    = keep_mel;
    source_first = keep_source;
    return true;
}

bool mtmd_minicpmo_speech::add_codes(const int32_t * codes, size_t n, bool last, std::vector<float> & pcm) {
    if (n_voice == 0) {
        LOG_ERR("%s: no voice is set\n", __func__);
        return false;
    }
    pending.insert(pending.end(), codes, codes + n);
    std::vector<float> chunk;
    while (pending.size() >= (size_t) (n_flow_chunk + graph_t::n_ahead)) {
        if (!flow(pending.data(), n_flow_chunk + graph_t::n_ahead, false, nullptr, chunk) || !vocode(chunk, false, pcm)) {
            return false;
        }
        pending.erase(pending.begin(), pending.begin() + n_flow_chunk);
    }
    if (last) {
        chunk.clear();
        if (!pending.empty() && !flow(pending.data(), (int) pending.size(), true, nullptr, chunk)) {
            return false;
        }
        if (!vocode(chunk, true, pcm)) {
            return false;
        }
        reset_wav();
    }
    return true;
}

// the start of a turn in a two-way conversation, see T2WFlushPolicy in utils.py
static constexpr int32_t unit_silence      = 4218;  // speech token of silence
static constexpr int     unit_n_silence    = 3;     // they open a turn
static constexpr int     unit_first_min    = 10;    // tokens that are enough for the first samples
static constexpr int     unit_short_turn   = 8;     // a turn with fewer tokens is filled up with silence
static constexpr int     unit_n_floor      = 2;     // mel frames set to the floor
static constexpr int     unit_notch_half   = 720;   // samples around the end of the silence that are faded, the vocoder makes a click there
static constexpr int     unit_n_samples    = 24000;

bool mtmd_minicpmo_speech::add_unit(const int32_t * codes, size_t n, bool last, std::vector<float> & pcm) {
    if (n_voice == 0) {
        LOG_ERR("%s: no voice is set\n", __func__);
        return false;
    }
    if (!unit_turn) {
        unit_turn  = true;
        floor_left = unit_n_floor;
        pending.assign(unit_n_silence, unit_silence);
    }
    pending.insert(pending.end(), codes, codes + n);

    std::vector<float> wav;
    std::vector<float> chunk;
    auto speak = [&](int n_tok, bool end) {
        chunk.clear();
        if (n_tok > 0 && !flow(pending.data(), n_tok, end, nullptr, chunk)) {
            return false;
        }
        const int n_frames = (int) chunk.size() / graph_t::n_flow_mel;
        const int n_floor  = std::min(floor_left, n_frames);
        for (int j = 0; n_floor > 0 && j < graph_t::n_flow_mel; j++) {
            float v = INFINITY;
            for (int i = 0; i < n_frames; i++) {
                v = std::min(v, chunk[(size_t) i * graph_t::n_flow_mel + j]);
            }
            for (int i = 0; i < n_floor; i++) {
                chunk[(size_t) i * graph_t::n_flow_mel + j] = v;
            }
        }
        floor_left -= n_floor;
        const bool first = unit_samples == 0 && wav.empty();
        if (!vocode(chunk, end, wav)) {
            return false;
        }
        // the samples that the vocoder holds back come first as silence, so that a unit is 1 s
        if (first && !end && !wav.empty()) {
            pcm.insert(pcm.end(), (size_t) (graph_t::f0_ahead + graph_t::voc_ahead + 1) * voc_mel_hop, 0.0f);
        }
        return true;
    };

    const size_t n_full = n_flow_chunk + graph_t::n_ahead;
    const size_t n_min  = last || unit_flushed ? n_full : (size_t) unit_first_min;
    while (pending.size() >= n_min) {
        const int n_tok = (int) std::min(n_full, pending.size());
        if (!speak(n_tok, false)) {
            return false;
        }
        pending.erase(pending.begin(), pending.begin() + (n_tok - graph_t::n_ahead));
        unit_flushed = true;
    }
    if (last) {
        if (!unit_flushed && pending.size() < (size_t) unit_short_turn) {
            pending.resize(unit_short_turn, unit_silence);
        }
        if (!speak((int) pending.size(), true)) {
            return false;
        }
    }

    const int64_t notch = (int64_t) unit_n_silence * 2 * voc_mel_hop;
    for (size_t i = 0; i < wav.size(); i++) {
        const double d = (double) std::abs(unit_samples + (int64_t) i - notch) / unit_notch_half;
        if (d < 1.0) {
            wav[i] *= (float) (0.5 - 0.5 * cos(M_PI * d));
        }
    }
    unit_samples += (int64_t) wav.size();
    pcm.insert(pcm.end(), wav.begin(), wav.end());
    if (last) {
        reset_wav();
    } else if (!wav.empty() && pcm.size() < (size_t) unit_n_samples) {
        pcm.insert(pcm.begin(), unit_n_samples - pcm.size(), 0.0f);
    }
    return true;
}
