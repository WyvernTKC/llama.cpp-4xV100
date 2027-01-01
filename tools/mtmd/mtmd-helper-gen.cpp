#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-helper-common.h"
#include "mtmd-helper-impl.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef MTMD_INTERNAL_HEADER
#error "mtmd-helper is a public library outside of mtmd. it must not include internal headers"
#endif

//
// Audio generation helpers
//

// --tts-lang codes -> language names used by the codec_language special tokens
static const std::unordered_map<std::string, std::string> tts_lang_codes = {
    { "zh", "chinese"    },
    { "en", "english"    },
    { "de", "german"     },
    { "it", "italian"    },
    { "pt", "portuguese" },
    { "es", "spanish"    },
    { "ja", "japanese"   },
    { "ko", "korean"     },
    { "fr", "french"     },
    { "ru", "russian"    },
};

static std::string tts_resolve_lang(const std::string & lang) {
    auto it = tts_lang_codes.find(lang);
    return it != tts_lang_codes.end() ? it->second : lang;
}

static llama_token find_special_token(const llama_vocab * vocab, const std::string & piece) {
    const int32_t n = llama_vocab_n_tokens(vocab);
    for (llama_token t = 0; t < n; t++) {
        if (piece == llama_vocab_get_text(vocab, t)) {
            return t;
        }
    }
    return LLAMA_TOKEN_NULL;
}

static bool batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n, llama_pos pos_0, llama_seq_id seq_id) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n; i++) {
        const int32_t   idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
        const llama_pos pos = pos_0 + i;
        if (idx < 0) {
            LOG_ERR("mtmd_helper_gen_audio: failed to add token %d to batch (error %d)\n", tokens[i], idx);
            return false;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    return true;
}

static void put_bytes(std::vector<char> & buf, const void * p, size_t n) {
    const char * c = (const char *) p;
    buf.insert(buf.end(), c, c + n);
}

// data_sz == UINT32_MAX writes the "unknown length" sentinel (streaming), same as ffmpeg does on a pipe
// multi-channel PCM is interleaved
static void write_wav16_header(std::vector<char> & buf, uint32_t data_sz, int32_t rate, uint16_t ch = 1) {
    const uint32_t riff_sz   = data_sz == UINT32_MAX ? UINT32_MAX : 36 + data_sz;
    const uint32_t fmt_sz    = 16, byte_rate = (uint32_t) rate * 2 * ch;
    const uint16_t fmt = 1, align = 2 * ch, bits = 16;
    const uint32_t rate32    = (uint32_t) rate;
    put_bytes(buf, "RIFF", 4); put_bytes(buf, &riff_sz, 4); put_bytes(buf, "WAVE", 4);
    put_bytes(buf, "fmt ", 4); put_bytes(buf, &fmt_sz, 4);
    put_bytes(buf, &fmt, 2); put_bytes(buf, &ch, 2); put_bytes(buf, &rate32, 4);
    put_bytes(buf, &byte_rate, 4); put_bytes(buf, &align, 2); put_bytes(buf, &bits, 2);
    put_bytes(buf, "data", 4); put_bytes(buf, &data_sz, 4);
}

static void append_wav16_pcm(std::vector<char> & buf, const float * pcm, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int16_t s = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, pcm[i])) * 32767.0f);
        put_bytes(buf, &s, 2);
    }
}

static bool write_wav16(std::vector<char> & buf, const std::vector<float> & pcm, int32_t rate, uint16_t ch = 1) {
    // RIFF chunk sizes are 32-bit; refuse to emit a file with a truncated header
    if (pcm.size() > ((size_t) UINT32_MAX - 36) / 2) {
        return false;
    }
    write_wav16_header(buf, (uint32_t) (pcm.size() * 2), rate, ch);
    append_wav16_pcm(buf, pcm.data(), pcm.size());
    return true;
}

class mtmd_gen_audio_pipeline {
public:
    mtmd_gen_audio_pipeline(llama_context * lctx, mtmd_context * mctx)
        : lctx(lctx), mctx(mctx), model(llama_get_model(lctx)), vocab(llama_model_get_vocab(model)),
          n_embd(llama_model_n_embd(model)), info(mtmd_gen_audio_get_info(mctx)) {}
    virtual ~mtmd_gen_audio_pipeline() = default;

    // false if the backbone context cannot run the pipeline, checked by mtmd_helper_gen_audio_init()
    virtual bool check_context() const { return true; }
    // see mtmd_helper_gen_audio_max_frames()
    virtual int32_t max_frames() const { return 512; }
    virtual void reset() = 0;
    virtual int32_t set_input(const mtmd_helper_gen_audio_inp * inp) = 0;
    // decodes at most n_batch prompt tokens; returns remaining count (0 = done), <0 on error
    virtual int32_t step_prompt(int32_t n_batch) = 0;
    // sampled can be LLAMA_TOKEN_NULL for pipelines with no discrete backbone token,
    // those read what they need from h_state_in instead
    // set out_stop on end-of-speech, h_state_out must be null if no frame is generated
    virtual int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) = 0;
    virtual int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) = 0;
    // forces any buffered codes through code2wav now, regardless of window_frames
    virtual int32_t flush() = 0;
    // continuing a sequence (inp->n_past > 0) with the model's own text/audio switching
    virtual bool supports_continue() const { return false; }
    // mtmd_helper_gen_audio_inp::speed and loudness other than the defaults
    virtual bool supports_delivery() const { return false; }
    // speed alone, for models without loudness control
    virtual bool supports_speed() const { return supports_delivery(); }
    // mtmd_helper_gen_audio_inp::cfg_scale other than the default
    virtual bool supports_cfg() const { return false; }
    // mtmd_helper_gen_audio_inp::flow_steps other than the default
    virtual bool supports_flow_steps() const { return false; }
    virtual bool next_is_text() const { return false; }
    // step_gen() reads the token the caller samples from the backbone logits; false if it samples by itself
    virtual bool uses_sampled() const { return true; }
    // see mtmd_helper_gen_audio_sample()
    virtual llama_token sample() { return LLAMA_TOKEN_NULL; }
    // mtmd_helper_gen_audio_inp::tools
    virtual bool supports_tools() const { return false; }
    // see mtmd_helper_gen_audio_is_silent()
    virtual bool is_silent(const char ** tool_call) const { *tool_call = nullptr; return false; }

    std::vector<llama_logit_bias> logit_bias; // see mtmd_helper_gen_audio_get_logit_bias()

protected:
    // one state per generation, so a fixed seed always gives the same output
    bool init_gen_state(uint32_t seed) {
        mtmd_gen_state_params params = mtmd_gen_state_params_default();
        params.seed = seed;
        gen_state.reset(mtmd_gen_state_init(mctx, params));
        if (!gen_state) {
            LOG_ERR("mtmd_helper_gen_audio: failed to create the gen state\n");
            return false;
        }
        return true;
    }

    // encodes a speaker clip or a voice, out receives the encoder embeddings
    bool encode_speaker(mtmd_bitmap * bitmap, std::vector<float> & out) {
        if (!mtmd_bitmap_is_voice(bitmap) && !mtmd_support_audio(mctx)) {
            LOG_ERR("mtmd_helper_gen_audio: mmproj has no speaker/audio encoder\n");
            return false;
        }
        const std::string  marker = mtmd_get_marker(mctx);
        mtmd_input_text     text{ marker.c_str(), marker.size(), false, true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bptr = bitmap;
        bool ok = mtmd_tokenize(mctx, chunks, &text, &bptr, 1) == 0;
        if (ok) {
            ok = false;
            for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
                const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
                if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_AUDIO) {
                    continue;
                }
                if (mtmd_encode_chunk(mctx, chunk) != 0) {
                    LOG_ERR("mtmd_helper_gen_audio: speaker encode failed\n");
                    break;
                }
                const float * embd = mtmd_get_output_embd(mctx);
                const size_t  n = (size_t) llama_model_n_embd_inp(model) * mtmd_input_chunk_get_n_tokens(chunk);
                out.assign(embd, embd + n);
                ok = true;
                break;
            }
        }
        mtmd_input_chunks_free(chunks);
        return ok;
    }

    llama_context * lctx;
    mtmd_context  * mctx;
    const llama_model * model;
    const llama_vocab  * vocab;
    int n_embd;
    mtmd_gen_audio_info info;
    mtmd::gen_state_ptr gen_state;
};

// Qwen3-TTS: backbone samples codec_0, code_predictor gives the other 15 codebooks,
// then code2wav decodes them to PCM
class qwen3tts_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    void reset() override {
        seq_id = 0;
        pos = 0;
        codes_buf.clear();
        next_window_frames = window_frames;
        gen_state.reset();
        audio_pcm.clear();
        overlay.clear();
        h_state_buf.clear();
        out_buf.clear();
        prompt_embd_buf.clear();
        prompt_batch.reset();
        n_prompt = 0;
        prompt_pos = 0;
        stream = false;
        pcm_sent = 0;
        wav_header_sent = false;
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id = inp->seq_id;

        if (!ensure_cache()) {
            return 1;
        }

        const std::string lang   = tts_resolve_lang((inp->lang && inp->lang[0]) ? inp->lang : "english");
        const llama_token c_lang = find_special_token(vocab, ("<|codec_language_" + lang + "|>").c_str());
        if (c_lang == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: unknown language '%s'\n", lang.c_str());
            return 1;
        }

        std::vector<float> speaker_embd;
        if (inp->speaker_ref) {
            mtmd_bitmap_set_transcript(inp->speaker_ref, inp->speaker_ref_text);
            if (!encode_speaker(inp->speaker_ref, speaker_embd)) {
                return 1;
            }
        }

        const int n_e = n_embd;

        // cloning with the reference transcript continues the reference speech, see generate_icl_prompt() upstream
        const bool   has_ref_text = inp->speaker_ref_text && inp->speaker_ref_text[0];
        const size_t n_ref_frames = speaker_embd.empty() ? 0 : speaker_embd.size() / (size_t) n_e - 1;
        const bool   icl          = has_ref_text && n_ref_frames > 0;
        if (has_ref_text && !icl) {
            LOG_WRN("mtmd_helper_gen_audio: no reference codes (mmproj without reference encoder, or clip too long), cloning from the speaker embedding only\n");
        }
        auto row = [&](llama_token t) {
            return std::vector<float>(tok_embd.begin() + (size_t) t * n_e,
                                       tok_embd.begin() + (size_t) (t + 1) * n_e);
        };
        auto sum_row = [&](llama_token a, llama_token b) {
            std::vector<float> va = row(a), vb = row(b);
            for (int i = 0; i < n_e; i++) va[(size_t) i] += vb[(size_t) i];
            return va;
        };
        auto sum_vec = [&](llama_token a, const std::vector<float> & vb) {
            std::vector<float> va = row(a);
            for (int i = 0; i < n_e; i++) va[(size_t) i] += vb[(size_t) i];
            return va;
        };

        // upstream chat wrap, then slices: [0:3] role, [3:-5] utterance body
        const std::string full = "<|im_start|>assistant\n" + std::string(inp->prompt, inp->prompt_len) +
                                  "<|im_end|>\n<|im_start|>assistant\n";
        auto tokenize = [&](const std::string & text) {
            std::vector<llama_token> tokens(text.size() + 16);
            const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(),
                                         false, true);
            tokens.resize(n < 0 ? 0 : (size_t) n);
            return tokens;
        };

        std::vector<llama_token> ids = tokenize(full);
        const int n_ids = (int) ids.size();
        if (n_ids < 8) {
            LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
            return 1;
        }

        // the reference transcript goes before the text, with the same chat wrap minus the next turn: slices [3:-2]
        std::vector<llama_token> ref_ids;
        if (icl) {
            ref_ids = tokenize("<|im_start|>assistant\n" + std::string(inp->speaker_ref_text) + "<|im_end|>\n");
            if (ref_ids.size() < 6) {
                LOG_ERR("mtmd_helper_gen_audio: tokenization of the reference text failed\n");
                return 1;
            }
            ref_ids = std::vector<llama_token>(ref_ids.begin() + 3, ref_ids.end() - 2);
        }

        std::vector<std::vector<float>> prompt;
        for (int i = 0; i < 3; i++) prompt.push_back(row(ids[(size_t) i]));
        prompt.push_back(sum_row(tts_pad, c_think));
        prompt.push_back(sum_row(tts_pad, c_think_b));
        prompt.push_back(sum_row(tts_pad, c_lang));
        prompt.push_back(sum_row(tts_pad, c_think_e));
        if (!speaker_embd.empty()) prompt.push_back(sum_vec(tts_pad, speaker_embd));
        prompt.push_back(sum_row(tts_bos, codec_pad));
        for (llama_token t : ref_ids) prompt.push_back(sum_row(t, codec_pad));
        for (int i = 3; i < n_ids - 5; i++) prompt.push_back(sum_row(ids[(size_t) i], codec_pad));
        prompt.push_back(sum_row(tts_eos, codec_pad));
        prompt.push_back(sum_row(tts_pad, codec_bos));
        // the reference frames, as if the talker had just spoken them
        if (icl) {
            for (size_t f = 0; f < n_ref_frames; f++) {
                const float * frame = speaker_embd.data() + (f + 1) * (size_t) n_e;
                prompt.push_back(sum_vec(tts_pad, std::vector<float>(frame, frame + n_e)));
            }
        }

        n_prompt = (int) prompt.size();

        // the talker uses the qwen3vl interleaved mrope, all sections are equal for a text/codec stream
        mrope = llama_model_rope_type(model) == LLAMA_ROPE_TYPE_MROPE ||
                llama_model_rope_type(model) == LLAMA_ROPE_TYPE_IMROPE;
        const int n_pos_per_embd = mrope ? 4 : 1;

        prompt_embd_buf.resize((size_t) n_prompt * (size_t) n_e);
        for (int i = 0; i < n_prompt; i++) {
            memcpy(prompt_embd_buf.data() + (size_t) i * n_e, prompt[(size_t) i].data(), (size_t) n_e * sizeof(float));
        }

        prompt_batch.reset(new decode_embd_batch(prompt_embd_buf.data(), n_prompt, n_pos_per_embd, n_e));
        if (mrope) prompt_batch->set_position_mrope_1d(0, seq_id);
        else       prompt_batch->set_position_normal  (0, seq_id);
        prompt_pos = 0;

        pos = 0;
        const mtmd_gen_inp def = mtmd_gen_inp_default(mctx);
        top_k = inp->top_k > 0 ? inp->top_k : def.top_k;
        top_p = inp->top_p > 0 ? inp->top_p : def.top_p;
        out_type = inp->out_type;
        stream = inp->stream;
        if (!init_gen_state(inp->seed)) {
            return 1;
        }
        // the decoder continues from the reference codes of the encode above
        if (icl) {
            if (mtmd_gen_state_set_ref(mctx, gen_state.get()) != 0) {
                return 1;
            }
            next_window_frames = window_frames - std::min(n_ref_frames, window_frames - 1);
        }

        // the prompt above holds the whole text stream up to tts_eos, so every generated
        // frame adds tts_pad on top of the codes embedding
        overlay = row(tts_pad);

        return 0;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        if (prompt_pos >= n_prompt) {
            return 0;
        }
        const int32_t n_tokens_batch = std::min(n_batch, n_prompt - prompt_pos);

        const bool is_last_batch = (prompt_pos + n_tokens_batch) == n_prompt;
        if (is_last_batch) {
            prompt_batch->logits[prompt_pos + n_tokens_batch - 1] = 1;
        }

        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, prompt_batch->render(lctx, prompt_pos, n_tokens_batch)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }

        pos        += n_tokens_batch;
        prompt_pos += n_tokens_batch;

        if (prompt_pos >= n_prompt) {
            // prompt fully processed, its embedding buffer is no longer needed
            prompt_batch.reset();
            prompt_embd_buf.clear();
            return 0;
        }
        return n_prompt - prompt_pos;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        if (sampled == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: qwen3tts requires a token sampled from the backbone\n");
            return 1;
        }

        // backbone signals end-of-speech with a token, no frame for this step
        if (sampled == codec_eos || llama_vocab_is_eog(vocab, sampled)) {
            *out_stop    = true;
            *h_state_out = nullptr;
            return 0;
        }

        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type  = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.code0 = sampled - codec_0;
        inp.embd  = const_cast<float *>(h_state_in);
        inp.top_k = top_k;
        inp.top_p = top_p;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: gen_code process failed\n");
            return 1;
        }

        codes_buf.insert(codes_buf.end(), out.codes, out.codes + out.n_codes);
        if (out.n_codes > 0 && codes_buf.size() / out.n_codes >= next_window_frames) {
            if (!flush_gen_wav()) {
                return 1;
            }
        }

        std::vector<float> fb(out.embd, out.embd + n_embd);
        for (int i = 0; i < n_embd; i++) fb[(size_t) i] += overlay[(size_t) i];

        const int n_pos_per_embd = mrope ? 4 : 1;
        decode_embd_batch batch_embd(fb.data(), 1, n_pos_per_embd, n_embd);
        if (mrope) batch_embd.set_position_mrope_1d(pos, seq_id);
        else       batch_embd.set_position_normal  (pos, seq_id);
        batch_embd.logits[0] = 1;
        pos++;

        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch_embd.render(lctx, 0, 1)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return 1;
        }

        const float * he = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(he, he + n_embd);
        *h_state_out = h_state_buf.data();

        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;

        if (!stream) {
            // one-shot call: force out whatever's left, regardless of window_frames
            if (!flush_gen_wav()) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) audio_pcm.size();
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        // streaming: only return audio produced since the previous call
        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n_new;
        }

        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }

        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        return flush_gen_wav() ? 0 : 1;
    }

private:
    bool ensure_cache() {
        if (specials_ok) {
            return true;
        }
        codec_0   = find_special_token(vocab, "<|codec_0|>");
        codec_bos = find_special_token(vocab, "<|codec_bos|>");
        codec_eos = find_special_token(vocab, "<|codec_eos_token|>");
        codec_pad = find_special_token(vocab, "<|codec_pad|>");
        c_think   = find_special_token(vocab, "<|codec_think|>");
        c_think_b = find_special_token(vocab, "<|codec_think_bos|>");
        c_think_e = find_special_token(vocab, "<|codec_think_eos|>");
        tts_pad   = find_special_token(vocab, "<tts_pad>");
        tts_bos   = find_special_token(vocab, "<tts_text_bos>");
        tts_eos   = find_special_token(vocab, "<tts_text_eod>");
        for (llama_token t : { codec_0, codec_bos, codec_eos, codec_pad,
                               c_think, c_think_b, c_think_e,
                               tts_pad, tts_bos, tts_eos }) {
            if (t == LLAMA_TOKEN_NULL) {
                LOG_ERR("mtmd_helper_gen_audio: missing a required special token in vocab\n");
                return false;
            }
        }
        const uint32_t n_tok_embd = llama_model_get_tok_embd(model, nullptr);
        if (n_tok_embd == 0) {
            LOG_ERR("mtmd_helper_gen_audio: model has no token embeddings\n");
            return false;
        }
        tok_embd.resize(n_tok_embd);
        if (llama_model_get_tok_embd(model, tok_embd.data()) != n_tok_embd) {
            LOG_ERR("mtmd_helper_gen_audio: token embedding copy failed\n");
            return false;
        }
        specials_ok = true;
        return true;
    }

    // one GEN_WAV process() call over the buffered codes, state is carried across batches
    bool flush_gen_wav() {
        if (codes_buf.empty()) {
            return true;
        }
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type       = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.codes      = codes_buf.data();
        inp.n_codes    = codes_buf.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: gen_wav process failed\n");
            return false;
        }
        audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
        codes_buf.clear();
        next_window_frames = window_frames;
        return true;
    }

    // vocab specials fixed across the whole session, looked up once
    bool specials_ok = false;
    llama_token codec_0    = LLAMA_TOKEN_NULL;
    llama_token codec_bos  = LLAMA_TOKEN_NULL;
    llama_token codec_eos  = LLAMA_TOKEN_NULL;
    llama_token codec_pad  = LLAMA_TOKEN_NULL;
    llama_token c_think    = LLAMA_TOKEN_NULL;
    llama_token c_think_b  = LLAMA_TOKEN_NULL;
    llama_token c_think_e  = LLAMA_TOKEN_NULL;
    llama_token tts_pad    = LLAMA_TOKEN_NULL;
    llama_token tts_bos    = LLAMA_TOKEN_NULL;
    llama_token tts_eos    = LLAMA_TOKEN_NULL;
    std::vector<float> tok_embd; // whole token embedding matrix, n_vocab * n_embd

    // must match hparams.wav_tfm_swa hardcoded in mtmd-model.cpp
    size_t window_frames = 72;

    // per-generation state, cleared by reset()
    llama_seq_id seq_id = 0;
    bool mrope = false;
    int pos = 0;
    // prompt decode state, consumed batch-by-batch by step_prompt()
    std::vector<float> prompt_embd_buf;
    std::unique_ptr<decode_embd_batch> prompt_batch;
    int n_prompt = 0;
    int prompt_pos = 0;
    int32_t  top_k = 50;
    float    top_p = 1.0f;
    std::vector<int32_t> codes_buf;
    size_t next_window_frames = window_frames; // the first window leaves room for the reference codes
    std::vector<float>   audio_pcm;
    std::vector<float> overlay;
    std::vector<float> h_state_buf;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    std::vector<char> out_buf;
    bool   stream          = false;
    size_t pcm_sent        = 0; // samples already returned by get_output()
    bool   wav_header_sent = false;
};

// settings that only live in the reference's per-pack yaml, not in the checkpoint
// the english packs share the same shapes and tokenizer, but disagree on these
// both are 0 / false when the pack does not tune them, the model default is then used
struct pockettts_pack_settings {
    int  frames_after_eos       = 0;
    bool pad_short_text         = false;
    // if > 0, a chunk of at most short_max_words words gets frames_after_eos_short frames instead
    int  short_max_words        = 0;
    int  frames_after_eos_short = 0;
};

static pockettts_pack_settings pockettts_pack(const char * variant) {
    static const std::unordered_map<std::string, pockettts_pack_settings> packs = {
        { "english",         { 0, false } },
        { "english_2026-01", { 0, true  } },
        { "english_2026-04", { 0, false } },
        { "french_24l",      { 8, false } },
        { "italian",         { 0, false } },
        // processor_config.json gives 1 and 3, +1 as the frame that crosses the threshold is dropped here
        { "phonon",          { 2, false, 4, 4 } },
    };
    auto it = packs.find(variant ? variant : "");
    if (it == packs.end()) {
        LOG_WRN("mtmd_helper_gen_audio: no tuned settings for pocket-tts variant \"%s\"\n",
                variant ? variant : "");
        return {};
    }
    return it->second;
}

// token ids of the pieces the reference splits on, see split_into_best_sentences().
// the leading token is dropped, it is the tokenizer's dummy prefix
// a mark is skipped if the vocab has no piece for it, else an unknown character would split too
static std::vector<llama_token> pockettts_punct_ids(const llama_vocab * vocab, const std::vector<std::string> & marks) {
    std::vector<llama_token> out;
    std::vector<llama_token> ids(8);
    std::string piece(16, '\0');
    for (const auto & mark : marks) {
        const int n = llama_tokenize(vocab, mark.c_str(), (int32_t) mark.size(), ids.data(), (int32_t) ids.size(), false, false);
        if (n != 2) {
            continue;
        }
        const int len = llama_token_to_piece(vocab, ids[1], piece.data(), (int32_t) piece.size(), 0, false);
        if (len == (int) mark.size() && piece.compare(0, len, mark) == 0) {
            out.push_back(ids[1]);
        }
    }
    return out;
}

// cut after runs of boundary tokens, so punctuation stays with the sentence it ends
static std::vector<std::vector<llama_token>> pockettts_split_on(const std::vector<llama_token> & ids,
                                                                const std::vector<llama_token> & boundary) {
    std::vector<std::vector<llama_token>> out;
    size_t start = 0;
    bool prev_was_boundary = false;
    for (size_t i = 0; i < ids.size(); i++) {
        const bool is_boundary = std::find(boundary.begin(), boundary.end(), ids[i]) != boundary.end();
        if (!is_boundary && prev_was_boundary) {
            out.emplace_back(ids.begin() + start, ids.begin() + i);
            start = i;
        }
        prev_was_boundary = is_boundary;
    }
    out.emplace_back(ids.begin() + start, ids.end());
    return out;
}

std::vector<std::vector<llama_token>> mtmd_helper_pockettts_split_chunks(const llama_vocab * vocab, const std::vector<llama_token> & ids,
                                                                         int max_chunk_tokens) {
    if ((int) ids.size() <= max_chunk_tokens) {
        return { ids };
    }
    // UTF-8: CJK full stop, exclamation and question marks, Devanagari danda, Arabic question mark
    const std::vector<llama_token> eos_punct = pockettts_punct_ids(vocab, { ".", "!", "...", "?", "\xe3\x80\x82", "\xef\xbc\x81", "\xef\xbc\x9f", "\xe0\xa5\xa4", "\xd8\x9f" });
    const std::vector<llama_token> mid_punct = pockettts_punct_ids(vocab, { ",", ";", ":" });

    // oversized sentences are split again on weaker punctuation, else words get skipped
    std::vector<std::vector<llama_token>> segments;
    for (auto & seg : pockettts_split_on(ids, eos_punct)) {
        if ((int) seg.size() <= max_chunk_tokens) {
            segments.push_back(std::move(seg));
            continue;
        }
        auto sub = pockettts_split_on(seg, mid_punct);
        if (sub.size() > 1) {
            for (auto & s : sub) {
                segments.push_back(std::move(s));
            }
        } else {
            segments.push_back(std::move(seg));
        }
    }

    std::vector<std::vector<llama_token>> out;
    for (auto & seg : segments) {
        if (seg.empty()) {
            continue;
        }
        if (!out.empty() && (int) (out.back().size() + seg.size()) <= max_chunk_tokens) {
            out.back().insert(out.back().end(), seg.begin(), seg.end());
        } else {
            out.push_back(std::move(seg));
        }
    }
    if (out.empty()) {
        out.push_back(ids);
    }
    for (const auto & c : out) {
        if ((int) c.size() > max_chunk_tokens) {
            LOG_WRN("mtmd_helper_gen_audio: chunk of %zu tokens exceeds the %d token budget, "
                    "generation may skip words\n", c.size(), max_chunk_tokens);
        }
    }
    return out;
}

// pocket-tts: the backbone emits no token, the flow net turns each hidden state into a latent
// the end-of-speech head also lives in the mmproj
class pockettts_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    void reset() override {
        seq_id = 0;
        pos = 0;
        feats_buf.clear();
        gen_state.reset();
        audio_pcm.clear();
        h_state_buf.clear();
        out_buf.clear();
        prompt_embd_buf.clear();
        prompt_batch.reset();
        n_prompt = 0;
        prompt_pos = 0;
        step_idx = 0;
        eos_step = -1;
        chunks.clear();
        chunk_idx = 0;
        n_voice_pos = 0;
        chunk_budget = 0;
        stream = false;
        pcm_sent = 0;
        wav_header_sent = false;
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id = inp->seq_id;

        if (!ensure_cache()) {
            return 1;
        }

        std::vector<float> voice;
        if (inp->speaker_ref) {
            if (!encode_speaker(inp->speaker_ref, voice)) {
                return 1;
            }
        }

        pack = pockettts_pack(info.model_variant);

        const std::string text = prepare_text(std::string(inp->prompt, inp->prompt_len),
                                              pack.pad_short_text);
        if (text.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: empty prompt\n");
            return 1;
        }

        std::vector<llama_token> ids(text.size() + 16);
        int n_ids = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), ids.data(),
                                   (int32_t) ids.size(), false, false);
        if (n_ids <= 0) {
            LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
            return 1;
        }
        ids.resize((size_t) n_ids);

        // long inputs degrade badly, so each chunk restarts from the voice conditioning
        // see split_into_best_sentences() in the reference
        chunks = mtmd_helper_pockettts_split_chunks(vocab, ids, max_chunk_tokens);
        chunk_idx = 0;
        if (chunks.size() > 1) {
            LOG_INF("mtmd_helper_gen_audio: %d tokens split into %zu chunks\n", n_ids, chunks.size());
        }

        const int n_e = n_embd;

        // sequence order is voice, then text, then the audio BOS that starts generation
        if (!voice.empty()) {
            GGML_ASSERT(voice.size() % (size_t) n_e == 0);
            if (bos_before_voice != LLAMA_TOKEN_NULL) {
                push_embd_row(prompt_embd_buf, bos_before_voice);
            }
            prompt_embd_buf.insert(prompt_embd_buf.end(), voice.begin(), voice.end());
        }
        // every later chunk rewinds to here and re-prompts, so the voice stays primed
        n_voice_pos = (int) (prompt_embd_buf.size() / (size_t) n_e);

        for (llama_token t : chunks[0]) {
            push_embd_row(prompt_embd_buf, t);
        }
        push_embd_row(prompt_embd_buf, audio_bos);
        arm_chunk_budget(0);

        n_prompt = (int) (prompt_embd_buf.size() / (size_t) n_e);
        prompt_batch.reset(new decode_embd_batch(prompt_embd_buf.data(), n_prompt, 1, n_e));
        prompt_batch->set_position_normal(0, seq_id);
        prompt_pos = 0;

        temp     = inp->temp;
        out_type = inp->out_type;
        stream   = inp->stream;
        if (!init_gen_state(inp->seed)) {
            return 1;
        }

        return 0;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        if (prompt_pos >= n_prompt) {
            return 0;
        }
        const int32_t n_tokens_batch = std::min(n_batch, n_prompt - prompt_pos);

        if ((prompt_pos + n_tokens_batch) == n_prompt) {
            prompt_batch->logits[prompt_pos + n_tokens_batch - 1] = 1;
        }

        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, prompt_batch->render(lctx, prompt_pos, n_tokens_batch)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }

        pos        += n_tokens_batch;
        prompt_pos += n_tokens_batch;

        if (prompt_pos >= n_prompt) {
            prompt_batch.reset();
            prompt_embd_buf.clear();
            return 0;
        }
        return n_prompt - prompt_pos;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        (void) sampled; // the backbone output is continuous, there is no token to consume

        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.embd = const_cast<float *>(h_state_in);
        if (temp >= 0.0f) {
            inp.temp = temp;
        }
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: flow decode failed\n");
            return 1;
        }
        if (out.is_eos && eos_step < 0) {
            eos_step = step_idx;
        }
        // the frame of the stopping step is discarded, matching _autoregressive_generation().
        // the budget is the reference's fallback for a chunk whose eos head never fires
        const bool chunk_done = (eos_step >= 0 && step_idx >= eos_step + frames_after_eos) ||
                                step_idx >= chunk_budget;
        if (chunk_done) {
            if (eos_step < 0) {
                LOG_WRN("mtmd_helper_gen_audio: chunk %zu hit its budget without end-of-speech\n", chunk_idx);
            }
            return finish_chunk(h_state_out, out_stop);
        }

        feats_buf.insert(feats_buf.end(), out.feats, out.feats + out.n_feats);
        step_idx++;
        if (out.n_feats > 0 && feats_buf.size() / out.n_feats >= window_frames) {
            if (!flush_gen_wav()) {
                return 1;
            }
        }

        decode_embd_batch batch_embd(out.embd, 1, 1, n_embd);
        batch_embd.set_position_normal(pos, seq_id);
        batch_embd.logits[0] = 1;
        pos++;

        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch_embd.render(lctx, 0, 1)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return 1;
        }

        const float * he = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(he, he + n_embd);
        *h_state_out = h_state_buf.data();

        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;

        if (!stream) {
            // one-shot call: force out whatever's left, regardless of window_frames
            if (!flush_gen_wav()) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) audio_pcm.size();
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        // streaming: only return audio produced since the previous call
        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n_new;
        }

        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }

        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        return flush_gen_wav() ? 0 : 1;
    }

private:
    bool ensure_cache() {
        if (specials_ok) {
            return true;
        }
        // bos_before_voice is optional, some packs do not insert it
        bos_before_voice = find_special_token(vocab, "<|bos_before_voice|>");
        audio_bos        = find_special_token(vocab, "<|audio_bos|>");
        if (audio_bos == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: missing <|audio_bos|> in vocab\n");
            return false;
        }
        const uint32_t n_tok_embd = llama_model_get_tok_embd(model, nullptr);
        if (n_tok_embd == 0) {
            LOG_ERR("mtmd_helper_gen_audio: model has no token embeddings\n");
            return false;
        }
        tok_embd.resize(n_tok_embd);
        if (llama_model_get_tok_embd(model, tok_embd.data()) != n_tok_embd) {
            LOG_ERR("mtmd_helper_gen_audio: token embedding copy failed\n");
            return false;
        }
        GGML_ASSERT(n_embd > 0 && n_tok_embd % (uint32_t) n_embd == 0);
        specials_ok = true;
        return true;
    }

    // the table can be shorter than the vocab, so bound the row lookup
    void push_embd_row(std::vector<float> & dst, llama_token t) const {
        const size_t n_rows = tok_embd.size() / (size_t) n_embd;
        GGML_ASSERT(t >= 0 && (size_t) t < n_rows);
        dst.insert(dst.end(),
                   tok_embd.begin() + (size_t) t * n_embd,
                   tok_embd.begin() + (size_t) (t + 1) * n_embd);
    }

    // _estimate_max_gen_len() plus the per-chunk tail guess, both in frames
    void arm_chunk_budget(size_t idx) {
        const int n_tok = (int) chunks[idx].size();
        chunk_budget = (int) std::ceil((n_tok / 3.0 + 2.0) * frame_rate);
        // the pack may pin the tail, else the reference guesses it from the word count
        if (pack.short_max_words > 0) {
            frames_after_eos = count_chunk_words(chunks[idx]) <= pack.short_max_words ? pack.frames_after_eos_short : pack.frames_after_eos;
        } else {
            frames_after_eos = pack.frames_after_eos > 0 ? pack.frames_after_eos : (n_tok <= 6 ? 5 : 3);
        }
        step_idx = 0;
        eos_step = -1;
    }

    // ends the current chunk and, if there is another, re-prompts it on top of the voice
    int32_t finish_chunk(const float ** h_state_out, bool * out_stop) {
        if (!flush_gen_wav()) {
            return 1;
        }
        // the decoder restarts too, the next chunk's audio is not continuous with this one
        mtmd_gen_state_reset(gen_state.get());

        if (chunk_idx + 1 >= chunks.size()) {
            *out_stop    = true;
            *h_state_out = nullptr;
            return 0;
        }
        chunk_idx++;

        // drop this chunk's text and audio, keep the voice conditioning
        llama_memory_seq_rm(llama_get_memory(lctx), seq_id, n_voice_pos, -1);
        pos = n_voice_pos;

        const int n_e = n_embd;
        prompt_embd_buf.clear();
        for (llama_token t : chunks[chunk_idx]) {
            push_embd_row(prompt_embd_buf, t);
        }
        push_embd_row(prompt_embd_buf, audio_bos);
        arm_chunk_budget(chunk_idx);

        const int n_rows = (int) (prompt_embd_buf.size() / (size_t) n_e);
        GGML_ASSERT(n_rows > 0);
        decode_embd_batch batch(prompt_embd_buf.data(), n_rows, 1, n_e);
        batch.set_position_normal(pos, seq_id);
        batch.logits[n_rows - 1] = 1;
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n_rows)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: chunk prompt decode failed\n");
            return 1;
        }
        pos += n_rows;
        prompt_embd_buf.clear();

        const float * he = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(he, he + n_embd);
        *h_state_out = h_state_buf.data();
        *out_stop    = false;
        return 0;
    }

    // same normalization as prepare_text_prompt() in the reference, it affects quality
    static std::string prepare_text(const std::string & in, bool pad_short) {
        std::string s;
        s.reserve(in.size() + 1);
        for (char c : in) {
            if (c == '\n' || c == '\r') {
                s += ' ';
            } else if (c == ';') {
                s += ',';
            } else {
                s += c;
            }
        }
        const size_t b = s.find_first_not_of(' ');
        const size_t e = s.find_last_not_of(' ');
        if (b == std::string::npos) {
            return "";
        }
        s = s.substr(b, e - b + 1);
        if (s[0] >= 'a' && s[0] <= 'z') {
            s[0] = (char) (s[0] - 'a' + 'A');
        }
        const unsigned char last = (unsigned char) s.back();
        if (std::isalnum(last)) {
            s += '.';
        }
        if (pad_short && count_words(s) < 5) {
            s = std::string(8, ' ') + s;
        }
        return s;
    }

    int count_chunk_words(const std::vector<llama_token> & ids) const {
        std::string text;
        std::string piece(64, '\0');
        for (llama_token t : ids) {
            int n = llama_token_to_piece(vocab, t, piece.data(), (int32_t) piece.size(), 0, false);
            if (n < 0) {
                piece.resize((size_t) -n);
                n = llama_token_to_piece(vocab, t, piece.data(), (int32_t) piece.size(), 0, false);
            }
            text.append(piece.data(), (size_t) std::max(n, 0));
        }
        return count_words(text);
    }

    static int count_words(const std::string & s) {
        int n = 0;
        bool in_word = false;
        for (char c : s) {
            if (c == ' ') {
                in_word = false;
            } else if (!in_word) {
                in_word = true;
                n++;
            }
        }
        return n;
    }

    // decodes the buffered latents, the mimi decoder state carries over between calls
    bool flush_gen_wav() {
        if (feats_buf.empty()) {
            return true;
        }
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type       = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.feats      = feats_buf.data();
        inp.n_feats    = feats_buf.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: mimi decode failed\n");
            return false;
        }
        audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
        feats_buf.clear();
        return true;
    }

    pockettts_pack_settings pack;
    float temp = -1.0f; // the caller's flow noise scale, < 0 for the model default
    bool specials_ok = false;
    llama_token bos_before_voice = LLAMA_TOKEN_NULL;
    llama_token audio_bos        = LLAMA_TOKEN_NULL;
    std::vector<float> tok_embd;

    llama_seq_id seq_id = 0;
    int pos = 0;
    std::vector<float> prompt_embd_buf;
    std::unique_ptr<decode_embd_batch> prompt_batch;
    int n_prompt = 0;
    int prompt_pos = 0;
    // end-of-speech is latched, then a few more frames are generated as tail padding
    int step_idx = 0;
    int eos_step = -1;
    int frames_after_eos = 3;
    static constexpr int max_chunk_tokens = 50;  // MAX_TOKEN_PER_CHUNK in the reference
    static constexpr double frame_rate    = 12.5;
    std::vector<std::vector<llama_token>> chunks;
    size_t chunk_idx   = 0;
    int    n_voice_pos = 0; // KV positions held by the voice conditioning
    int    chunk_budget = 0;

    // latents are decoded a window at a time, the decoder state bridges the windows
    size_t window_frames = 8;
    std::vector<float>   feats_buf;
    std::vector<float>   audio_pcm;
    std::vector<float>   h_state_buf;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    std::vector<char> out_buf;
    bool   stream          = false;
    size_t pcm_sent        = 0; // samples already returned by get_output()
    bool   wav_header_sent = false;
};

// Kokoro is not autoregressive: the backbone encodes the phonemes once, the mmproj turns its states into the whole utterance
// the prompt is a phoneme string (the output of the "tts" chat template), one token per character
class kokoro_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    // the predicted durations are divided by the speed
    bool supports_speed() const override { return true; }

    void reset() override {
        segments.clear();
        audio.clear();
        wav.clear();
        n_encoded = 0;
        decoded   = false;
        sent      = false;
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        if (!inp->prompt || inp->prompt_len == 0 || inp->seq_id < 0 || (uint32_t) inp->seq_id >= llama_n_seq_max(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: kokoro requires a prompt\n");
            return 1;
        }
        if (inp->speaker_ref && !mtmd_bitmap_is_voice(inp->speaker_ref)) {
            LOG_ERR("mtmd_helper_gen_audio: kokoro has no voice cloning, use one of its voices\n");
            return 1;
        }
        seq_id   = inp->seq_id;
        out_type = inp->out_type;
        stream   = inp->stream;
        speed    = inp->speed;

        // one token per phoneme character, unknown characters are dropped like in the reference
        if (token_of.empty()) {
            for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); id++) {
                if (llama_vocab_get_attr(vocab, id) & LLAMA_TOKEN_ATTR_NORMAL) {
                    token_of[llama_vocab_get_text(vocab, id)] = id;
                }
            }
        }
        std::vector<llama_token> phonemes;
        const std::string prompt(inp->prompt, inp->prompt_len);
        for (size_t i = 0; i < prompt.size();) {
            const unsigned char c = (unsigned char) prompt[i];
            const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            const auto it = token_of.find(prompt.substr(i, n));
            if (it != token_of.end()) {
                phonemes.push_back(it->second);
            }
            i += n;
        }
        if (phonemes.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: the prompt has no phoneme the model knows\n");
            return 1;
        }

        // a voice is a table of style rows, the row is picked by the number of phonemes
        const char * voice = inp->speaker_ref ? mtmd_bitmap_get_id(inp->speaker_ref) : mtmd_gen_audio_voice_name(mctx, 0);
        if (!voice) {
            LOG_ERR("mtmd_helper_gen_audio: the model has no voice\n");
            return 1;
        }
        const std::string name = std::string("voice.") + voice;
        std::vector<float> table(mtmd_gen_audio_read_tensor(mctx, name.c_str(), nullptr, 0));
        if (table.size() < n_voice_row || table.size() % n_voice_row != 0 ||
            mtmd_gen_audio_read_tensor(mctx, name.c_str(), table.data(), table.size()) != table.size()) {
            LOG_ERR("mtmd_helper_gen_audio: unknown voice \"%s\"\n", voice);
            return 1;
        }

        // the backbone takes a whole segment in one batch, padded on both ends
        const size_t n_max = std::min({(size_t) llama_n_ctx_seq(lctx), (size_t) llama_n_ubatch(lctx), (size_t) llama_model_n_ctx_train(model)});
        if (n_max < 3) {
            LOG_ERR("mtmd_helper_gen_audio: the context is too small\n");
            return 1;
        }
        const llama_token pad = llama_vocab_bos(vocab);
        for (size_t pos = 0; pos < phonemes.size();) {
            const size_t len = split_len(phonemes, pos, n_max - 2);
            segment seg;
            seg.tokens.push_back(pad);
            seg.tokens.insert(seg.tokens.end(), phonemes.begin() + pos, phonemes.begin() + pos + len);
            seg.tokens.push_back(pad);
            const size_t row = std::min(len - 1, table.size() / n_voice_row - 1);
            seg.feats.assign(table.begin() + row * n_voice_row, table.begin() + (row + 1) * n_voice_row);
            segments.push_back(std::move(seg));
            pos += len;
            // a segment does not start with a space
            while (pos < phonemes.size() && is_any(phonemes[pos], " ")) {
                pos++;
            }
        }

        if (!init_gen_state(inp->seed)) {
            return 1;
        }
        return 0;
    }

    // the encoder is not causal, it takes one whole segment per call
    int32_t step_prompt(int32_t) override {
        if (segments.empty()) {
            return -1;
        }
        if (n_encoded == segments.size()) {
            return 0;
        }
        auto & seg = segments[n_encoded];
        const int n = (int) seg.tokens.size();
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), seg.tokens.data(), n, 0, seq_id)) {
            return -1;
        }
        for (int i = 0; i < n; ++i) {
            llama_batch_ext_set_output_embd(batch.get(), i, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: kokoro backbone failed\n");
            return -1;
        }
        for (int i = 0; i < n; ++i) {
            const float * h = llama_get_embeddings_ith(lctx, i);
            if (!h) {
                return -1;
            }
            seg.feats.insert(seg.feats.end(), h, h + n_embd);
        }
        n_encoded++;
        return (int32_t) (segments.size() - n_encoded);
    }

    // nothing is generated step by step
    int32_t step_gen(llama_token, const float *, const float ** h_state_out, bool * out_stop) override {
        *h_state_out = nullptr;
        *out_stop = true;
        return !segments.empty() && n_encoded == segments.size() ? 0 : 1;
    }

    int32_t get_output(int32_t * sample_rate, const char ** data, size_t * data_len, int64_t * n_samples) override {
        *sample_rate = info.sample_rate;
        *data_len = 0;
        if (n_samples) { *n_samples = 0; }
        if (stream) {
            // the audio comes out in one chunk after flush()
            if (!decoded || sent) {
                return 0;
            }
            sent = true;
        } else if (!decode_audio()) {
            return 1;
        }
        if (n_samples) { *n_samples = audio.size(); }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *data = (const char *) audio.data();
            *data_len = audio.size() * sizeof(float);
        } else {
            wav.clear();
            if (!write_wav16(wav, audio, info.sample_rate)) {
                return 1;
            }
            *data = wav.data();
            *data_len = wav.size();
        }
        return 0;
    }

    int32_t flush() override {
        return decode_audio() ? 0 : 1;
    }

private:
    struct segment {
        std::vector<llama_token> tokens;
        std::vector<float> feats; // the voice row, then the backbone state of each token
    };

    bool is_any(llama_token id, const char * chars) const {
        const char * text = llama_vocab_get_text(vocab, id);
        return text[0] != '\0' && strstr(chars, text) != nullptr;
    }

    // length of the segment that starts at pos: a long text is cut at the last sentence end that fits, else at a weaker break
    size_t split_len(const std::vector<llama_token> & phonemes, size_t pos, size_t n_max) const {
        if (phonemes.size() - pos <= n_max) {
            return phonemes.size() - pos;
        }
        for (const char * breaks : {"!.?\xe2\x80\xa6", ":;", ",\xe2\x80\x94", " "}) {
            for (size_t len = n_max; len > 1; len--) {
                if (is_any(phonemes[pos + len - 1], breaks)) {
                    return len;
                }
            }
        }
        return n_max;
    }

    bool decode_audio() {
        if (decoded) {
            return true;
        }
        if (segments.empty() || n_encoded != segments.size()) {
            return false;
        }
        for (const auto & seg : segments) {
            std::vector<int32_t> codes(seg.tokens.begin(), seg.tokens.end());
            mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
            inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            inp.codes   = codes.data();
            inp.n_codes = codes.size();
            inp.feats   = seg.feats.data();
            inp.n_feats = seg.feats.size();
            inp.speed   = speed;
            mtmd_gen_out out{};
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
                return false;
            }
            audio.insert(audio.end(), out.audio, out.audio + out.n_samples);
        }
        decoded = true;
        return true;
    }

    static constexpr size_t n_voice_row = 256; // decoder style, then predictor style

    llama_seq_id seq_id = 0;
    std::unordered_map<std::string, llama_token> token_of;
    std::vector<segment> segments;
    size_t n_encoded = 0;
    float speed = 1.0f;
    std::vector<float> audio;
    std::vector<char> wav;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream  = false;
    bool decoded = false;
    bool sent    = false;
};

// tiny-voca is not autoregressive: the backbone encodes the phonemes of one sentence, the mmproj turns its states into audio
// the prompt is a phoneme string, symbols separated by spaces, a stress mark (ˈ or ˌ) before a stressed vowel
// each sentence is one utterance, like the reference pipeline: the "tts" template ends each one with <eos>
// a prompt without <eos> (phonemes given by the user) is cut after each sentence mark, and a missing final mark is added
class tiny_voca_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    // the predicted durations are divided by the speed
    bool supports_speed() const override { return true; }

    void reset() override {
        segments.clear();
        audio.clear();
        wav.clear();
        n_encoded = 0;
        decoded   = false;
        sent      = false;
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        if (!inp->prompt || inp->prompt_len == 0 || inp->seq_id < 0 || (uint32_t) inp->seq_id >= llama_n_seq_max(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: tiny-voca requires a prompt\n");
            return 1;
        }
        if (inp->speaker_ref && !mtmd_bitmap_is_voice(inp->speaker_ref)) {
            LOG_ERR("mtmd_helper_gen_audio: tiny-voca has no voice cloning, use one of its voices\n");
            return 1;
        }
        seq_id   = inp->seq_id;
        out_type = inp->out_type;
        stream   = inp->stream;
        speed    = inp->speed;

        if (!load_tables()) {
            return 1;
        }

        const char * voice = inp->speaker_ref ? mtmd_bitmap_get_id(inp->speaker_ref) : mtmd_gen_audio_voice_name(mctx, 0);
        std::vector<float> voice_row(2 * (size_t) n_embd);
        const std::string name = std::string("voice.") + (voice ? voice : "");
        if (!voice || mtmd_gen_audio_read_tensor(mctx, name.c_str(), voice_row.data(), voice_row.size()) != voice_row.size()) {
            LOG_ERR("mtmd_helper_gen_audio: unknown voice \"%s\"\n", voice ? voice : "");
            return 1;
        }

        // symbols -> (token, stress); the begin and end tokens are added per sentence
        std::vector<std::pair<llama_token, int32_t>> phones;
        explicit_ends = false;
        const std::string prompt(inp->prompt, inp->prompt_len);
        size_t n_unknown = 0;
        for (size_t i = 0; i < prompt.size();) {
            while (i < prompt.size() && isspace((unsigned char) prompt[i])) {
                i++;
            }
            size_t j = i;
            while (j < prompt.size() && !isspace((unsigned char) prompt[j])) {
                j++;
            }
            if (j == i) {
                break;
            }
            std::string sym = prompt.substr(i, j - i);
            i = j;
            int32_t stress = 0;
            if (sym.rfind("\xcb\x88", 0) == 0) {        // ˈ primary
                stress = 1;
            } else if (sym.rfind("\xcb\x8c", 0) == 0) { // ˌ secondary
                stress = 2;
            }
            if (stress > 0) {
                sym = sym.substr(2);
            }
            if (sym == "<eos>") {
                // the end of a sentence, as the text was split by the template
                explicit_ends = true;
                phones.push_back({ tok_eos, 0 });
                continue;
            }
            if (sym == "<bos>" || sym == "<pad>") {
                continue;
            }
            auto it = token_of.find(sym);
            if (it == token_of.end()) {
                n_unknown++;
                phones.push_back({ tok_unk, 0 });
                continue;
            }
            phones.push_back({ it->second, stress });
        }
        if (n_unknown > 0) {
            LOG_WRN("mtmd_helper_gen_audio: %zu symbols of the prompt are not phonemes of the model, they are read as <unk>\n", n_unknown);
        }

        // cut after each sentence end, then cut long sentences at weaker breaks
        const size_t n_max = std::min({ (size_t) llama_n_ctx_seq(lctx), (size_t) llama_n_ubatch(lctx), (size_t) llama_model_n_ctx_train(model) });
        if (n_max < 8) {
            LOG_ERR("mtmd_helper_gen_audio: the context is too small\n");
            return 1;
        }
        for (size_t pos = 0; pos < phones.size();) {
            while (pos < phones.size() && (phones[pos].first == tok_sp || phones[pos].first == tok_eos)) {
                pos++;
            }
            if (pos == phones.size()) {
                break;
            }
            const size_t len = split_len(phones, pos, n_max - 3);
            add_segment(phones, pos, len, voice_row);
            pos += len;
        }
        if (segments.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: the prompt has no phoneme\n");
            return 1;
        }

        if (!init_gen_state(inp->seed)) {
            return 1;
        }
        return 0;
    }

    // the encoder is not causal, it takes one whole sentence per call
    int32_t step_prompt(int32_t) override {
        if (segments.empty()) {
            return -1;
        }
        if (n_encoded == segments.size()) {
            return 0;
        }
        auto & seg = segments[n_encoded];
        const int n = (int) seg.tokens.size();
        decode_embd_batch batch(seg.embd.data(), n, 1, n_embd);
        batch.set_position_normal(0, seq_id);
        std::fill(batch.logits.begin(), batch.logits.end(), 1);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: tiny-voca encoder failed\n");
            return -1;
        }
        for (int i = 0; i < n; ++i) {
            const float * h = llama_get_embeddings_ith(lctx, i);
            if (!h) {
                return -1;
            }
            seg.feats.insert(seg.feats.end(), h, h + n_embd);
        }
        seg.embd.clear();
        n_encoded++;
        return (int32_t) (segments.size() - n_encoded);
    }

    // nothing is generated step by step
    int32_t step_gen(llama_token, const float *, const float ** h_state_out, bool * out_stop) override {
        *h_state_out = nullptr;
        *out_stop = true;
        return !segments.empty() && n_encoded == segments.size() ? 0 : 1;
    }

    int32_t get_output(int32_t * sample_rate, const char ** data, size_t * data_len, int64_t * n_samples) override {
        *sample_rate = info.sample_rate;
        *data_len = 0;
        if (n_samples) { *n_samples = 0; }
        if (stream) {
            // the audio comes out in one chunk after flush()
            if (!decoded || sent) {
                return 0;
            }
            sent = true;
        } else if (!decode_audio()) {
            return 1;
        }
        if (n_samples) { *n_samples = audio.size(); }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *data = (const char *) audio.data();
            *data_len = audio.size() * sizeof(float);
        } else {
            wav.clear();
            if (!write_wav16(wav, audio, info.sample_rate)) {
                return 1;
            }
            *data = wav.data();
            *data_len = wav.size();
        }
        return 0;
    }

    int32_t flush() override {
        return decode_audio() ? 0 : 1;
    }

private:
    struct segment {
        std::vector<llama_token> tokens;
        std::vector<float> embd;  // encoder input rows
        std::vector<float> feats; // the voice row, then the encoder state of each token
    };

    bool load_tables() {
        if (!token_of.empty()) {
            return true;
        }
        const llama_token n_vocab = llama_vocab_n_tokens(vocab);
        for (llama_token id = 0; id < n_vocab; id++) {
            token_of[llama_vocab_get_text(vocab, id)] = id;
        }
        auto find = [&](const char * text) {
            auto it = token_of.find(text);
            return it == token_of.end() ? LLAMA_TOKEN_NULL : it->second;
        };
        tok_bos = find("<bos>");
        tok_eos = find("<eos>");
        tok_sp  = find("<sp>");
        tok_unk = find("<unk>");
        tok_dot = find(".");
        tok_emb.resize((size_t) n_vocab * n_embd);
        str_emb.resize(3 * (size_t) n_embd);
        if (tok_bos == LLAMA_TOKEN_NULL || tok_eos == LLAMA_TOKEN_NULL || tok_sp == LLAMA_TOKEN_NULL || tok_unk == LLAMA_TOKEN_NULL || tok_dot == LLAMA_TOKEN_NULL ||
                mtmd_gen_audio_read_tensor(mctx, "a.gen.tok_embd.weight",    tok_emb.data(), tok_emb.size()) != tok_emb.size() ||
                mtmd_gen_audio_read_tensor(mctx, "a.gen.stress_embd.weight", str_emb.data(), str_emb.size()) != str_emb.size()) {
            LOG_ERR("mtmd_helper_gen_audio: the backbone and the mmproj are not a tiny-voca pair\n");
            token_of.clear();
            return false;
        }
        return true;
    }

    bool is_any(llama_token id, const char * chars) const {
        const char * text = llama_vocab_get_text(vocab, id);
        return text[0] != '\0' && strstr(chars, text) != nullptr;
    }

    // phones of the sentence that starts at pos, cut after a weaker break if it is longer than n_max
    size_t split_len(const std::vector<std::pair<llama_token, int32_t>> & phones, size_t pos, size_t n_max) const {
        size_t n_left = phones.size() - pos;
        if (explicit_ends) {
            // up to the next <eos>
            for (size_t len = 0; len < n_left; len++) {
                if (phones[pos + len].first == tok_eos) {
                    n_left = len;
                    break;
                }
            }
        } else {
            for (size_t len = 1; len <= std::min(n_left, n_max); len++) {
                if (is_any(phones[pos + len - 1].first, "!.?\xe2\x80\xa6")) {
                    return len;
                }
            }
        }
        if (n_left <= n_max) {
            return n_left;
        }
        for (const char * breaks : {":;", ",\xe2\x80\x94"}) {
            for (size_t len = n_max; len > 1; len--) {
                if (is_any(phones[pos + len - 1].first, breaks)) {
                    return len;
                }
            }
        }
        for (size_t len = n_max; len > 1; len--) {
            if (phones[pos + len - 1].first == tok_sp) {
                return len;
            }
        }
        return n_max;
    }

    // <bos> phones <eos>; without a final mark the last word breaks off, so a full stop is added
    // (not when the template has split the text: it adds the stop where the reference does)
    void add_segment(const std::vector<std::pair<llama_token, int32_t>> & phones, size_t pos, size_t len, const std::vector<float> & voice_row) {
        segment seg;
        std::vector<int32_t> stress;
        seg.tokens.push_back(tok_bos);
        stress.push_back(0);
        size_t end = pos + len;
        while (end > pos && phones[end - 1].first == tok_sp) {
            end--;
        }
        for (size_t i = pos; i < end; i++) {
            seg.tokens.push_back(phones[i].first);
            stress.push_back(phones[i].second);
        }
        const char * last = llama_vocab_get_text(vocab, seg.tokens.back());
        if (!explicit_ends && (!is_any(seg.tokens.back(), "!.?\xe2\x80\xa6,;:") || last[0] == '\0')) {
            seg.tokens.push_back(tok_dot);
            stress.push_back(0);
        }
        seg.tokens.push_back(tok_eos);
        stress.push_back(0);

        seg.embd.resize(seg.tokens.size() * n_embd);
        for (size_t i = 0; i < seg.tokens.size(); i++) {
            const float * t = tok_emb.data() + (size_t) seg.tokens[i] * n_embd;
            const float * s = str_emb.data() + (size_t) stress[i] * n_embd;
            for (int c = 0; c < n_embd; c++) {
                seg.embd[i * n_embd + c] = t[c] + s[c] + voice_row[c];
            }
        }
        seg.feats = voice_row;
        segments.push_back(std::move(seg));
    }

    bool decode_audio() {
        if (decoded) {
            return true;
        }
        if (segments.empty() || n_encoded != segments.size()) {
            return false;
        }
        for (const auto & seg : segments) {
            std::vector<int32_t> codes(seg.tokens.begin(), seg.tokens.end());
            mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
            inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            inp.codes   = codes.data();
            inp.n_codes = codes.size();
            inp.feats   = seg.feats.data();
            inp.n_feats = seg.feats.size();
            inp.speed   = speed;
            mtmd_gen_out out{};
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
                return false;
            }
            audio.insert(audio.end(), out.audio, out.audio + out.n_samples);
        }
        // the model can peak above 1.0, the reference scales the whole text down to a peak of 0.99
        float peak = 0.0f;
        for (float v : audio) {
            peak = std::max(peak, std::fabs(v));
        }
        if (peak > 0.99f) {
            for (float & v : audio) {
                v *= 0.99f / peak;
            }
        }
        decoded = true;
        return true;
    }

    llama_seq_id seq_id = 0;
    std::unordered_map<std::string, llama_token> token_of;
    llama_token tok_bos = LLAMA_TOKEN_NULL;
    llama_token tok_eos = LLAMA_TOKEN_NULL;
    llama_token tok_sp  = LLAMA_TOKEN_NULL;
    llama_token tok_unk = LLAMA_TOKEN_NULL;
    llama_token tok_dot = LLAMA_TOKEN_NULL;
    bool explicit_ends  = false; // the prompt marks the end of each sentence with <eos>
    std::vector<float> tok_emb; // [n_vocab, n_embd]
    std::vector<float> str_emb; // [3, n_embd]
    std::vector<segment> segments;
    size_t n_encoded = 0;
    float speed = 1.0f;
    std::vector<float> audio;
    std::vector<char> wav;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream  = false;
    bool decoded = false;
    bool sent    = false;
};

// Soprano uses the hidden state that predicts each non-EOS token, including the prompt's last state.
class soprano_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    void reset() override {
        prompt.clear();
        features.clear();
        h_next.clear();
        audio.clear();
        wav.clear();
        pos = 0;
        prompt_pos = 0;
        decoded = false;
        sent = false;
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        if (inp->speaker_ref || !inp->prompt || inp->prompt_len == 0 || inp->prompt_len > INT32_MAX ||
            inp->seq_id < 0 || (uint32_t) inp->seq_id >= llama_n_seq_max(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: soprano requires text, without a speaker reference\n");
            return 1;
        }
        seq_id = inp->seq_id;
        out_type = inp->out_type;
        stream = inp->stream;
        const llama_token text = find_special_token(vocab, "[TEXT]");
        const llama_token start = find_special_token(vocab, "[START]");
        const llama_token stop = find_special_token(vocab, "[STOP]");
        if (text == LLAMA_TOKEN_NULL || start == LLAMA_TOKEN_NULL || stop == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: incompatible soprano vocabulary\n");
            return 1;
        }
        const int required = llama_tokenize(vocab, inp->prompt, inp->prompt_len, nullptr, 0, false, false);
        if (required >= 0 || (uint32_t) (-required + 3) >= llama_n_ctx_seq(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: soprano prompt does not fit in the context\n");
            return 1;
        }
        const int n = -required;
        prompt.resize(n + 3);
        prompt[0] = stop;
        prompt[1] = text;
        if (llama_tokenize(vocab, inp->prompt, inp->prompt_len, prompt.data() + 2, n, false, false) != n) {
            return 1;
        }
        prompt.back() = start;
        if (!llama_memory_seq_rm(llama_get_memory(lctx), seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset soprano sequence\n");
            return 1;
        }
        if (!init_gen_state(inp->seed)) {
            return 1;
        }
        return 0;
    }

    int32_t step_prompt(int32_t n_batch) override {
        if (n_batch <= 0 || prompt.empty()) {
            return -1;
        }
        const int n = std::min(n_batch, (int) prompt.size() - prompt_pos);
        if (n == 0) {
            return 0;
        }
        if (!decode(prompt.data() + prompt_pos, n)) {
            return -1;
        }
        prompt_pos += n;
        return (int) prompt.size() - prompt_pos;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        *h_state_out = nullptr;
        *out_stop = false;
        if (sampled < 0 || sampled >= llama_vocab_n_tokens(vocab) || !h_state_in || prompt_pos != (int) prompt.size() || prompt.empty()) {
            return 1;
        }
        if (llama_vocab_is_eog(vocab, sampled) || (uint32_t) pos >= llama_n_ctx_seq(lctx)) {
            *out_stop = true;
            return 0;
        }
        features.insert(features.end(), h_state_in, h_state_in + n_embd);
        if (!decode(&sampled, 1)) {
            features.resize(features.size() - n_embd);
            return 1;
        }
        const float * h = llama_get_embeddings_ith(lctx, -1);
        if (!h) {
            return 1;
        }
        h_next.assign(h, h + n_embd);
        *h_state_out = h_next.data();
        return 0;
    }

    int32_t get_output(int32_t * sample_rate, const char ** data, size_t * data_len, int64_t * n_samples) override {
        *sample_rate = info.sample_rate;
        *data_len = 0;
        if (n_samples) { *n_samples = 0; }
        if (stream) {
            // the decoder needs the whole utterance, so the audio comes out in one chunk after flush()
            if (!decoded || sent) {
                return 0;
            }
            sent = true;
        } else if (!decode_audio()) {
            return 1;
        }
        if (n_samples) { *n_samples = audio.size(); }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *data = (const char *) audio.data();
            *data_len = audio.size() * sizeof(float);
        } else {
            wav.clear();
            if (!write_wav16(wav, audio, info.sample_rate)) {
                return 1;
            }
            *data = wav.data();
            *data_len = wav.size();
        }
        return 0;
    }

    // the whole utterance is decoded at once
    int32_t flush() override {
        return decode_audio() ? 0 : 1;
    }

private:
    bool decode_audio() {
        if (decoded) {
            return true;
        }
        if (features.size() < 2 * (size_t) n_embd) {
            LOG_ERR("mtmd_helper_gen_audio: soprano needs at least two generated frames\n");
            return false;
        }
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.feats = features.data();
        inp.n_feats = features.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            return false;
        }
        audio.assign(out.audio, out.audio + out.n_samples);
        decoded = true;
        return true;
    }

    bool decode(llama_token * tokens, int n) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), tokens, n, pos, seq_id)) {
            return false;
        }
        llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: soprano backbone decode failed\n");
            return false;
        }
        pos += n;
        return true;
    }

    llama_seq_id seq_id = 0;
    llama_pos pos = 0;
    int prompt_pos = 0;
    std::vector<llama_token> prompt;
    std::vector<float> features;
    std::vector<float> h_next;
    std::vector<float> audio;
    std::vector<char> wav;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream  = false;
    bool decoded = false;
    bool sent    = false;
};

// LFM3-Audio TTS, see generate() in the reference: each step samples a frame of codes by MaskGIT
// and feeds its embedding back, the end-of-audio code stops
class lfm3a_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    void reset() override {
        seq_id = 0;
        pos = 0;
        continuing = false;
        mode = MODE_AUDIO;
        slots_left = 0;
        speaking = false;
        text_done = false;
        prompt_tokens.clear();
        prompt_pos = 0;
        hist.clear();
        gen_state.reset();
        pending_tail = false;
        pcm_sent = 0;
        wav_header_sent = false;
        audio_pcm.clear();
        h_state_buf.clear();
        out_buf.clear();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id = inp->seq_id;

        // a voice is named in the prompt instead
        if (inp->speaker_ref && !mtmd_bitmap_is_voice(inp->speaker_ref)) {
            LOG_WRN("mtmd_helper_gen_audio: the model has no voice conditioning, the speaker file is ignored\n");
        }

        // the prompt is rendered by the caller: the "tts" chat template of the model, or the next turn of a conversation
        continuing = inp->n_past > 0;
        pos        = continuing ? inp->n_past : 0;
        const std::string full(inp->prompt, inp->prompt_len);
        prompt_tokens.resize(full.size() + 16);
        const int n_ids = llama_tokenize(vocab, full.c_str(), (int32_t) full.size(), prompt_tokens.data(),
                                         (int32_t) prompt_tokens.size(), false, true);
        if (n_ids <= 0) {
            LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
            return 1;
        }
        prompt_tokens.resize((size_t) n_ids);

        if (!find_tokens()) {
            return 1;
        }
        // a continued response opens with the token of the asked mode, a text-only one cannot switch to audio
        if (continuing) {
            switch (inp->out_mode) {
                case MTMD_HELPER_GEN_AUDIO_OUT_AUDIO: prompt_tokens.push_back(tok_audio_start); break;
                case MTMD_HELPER_GEN_AUDIO_OUT_MIXED: prompt_tokens.push_back(tok_mixed_start); break;
                case MTMD_HELPER_GEN_AUDIO_OUT_TEXT:
                    logit_bias = { { tok_audio_start, -INFINITY }, { tok_mixed_start, -INFINITY } };
                    break;
                default: break;
            }
        }
        // the last prompt token picks the mode, see generate() of the reference
        const llama_token last = prompt_tokens.back();
        mode = last == tok_audio_start ? MODE_AUDIO : last == tok_mixed_start ? MODE_MIXED : MODE_TEXT;
        slots_left = n_text_block;
        if (!continuing && mode != MODE_AUDIO) {
            LOG_ERR("mtmd_helper_gen_audio: the prompt must come from the \"tts\" chat template of the model\n");
            return 1;
        }

        // the sampling defaults of the model, the caller can only override the temperature
        const mtmd_gen_inp def = mtmd_gen_inp_default(mctx);
        temp        = inp->temp >= 0.0f ? inp->temp : def.temp;
        top_k       = def.top_k;
        rep_penalty = def.penalty_repeat;
        rep_window  = def.penalty_last_n;

        out_type = inp->out_type;
        stream   = inp->stream;
        rng.seed(inp->seed == UINT32_MAX ? std::random_device{}() : inp->seed);
        return init_gen_state(inp->seed) ? 0 : 1;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        const int n_prompt = (int) prompt_tokens.size();
        if (prompt_pos >= n_prompt) {
            return 0;
        }
        const int n = std::min(n_batch, n_prompt - prompt_pos);
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), prompt_tokens.data() + prompt_pos, n, pos, seq_id)) {
            return -1;
        }
        if (prompt_pos + n == n_prompt) {
            llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }
        pos        += n;
        prompt_pos += n;
        return n_prompt - prompt_pos;
    }

    bool supports_continue() const override {
        return true;
    }

    bool next_is_text() const override {
        return mode == MODE_TEXT || (mode == MODE_MIXED && !speaking);
    }

    // one generate() step: a text token from the caller or an audio frame from the hidden state
    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        const bool interleaving = mode == MODE_MIXED;
        if (next_is_text()) {
            // <|im_end|> ends the response in any text slot, <|text_end|> outside an interleaved block too
            if (sampled == tok_im_end || (!interleaving && sampled == tok_text_end)) {
                *out_stop    = true;
                *h_state_out = nullptr;
                return 0;
            }
            // the switching tokens are fed back like any text token
            if (!interleaving) {
                if (sampled == tok_audio_start) {
                    mode = MODE_AUDIO;
                } else if (sampled == tok_mixed_start) {
                    mode       = MODE_MIXED;
                    slots_left = n_text_block;
                    speaking   = false;
                    text_done  = false;
                }
            } else if (sampled == tok_text_end) {
                text_done = true;
                speaking  = true;
            }
            if (!decode(sampled)) {
                return 1;
            }
        } else {
            std::vector<int32_t> codes;
            const float * fb = nullptr;
            bool is_eos = false;
            if (!sample_frame(h_state_in, codes, &fb, &is_eos)) {
                return 1;
            }
            if (is_eos) {
                if (!continuing) {
                    // TTS: the end of audio ends the generation
                    *out_stop    = true;
                    *h_state_out = nullptr;
                    return 0;
                }
                // the segment ends, the codec tail goes out and the response continues in text
                if (flush() != 0) {
                    return 1;
                }
                mode = MODE_TEXT;
            } else {
                hist.insert(hist.end(), codes.begin(), codes.end());
                if (!decode_wav(codes.data(), codes.size())) {
                    return 1;
                }
            }
            decode_embd_batch batch_embd(const_cast<float *>(fb), 1, 1, n_embd);
            batch_embd.set_position_normal(pos, seq_id);
            batch_embd.logits[0] = 1;
            if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch_embd.render(lctx, 0, 1)) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
                return 1;
            }
            pos++;
        }

        // a slot emitted while interleaving counts down the block, the switching token itself does not
        if (interleaving && !text_done && --slots_left == 0) {
            speaking   = !speaking;
            slots_left = speaking ? n_audio_block : n_text_block;
        }

        const float * he = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(he, he + n_embd);
        *h_state_out = h_state_buf.data();
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;

        if (!stream) {
            if (flush() != 0) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) audio_pcm.size();
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        // streaming: only the audio produced since the previous call, every frame is decoded as it is sampled
        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n_new;
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    // the ISTFT holds back the overlap of the last frame
    int32_t flush() override {
        if (pending_tail) {
            if (!decode_wav(nullptr, 0)) {
                return 1;
            }
            pending_tail = false;
        }
        return 0;
    }

private:
    // checked by the converter
    static constexpr int   n_cb        = 12;
    static constexpr int   schedule[]  = { 4, 4, 4 }; // codebooks revealed per depthformer pass

    // a random order of the codebooks, revealed by the schedule; fb is the feedback embedding of the codes.
    // at the end of audio every code is the end code, its feedback embedding is only built when continuing
    bool sample_frame(const float * h_state, std::vector<int32_t> & codes, const float ** fb, bool * is_eos) {
        std::vector<int> order(n_cb);
        for (int i = 0; i < n_cb; i++) {
            order[(size_t) i] = i;
        }
        std::shuffle(order.begin(), order.end(), rng);

        codes.assign(n_cb, -1);
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.embd    = const_cast<float *>(h_state);
        inp.codes   = codes.data();
        inp.n_codes = codes.size();
        mtmd_gen_out out{};

        int k = 0;
        for (int n_pick : schedule) {
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || out.n_feats == 0 || out.n_feats % n_cb != 0) {
                LOG_ERR("mtmd_helper_gen_audio: depthformer pass failed\n");
                return false;
            }
            const size_t n_vocab = out.n_feats / n_cb;
            logits.assign(out.feats, out.feats + out.n_feats);
            for (int j = 0; j < n_pick; j++, k++) {
                const int i = order[(size_t) k];
                float * l = logits.data() + (size_t) i * n_vocab;
                apply_rep_penalty(l, n_vocab, i);
                codes[(size_t) i] = sample(l, n_vocab);
            }
        }

        // the last code of every codebook ends the audio
        const int32_t eos = (int32_t) (logits.size() / n_cb) - 1;
        *is_eos = std::find(codes.begin(), codes.end(), eos) != codes.end();
        if (*is_eos) {
            codes.assign(n_cb, eos);
            if (!continuing) {
                *fb = nullptr;
                return true;
            }
        }

        // all codes known: only the feedback embedding
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: codebook embedding failed\n");
            return false;
        }
        fb_buf.assign(out.embd, out.embd + n_embd);
        *fb = fb_buf.data();
        return true;
    }

    // CTRL penalty over the codes codebook cb took in the last rep_window frames
    void apply_rep_penalty(float * l, size_t n_vocab, int cb) const {
        if (rep_penalty <= 1.0f || rep_window <= 0) {
            return;
        }
        const size_t n_hist = hist.size() / n_cb;
        const size_t n_win  = std::min(n_hist, (size_t) rep_window);
        std::vector<bool> seen(n_vocab, false);
        for (size_t f = n_hist - n_win; f < n_hist; f++) {
            const int32_t c = hist[f * n_cb + (size_t) cb];
            if (c >= 0 && (size_t) c < n_vocab && !seen[(size_t) c]) {
                seen[(size_t) c] = true;
                l[c] = l[c] > 0.0f ? l[c] / rep_penalty : l[c] * rep_penalty;
            }
        }
    }

    // TODO: reuse the samplers of common (top-k, temperature, penalties) instead of this one
    int32_t sample(const float * l, size_t n_vocab) {
        if (temp <= 0.0f) {
            return (int32_t) (std::max_element(l, l + n_vocab) - l);
        }
        // top-k keeps the codes scoring at least the k-th best, ties included
        float lmin = -INFINITY;
        if (top_k > 0 && (size_t) top_k < n_vocab) {
            std::vector<float> sorted(l, l + n_vocab);
            std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(), std::greater<float>());
            lmin = sorted[(size_t) top_k - 1];
        }
        const float lmax = *std::max_element(l, l + n_vocab);
        std::vector<double> prob(n_vocab);
        double sum = 0.0;
        for (size_t v = 0; v < n_vocab; v++) {
            prob[v] = l[v] < lmin ? 0.0 : std::exp((double) (l[v] - lmax) / temp);
            sum += prob[v];
        }
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
        for (size_t v = 0; v < n_vocab; v++) {
            r -= prob[v];
            if (r <= 0.0) {
                return (int32_t) v;
            }
        }
        return (int32_t) n_vocab - 1;
    }

    // n_codes == 0 flushes the ISTFT tail
    bool decode_wav(const int32_t * codes, size_t n_codes) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type       = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.codes      = const_cast<int32_t *>(codes);
        inp.n_codes    = n_codes;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: codec decode failed\n");
            return false;
        }
        audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
        pending_tail = n_codes > 0;
        return true;
    }

    bool find_tokens() {
        tok_audio_start = find_special_token(vocab, "<|audio_start|>");
        tok_mixed_start = find_special_token(vocab, "<|mixed_start|>");
        tok_text_end    = find_special_token(vocab, "<|text_end|>");
        tok_im_end      = find_special_token(vocab, "<|im_end|>");
        if (tok_audio_start == LLAMA_TOKEN_NULL || tok_mixed_start == LLAMA_TOKEN_NULL ||
            tok_text_end == LLAMA_TOKEN_NULL || tok_im_end == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: missing LFM3-Audio control tokens in vocab\n");
            return false;
        }
        return true;
    }

    bool decode(llama_token token) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), &token, 1, pos, seq_id)) {
            return false;
        }
        llama_batch_ext_set_output_logits(batch.get(), 0, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        pos += 1;
        return true;
    }

    // generate() modes: text, audio until end of audio, interleaved until <|text_end|>
    enum gen_mode { MODE_TEXT, MODE_AUDIO, MODE_MIXED };
    // checked by the converter
    static constexpr int n_text_block  = 6;  // interleaved_n_text
    static constexpr int n_audio_block = 12; // interleaved_n_audio

    llama_token tok_audio_start = LLAMA_TOKEN_NULL;
    llama_token tok_mixed_start = LLAMA_TOKEN_NULL;
    llama_token tok_text_end    = LLAMA_TOKEN_NULL;
    llama_token tok_im_end      = LLAMA_TOKEN_NULL;

    bool     continuing = false; // the prompt continues a sequence, the response follows the model's switching
    gen_mode mode       = MODE_AUDIO;
    int      slots_left = 0;
    bool     speaking   = false; // interleaving: the current block is audio
    bool     text_done  = false; // interleaving: <|text_end|> was emitted, audio until the end-of-audio frame

    llama_seq_id seq_id = 0;
    int pos = 0;
    std::vector<llama_token> prompt_tokens;
    int prompt_pos = 0;

    float   temp        = 0.0f;
    int32_t top_k       = 0;
    float   rep_penalty = 1.0f;
    int32_t rep_window  = 0; // frames
    std::mt19937 rng;
    std::vector<float>   logits;
    std::vector<float>   fb_buf;
    std::vector<int32_t> hist; // frame-major codes of the frames so far

    bool pending_tail = false; // the ISTFT holds back the overlap of the last frame
    std::vector<float>   audio_pcm;
    std::vector<float>   h_state_buf;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    std::vector<char> out_buf;
    bool   stream          = false;
    size_t pcm_sent        = 0;     // samples already returned by get_output()
    bool   wav_header_sent = false;
};

// Chatterbox: the backbone emits s3 speech tokens, then one flow-matching mel decode and the NSF-iSTFT vocoder make the PCM
// the multilingual variant runs cfg with an uncond sequence (text rows zeroed), paired as seq_id and n_seq_max / 2 + seq_id
class chatterbox_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    void reset() override {
        seq_id = 0;
        seq_uncond = 0;
        pos = 0;
        ar_idx = 0;
        codes_buf.clear();
        audio_pcm.clear();
        h_state_buf.clear();
        out_buf.clear();
        prompt_embd_buf.clear();
        uncond_embd_buf.clear();
        cond_logits.clear();
        n_prompt = 0;
        prompt_pos = 0;
        decoded = false;
        stream = false;
        pcm_sent = 0;
        wav_header_sent = false;
        gen_state.reset();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id = inp->seq_id;

        if (!ensure_cache()) {
            return 1;
        }

        out_type = inp->out_type;
        stream   = inp->stream;
        if (!init_gen_state(inp->seed)) {
            return 1;
        }

        if (mtl) {
            // the uncond sequence lives half a seq space away from the cond one
            const int32_t n_seq_max = (int32_t) llama_n_seq_max(lctx);
            seq_uncond = (llama_seq_id) (n_seq_max / 2 + seq_id);
            if (!llama_model_classifier_free_guidance(llama_get_model(lctx)) || seq_id >= n_seq_max / 2) {
                LOG_ERR("mtmd_helper_gen_audio: multilingual chatterbox needs a backbone with classifier_free_guidance and a paired cfg sequence "
                        "(n_seq_max = %d, seq_id = %d)\n", n_seq_max, seq_id);
                return 1;
            }
        }
        llama_memory_t mem = llama_get_memory(lctx);
        if (!llama_memory_seq_rm(mem, seq_id, 0, -1) || (mtl && !llama_memory_seq_rm(mem, seq_uncond, 0, -1))) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset chatterbox sequences\n");
            return 1;
        }

        // the encode gives the talker conditioning rows, set_ref keeps the flow decoder reference
        if (!inp->speaker_ref) {
            LOG_ERR("mtmd_helper_gen_audio: chatterbox requires a speaker reference or a voice\n");
            return 1;
        }
        if (!encode_speaker(inp->speaker_ref, prompt_embd_buf) ||
            mtmd_gen_state_set_ref(mctx, gen_state.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: speaker reference encoding failed\n");
            return 1;
        }

        const int n_e = n_embd;
        auto push_row = [&](const float * src) {
            prompt_embd_buf.insert(prompt_embd_buf.end(), src, src + n_e);
        };
        auto add_pos = [&](float * r, const std::vector<float> & tab, int idx) {
            const float * p = tab.data() + (size_t) idx * n_e;
            for (int j = 0; j < n_e; j++) {
                r[j] += p[j];
            }
        };

        // prompt rows: [conditioning, text, speech bos]
        // no text preprocessing here, the [SPACE] substitution and the case folding are baked in at conversion
        std::string txt(inp->prompt, inp->prompt_len);
        if (mtl && inp->lang && inp->lang[0]) {
            // the reference prefixes the language tag, e.g. "[fr]"
            std::string lang = inp->lang;
            std::transform(lang.begin(), lang.end(), lang.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            txt = "[" + lang + "]" + txt;
        }
        std::vector<llama_token> ids(txt.size() + 16);
        int n_ids = llama_tokenize(vocab, txt.c_str(), (int32_t) txt.size(), ids.data(), (int32_t) ids.size(),
                                   false, true);
        if (n_ids < 1) {
            LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
            return 1;
        }
        ids.resize((size_t) n_ids);
        if (mtl) {
            // only the multilingual prompt wraps the text in start/stop tokens
            ids.insert(ids.begin(), text_start);
            ids.push_back(text_stop);
            if (ids.size() > text_pos.size() / (size_t) n_e) {
                LOG_ERR("mtmd_helper_gen_audio: prompt too long (%zu tokens, max %zu)\n", ids.size(), text_pos.size() / (size_t) n_e);
                return 1;
            }
        }
        const size_t text0 = prompt_embd_buf.size() / (size_t) n_e;
        for (size_t i = 0; i < ids.size(); i++) {
            push_row(tok_embd.data() + (size_t) ids[i] * n_e);
            if (mtl) {
                add_pos(prompt_embd_buf.data() + (text0 + i) * n_e, text_pos, (int) i);
            }
        }

        // speech bos opens the AR stream
        push_row(tok_embd.data() + (size_t) llama_vocab_bos(vocab) * n_e);
        if (mtl) {
            add_pos(prompt_embd_buf.data() + prompt_embd_buf.size() - n_e, speech_pos, 0);
        }
        ar_idx = 1;
        n_prompt = (int) (prompt_embd_buf.size() / (size_t) n_e);

        if (mtl) {
            // cfg uncond prompt: text rows are zeroed but keep their learned positions, as in the reference
            uncond_embd_buf = prompt_embd_buf;
            for (size_t i = 0; i < ids.size(); i++) {
                float * r = uncond_embd_buf.data() + (text0 + i) * n_e;
                std::fill(r, r + n_e, 0.0f);
                add_pos(r, text_pos, (int) i);
            }
        }

        prompt_pos = 0;
        return 0;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        // the uncond prompt follows the cond one on mtl
        const int n_total = mtl ? 2 * n_prompt : n_prompt;
        if (prompt_pos >= n_total) {
            return 0;
        }
        const bool  uncond = prompt_pos >= n_prompt;
        const int   p0     = uncond ? prompt_pos - n_prompt : prompt_pos;
        const int32_t n_tokens_batch = std::min(n_batch, n_prompt - p0);
        const bool  last   = p0 + n_tokens_batch == n_prompt;

        decode_embd_batch batch((uncond ? uncond_embd_buf : prompt_embd_buf).data(), n_prompt, 1, n_embd);
        batch.set_position_normal(0, uncond ? seq_uncond : seq_id);
        if (last) {
            batch.logits[n_prompt - 1] = 1;
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, p0, n_tokens_batch)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }
        prompt_pos += n_tokens_batch;

        if (last && mtl) {
            if (!uncond) {
                cfg_read();
            } else {
                cfg_apply();
            }
        }

        if (prompt_pos >= n_total) {
            pos = n_prompt;
            prompt_embd_buf.clear();
            uncond_embd_buf.clear();
            return 0;
        }
        return n_total - prompt_pos;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        GGML_UNUSED(h_state_in);
        if (sampled < 0 || sampled >= llama_vocab_n_tokens(vocab)) {
            LOG_ERR("mtmd_helper_gen_audio: chatterbox requires a token sampled from the backbone\n");
            return 1;
        }

        // the speech stop token is the backbone eos, the multilingual speech positions end the stream too
        if (llama_vocab_is_eog(vocab, sampled) || (int) codes_buf.size() >= max_new_tokens ||
            (mtl && (size_t) ar_idx >= speech_pos.size() / (size_t) n_embd)) {
            *out_stop    = true;
            *h_state_out = nullptr;
            return 0;
        }

        // keep only the 6561 s3gen codes, dropping start/stop and oov ids
        if (sampled >= speech_base && sampled - speech_base < 6561) {
            codes_buf.push_back(sampled - speech_base);
        }

        std::vector<float> e(tok_embd.begin() + (size_t) sampled * n_embd,
                             tok_embd.begin() + (size_t) (sampled + 1) * n_embd);
        if (mtl) {
            // the multilingual backbone takes the token row plus the learned speech position
            const float * p = speech_pos.data() + (size_t) ar_idx * n_embd;
            for (int j = 0; j < n_embd; j++) {
                e[(size_t) j] += p[j];
            }
            ar_idx++;
        }

        if (!decode_one(e.data(), seq_id)) {
            return 1;
        }
        if (mtl) {
            // cfg: the sampled token feeds both branches
            cfg_read();
            if (!decode_one(e.data(), seq_uncond)) {
                return 1;
            }
            cfg_apply();
        }
        pos++;

        const float * h = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(h, h + n_embd);
        *h_state_out = h_state_buf.data();
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;

        if (!stream) {
            if (!flush_gen_wav()) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) audio_pcm.size();
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        // streaming: the flow decode is one-shot, so all the audio arrives after flush()
        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n_new;
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        return flush_gen_wav() ? 0 : 1;
    }

private:
    bool decode_one(const float * e, llama_seq_id seq) {
        decode_embd_batch batch(e, 1, 1, n_embd);
        batch.set_position_normal(pos, seq);
        batch.logits[0] = 1;
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, 1)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: step decode failed\n");
            return false;
        }
        return true;
    }

    // cfg of the reference: logits = cond + 0.5 * (cond - uncond)
    // the mix goes into the last output row (the uncond one), the caller samples from it
    void cfg_read() {
        const float * c = llama_get_logits_ith(lctx, -1);
        cond_logits.assign(c, c + llama_vocab_n_tokens(vocab));
    }
    void cfg_apply() {
        float * u = llama_get_logits_ith(lctx, -1);
        for (size_t i = 0; i < cond_logits.size(); i++) {
            u[i] = cond_logits[i] + 0.5f * (cond_logits[i] - u[i]);
        }
    }

    // one GEN_WAV call over the whole utterance, the flow decode is not streamed
    bool flush_gen_wav() {
        if (decoded || codes_buf.empty()) {
            return true;
        }
        if (!mtl) {
            // turbo appends a short silence tail before vocoding
            codes_buf.insert(codes_buf.end(), 3, 4299);
        }
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.codes   = codes_buf.data();
        inp.n_codes = codes_buf.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: gen_wav decode failed\n");
            return false;
        }
        audio_pcm.assign(out.audio, out.audio + out.n_samples);
        decoded = true;
        return true;
    }

    bool ensure_cache() {
        if (!tok_embd.empty()) {
            return true;
        }
        // fused vocab layout: [text 0..speech_base) then the speech tokens
        speech_base = find_special_token(vocab, "<|speech_0|>");
        if (speech_base == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: fused speech tokens not found in vocab\n");
            return false;
        }

        const uint32_t n_tok_embd = llama_model_get_tok_embd(model, nullptr);
        if (n_tok_embd != (uint32_t) llama_vocab_n_tokens(vocab) * (uint32_t) n_embd) {
            LOG_ERR("mtmd_helper_gen_audio: unexpected token embedding size\n");
            return false;
        }
        tok_embd.resize(n_tok_embd);
        llama_model_get_tok_embd(model, tok_embd.data());

        auto read_table = [&](const char * name, std::vector<float> & dst) {
            const size_t n = mtmd_gen_audio_read_tensor(mctx, name, nullptr, 0);
            dst.resize(n);
            if (n == 0 || mtmd_gen_audio_read_tensor(mctx, name, dst.data(), n) != n) {
                LOG_ERR("mtmd_helper_gen_audio: %s read failed\n", name);
                return false;
            }
            return true;
        };

        // multilingual: the learned position tables
        mtl = mtmd_gen_audio_read_tensor(mctx, "a.gen.t3.text_pos_emb", nullptr, 0) > 0;
        if (mtl && (!read_table("a.gen.t3.text_pos_emb", text_pos) || !read_table("a.gen.t3.speech_pos_emb", speech_pos))) {
            return false;
        }
        return true;
    }

    // vocab and mmproj data fixed across the whole session, read once
    std::vector<float> tok_embd;
    bool mtl = false;
    std::vector<float> text_pos;
    std::vector<float> speech_pos;
    llama_token speech_base = LLAMA_TOKEN_NULL;
    // start_text_token and stop_text_token of the reference, only the multilingual prompt uses them
    static constexpr llama_token text_start = 255;
    static constexpr llama_token text_stop  = 0;
    // max_new_tokens of the reference t3, see mtmd_graph_chatterbox::n_gen_tokens_max
    static constexpr int max_new_tokens = 1000;

    // per-generation state, cleared by reset()
    llama_seq_id seq_id     = 0;
    llama_seq_id seq_uncond = 0;
    llama_pos pos = 0;
    int ar_idx = 0;
    std::vector<float> prompt_embd_buf;
    std::vector<float> uncond_embd_buf;
    int n_prompt   = 0;
    int prompt_pos = 0;
    std::vector<float> cond_logits;
    std::vector<int32_t> codes_buf;
    bool decoded = false;
    std::vector<float> audio_pcm;
    std::vector<float> h_state_buf;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    std::vector<char> out_buf;
    bool   stream          = false;
    size_t pcm_sent        = 0; // samples already returned by get_output()
    bool   wav_header_sent = false;
};

// Drama 3: backbone samples the main token of each frame, codebook tower samples the other codes, Fish DAC makes the PCM
// the tower attends over the whole sequence, so it also runs on every prompt row
class drama3_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    void reset() override {
        seq_id = 0;
        pos = 0;
        prompt_tokens.clear();
        ref_codes.clear();
        ref_embd.clear();
        ref_begin = 0;
        prompt_pos = 0;
        frame.clear();
        main_logits.clear();
        hist.clear();
        codes_buf.clear();
        n_decoded = 0;
        gen_state.reset();
        pcm_sent = 0;
        wav_header_sent = false;
        audio_pcm.clear();
        h_state_buf.clear();
        out_buf.clear();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id   = inp->seq_id;
        out_type = inp->out_type;
        stream   = inp->stream;

        // voice cloning: backbone rows from the codec encoder, the codes of the clip go to the gen state
        std::vector<float> ref_rows;
        if (inp->speaker_ref && !mtmd_bitmap_is_voice(inp->speaker_ref) && !mtmd_support_audio(mctx)) {
            LOG_WRN("mtmd_helper_gen_audio: mmproj has no speaker encoder (re-convert it for voice cloning), the speaker file is ignored\n");
        } else if (inp->speaker_ref) {
            if (!encode_speaker(inp->speaker_ref, ref_rows) || !init_gen_state(inp->seed) ||
                    mtmd_gen_state_set_ref(mctx, gen_state.get()) != 0) {
                return 1;
            }
        }

        sem_begin = find_special_token(vocab, "<|semantic:0|>");
        eos       = find_special_token(vocab, "<|im_end|>");
        if (sem_begin == LLAMA_TOKEN_NULL || eos == LLAMA_TOKEN_NULL ||
                sem_begin + n_cb_vocab > llama_vocab_n_tokens(vocab)) {
            LOG_ERR("mtmd_helper_gen_audio: missing semantic tokens in vocab\n");
            return 1;
        }

        const std::string text(inp->prompt, inp->prompt_len);
        if (ref_rows.empty()) {
            if (!tokenize_segments(prompt_segments(text), prompt_tokens)) {
                return 1;
            }
        } else if (!build_reference_prompt(text, inp->speaker_ref_text ? inp->speaker_ref_text : "", std::move(ref_rows))) {
            return 1;
        }
        if (prompt_tokens.size() >= llama_n_ctx_seq(lctx) || prompt_tokens.size() > max_rows()) {
            LOG_ERR("mtmd_helper_gen_audio: prompt does not fit in the context\n");
            return 1;
        }
        if (!llama_memory_seq_rm(llama_get_memory(lctx), seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset the sequence\n");
            return 1;
        }
        rng.seed(inp->seed == UINT32_MAX ? std::random_device{}() : inp->seed);
        return gen_state || init_gen_state(inp->seed) ? 0 : 1;
    }

    // run the tower on every prompt row to fill its KV
    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        const int n_prompt = (int) prompt_tokens.size();
        if (prompt_pos >= n_prompt) {
            return 0;
        }
        // small batches of rows of one kind (text tokens or reference frames): every row also outputs logits
        const bool speech = is_speech_row(prompt_pos);
        int n = std::min({ n_batch, n_prompt - prompt_pos, 64 });
        for (int i = 1; i < n; i++) {
            if (is_speech_row(prompt_pos + i) != speech) {
                n = i;
                break;
            }
        }
        int ret = 0;
        if (speech) {
            ret = decode_embd_rows(ref_embd.data() + (size_t) (prompt_pos - ref_begin) * n_embd, n);
        } else {
            llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
            if (!batch_set_tokens(batch.get(), prompt_tokens.data() + prompt_pos, n, pos, seq_id)) {
                return -1;
            }
            for (int i = 0; i < n; i++) {
                llama_batch_ext_set_output_logits(batch.get(), i, true);
            }
            ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        if (ret != 0) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }
        for (int i = 0; i < n; i++) {
            const int row = prompt_pos + i;
            const float * h = llama_get_embeddings_ith(lctx, i);
            if (row == n_prompt - 1) {
                h_state_buf.assign(h, h + n_embd); // first frame comes from the last prompt row
                save_main_logits(i);
                break;
            }
            if (!run_prompt_tower(row, h)) {
                return -1;
            }
        }
        pos        += n;
        prompt_pos += n;
        return n_prompt - prompt_pos;
    }

    // sample the main token here, ignore the token of the caller
    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        GGML_UNUSED(sampled);
        GGML_UNUSED(h_state_in);
        *h_state_out = nullptr;
        *out_stop    = false;

        const llama_token main = sample_main(main_logits.data());
        const size_t n_rows = prompt_tokens.size() - 1 + codes_buf.size() / n_cb;
        if (main == eos || (uint32_t) pos >= llama_n_ctx_seq(lctx) || n_rows >= max_rows()) {
            *out_stop = true;
            return 0;
        }
        hist.push_back(main);
        if (hist.size() > ras_window) {
            hist.erase(hist.begin());
        }

        const float * next_embd = run_tower(main - sem_begin, h_state_buf.data());
        if (!next_embd) {
            return 1;
        }
        codes_buf.insert(codes_buf.end(), frame.begin(), frame.end());

        if (decode_embd_rows(next_embd, 1) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return 1;
        }
        pos++;
        const float * h = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(h, h + n_embd);
        save_main_logits(-1);
        *h_state_out = h_state_buf.data();

        return decode_wav(false) ? 0 : 1;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;

        if (!stream) {
            if (flush() != 0) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) audio_pcm.size();
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        // streaming: only the audio since the previous call
        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n_new;
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        return decode_wav(true) ? 0 : 1;
    }

protected:
    // tokenize each segment alone as the reference does
    bool tokenize_segments(const std::vector<std::string> & segments, std::vector<llama_token> & out) const {
        for (const std::string & seg : segments) {
            std::vector<llama_token> ids(seg.size() + 16);
            const int32_t n = llama_tokenize(vocab, seg.c_str(), (int32_t) seg.size(), ids.data(), (int32_t) ids.size(), false, true);
            if (n < 0) {
                LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
                return false;
            }
            out.insert(out.end(), ids.begin(), ids.begin() + n);
        }
        return true;
    }

    // offset of the leading speaker tag <|speaker:N|> after optional whitespace, npos without one
    static size_t speaker_tag_pos(const std::string & text) {
        const size_t lead = text.find_first_not_of(" \t\n\r\f\v");
        static const std::string open = "<|speaker:";
        if (lead == std::string::npos || text.compare(lead, open.size(), open) != 0) {
            return std::string::npos;
        }
        size_t i = lead + open.size();
        const size_t digits = i;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            i++;
        }
        return i > digits && text.compare(i, 2, "|>") == 0 ? lead : std::string::npos;
    }

    // reference-bracket-v1 prompt without references
    virtual std::vector<std::string> prompt_segments(std::string text) const {
        if (speaker_tag_pos(text) == std::string::npos) {
            text = "<|speaker:0|> " + text;
        }
        return {
            "<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n",
            "<|im_start|>user\n", text, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>",
        };
    }

    // prompt rows but the last + generated frames
    virtual size_t max_rows() const { return n_tower_rows; }

    // n speech rows from pos, every row outputs logits
    // text/speech stream: all mrope sections use the same position
    int32_t decode_embd_rows(const float * embd, int n) {
        const bool mrope = llama_model_rope_type(model) == LLAMA_ROPE_TYPE_MROPE ||
                           llama_model_rope_type(model) == LLAMA_ROPE_TYPE_IMROPE;
        decode_embd_batch batch(embd, n, mrope ? 4 : 1, n_embd);
        if (mrope) {
            batch.set_position_mrope_1d(pos, seq_id);
        } else {
            batch.set_position_normal(pos, seq_id);
        }
        for (int i = 0; i < n; i++) {
            batch.logits[i] = 1;
        }
        return llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n));
    }

    bool is_speech_row(int row) const {
        return row >= ref_begin && (size_t) (row - ref_begin) < ref_embd.size() / n_embd;
    }

    // reference-bracket-v1 with one reference, see vLLM-Omni fish_omni/prompt.py
    // system: instruction, "\n\n[Reference 1]\nText: <transcript>\nSpeech: " then one row per frame of the clip
    bool build_reference_prompt(std::string text, std::string ref_text, std::vector<float> && ref_rows) {
        size_t n_codes = 0;
        const int32_t * codes = mtmd_gen_state_get_ref_codes(gen_state.get(), &n_codes);
        const size_t n_frames = ref_rows.size() / n_embd;
        if (!codes || n_frames == 0 || n_codes != n_frames * n_cb || ref_rows.size() != n_frames * n_embd) {
            LOG_ERR("mtmd_helper_gen_audio: the speaker encoder gave no codes for the clip\n");
            return false;
        }
        // the speaker tag follows "Text: " directly (default speaker 0), an untagged target reuses it
        std::string tag = "<|speaker:0|>";
        const size_t lead = speaker_tag_pos(ref_text);
        if (lead == std::string::npos) {
            ref_text = tag + " " + ref_text;
        } else {
            ref_text = ref_text.substr(lead);
            tag = ref_text.substr(0, ref_text.find("|>") + 2);
        }
        if (speaker_tag_pos(text) == std::string::npos) {
            text = tag + " " + text;
        }

        std::vector<llama_token> head, tail;
        if (!tokenize_segments({ "<|im_start|>system\n", "convert the provided text to speech reference to the following:",
                                 "\n\n[Reference 1]\nText: " + ref_text + "\nSpeech: " }, head) ||
                !tokenize_segments({ "<|im_end|>\n", "<|im_start|>user\n", text, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>" }, tail)) {
            return false;
        }
        prompt_tokens.assign(head.begin(), head.end());
        prompt_tokens.insert(prompt_tokens.end(), n_frames, LLAMA_TOKEN_NULL);
        prompt_tokens.insert(prompt_tokens.end(), tail.begin(), tail.end());
        ref_codes.assign(codes, codes + n_codes);
        ref_embd  = std::move(ref_rows);
        ref_begin = (int) head.size();
        return true;
    }

    // tower row of a prompt row: the input frame is the codes of this row (reference frame) or none,
    // the codes of the next row are forced when it is a reference frame
    bool run_prompt_tower(int row, const float * h) {
        const bool cur  = is_speech_row(row);
        const bool next = is_speech_row(row + 1);
        const auto ref_frame = [&](int r) { return ref_codes.begin() + (size_t) (r - ref_begin) * n_cb; };
        if (next) {
            // [input frame, -1 for a text row | forced next frame]
            frame.assign(n_cb, -1);
            if (cur) {
                std::copy(ref_frame(row), ref_frame(row + 1), frame.begin());
            }
            frame.insert(frame.end(), ref_frame(row + 1), ref_frame(row + 2));
        } else if (cur) {
            frame.assign(ref_frame(row), ref_frame(row + 1));
        }
        const bool ok = run_tower(next ? frame[n_cb] : -1, h) != nullptr;
        frame.clear();
        return ok;
    }

    // copy right after our own decode, other sequences may decode on lctx before the next step_gen
    // layout: eos, then semantic codes 0..n_cb_vocab-1
    void save_main_logits(int32_t i) {
        const float * logits = llama_get_logits_ith(lctx, i);
        main_logits.resize(n_cb_vocab + 1);
        main_logits[0] = logits[eos];
        std::copy(logits + sem_begin, logits + sem_begin + n_cb_vocab, main_logits.begin() + 1);
    }

    // repetition-aware sampling: if a semantic draw repeats one of the last ras_window main tokens, draw again with fixed settings
    static constexpr size_t ras_window = 16;
    static constexpr size_t n_cb       = 10;
    // codebook tower KV rows (mtmd_graph_drama3_gen::n_pos_max): one per prompt row but the last, one per frame
    static constexpr size_t n_tower_rows = 4096;

    // top-p keeps the token that crosses the threshold, as the reference does
    llama_token draw(const std::vector<float> & cand_logits, float temp, int32_t top_k, float top_p) {
        std::vector<std::pair<float, int>> cand(cand_logits.size());
        for (size_t i = 0; i < cand.size(); i++) {
            cand[i] = { cand_logits[i] / temp, (int) i };
        }
        std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        const float  lmax = cand[0].first;
        double       sum  = 0.0;
        std::vector<double> prob(cand.size());
        for (size_t i = 0; i < cand.size(); i++) {
            prob[i] = std::exp((double) (cand[i].first - lmax));
            sum += prob[i];
        }
        size_t n_keep = cand.size();
        if (top_k > 0) {
            n_keep = std::min(n_keep, (size_t) top_k);
        }
        double cum = 0.0;
        for (size_t i = 0; i < n_keep; i++) {
            if (cum > top_p * sum) {
                n_keep = i;
                break;
            }
            cum += prob[i];
        }
        double kept = 0.0;
        for (size_t i = 0; i < n_keep; i++) {
            kept += prob[i];
        }
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * kept;
        for (size_t i = 0; i < n_keep; i++) {
            r -= prob[i];
            if (r <= 0.0) {
                return cand[i].second;
            }
        }
        return cand[n_keep - 1].second;
    }

    // candidates: eos, then semantic codes 1.. (the reference never samples code 0)
    // logits as saved by save_main_logits()
    virtual llama_token sample_main(const float * logits) {
        std::vector<float> cand(n_cb_vocab);
        cand[0] = logits[0];
        for (int i = 1; i < n_cb_vocab; i++) {
            cand[i] = logits[1 + i];
        }
        auto to_token = [&](int i) { return i == 0 ? eos : sem_begin + i; };
        const llama_token first = to_token(draw(cand, 1.0f, 0, 0.9f));
        if (first != eos && std::find(hist.begin(), hist.end(), first) != hist.end()) {
            return to_token(draw(cand, 1.0f, 30, 0.95f));
        }
        return first;
    }

    // code0 < 0 for a prompt row, else the main code of the next frame
    // returns the next backbone input, the codes of the next frame go to frame
    const float * run_tower(int32_t code0, const float * h) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.code0   = code0;
        inp.embd    = const_cast<float *>(h);
        inp.codes   = frame.empty() ? nullptr : frame.data();
        inp.n_codes = frame.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || (code0 >= 0 && out.n_codes != n_cb)) {
            LOG_ERR("mtmd_helper_gen_audio: codebook tower failed\n");
            return nullptr;
        }
        if (code0 >= 0) {
            frame.assign(out.codes, out.codes + out.n_codes);
        }
        return out.embd;
    }

    // the codec is stateful, so frames can be decoded in pieces
    bool decode_wav(bool flush) {
        const size_t n_frames = codes_buf.size() / n_cb;
        return mtmd_helper_fish_dac_decode(info.type, n_frames, n_decoded, stream, flush, [&](size_t start, size_t n) {
            mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
            inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            inp.codes   = codes_buf.data() + start * n_cb;
            inp.n_codes = n * n_cb;
            mtmd_gen_out out{};
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: codec decode failed\n");
                return false;
            }
            audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
            return true;
        });
    }

    static constexpr int n_cb_vocab = 4096; // <|semantic:0..4095|>

    llama_token sem_begin = LLAMA_TOKEN_NULL;
    llama_token eos       = LLAMA_TOKEN_NULL;

    llama_seq_id seq_id = 0;
    llama_pos    pos    = 0;
    std::vector<llama_token> prompt_tokens;    // one per prompt row, LLAMA_TOKEN_NULL for a reference frame
    std::vector<int32_t>     ref_codes;        // codes of the reference frames, n_cb per frame
    std::vector<float>       ref_embd;         // backbone rows of the reference frames
    int ref_begin = 0;                         // prompt row of the first reference frame
    int prompt_pos = 0;

    std::mt19937 rng;
    std::vector<float>       main_logits; // see save_main_logits()
    std::vector<int32_t>     frame;     // codes of the last frame, input of the next tower row
    std::vector<llama_token> hist;      // last main tokens, for repetition-aware sampling
    std::vector<int32_t>     codes_buf; // frame-major
    size_t n_decoded = 0;               // frames already through the codec

    std::vector<float>   audio_pcm;
    std::vector<float>   h_state_buf;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    std::vector<char> out_buf;
    bool   stream          = false;
    size_t pcm_sent        = 0; // samples already returned by get_output()
    bool   wav_header_sent = false;
};

// Fish Audio S2 Pro: same tokens, main-token loop and Fish DAC as drama3
// the fast AR only runs on generated frames, so the prompt is a plain decode
class fish_s2_gen_audio_pipeline : public drama3_gen_audio_pipeline {
public:
    using drama3_gen_audio_pipeline::drama3_gen_audio_pipeline;

    void reset() override {
        drama3_gen_audio_pipeline::reset();
        parts.clear();
        part_idx = 0;
        part_pos = 0;
    }

    // voice cloning (sglang-omni fishaudio_s2_pro): a system message with the transcript and the codec rows of the clip
    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        std::vector<float> ref_rows;
        if (inp->speaker_ref && !encode_speaker(inp->speaker_ref, ref_rows)) {
            return 1;
        }
        mtmd_helper_gen_audio_inp text_inp = *inp;
        text_inp.speaker_ref = nullptr;
        if (drama3_gen_audio_pipeline::set_input(&text_inp) != 0) {
            return 1;
        }

        size_t n_total = prompt_tokens.size();
        if (!ref_rows.empty()) {
            // optional, the reference leaves the text empty when it has none
            std::string ref_text = inp->speaker_ref_text ? inp->speaker_ref_text : "";
            if (!ref_text.empty() && ref_text.rfind("<|speaker:", 0) != 0) {
                ref_text = "<|speaker:0|>" + ref_text;
            }
            prompt_part head, rows, tail;
            if (!tokenize_segments({ "<|im_start|>system\n", "convert the provided text to speech reference to the following:\n\nText:\n",
                                     ref_text, "\n\nSpeech:\n" }, head.tokens) ||
                !tokenize_segments({ "<|im_end|>\n" }, tail.tokens)) {
                return 1;
            }
            rows.rows = std::move(ref_rows);
            for (auto * part : { &head, &rows, &tail }) {
                n_total += part->size(n_embd);
                parts.push_back(std::move(*part));
            }
        }
        if (n_total >= llama_n_ctx_seq(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: prompt does not fit in the context\n");
            return 1;
        }
        prompt_part text;
        text.tokens = prompt_tokens;
        parts.push_back(std::move(text));
        return 0;
    }

    // the first frame comes from the last prompt row
    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        if (part_idx >= parts.size()) {
            return 0;
        }
        const prompt_part & part = parts[part_idx];
        const int  n_part = part.size(n_embd);
        const int  n      = std::min(n_batch, n_part - part_pos);
        const bool last   = part_idx + 1 == parts.size() && part_pos + n == n_part;

        int ret = 0;
        if (part.rows.empty()) {
            llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
            if (!batch_set_tokens(batch.get(), part.tokens.data() + part_pos, n, pos, seq_id)) {
                return -1;
            }
            if (last) {
                llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
            }
            ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        } else {
            decode_embd_batch batch(part.rows.data() + (size_t) part_pos * n_embd, n, 1, n_embd);
            batch.set_position_normal(pos, seq_id);
            ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n));
        }
        if (ret != 0) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }
        if (last) {
            const float * h = llama_get_embeddings_ith(lctx, -1);
            h_state_buf.assign(h, h + n_embd);
            save_main_logits(-1);
        }
        pos      += n;
        part_pos += n;
        if (part_pos == n_part) {
            part_idx++;
            part_pos = 0;
        }
        int32_t n_left = -part_pos;
        for (size_t i = part_idx; i < parts.size(); i++) {
            n_left += parts[i].size(n_embd);
        }
        return n_left;
    }

protected:
    // reference (sglang-omni fishaudio_s2_pro) has no system message
    std::vector<std::string> prompt_segments(std::string text) const override {
        if (text.rfind("<|speaker:", 0) != 0) {
            text = "<|speaker:0|>" + text;
        }
        return {
            "<|im_start|>user\n", text, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>",
        };
    }

    // no codebook tower, only the context limits the length
    size_t max_rows() const override { return SIZE_MAX; }

    // token ids, or backbone input rows of n_embd floats
    struct prompt_part {
        std::vector<llama_token> tokens;
        std::vector<float>       rows;
        int size(int n_embd) const { return rows.empty() ? (int) tokens.size() : (int) (rows.size() / n_embd); }
    };
    std::vector<prompt_part> parts;
    size_t part_idx = 0;
    int    part_pos = 0;

    // same as the reference: repetition penalty over the last ras_window main tokens, top-k, top-p on the
    // untempered logits (the crossing token is dropped), then temperature
    // a repeat within the last 4 main tokens switches to the RAS settings
    llama_token sample_main(const float * logits) override {
        static constexpr int32_t top_k       = 30;
        static constexpr float   rep_penalty = 1.1f;

        std::vector<std::pair<float, llama_token>> cand;
        cand.reserve(n_cb_vocab + 1);
        cand.push_back({ logits[0], eos });
        for (int i = 0; i < n_cb_vocab; i++) {
            cand.push_back({ logits[1 + i], sem_begin + i });
        }
        for (auto & c : cand) {
            if (std::find(hist.begin(), hist.end(), c.second) != hist.end()) {
                c.first = c.first < 0.0f ? c.first * rep_penalty : c.first / rep_penalty;
            }
        }

        bool ras = false;
        if (hist.size() >= 4) {
            std::vector<llama_token> last4(hist.end() - 4, hist.end());
            std::sort(last4.begin(), last4.end());
            ras = std::adjacent_find(last4.begin(), last4.end()) != last4.end();
        }
        const float temp  = ras ? 1.0f : 0.8f;
        const float top_p = ras ? 0.9f : 0.8f;

        const size_t k = std::min<size_t>(top_k, cand.size());
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

        std::vector<double> prob(k);
        double sum = 0.0;
        for (size_t i = 0; i < k; i++) {
            prob[i] = std::exp((double) (cand[i].first - cand[0].first));
            sum += prob[i];
        }
        size_t n_keep = k;
        double cum = 0.0;
        for (size_t i = 0; i < k; i++) {
            cum += prob[i];
            if (i > 0 && cum > top_p * sum) {
                n_keep = i;
                break;
            }
        }

        double kept = 0.0;
        for (size_t i = 0; i < n_keep; i++) {
            prob[i] = std::exp((double) (cand[i].first - cand[0].first) / temp);
            kept += prob[i];
        }
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * kept;
        for (size_t i = 0; i < n_keep; i++) {
            r -= prob[i];
            if (r <= 0.0) {
                return cand[i].second;
            }
        }
        return cand[n_keep - 1].second;
    }
};

// ZONOS3: one backbone row per frame of 10 codebooks, codebook j lags j frames
class zonos3_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    bool supports_delivery() const override { return true; }

    void reset() override {
        seq_id = 0;
        pos = 0;
        segments.clear();
        seg_idx = 0;
        seg_pos = 0;
        rows.clear();
        step = 0;
        eos_row = -1;
        countdown = 0;
        done = false;
        n_decoded = 0;
        n_codec_samples = 0;
        flushed = false;
        gen_state.reset();
        pcm_sent = 0;
        wav_header_sent = false;
        audio_pcm.clear();
        h_state_buf.clear();
        out_buf.clear();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id   = inp->seq_id;
        out_type = inp->out_type;
        stream   = inp->stream;

        // settings of the reference, only the temperature can be changed
        const mtmd_gen_inp def = mtmd_gen_inp_default(mctx);
        temp    = inp->temp >= 0.0f ? inp->temp : def.temp;
        top_k   = def.top_k;
        top_p   = def.top_p;
        rep_pen = def.penalty_repeat;
        rep_win = def.penalty_last_n;
        rng.seed(inp->seed == UINT32_MAX ? std::random_device{}() : inp->seed);

        if (!init_gen_state(inp->seed)) {
            return 1;
        }

        // prompt: [voice rows] [condition rows] BOS text EOS [silence rows]
        // the speaker CFG of the reference is omitted: it adds too much code and maintenance cost
        if (inp->speaker_ref) {
            segment seg;
            if (!encode_speaker(inp->speaker_ref, seg.embd)) {
                return 1;
            }
            segments.push_back(std::move(seg));
        }

        // condition rows: the bucket of each value over the checkpoint edges, or unknown
        auto bucket = [](const std::vector<float> & edges, float v) {
            return std::to_string(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
        };
        const std::string loudness = inp->loudness != 0.0f ? bucket(loudness_edges, inp->loudness) : "unk";
        const std::string rate     = inp->speed != 1.0f ? bucket(rate_edges, inp->speed * typical_rate) : "unk";
        segment text;
        for (const std::string & name : { "<|loudness_" + loudness + "|>", std::string("<|fmax_unk|>"), "<|speaking_rate_" + rate + "|>" }) {
            const llama_token t = find_special_token(vocab, name);
            if (t == LLAMA_TOKEN_NULL) {
                LOG_ERR("mtmd_helper_gen_audio: missing ZONOS3 token %s in vocab\n", name.c_str());
                return 1;
            }
            text.tokens.push_back(t);
        }
        const std::string prompt(inp->prompt, inp->prompt_len);
        std::vector<llama_token> ids(prompt.size() + 16);
        const int32_t n_ids = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), ids.data(), (int32_t) ids.size(), true, false);
        if (n_ids <= 2) {
            LOG_ERR("mtmd_helper_gen_audio: empty prompt or tokenization failed\n");
            return 1;
        }
        text.tokens.insert(text.tokens.end(), ids.begin(), ids.begin() + n_ids);
        segments.push_back(std::move(text));

        // codec silence, delayed
        segment silence;
        for (int k = 0; k < n_prefill; k++) {
            std::vector<int32_t> row(n_cb, audio_pad);
            for (int cb = 0; cb <= k && cb < n_cb; cb++) {
                row[cb] = silence_frame[cb];
            }
            const float * embd = embed_row(row);
            if (!embd) {
                return 1;
            }
            silence.embd.insert(silence.embd.end(), embd, embd + n_embd);
            rows.insert(rows.end(), row.begin(), row.end());
        }
        segments.push_back(std::move(silence));

        size_t n_prompt = 0;
        for (const auto & seg : segments) {
            n_prompt += seg.n_rows(n_embd);
        }
        if (n_prompt >= llama_n_ctx_seq(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: prompt does not fit in the context\n");
            return 1;
        }
        if (!llama_memory_seq_rm(llama_get_memory(lctx), seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset the sequence\n");
            return 1;
        }
        return 0;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        if (seg_idx >= segments.size()) {
            return 0;
        }
        const segment & seg = segments[seg_idx];
        const int n_rows = (int) seg.n_rows(n_embd);
        const int n      = std::min(n_batch, n_rows - seg_pos);
        const bool last  = seg_idx + 1 == segments.size() && seg_pos + n == n_rows;

        int ret;
        if (!seg.tokens.empty()) {
            llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
            if (!batch_set_tokens(batch.get(), seg.tokens.data() + seg_pos, n, pos, seq_id)) {
                return -1;
            }
            if (last) {
                llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
            }
            ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        } else {
            decode_embd_batch batch(seg.embd.data() + (size_t) seg_pos * n_embd, n, 1, n_embd);
            batch.set_position_normal(pos, seq_id);
            batch.logits[n - 1] = last;
            ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n));
        }
        if (ret != 0) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }
        pos     += n;
        seg_pos += n;
        if (seg_pos == n_rows) {
            seg_idx++;
            seg_pos = 0;
        }

        int32_t n_left = 0;
        for (size_t i = seg_idx; i < segments.size(); i++) {
            n_left += (int32_t) segments[i].n_rows(n_embd) - (i == seg_idx ? seg_pos : 0);
        }
        if (n_left == 0) {
            const float * h = llama_get_embeddings_ith(lctx, -1);
            h_state_buf.assign(h, h + n_embd);
        }
        return n_left;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        GGML_UNUSED(sampled);
        GGML_UNUSED(h_state_in);
        *h_state_out = nullptr;
        *out_stop    = false;
        if (done) {
            *out_stop = true;
            return 0;
        }

        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.embd = h_state_buf.data();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || out.n_feats != (size_t) n_cb * n_vocab) {
            LOG_ERR("mtmd_helper_gen_audio: codebook heads failed\n");
            return 1;
        }

        std::vector<int32_t> frame(n_cb);
        for (int cb = 0; cb < n_cb; cb++) {
            frame[cb] = sample(out.feats + (size_t) cb * n_vocab, cb);
        }
        // codebooks whose delayed stream has not started yet are pad
        const int r = n_prefill + step;
        for (int cb = r + 1; cb < n_cb; cb++) {
            frame[cb] = audio_pad;
        }
        rows.insert(rows.end(), frame.begin(), frame.end());
        step++;

        // after EOA, n_cb + 1 more rows flush the delay
        int max_eoa = -1;
        for (int cb = 0; cb < n_cb; cb++) {
            if (frame[cb] == audio_eoa) {
                max_eoa = cb;
            }
        }
        if (eos_row < 0 && max_eoa >= 0) {
            eos_row   = std::max(0, r - max_eoa);
            countdown = n_cb + 1;
        }
        if ((countdown > 0 && --countdown == 0) || step >= max_frames || (uint32_t) pos >= llama_n_ctx_seq(lctx)) {
            done = true;
            *out_stop = true;
            return 0;
        }

        const float * next = embed_row(frame);
        if (!next) {
            return 1;
        }
        decode_embd_batch batch(next, 1, 1, n_embd);
        batch.set_position_normal(pos, seq_id);
        batch.logits[0] = 1;
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, 1)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return 1;
        }
        pos++;
        const float * h = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(h, h + n_embd);
        *h_state_out = h_state_buf.data();

        if (stream) {
            return decode_stream() ? 0 : 1;
        }
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;

        if (!stream) {
            if (flush() != 0) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) audio_pcm.size();
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        // streaming: only the audio since the previous call
        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n_new;
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        return decode_wav(true) ? 0 : 1;
    }

private:
    static constexpr int n_cb      = 10;
    static constexpr int n_vocab   = 4098; // codes, EOA, pad
    static constexpr int audio_eoa = 4096;
    static constexpr int audio_pad = 4097;

    // condition_edges of params.json; speed 1 is this many UTF-8 bytes per second, the middle of the rate buckets
    const std::vector<float> loudness_edges = { -29.778f, -26.947f, -25.047f, -23.3f, -21.743f, -20.386f, -19.186f, -17.851f, -15.967f };
    const std::vector<float> rate_edges = {
        6.546f, 8.182f, 9.273f, 10.31f, 11.054f, 11.667f, 12.193f, 12.656f, 13.083f, 13.476f, 13.846f, 14.196f, 14.53f, 14.887f, 15.193f,
        15.517f, 15.865f, 16.208f, 16.579f, 16.972f, 17.411f, 17.898f, 18.434f, 19.069f, 19.818f, 20.816f, 22.286f, 24.722f, 29.25f,
    };
    static constexpr float typical_rate = 15.0f;

    // digital silence of the ZAC codec (registries/silence_frame_*.json)
    static constexpr int32_t silence_frame[n_cb] = { 1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337 };
    static constexpr int n_prefill = 3;

    // -3 dB of headroom
    static constexpr int   samples_per_frame = 2940;
    static constexpr float out_gain          = 0.70794578f;

    static constexpr int rep_codebooks = 6;
    static constexpr int max_frames    = 2000;
    static constexpr size_t stream_frames = 8;

    struct segment {
        std::vector<llama_token> tokens; // either tokens or embd rows
        std::vector<float>       embd;
        size_t n_rows(int n) const { return tokens.empty() ? embd.size() / (size_t) n : tokens.size(); }
    };

    const float * embed_row(const std::vector<int32_t> & codes) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.codes   = const_cast<int32_t *>(codes.data());
        inp.n_codes = codes.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: codebook embedding failed\n");
            return nullptr;
        }
        return out.embd;
    }

    // same as the reference sampler (servers/ggml/src/zonos3-sampler.cpp)
    int32_t sample(const float * in, int cb) {
        std::vector<float> l(in, in + n_vocab);
        l[audio_pad] = -INFINITY;

        if (rep_pen != 1.0f && cb < rep_codebooks) {
            const size_t n_rows = rows.size() / n_cb - n_prefill;
            const size_t n_win  = std::min(n_rows, (size_t) std::max(rep_win, 0));
            std::vector<bool> seen(audio_eoa, false);
            for (size_t f = n_prefill + n_rows - n_win; f < n_prefill + n_rows; f++) {
                const int32_t c = rows[f * n_cb + (size_t) cb];
                if (c >= 0 && c < audio_eoa && !seen[(size_t) c]) {
                    seen[(size_t) c] = true;
                    l[c] = l[c] > 0.0f ? l[c] / rep_pen : l[c] * rep_pen;
                }
            }
        }

        if (temp <= 0.0f) {
            return (int32_t) (std::max_element(l.begin(), l.end()) - l.begin());
        }
        for (auto & v : l) {
            v /= temp;
        }

        float kth = -INFINITY;
        if (top_k > 0 && top_k < n_vocab) {
            std::vector<float> tmp(l);
            std::nth_element(tmp.begin(), tmp.begin() + (top_k - 1), tmp.end(), std::greater<float>());
            kth = tmp[(size_t) top_k - 1];
        }
        std::vector<int32_t> idx;
        for (int32_t i = 0; i < n_vocab; i++) {
            if (l[i] >= kth && l[i] > -INFINITY) {
                idx.push_back(i);
            }
        }
        float lmax = -INFINITY;
        for (int32_t i : idx) {
            lmax = std::max(lmax, l[i]);
        }
        std::vector<double> p(idx.size());
        double sum = 0.0;
        for (size_t j = 0; j < idx.size(); j++) {
            p[j] = std::exp((double) (l[idx[j]] - lmax));
            sum += p[j];
        }
        std::vector<size_t> ord(idx.size());
        for (size_t j = 0; j < ord.size(); j++) {
            ord[j] = j;
        }
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return p[a] > p[b]; });
        if (top_p > 0.0f && top_p < 1.0f) {
            double before = 0.0;
            for (size_t j : ord) {
                const double pj = p[j];
                if (before > top_p * sum) {
                    p[j] = 0.0;
                }
                before += pj;
            }
        }
        double kept = 0.0;
        for (double v : p) {
            kept += v;
        }
        double u = std::uniform_real_distribution<double>(0.0, kept)(rng);
        for (size_t j = 0; j < p.size(); j++) {
            u -= p[j];
            if (u <= 0.0 && p[j] > 0.0) {
                return idx[j];
            }
        }
        return idx[ord[0]];
    }

    // frames with all codebooks known
    size_t n_ready() const {
        const size_t n_rows = rows.size() / n_cb;
        size_t n = n_rows >= (size_t) n_cb ? n_rows - (n_cb - 1) : 0;
        if (eos_row >= 0) {
            n = std::min(n, (size_t) eos_row);
        }
        return n;
    }

    // streaming, as the reference does for the first audio: the silence frames are decoded with silence codes only,
    // then the first generated frame from its first code alone; later chunks of complete frames grow 2, 4, 8
    bool decode_stream() {
        if (n_decoded == 0) {
            const size_t n_rows = rows.size() / n_cb;
            if (n_rows <= (size_t) n_prefill || rows[(size_t) n_prefill * n_cb] >= audio_eoa) {
                return true;
            }
            std::vector<int32_t> codes;
            for (int k = 0; k < n_prefill; k++) {
                codes.insert(codes.end(), silence_frame, silence_frame + n_cb);
            }
            for (int cb = 0; cb < n_cb; cb++) {
                const size_t r = (size_t) n_prefill + cb;
                const int32_t c = r < n_rows ? rows[r * n_cb + cb] : -1;
                codes.push_back(c >= audio_eoa ? -1 : c);
            }
            if (!run_codec(codes.data(), codes.size())) {
                return false;
            }
            n_decoded = n_prefill + 1;
            return true;
        }
        const size_t n_chunk = std::min(stream_frames, n_decoded - n_prefill + 1);
        if (n_ready() >= n_decoded + n_chunk) {
            return decode_wav(false);
        }
        return true;
    }

    // the silence frames are decoded too, as left context
    bool decode_wav(bool final) {
        const size_t n_frames = n_ready();
        std::vector<int32_t> codes;
        while (n_decoded < n_frames) {
            const size_t n = std::min(n_frames - n_decoded, (size_t) 64);
            codes.resize(n * n_cb);
            for (size_t f = 0; f < n; f++) {
                for (int cb = 0; cb < n_cb; cb++) {
                    // EOA and pad have no codec row
                    const int32_t c = rows[(n_decoded + f + cb) * n_cb + cb];
                    codes[f * n_cb + cb] = std::clamp(c, 0, audio_eoa - 1);
                }
            }
            if (!run_codec(codes.data(), codes.size())) {
                return false;
            }
            n_decoded += n;
        }
        if (final && done && n_decoded > 0 && !flushed) {
            flushed = true;
            return run_codec(nullptr, 0);
        }
        return true;
    }

    bool run_codec(const int32_t * codes, size_t n_codes) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.codes   = const_cast<int32_t *>(codes);
        inp.n_codes = n_codes;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: codec decode failed\n");
            return false;
        }
        // drop the audio of the silence frames, then the output gain and soft limiter of the reference
        const float knee = std::pow(10.0f, -1.0f / 20.0f);
        for (size_t i = 0; i < out.n_samples; i++, n_codec_samples++) {
            if (n_codec_samples < (size_t) n_prefill * samples_per_frame) {
                continue;
            }
            const float x = out.audio[i] * out_gain;
            const float a = std::fabs(x);
            audio_pcm.push_back(a <= knee ? x : std::copysign(knee + (1.0f - knee) * std::tanh((a - knee) / (1.0f - knee)), x));
        }
        return true;
    }

    std::vector<segment> segments;
    size_t seg_idx = 0;
    int    seg_pos = 0;

    std::vector<int32_t> rows; // delayed rows: silence rows, then the generated ones
    int  step      = 0;
    int  eos_row   = -1;
    int  countdown = 0;
    bool done      = false;
    size_t n_decoded = 0;
    size_t n_codec_samples = 0;
    bool   flushed   = false;

    float   temp    = 0.75f;
    int32_t top_k   = 80;
    float   top_p   = 0.69f;
    float   rep_pen = 2.4f;
    int32_t rep_win = 96;
    std::mt19937 rng;

    llama_seq_id seq_id = 0;
    llama_pos    pos    = 0;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream = false;

    std::vector<float> h_state_buf;
    std::vector<float> audio_pcm;
    std::vector<char>  out_buf;
    size_t pcm_sent        = 0;
    bool   wav_header_sent = false;
};

// YuE2: the backbone writes an ABC score (text), then the semantic codes; both are sampled here like the reference (sampling.py)
// the NAR flow matching (in mtmd, on the backbone keys/values) and the VAE then make the stereo PCM
class yue2_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    bool supports_cfg() const override { return true; }
    bool supports_flow_steps() const override { return true; }

    // step_gen() stops at the score and code limits of the reference
    int32_t max_frames() const override { return 0; }

    // the limits and the NAR chunks of the reference need the training context (24576 positions)
    bool check_context() const override {
        if (llama_vocab_n_tokens(vocab) < tok_codec0 + n_codec) {
            LOG_ERR("mtmd_helper_gen_audio: the vocab of the backbone has no yue2 codec tokens\n");
            return false;
        }
        const uint32_t n_ctx_train = (uint32_t) llama_model_n_ctx_train(model);
        if (llama_n_ctx_seq(lctx) < n_ctx_train) {
            LOG_ERR("mtmd_helper_gen_audio: yue2 needs a context of %u positions per sequence, got %u (use the default context size)\n",
                    n_ctx_train, llama_n_ctx_seq(lctx));
            return false;
        }
        return true;
    }

    void reset() override {
        seq_id = 0;
        pos = 0;
        prompt.clear();
        prompt_pos = 0;
        in_codes = false;
        mode_off = false;
        cfg_scale = 1.0f;
        seq_uncond = 0;
        upos = 0;
        neg_prefix.clear();
        abc_tail.clear();
        prefix_tok.clear();
        history.clear();
        codes.clear();
        latents.clear();
        n_nar_done = 0;
        n_vae_done = 0;
        scratch.reset();
        scratch_n_ctx = 0;
        done = false;
        decoded = false;
        audio_pcm.clear();
        h_state_buf.clear();
        out_buf.clear();
        stream = false;
        pcm_sent = 0;
        wav_header_sent = false;
        gen_state.reset();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id   = inp->seq_id;
        out_type = inp->out_type;
        stream   = inp->stream;
        code_cfg.temp = inp->temp >= 0.0f ? inp->temp : 1.0f;
        flow_steps    = inp->flow_steps;
        rng.seed(inp->seed == UINT32_MAX ? std::random_device{}() : inp->seed);
        if (!init_gen_state(inp->seed)) {
            return 1;
        }

        // the "tts" template renders the whole prompt, special tokens included
        const std::string text(inp->prompt, inp->prompt_len);
        prompt.resize(text.size() + 16);
        const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), prompt.data(), (int32_t) prompt.size(), false, true);
        if (n < 2 || prompt[0] != tok_eod) {
            LOG_ERR("mtmd_helper_gen_audio: yue2 expects the prompt of its tts template\n");
            return 1;
        }
        prompt.resize((size_t) n);
        // cover mode and cot=off give the score in the prompt, the codes come next
        auto abc = std::find(prompt.begin(), prompt.end(), tok_abc_start);
        if (prompt.back() == tok_music_start && abc != prompt.end()) {
            in_codes = true;
            mode_off = prompt.end() - abc == 3; // empty score
        } else if (prompt.back() != tok_abc_start) {
            LOG_ERR("mtmd_helper_gen_audio: yue2 prompt must end with <abc> or <|music_start|>\n");
            return 1;
        }
        abc_tail.assign(abc, prompt.end());
        prefix_tok = prompt;
        if (prompt.size() >= llama_n_ctx_seq(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: prompt does not fit in the context\n");
            return 1;
        }
        llama_memory_t mem = llama_get_memory(lctx);
        if (!llama_memory_seq_rm(mem, seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset the sequence\n");
            return 1;
        }

        // classifier-free guidance of the codes, defaults of the reference (protocol.py)
        cfg_scale = inp->cfg_scale > 0.0f ? inp->cfg_scale : mode_off ? 1.01f : 1.0f;
        if (cfg_scale != 1.0f) {
            // the uncond sequence lives half a seq space away from the cond one
            const int32_t n_seq_max = (int32_t) llama_n_seq_max(lctx);
            seq_uncond = (llama_seq_id) (n_seq_max / 2 + seq_id);
            if (!llama_model_classifier_free_guidance(model) || seq_id >= n_seq_max / 2) {
                if (inp->cfg_scale > 0.0f) {
                    LOG_ERR("mtmd_helper_gen_audio: cfg_scale needs a paired sequence (n_seq_max = %d, seq_id = %d), reconvert the model\n", n_seq_max, seq_id);
                    return 1;
                }
                LOG_WRN("mtmd_helper_gen_audio: no paired cfg sequence (n_seq_max = %d, seq_id = %d), cfg is disabled\n", n_seq_max, seq_id);
                cfg_scale = 1.0f;
            } else if (!llama_memory_seq_rm(mem, seq_uncond, 0, -1)) {
                LOG_ERR("mtmd_helper_gen_audio: cannot reset the cfg sequence\n");
                return 1;
            }
        }
        if (cfg_scale != 1.0f) {
            // the negative prompt is the bare instruction, tokenized alone like the reference
            const size_t i0 = text.find("<|endoftext|>");
            const size_t i1 = text.find('\n');
            if (i0 != 0 || i1 == std::string::npos) {
                LOG_ERR("mtmd_helper_gen_audio: yue2 expects the prompt of its tts template\n");
                return 1;
            }
            const std::string instr = text.substr(13, i1 - 13);
            neg_prefix.resize(instr.size() + 16);
            const int32_t n_instr = llama_tokenize(vocab, instr.c_str(), (int32_t) instr.size(), neg_prefix.data() + 1, (int32_t) neg_prefix.size() - 1, false, false);
            if (n_instr < 1) {
                LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
                return 1;
            }
            neg_prefix[0] = tok_eod;
            neg_prefix.resize((size_t) n_instr + 1);
        }
        return 0;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        const int32_t n_left = (int32_t) prompt.size() - prompt_pos;
        if (n_left <= 0) {
            return 0;
        }
        const int32_t n = std::min(n_batch, n_left);
        if (!decode(prompt.data() + prompt_pos, n)) {
            return -1;
        }
        prompt_pos += n;
        if (n == n_left) {
            if (in_codes) {
                if (!start_uncond()) {
                    return -1;
                }
            } else {
                save_logits(llama_get_logits_ith(lctx, -1));
            }
        }
        return n_left - n;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        GGML_UNUSED(sampled);
        GGML_UNUSED(h_state_in);
        *h_state_out = nullptr;
        *out_stop    = false;
        if (done) {
            *out_stop = true;
            return 0;
        }

        const bool use_cfg = in_codes && cfg_scale != 1.0f;
        const llama_token tok = sample(logits.data());
        int32_t i_out = -1; // output row of the cond sequence
        if (!in_codes) {
            // the score ends with </abc>, or is cut at max_tokens like the reference
            if (tok == tok_abc_end || (int32_t) history.size() + 1 >= abc_cfg.max_tokens) {
                const llama_token next[2] = { tok_abc_end, tok_music_start };
                if (!decode(next, 2)) {
                    return 1;
                }
                abc_tail.insert(abc_tail.end(), next, next + 2);
                prefix_tok.insert(prefix_tok.end(), next, next + 2);
                in_codes = true;
                history.clear();
                if (!start_uncond()) {
                    return 1;
                }
            } else {
                history.push_back(tok);
                abc_tail.push_back(tok);
                prefix_tok.push_back(tok);
                if (!decode(&tok, 1)) {
                    return 1;
                }
                save_logits(llama_get_logits_ith(lctx, -1));
            }
        } else {
            // the NAR pass also attends to <|music_end|>, the uncond sequence shares the unified KV cache
            const bool full = (int32_t) codes.size() + 1 >= code_cfg.max_tokens || pos + upos + 2 >= (llama_pos) llama_n_ctx_seq(lctx);
            if (tok == tok_music_end || full) {
                if (!decode(&tok_music_end, 1)) {
                    return 1;
                }
                done = true;
                *out_stop = true;
                return 0;
            }
            history.push_back(tok);
            codes.push_back(tok - tok_codec0);
            if (use_cfg) {
                // the sampled code feeds both branches, in one decode
                if (!decode_pair(tok)) {
                    return 1;
                }
                i_out = 0;
            } else {
                if (!decode(&tok, 1)) {
                    return 1;
                }
                save_logits(llama_get_logits_ith(lctx, -1));
            }
        }
        const float * h = llama_get_embeddings_ith(lctx, i_out);
        h_state_buf.assign(h, h + n_embd);
        *h_state_out = h_state_buf.data();

        // streaming: each full chunk of codes goes through the NAR pass and the VAE right away
        if (stream && in_codes && codes.size() - n_nar_done >= chunk_size()) {
            if (!nar_chunk(n_nar_done, n_nar_done + chunk_size(), false) || !vae_emit(false)) {
                return 1;
            }
        }
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;
        const uint16_t n_ch = (uint16_t) info.n_channels;

        if (!stream) {
            if (flush() != 0) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) (audio_pcm.size() / n_ch);
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate, n_ch)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) (n_new / n_ch);
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate, n_ch);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        if (decoded) {
            return 0;
        }
        if (codes.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: yue2 stopped before the first code\n");
            return 1;
        }
        if (!done) {
            // stopped by the caller: the NAR pass still needs <|music_end|>
            if (!decode(&tok_music_end, 1)) {
                return 1;
            }
            done = true;
        }

        // a song that fits in one chunk uses the backbone sequence itself, as it holds <|music_end|> now
        const size_t n_codes = codes.size();
        while (n_nar_done < n_codes) {
            const size_t a = n_nar_done;
            const size_t b = std::min(a + chunk_size(), n_codes);
            if (!nar_chunk(a, b, a == 0 && b == n_codes)) {
                return 1;
            }
        }
        if (!vae_emit(true)) {
            return 1;
        }
        scratch.reset();
        decoded = true;
        return 0;
    }

private:
    // token ids of the yue2_infer protocol (protocol.py)
    static constexpr llama_token tok_eod         = 151643;
    static constexpr llama_token tok_abc_start   = 151847;
    static constexpr llama_token tok_abc_end     = 151848;
    static constexpr llama_token tok_music_start = 151851;
    static constexpr llama_token tok_music_end   = 151852;
    static constexpr llama_token tok_codec0      = 151853;
    static constexpr int32_t     n_codec         = 32768;

    // NAR chunks and VAE tiles, see synthesize() and decode_tiled() of the reference
    static constexpr int64_t n_ctx_max    = 24576;
    static constexpr size_t  stream_chunk = 750; // 30 s
    static constexpr size_t  n_latent     = 64;
    // a tile (vae_core + 2 * vae_halo) must fit in mtmd_graph_yue2_gen::n_vae_rows_max
    static constexpr size_t  vae_core     = 128; // frames kept per tile
    static constexpr size_t  vae_halo     = 16;  // frames of context on each side
    static constexpr size_t  vae_ratio    = 1920;
    static constexpr size_t  vae_trim     = 64;

    struct sampling {
        float   temp;
        float   top_p;
        int32_t top_k;
        float   penalty;
        int32_t penalty_window;
        int32_t min_tokens;
        int32_t max_tokens;
    };
    sampling abc_cfg  = { 0.7f, 0.9f,  30,  1.005f, 100, 32,  4096 };
    sampling code_cfg = { 1.0f, 0.95f, 100, 1.2f,   50,  200, 9000 };

    bool decode_ctx(llama_context * ctx, const llama_token * toks, int32_t n, llama_seq_id seq, llama_pos & p) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
        if (!batch_set_tokens(batch.get(), toks, n, p, seq)) {
            return false;
        }
        llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        p += n;
        return true;
    }

    bool decode(const llama_token * toks, int32_t n) {
        return decode_ctx(lctx, toks, n, seq_id, pos);
    }

    // keeps the logits of the next token, as the context logits belong to the last decode of any sequence (server slots)
    // only the window that sample() reads: the text and </abc> for the score, <|music_end|> and the codes after it
    // with guidance: uncond + scale * (cond - uncond)
    void save_logits(const float * cond, const float * uncond = nullptr) {
        const llama_token lo = in_codes ? tok_music_end : 0;
        const llama_token hi = in_codes ? tok_codec0 + n_codec : tok_abc_end + 1;
        logits.resize((size_t) llama_vocab_n_tokens(vocab));
        for (llama_token t = lo; t < hi; t++) {
            logits[t] = uncond ? uncond[t] + cfg_scale * (cond[t] - uncond[t]) : cond[t];
        }
    }

    // the negative prompt of the reference (negative_prefix): the instruction, then the score of the cond prompt
    // the logits of the cond prompt must be the last ones when this is called
    bool start_uncond() {
        if (cfg_scale == 1.0f) {
            save_logits(llama_get_logits_ith(lctx, -1));
            return true;
        }
        const float * c = llama_get_logits_ith(lctx, -1);
        std::vector<float> cond(c, c + llama_vocab_n_tokens(vocab));

        std::vector<llama_token> neg = neg_prefix;
        if (mode_off) {
            neg.push_back(tok_music_start);
        } else {
            neg.insert(neg.end(), abc_tail.begin(), abc_tail.end());
        }
        if (pos + (llama_pos) neg.size() + 2 >= (llama_pos) llama_n_ctx_seq(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: the cfg prompt does not fit in the context\n");
            return false;
        }
        const int32_t n_batch = (int32_t) llama_n_batch(lctx);
        for (size_t i = 0; i < neg.size(); i += (size_t) n_batch) {
            const int32_t n = std::min(n_batch, (int32_t) (neg.size() - i));
            if (!decode_ctx(lctx, neg.data() + i, n, seq_uncond, upos)) {
                return false;
            }
        }
        save_logits(cond.data(), llama_get_logits_ith(lctx, -1));
        return true;
    }

    bool decode_pair(llama_token tok) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        const llama_seq_id seqs[2] = { seq_id, seq_uncond };
        const llama_pos    p[2]    = { pos, upos };
        for (int i = 0; i < 2; i++) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), seqs[i], tok);
            if (idx < 0) {
                LOG_ERR("mtmd_helper_gen_audio: failed to add token %d to batch (error %d)\n", tok, idx);
                return false;
            }
            llama_batch_ext_set_pos(batch.get(), idx, &p[i]);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        pos++;
        upos++;
        save_logits(llama_get_logits_ith(lctx, 0), llama_get_logits_ith(lctx, 1));
        return true;
    }

    // song_chunks() of the reference: each NAR chunk sees the prefix and its own codes
    // the reference uses the largest chunk that fits in n_ctx_max, streaming uses smaller ones
    size_t chunk_size() const {
        const int64_t ref = std::max<int64_t>(1, (n_ctx_max - (int64_t) prefix_tok.size() - 3) / 2);
        return (size_t) (stream ? std::min<int64_t>(ref, stream_chunk) : ref);
    }

    // backbone keys/values of [prefix, codes[a, b), <|music_end|>] -> latents of the chunk
    bool nar_chunk(size_t a, size_t b, bool use_main) {
        llama_context * ctx = lctx;
        llama_seq_id    seq = seq_id;
        llama_pos       n_past = pos;
        if (!use_main) {
            // a scratch context on the backbone model, the prefix is decoded once
            const llama_pos n_prefix = (llama_pos) prefix_tok.size();
            const uint32_t  n_need   = (uint32_t) (n_prefix + (b - a) + 1);
            if (!scratch || scratch_n_ctx < n_need) {
                llama_context_params cparams = llama_context_default_params();
                cparams.n_ctx           = n_need;
                cparams.n_seq_max       = 1;
                cparams.n_threads       = llama_n_threads(lctx);
                cparams.n_threads_batch = llama_n_threads_batch(lctx);
                cparams.no_perf         = true;
                scratch.reset(llama_init_from_model(const_cast<llama_model *>(model), cparams));
                if (!scratch) {
                    LOG_ERR("mtmd_helper_gen_audio: cannot create the yue2 chunk context\n");
                    return false;
                }
                scratch_n_ctx = n_need;
                llama_pos p = 0;
                const int32_t n_batch = (int32_t) llama_n_batch(scratch.get());
                for (size_t i = 0; i < prefix_tok.size(); i += (size_t) n_batch) {
                    const int32_t n = std::min(n_batch, (int32_t) (prefix_tok.size() - i));
                    if (!decode_ctx(scratch.get(), prefix_tok.data() + i, n, 0, p)) {
                        return false;
                    }
                }
            }
            llama_memory_seq_rm(llama_get_memory(scratch.get()), 0, n_prefix, -1);
            std::vector<llama_token> toks;
            for (size_t i = a; i < b; i++) {
                toks.push_back(codes[i] + tok_codec0);
            }
            toks.push_back(tok_music_end);
            llama_pos p = n_prefix;
            const int32_t n_batch = (int32_t) llama_n_batch(scratch.get());
            for (size_t i = 0; i < toks.size(); i += (size_t) n_batch) {
                const int32_t n = std::min(n_batch, (int32_t) (toks.size() - i));
                if (!decode_ctx(scratch.get(), toks.data() + i, n, 0, p)) {
                    return false;
                }
            }
            ctx    = scratch.get();
            seq    = 0;
            n_past = p;
        }

        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, seq));
        if (state.empty() || llama_state_seq_get_data(ctx, state.data(), state.size(), seq) != state.size()) {
            LOG_ERR("mtmd_helper_gen_audio: cannot read the backbone state\n");
            return false;
        }
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type                = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.n_codes             = b - a;
        inp.backbone_state      = state.data();
        inp.backbone_state_size = state.size();
        inp.backbone_n_past     = n_past;
        inp.n_steps             = flow_steps;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: flow matching failed\n");
            return false;
        }
        latents.insert(latents.end(), out.feats, out.feats + out.n_feats);
        n_nar_done = b;
        return true;
    }

    // decodes the VAE tiles whose context on both sides is known, same cropping as decode_tiled() of the reference
    bool vae_emit(bool final) {
        const size_t n_lat = latents.size() / n_latent;
        while (n_vae_done < n_lat) {
            const size_t start = n_vae_done;
            const size_t end   = std::min(start + vae_core, n_lat);
            if (!final && end + vae_halo > n_lat) {
                break;
            }
            const size_t left  = start >= vae_halo ? start - vae_halo : 0;
            const size_t right = std::min(end + vae_halo, n_lat);
            mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
            inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            inp.feats   = latents.data() + left * n_latent;
            inp.n_feats = (right - left) * n_latent;
            mtmd_gen_out out{};
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: VAE decode failed\n");
                return false;
            }
            // the whole song has vae_ratio * n - vae_trim samples
            const size_t n_ch   = (size_t) info.n_channels;
            const size_t crop0  = (start - left) * vae_ratio;
            const size_t n_keep = (end - start) * vae_ratio - (final && end == n_lat ? vae_trim : 0);
            if (out.n_samples < (crop0 + n_keep) * n_ch) {
                LOG_ERR("mtmd_helper_gen_audio: VAE tile is too short\n");
                return false;
            }
            audio_pcm.insert(audio_pcm.end(), out.audio + crop0 * n_ch, out.audio + (crop0 + n_keep) * n_ch);
            n_vae_done = end;
        }
        return true;
    }

    // distribution() of the reference: allowed range, no end token before min_tokens, windowed penalty, top-k, top-p
    llama_token sample(const float * logits) {
        const sampling & c = in_codes ? code_cfg : abc_cfg;
        const llama_token end = in_codes ? tok_music_end : tok_abc_end;
        const llama_token lo  = in_codes ? tok_codec0 : 0;
        const llama_token hi  = in_codes ? tok_codec0 + n_codec : tok_eod;

        std::unordered_map<llama_token, int> freq;
        const size_t n_win = std::min(history.size(), (size_t) c.penalty_window);
        for (size_t i = history.size() - n_win; i < history.size(); i++) {
            freq[history[i]]++;
        }

        std::vector<std::pair<float, llama_token>> cand;
        cand.reserve((size_t) (hi - lo) + 1);
        auto push = [&](llama_token t) {
            float l = logits[t];
            auto it = freq.find(t);
            if (it != freq.end()) {
                const float alpha = std::pow(c.penalty, (float) it->second);
                l = l < 0.0f ? l * alpha : l / alpha;
            }
            cand.emplace_back(l, t);
        };
        for (llama_token t = lo; t < hi; t++) {
            push(t);
        }
        if ((int32_t) history.size() >= c.min_tokens) {
            push(end);
        }

        if (c.temp <= 0.0f) {
            return std::max_element(cand.begin(), cand.end())->second;
        }
        const size_t k = std::min(cand.size(), (size_t) std::max(c.top_k, 1));
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), std::greater<std::pair<float, llama_token>>());
        cand.resize(k);

        std::vector<double> p(k);
        double sum = 0.0;
        for (size_t i = 0; i < k; i++) {
            p[i] = std::exp((double) ((cand[i].first - cand[0].first) / c.temp));
            sum += p[i];
        }
        // keep the smallest prefix whose mass reaches top_p, the first token always stays (3 for the codes of cot=off)
        const size_t n_keep = in_codes && mode_off ? 3 : 1;
        double before = 0.0;
        for (size_t i = 0; i < k; i++) {
            const double pi = p[i];
            if (i >= n_keep && before > c.top_p * sum) {
                p[i] = 0.0;
            }
            before += pi;
        }
        double kept = 0.0;
        for (double v : p) {
            kept += v;
        }
        double u = std::uniform_real_distribution<double>(0.0, kept)(rng);
        for (size_t i = 0; i < k; i++) {
            u -= p[i];
            if (u <= 0.0 && p[i] > 0.0) {
                return cand[i].second;
            }
        }
        return cand[0].second;
    }

    llama_seq_id seq_id = 0;
    llama_pos    pos    = 0;
    std::vector<llama_token> prompt;
    int32_t prompt_pos = 0;
    bool in_codes = false;
    bool mode_off = false; // cot=off: no score
    float        cfg_scale  = 1.0f;
    int32_t      flow_steps = 0; // 0 = the model default
    llama_seq_id seq_uncond = 0;
    llama_pos    upos       = 0;
    std::vector<llama_token> neg_prefix; // EOD + instruction
    std::vector<llama_token> abc_tail;   // the cond tokens from <abc> on
    std::vector<float>       logits;     // see save_logits()
    std::vector<llama_token> prefix_tok; // the cond tokens before the first code
    std::vector<float>       latents;    // of the chunks done so far
    size_t n_nar_done = 0; // codes
    size_t n_vae_done = 0; // latent frames
    llama_context_ptr scratch; // backbone keys/values of a chunk other than the first
    uint32_t scratch_n_ctx = 0;
    std::vector<llama_token> history; // tokens sampled in the current phase
    std::vector<int32_t> codes;
    bool done    = false;
    bool decoded = false;
    std::mt19937 rng;

    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream = false;
    std::vector<float> h_state_buf;
    std::vector<float> audio_pcm; // interleaved
    std::vector<char>  out_buf;
    size_t pcm_sent        = 0;
    bool   wav_header_sent = false;
};

// MiniMax Music 3: the backbone samples the semantic code of each frame with guidance, the depth decoder (mtmd) the other codes
// the condition rows of the frames go to the flow matching and the vocoder (mtmd) in windows, like the reference (diffusers pipeline)
class music3_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    bool supports_cfg() const override { return true; }
    bool supports_flow_steps() const override { return true; }
    // the semantic code comes from sample() over the codes slice of the logits
    bool uses_sampled() const override { return false; }

    // step_gen() stops at the frame limit of the reference
    int32_t max_frames() const override { return 0; }

    bool check_context() const override {
        if (llama_vocab_n_tokens(vocab) < tok_code0 + n_semantic) {
            LOG_ERR("mtmd_helper_gen_audio: the vocab of the backbone has no minimax_music3 audio codes\n");
            return false;
        }
        return true;
    }

    void reset() override {
        seq_id = 0;
        seq_uncond = 0;
        use_cfg = false;
        cfg_scale = 1.0f;
        temp = 1.0f;
        flow_steps = 0;
        pos = 0;
        prompt.clear();
        prompt_uncond.clear();
        prompt_pos = 0;
        uprompt_pos = 0;
        logits_cond.clear();
        logits_uncond.clear();
        h_rows.clear();
        n_gen = 0;
        cond_rows.clear();
        n_rows_dropped = 0;
        n_win_done = 0;
        done = false;
        decoded = false;
        audio_pcm.clear();
        out_buf.clear();
        stream = false;
        pcm_sent = 0;
        wav_header_sent = false;
        gen_state.reset();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id     = inp->seq_id;
        out_type   = inp->out_type;
        stream     = inp->stream;
        temp       = inp->temp >= 0.0f ? inp->temp : 1.0f;
        flow_steps = inp->flow_steps;
        cfg_scale  = inp->cfg_scale > 0.0f ? inp->cfg_scale : 1.5f;
        rng.seed(inp->seed == UINT32_MAX ? std::random_device{}() : inp->seed);
        if (!init_gen_state(inp->seed)) {
            return 1;
        }

        // the "tts" template renders the whole prompt, special tokens included
        const std::string text(inp->prompt, inp->prompt_len);
        prompt.resize(text.size() + 16);
        const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), prompt.data(), (int32_t) prompt.size(), false, true);
        if (n < 3 || prompt[0] != tok_im_start || prompt[n - 1] != tok_audio_start) {
            LOG_ERR("mtmd_helper_gen_audio: minimax_music3 expects the prompt of its tts template\n");
            return 1;
        }
        prompt.resize((size_t) n);
        if (n > max_prompt) {
            LOG_ERR("mtmd_helper_gen_audio: the prompt has %d tokens, the maximum is %d\n", n, max_prompt);
            return 1;
        }

        llama_memory_t mem = llama_get_memory(lctx);
        if (!llama_memory_seq_rm(mem, seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset the sequence\n");
            return 1;
        }
        use_cfg = cfg_scale != 1.0f;
        if (use_cfg) {
            // the uncond sequence lives half a seq space away from the cond one
            const int32_t n_seq_max = (int32_t) llama_n_seq_max(lctx);
            seq_uncond = (llama_seq_id) (n_seq_max / 2 + seq_id);
            if (!llama_model_classifier_free_guidance(model) || seq_id >= n_seq_max / 2) {
                LOG_ERR("mtmd_helper_gen_audio: cfg needs a paired sequence (n_seq_max = %d, seq_id = %d), reconvert the model or use cfg_scale = 1\n", n_seq_max, seq_id);
                return 1;
            }
            if (!llama_memory_seq_rm(mem, seq_uncond, 0, -1)) {
                LOG_ERR("mtmd_helper_gen_audio: cannot reset the cfg sequence\n");
                return 1;
            }
            // the uncond prompt keeps <|im_start|> and the last 2 tokens, the rest is <|audio_cfg|>
            prompt_uncond = prompt;
            std::fill(prompt_uncond.begin() + 1, prompt_uncond.end() - 2, tok_audio_cfg);
        }
        if (n_pos_needed((llama_pos) n + 1) > (int64_t) llama_n_ctx_seq(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: the prompt does not fit in the context\n");
            return 1;
        }
        return 0;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        const int32_t n_prompt = (int32_t) prompt.size();
        if (prompt_pos < n_prompt) {
            const int32_t n = std::min(n_batch, n_prompt - prompt_pos);
            llama_pos p = prompt_pos;
            if (!decode_tokens(prompt.data() + prompt_pos, n, seq_id, p)) {
                return -1;
            }
            prompt_pos += n;
            if (prompt_pos == n_prompt) {
                save_outputs(0, -1);
            }
        } else if (use_cfg && uprompt_pos < n_prompt) {
            const int32_t n = std::min(n_batch, n_prompt - uprompt_pos);
            llama_pos p = uprompt_pos;
            if (!decode_tokens(prompt_uncond.data() + uprompt_pos, n, seq_uncond, p)) {
                return -1;
            }
            uprompt_pos += n;
            if (uprompt_pos == n_prompt) {
                save_outputs(1, -1);
            }
        }
        pos = n_prompt;
        const int32_t n_left = (n_prompt - prompt_pos) + (use_cfg ? n_prompt - uprompt_pos : 0);
        return n_left;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        GGML_UNUSED(sampled);
        GGML_UNUSED(h_state_in);
        *h_state_out = nullptr;
        *out_stop    = false;

        // the first frame only moves the backbone past <|audio_start|>, its condition row is dropped like the reference
        const size_t n_rows = n_frames();
        while (!done && n_frames() == n_rows) {
            if (!gen_frame()) {
                return 1;
            }
        }
        if (n_frames() == n_rows) {
            *out_stop = true;
            return 0;
        }
        *h_state_out = h_rows.data();
        *out_stop    = done;

        // a window is final once a frame past it exists, see MiniMaxMusic3PrepareChunksStep of the reference
        while (n_frames() > window_start(n_win_done) + win_frames) {
            if (!run_window(false)) {
                return 1;
            }
        }
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;
        const uint16_t n_ch = (uint16_t) info.n_channels;

        if (!stream) {
            if (flush() != 0) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) (audio_pcm.size() / n_ch);
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate, n_ch)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) (n_new / n_ch);
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate, n_ch);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        if (decoded) {
            return 0;
        }
        if (n_frames() == 0) {
            LOG_ERR("mtmd_helper_gen_audio: minimax_music3 stopped before the first frame\n");
            return 1;
        }
        done = true;
        // the windows start every win_hop frames before n_frames - win_hop, the last one ends at n_frames
        while (n_win_done == 0 || window_start(n_win_done) + win_hop < n_frames()) {
            const bool last = window_start(n_win_done + 1) + win_hop >= n_frames();
            if (!run_window(last)) {
                return 1;
            }
            if (last) {
                break;
            }
        }
        decoded = true;
        return 0;
    }

private:
    // token ids of the checkpoint, see encoders.py of the reference
    static constexpr llama_token tok_im_start    = 151644;
    static constexpr llama_token tok_audio_cfg   = 151654;
    static constexpr llama_token tok_audio_start = 151669;
    static constexpr llama_token tok_audio_end   = 151670;
    static constexpr llama_token tok_code0       = 151675;
    static constexpr int32_t     n_semantic      = 16384;
    static constexpr int32_t     max_prompt      = 5000;
    static constexpr size_t      max_audio_frames = 9000;
    static constexpr int32_t     top_k           = 50;

    // windows of the flow matching and their crop, see before_denoise.py and decoders.py of the reference
    static constexpr size_t win_frames = 200; // see mtmd_graph_music3_gen::n_win_frames_max
    static constexpr size_t win_hop    = 100;
    static constexpr size_t crop_left  = 86;       // latent frames
    static constexpr size_t crop_right = 344 - 86; // latent frames
    static constexpr size_t hop_samples = 512;     // samples per latent frame

    // with guidance, both sequences share the unified KV cache
    int64_t n_pos_needed(llama_pos n) const {
        return use_cfg ? 2 * (int64_t) n : (int64_t) n;
    }

    size_t n_frames() const {
        return n_rows_dropped + cond_rows.size() / (size_t) n_embd;
    }

    static size_t window_start(size_t k) {
        return k * win_hop;
    }

    bool decode_tokens(const llama_token * toks, int32_t n, llama_seq_id seq, llama_pos & p) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), toks, n, p, seq)) {
            return false;
        }
        llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        p += n;
        return true;
    }

    // the context outputs belong to the last decode of any sequence (server slots), keep ours right away
    // only the window that sample() reads: <|audio_end|> and the semantic codes
    void save_outputs(int row, int32_t idx) {
        auto & lg = row == 0 ? logits_cond : logits_uncond;
        const float * l = llama_get_logits_ith(lctx, idx);
        lg.assign(l + tok_audio_end, l + tok_code0 + n_semantic);
        const float * h = llama_get_embeddings_ith(lctx, idx);
        h_rows.resize((size_t) (use_cfg ? 2 : 1) * n_embd);
        std::copy(h, h + n_embd, h_rows.begin() + (size_t) row * n_embd);
    }

    // feeds the next backbone input row to both sequences
    bool decode_embd(const float * embd) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        const int n_seq = use_cfg ? 2 : 1;
        const llama_seq_id seqs[2] = { seq_id, seq_uncond };
        for (int i = 0; i < n_seq; i++) {
            const llama_embd row = { embd, 1, (size_t) n_embd };
            const int32_t idx = llama_batch_ext_add_embd(batch.get(), seqs[i], row);
            if (idx < 0) {
                LOG_ERR("mtmd_helper_gen_audio: failed to add a row to the batch (error %d)\n", idx);
                return false;
            }
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        pos++;
        for (int i = 0; i < n_seq; i++) {
            save_outputs(i, i);
        }
        return true;
    }

    // semantic code or <|audio_end|>: guidance on the top-k of the cond logits, then top-k sampling, see SemanticGenerationStep
    llama_token sample() {
        const size_t n = logits_cond.size();
        std::vector<std::pair<float, size_t>> cand;
        cand.reserve(n);
        for (size_t i = 0; i < n; i++) {
            const llama_token t = tok_audio_end + (llama_token) i;
            if (t == tok_audio_end || t >= tok_code0) {
                cand.emplace_back(logits_cond[i], i);
            }
        }
        const size_t k = std::min(cand.size(), (size_t) top_k);
        std::nth_element(cand.begin(), cand.begin() + (k - 1), cand.end(), std::greater<std::pair<float, size_t>>());
        const float thr = cand[k - 1].first;

        std::vector<std::pair<float, size_t>> guided;
        for (const auto & c : cand) {
            if (c.first >= thr) {
                const float u = use_cfg ? logits_uncond[c.second] : c.first;
                guided.emplace_back(u + (c.first - u) * cfg_scale, c.second);
            }
        }
        std::sort(guided.begin(), guided.end(), std::greater<std::pair<float, size_t>>());
        if (temp <= 0.0f) {
            return tok_audio_end + (llama_token) guided[0].second;
        }
        // values below the k-th one are masked, ties stay
        const float gthr = guided[std::min(guided.size(), (size_t) top_k) - 1].first;
        std::vector<double> p;
        double sum = 0.0;
        for (const auto & g : guided) {
            if (g.first < gthr) {
                break;
            }
            p.push_back(std::exp((double) (g.first - guided[0].first) / temp));
            sum += p.back();
        }
        double u = std::uniform_real_distribution<double>(0.0, sum)(rng);
        for (size_t i = 0; i < p.size(); i++) {
            u -= p[i];
            if (u <= 0.0) {
                return tok_audio_end + (llama_token) guided[i].second;
            }
        }
        return tok_audio_end + (llama_token) guided[p.size() - 1].second;
    }

    // one frame: semantic code, depth decoder, condition row, then the next backbone input
    bool gen_frame() {
        const llama_token tok = sample();
        if (tok == tok_audio_end) {
            done = true;
            return true;
        }

        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type      = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.code0     = tok - tok_code0;
        inp.feats     = h_rows.data();
        inp.n_feats   = h_rows.size();
        inp.cfg_scale = use_cfg ? cfg_scale : 1.0f;
        inp.temp      = temp;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || out.n_feats != (size_t) n_embd) {
            LOG_ERR("mtmd_helper_gen_audio: depth decoder failed\n");
            return false;
        }
        if (n_gen++ > 0) {
            cond_rows.insert(cond_rows.end(), out.feats, out.feats + out.n_feats);
            if (n_frames() >= max_audio_frames) {
                done = true;
                return true;
            }
        }
        if (n_pos_needed(pos + 1) > (int64_t) llama_n_ctx_seq(lctx)) {
            LOG_WRN("mtmd_helper_gen_audio: the context is full, the song ends at %zu frames\n", n_frames());
            done = true;
            return true;
        }
        return decode_embd(out.embd);
    }

    // flow matching and vocoder of one window, then the crop of the reference
    bool run_window(bool last) {
        const size_t s = window_start(n_win_done);
        const size_t e = std::min(s + win_frames, n_frames());
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.feats   = cond_rows.data() + (s - n_rows_dropped) * n_embd;
        inp.n_feats = (e - s) * n_embd;
        inp.n_steps = flow_steps;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: flow matching failed\n");
            return false;
        }
        const size_t n_ch  = (size_t) info.n_channels;
        const size_t n     = out.n_samples / n_ch;
        const size_t left  = n_win_done == 0 ? 0 : crop_left * hop_samples;
        const size_t right = last ? 0 : crop_right * hop_samples;
        if (n < left + right) {
            LOG_ERR("mtmd_helper_gen_audio: window is too short\n");
            return false;
        }
        audio_pcm.insert(audio_pcm.end(), out.audio + left * n_ch, out.audio + (n - right) * n_ch);
        n_win_done++;
        // the rows before the next window are not needed anymore
        const size_t n_drop = std::min(window_start(n_win_done), n_frames()) - n_rows_dropped;
        cond_rows.erase(cond_rows.begin(), cond_rows.begin() + n_drop * n_embd);
        n_rows_dropped += n_drop;
        return true;
    }

    llama_seq_id seq_id     = 0;
    llama_seq_id seq_uncond = 0;
    bool  use_cfg    = false;
    float cfg_scale  = 1.0f;
    float temp       = 1.0f;
    int32_t flow_steps = 0; // 0 = the model default
    llama_pos pos = 0;
    std::vector<llama_token> prompt;
    std::vector<llama_token> prompt_uncond;
    int32_t prompt_pos  = 0;
    int32_t uprompt_pos = 0;
    std::vector<float> logits_cond;   // see save_outputs()
    std::vector<float> logits_uncond;
    std::vector<float> h_rows;        // backbone hidden of the cond, then uncond sequence
    size_t n_gen = 0;                 // frames sampled, the first one included
    std::vector<float> cond_rows;     // one condition row per frame, from frame n_rows_dropped
    size_t n_rows_dropped = 0;
    size_t n_win_done = 0;
    bool done    = false;
    bool decoded = false;
    std::mt19937 rng;

    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream = false;
    std::vector<float> audio_pcm; // interleaved
    std::vector<char>  out_buf;
    size_t pcm_sent        = 0;
    bool   wav_header_sent = false;
};

// ACE-Music V1 Flash: the backbone writes a plan, an optional ABC score, then music tokens (25 per second); the DiT
// and decoder in mtmd turn the music tokens into 48 kHz stereo window by window, see acemusic/lm/stages.py,
// acemusic/lm/contract.py and acemusic/lm/conditions.py of the reference
// the prompt is "[Tags]\n<caption>\n[Lyrics]\n<lyrics>" (as MCP music sends it) or a caption alone (an instrumental)
// step_prompt() runs the text stages, step_gen() makes one music token, so a frame is 1/25 s of the song
class ace_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    ace_gen_audio_pipeline(llama_context * lctx, mtmd_context * mctx) : mtmd_gen_audio_pipeline(lctx, mctx) {
        tok_music0 = single_token("<|00000|>");
        tok_music1 = single_token("<|32767|>");
        tok_think  = single_token("</think>");
        tok_im_end = single_token("<|im_end|>");
        tok_eot    = single_token("<|endoftext|>");
    }

    bool supports_flow_steps() const override { return true; }
    // the pipeline samples every stage with its own rule
    bool uses_sampled() const override { return false; }
    // step_gen() stops at the length of the plan or the caller's limit
    int32_t max_frames() const override { return 0; }

    bool check_context() const override {
        if (tok_music0 == LLAMA_TOKEN_NULL || tok_music1 - tok_music0 + 1 != n_music_vocab || tok_think == LLAMA_TOKEN_NULL ||
            tok_im_end == LLAMA_TOKEN_NULL || tok_eot == LLAMA_TOKEN_NULL || tok_eot >= tok_music0) {
            LOG_ERR("mtmd_helper_gen_audio: the vocab of the backbone has no ace_music tokens\n");
            return false;
        }
        return true;
    }

    void reset() override {
        seq_id = 0;
        seed = 0;
        caption.clear();
        lyrics.clear();
        chat.clear();
        user.clear();
        max_seconds = max_song_seconds;
        music_temp = -1.0f;
        music_top_k = 0;
        music_top_p = 0.0f;
        flow_steps = 0;
        decoded.clear();
        pending.clear();
        n_prefilled = 0;
        stage = STAGE_PLAN;
        stage_ids.clear();
        stage_text.clear();
        attempt = 0;
        next_tok = LLAMA_TOKEN_NULL;
        plan.clear();
        music_limit = 0;
        n_music = 0;
        music_done = false;
        closed = false;
        failed = false;
        t_stage = 0;
        audio_pcm.clear();
        out_buf.clear();
        stream = false;
        pcm_sent = 0;
        wav_header_sent = false;
        gen_state.reset();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id     = inp->seq_id;
        out_type   = inp->out_type;
        stream     = inp->stream;
        music_temp = inp->temp;
        music_top_k = inp->top_k;
        music_top_p = inp->top_p;
        flow_steps = inp->flow_steps;
        // one seed for every stage and the DiT noise, so a fixed seed always gives the same song
        seed = inp->seed == UINT32_MAX ? std::random_device{}() & 0x7fffffff : inp->seed;
        if (!init_gen_state((uint32_t) seed)) {
            return 1;
        }
        if (inp->n_frames_max > 0) {
            max_seconds = std::min(max_seconds, inp->n_frames_max / (double) frame_rate);
        }

        split_prompt(std::string(inp->prompt, inp->prompt_len), caption, lyrics);
        if (caption.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: ace_music needs a caption (\"[Tags]\\n<caption>\\n[Lyrics]\\n<lyrics>\")\n");
            return 1;
        }
        user = user_prompt(caption, lyrics);
        chat = chat_prompt(user, true);

        llama_memory_t mem = llama_get_memory(lctx);
        if (!llama_memory_seq_rm(mem, seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset the sequence\n");
            return 1;
        }
        begin_stage(STAGE_PLAN, chat);
        if ((int64_t) pending.size() + plan_limit > (int64_t) llama_n_ctx_seq(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: the prompt does not fit in the context\n");
            return 1;
        }
        return 0;
    }

    // the plan and the score: a token per call once the stage prompt is in
    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        if (failed) {
            return -1;
        }
        if (n_prefilled < pending.size()) {
            const int32_t n = (int32_t) std::min((size_t) n_batch, pending.size() - n_prefilled);
            const bool last = n_prefilled + n == pending.size();
            if (!decode_tokens(pending.data() + n_prefilled, n, last, last && stage == STAGE_MUSIC)) {
                return -1;
            }
            n_prefilled += n;
            if (!last) {
                return 1;
            }
            next_tok = sample_token(llama_get_logits_ith(lctx, -1));
            // the music tokens are the frames of step_gen()
            return stage == STAGE_MUSIC ? 0 : 1;
        }
        if (!step_text()) {
            failed = true;
            return -1;
        }
        return 1;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        GGML_UNUSED(sampled);
        GGML_UNUSED(h_state_in);
        *h_state_out = nullptr;
        *out_stop    = false;
        if (music_done) {
            *out_stop = true;
            return 0;
        }
        const llama_token tok = next_tok;
        if (tok < tok_music0 || tok > tok_music1) {
            // an end token
            music_done = true;
            log_stage("music", "end token");
            *out_stop = true;
            return n_music > 0 ? 0 : 1;
        }
        stage_ids.push_back(tok);
        n_music++;
        if (!feed_music(tok - tok_music0)) {
            return 1;
        }
        *h_state_out = h_dummy();
        if (n_music >= music_limit || decoded.size() + 2 > (size_t) llama_n_ctx_seq(lctx)) {
            music_done = true;
            log_stage("music", n_music >= music_limit ? "length" : "context full");
            *out_stop = true;
            return 0;
        }
        if (!decode_tokens(&tok, 1, true)) {
            return 1;
        }
        next_tok = sample_token(llama_get_logits_ith(lctx, -1));
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;
        const uint16_t n_ch = (uint16_t) info.n_channels;

        if (!stream) {
            if (flush() != 0) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) (audio_pcm.size() / n_ch);
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate, n_ch)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) (n_new / n_ch);
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate, n_ch);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    // the song ends here: the last windows and the rest of the crossfade
    int32_t flush() override {
        if (closed) {
            return 0;
        }
        if (n_music == 0) {
            LOG_ERR("mtmd_helper_gen_audio: ace_music stopped before the first music token\n");
            return 1;
        }
        closed = true;
        return feed_music(-1) ? 0 : 1;
    }

private:
    enum stage_type { STAGE_PLAN, STAGE_ABC, STAGE_MUSIC };

    // sampling of each stage, see SAMPLING_DEFAULTS in acemusic/options.py of the reference
    struct stage_recipe {
        double temp;
        int    top_k;
        double top_p;
        double penalty; // a logit among the last `window` tokens of the stage is divided (> 0) or multiplied (< 0) by it per occurrence
        int    window;
    };
    static constexpr stage_recipe recipes[3] = {
        { 1.0, 30,  0.9,  1.0,   0   },
        { 0.7, 30,  0.9,  1.005, 100 },
        { 1.0, 100, 0.95, 1.2,   50  },
    };

    static constexpr int32_t n_music_vocab    = 32768;
    static constexpr int32_t frame_rate       = 25;
    static constexpr int32_t plan_limit       = 1024;
    static constexpr int32_t abc_limit        = 8192;
    static constexpr double  max_song_seconds = 600.0;
    static constexpr double  min_plan_seconds = 30.0; // the floor of a length the model plans itself
    static constexpr int32_t max_attempts     = 5;    // plans that do not parse are written again with the next seed
    static constexpr uint64_t retry_stride    = 1000003;
    static constexpr int32_t n_cap_max        = 512;  // DiT condition tokens, see format_condition()
    static constexpr int32_t n_lyr_max        = 2048;

    llama_token single_token(const char * text) const {
        llama_token buf[4];
        const int32_t n = llama_tokenize(vocab, text, (int32_t) strlen(text), buf, 4, false, true);
        return n == 1 ? buf[0] : LLAMA_TOKEN_NULL;
    }

    std::vector<llama_token> tokenize(const std::string & text) const {
        std::vector<llama_token> out(text.size() + 16);
        int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, true);
        if (n < 0) {
            out.resize((size_t) -n);
            n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, true);
        }
        out.resize((size_t) std::max(n, 0));
        return out;
    }

    std::string piece(llama_token tok) const {
        char buf[256];
        const int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        return n > 0 ? std::string(buf, (size_t) n) : std::string();
    }

    const float * h_dummy() {
        h_zero.resize((size_t) n_embd, 0.0f);
        return h_zero.data();
    }

    static std::string trim(const std::string & s) {
        size_t b = 0, e = s.size();
        while (b < e && isspace((unsigned char) s[b])) {
            b++;
        }
        while (e > b && isspace((unsigned char) s[e - 1])) {
            e--;
        }
        return s.substr(b, e - b);
    }

    static std::string lower(std::string s) {
        for (auto & c : s) {
            c = (char) tolower((unsigned char) c);
        }
        return s;
    }

    // the first n code points
    static std::string utf8_prefix(const std::string & s, size_t n) {
        size_t i = 0, count = 0;
        while (i < s.size() && count < n) {
            const unsigned char c = (unsigned char) s[i];
            i += c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
            count++;
        }
        return s.substr(0, std::min(i, s.size()));
    }

    static void split_prompt(const std::string & text, std::string & cap, std::string & lyr) {
        const size_t t = text.find("[Tags]");
        const size_t l = text.find("[Lyrics]");
        if (t == std::string::npos || l == std::string::npos || l < t) {
            cap = trim(text);
            lyr.clear();
            return;
        }
        cap = trim(text.substr(t + 6, l - t - 6));
        lyr = trim(text.substr(l + 8));
    }

    // a line of section tags only, such as "[verse]" or "[00:12][chorus]"
    static bool is_tag_line(const std::string & line) {
        size_t i = 0;
        bool any = false;
        while (i < line.size()) {
            if (isspace((unsigned char) line[i])) {
                i++;
                continue;
            }
            if (line[i] != '[') {
                return false;
            }
            const size_t e = line.find(']', i + 1);
            if (e == std::string::npos || e == i + 1) {
                return false;
            }
            any = true;
            i = e + 1;
        }
        return any;
    }

    // see prepare_user_prompt() and is_instrumental_lyric() of the reference
    static std::string user_prompt(const std::string & cap, const std::string & lyr) {
        std::string norm;
        bool instrumental = true;
        size_t start = 0;
        while (start <= lyr.size()) {
            size_t end = lyr.find('\n', start);
            if (end == std::string::npos) {
                end = lyr.size();
            }
            const std::string line = trim(lyr.substr(start, end - start));
            if (!norm.empty() || start > 0) {
                norm += "\n";
            }
            norm += line;
            if (!line.empty() && !is_tag_line(line)) {
                instrumental = false;
            }
            start = end + 1;
        }
        if (instrumental) {
            norm = "[Instrumental]";
        }
        return utf8_prefix("# Caption\n" + cap + "\n\n# Lyric\n" + norm + "\n", 4096);
    }

    static std::string chat_prompt(const std::string & usr, bool use_abc) {
        return "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
               "<|im_start|>user\n" + usr + "\n\n# Reference\nnone\nuse_abc: " + (use_abc ? "true" : "false") + "<|im_end|>\n"
               "<|im_start|>assistant\n";
    }

    // the prompt of a stage: what extends the decoded tokens is decoded, anything else starts the sequence over
    // (the recurrent layers cannot roll back)
    void begin_stage(stage_type s, const std::string & prefix) {
        std::vector<llama_token> full = tokenize(prefix);
        const bool extends = full.size() > decoded.size() && std::equal(decoded.begin(), decoded.end(), full.begin());
        if (!extends) {
            llama_memory_seq_rm(llama_get_memory(lctx), seq_id, 0, -1);
            decoded.clear();
        }
        pending.assign(full.begin() + (ptrdiff_t) decoded.size(), full.end());
        n_prefilled = 0;
        stage = s;
        stage_ids.clear();
        stage_text.clear();
        next_tok = LLAMA_TOKEN_NULL;
        const uint64_t stage_seed = s == STAGE_PLAN ? seed + (uint64_t) attempt * retry_stride : seed + (s == STAGE_MUSIC ? 1 : 0);
        rng.seed(stage_seed);
        t_stage = ggml_time_us();
    }

    // the server turns the embeddings on for a TTS slot, which makes every token of a batch an output row:
    // a prompt chunk decodes without them, single tokens keep them (a switch costs a graph reserve);
    // embd: the server reads the embeddings of the last token after the last prompt step
    bool decode_tokens(const llama_token * toks, int32_t n, bool logits, bool embd = false) {
        if (embd && n > 1) {
            return decode_tokens(toks, n - 1, false) && decode_tokens(toks + n - 1, 1, logits);
        }
        const bool embd_off = n > 1 || !logits;
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), toks, n, (llama_pos) decoded.size(), seq_id)) {
            return false;
        }
        if (logits) {
            llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        }
        if (embd_off) {
            llama_set_embeddings(lctx, false);
        }
        const bool ok = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        if (embd_off) {
            llama_set_embeddings(lctx, true);
        }
        if (!ok) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        decoded.insert(decoded.end(), toks, toks + n);
        return true;
    }

    // the stage's distribution and one draw, see distribution() in acemusic-lm.cpp of the reference:
    // its vocabulary (the music stage: the music tokens and the end tokens; the plan: all but the music tokens;
    // the score: text only), the window penalty, then temperature, top-k and top-p
    llama_token sample_token(const float * logits) {
        stage_recipe r = recipes[stage];
        // the request's temperature, top-k and top-p apply to the music tokens
        if (stage == STAGE_MUSIC) {
            r.temp  = music_temp >= 0.0f ? music_temp : r.temp;
            r.top_k = music_top_k > 0 ? music_top_k : r.top_k;
            r.top_p = music_top_p > 0.0f ? music_top_p : r.top_p;
        }
        std::vector<std::pair<llama_token, float>> penalized;
        if (r.window > 0 && r.penalty != 1.0) {
            const size_t from = stage_ids.size() > (size_t) r.window ? stage_ids.size() - r.window : 0;
            for (size_t i = from; i < stage_ids.size(); i++) {
                const llama_token id = stage_ids[i];
                if (std::find_if(penalized.begin(), penalized.end(), [&](const auto & e) { return e.first == id; }) != penalized.end()) {
                    continue;
                }
                const double factor = std::pow(r.penalty, (double) std::count(stage_ids.begin() + (ptrdiff_t) from, stage_ids.end(), id));
                penalized.emplace_back(id, (float) (logits[id] < 0 ? logits[id] * factor : logits[id] / factor));
            }
        }
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const size_t  top_k   = (size_t) (r.top_k > 0 ? r.top_k : n_vocab);
        std::vector<std::pair<float, llama_token>> heap;
        heap.reserve(top_k + 1);
        auto offer = [&](llama_token id) {
            float value = logits[id];
            if (heap.size() == top_k && value <= heap.front().first) {
                return;
            }
            for (const auto & e : penalized) {
                if (e.first == id) {
                    value = e.second;
                }
            }
            if (heap.size() < top_k) {
                heap.emplace_back(value, id);
                std::push_heap(heap.begin(), heap.end(), std::greater<>());
            } else if (value > heap.front().first) {
                std::pop_heap(heap.begin(), heap.end(), std::greater<>());
                heap.back() = { value, id };
                std::push_heap(heap.begin(), heap.end(), std::greater<>());
            }
        };
        if (stage == STAGE_MUSIC) {
            for (llama_token id = tok_music0; id <= tok_music1; id++) {
                offer(id);
            }
            offer(tok_eot);
            offer(tok_im_end);
        } else {
            const llama_token blocked = stage == STAGE_PLAN ? tok_music0 : tok_eot;
            for (llama_token id = 0; id < blocked; id++) {
                offer(id);
            }
            for (llama_token id = tok_music1 + 1; id < n_vocab; id++) {
                offer(id);
            }
        }
        std::sort(heap.begin(), heap.end(), std::greater<>());
        if (r.temp <= 0.0) {
            return heap[0].second;
        }
        std::vector<double> p(heap.size());
        double total = 0.0;
        for (size_t i = 0; i < heap.size(); i++) {
            p[i] = std::exp(((double) heap[i].first - heap[0].first) / r.temp);
            total += p[i];
        }
        // top-p: the smallest set of most likely tokens whose probability reaches top_p
        double kept = 0.0;
        size_t size = 0;
        while (size < p.size() && kept < r.top_p * total) {
            kept += p[size++];
        }
        double point = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * kept;
        for (size_t i = 0; i < size; i++) {
            point -= p[i];
            if (point < 0) {
                return heap[i].second;
            }
        }
        return heap[size - 1].second;
    }

    void log_stage(const char * name, const char * reason) const {
        const double s = (ggml_time_us() - t_stage) / 1e6;
        LOG_INF("mtmd_helper_gen_audio: ace_music %s stage ended (%s): %zu tokens in %.2f s\n", name, reason, stage_ids.size(), s);
    }

    // one token of a text stage
    bool step_text() {
        const llama_token tok = next_tok;
        const bool stop = tok == tok_eot || tok == tok_im_end || (stage == STAGE_PLAN && tok == tok_think);
        if (stage == STAGE_PLAN && tok == tok_think) {
            stage_ids.push_back(tok);
            stage_text += piece(tok);
        }
        if (stop) {
            return end_stage(false);
        }
        stage_ids.push_back(tok);
        stage_text += piece(tok);
        if (stage == STAGE_ABC && stage_text.find("</abc>") != std::string::npos) {
            stage_text.resize(stage_text.find("</abc>") + 6);
            return end_stage(true);
        }
        const int32_t limit = stage == STAGE_PLAN ? plan_limit : abc_limit;
        if ((int32_t) stage_ids.size() >= limit || decoded.size() + 2 > (size_t) llama_n_ctx_seq(lctx)) {
            return end_stage(false);
        }
        if (!decode_tokens(&tok, 1, true)) {
            return false;
        }
        next_tok = sample_token(llama_get_logits_ith(lctx, -1));
        return true;
    }

    bool end_stage(bool marker) {
        if (stage == STAGE_PLAN) {
            log_stage("plan", next_tok == tok_think ? "</think>" : "no </think>");
            return end_plan();
        }
        // the score: complete bars are kept when it was not closed, see run_stages() of the reference
        log_stage("abc", marker ? "</abc>" : "not closed");
        std::string score = stage_text;
        if (!marker) {
            const std::string complete = completed_abc_prefix(score);
            if (complete.empty()) {
                LOG_WRN("mtmd_helper_gen_audio: ace_music score has no complete bar, the music follows the plan alone\n");
                begin_stage(STAGE_MUSIC, chat_prompt(user, false) + plan + "\n\n");
                return true;
            }
            LOG_WRN("mtmd_helper_gen_audio: ace_music score was not closed, its complete bars are kept\n");
            score = complete + "\n</abc>";
        }
        begin_stage(STAGE_MUSIC, chat + plan + "\n<abc>\n" + score + "\n\n");
        return true;
    }

    // a plan that does not parse is written again with the next seed
    bool retry_plan(const char * why) {
        if (++attempt >= max_attempts) {
            LOG_ERR("mtmd_helper_gen_audio: ace_music plan failed %d times (%s)\n", attempt, why);
            return false;
        }
        LOG_WRN("mtmd_helper_gen_audio: ace_music plan %s, writing it again (attempt %d)\n", why, attempt + 1);
        begin_stage(STAGE_PLAN, chat);
        return true;
    }

    bool end_plan() {
        const size_t close = stage_text.find("</think>");
        if (close == std::string::npos) {
            return retry_plan("was not closed");
        }
        plan = stage_text.substr(0, close + 8);
        std::map<std::string, std::string> meta;
        if (!parse_plan(plan, meta)) {
            return retry_plan("is not a mapping");
        }
        double planned = 0.0;
        if (!meta.count("duration") || !parse_number(meta["duration"], planned)) {
            return retry_plan("has no duration");
        }
        // the context also holds the plan, the score and the music tokens
        const int64_t room = (int64_t) llama_n_ctx_seq(lctx) - (int64_t) decoded.size() - 64 - abc_limit;
        const double maximum = std::min(max_seconds, (double) room / frame_rate);
        if (maximum * frame_rate < 2) {
            LOG_ERR("mtmd_helper_gen_audio: the context has no room for the music tokens\n");
            return false;
        }
        double duration = std::max(min_plan_seconds, std::min(planned, max_song_seconds));
        duration = std::min(duration, maximum);
        if (duration != planned) {
            // a plan longer than the song may be is shortened to the maximum
            char buf[64];
            snprintf(buf, sizeof(buf), "%.15g", duration);
            replace_plan_field(plan, "duration", buf);
        }
        music_limit = (int64_t) std::floor(maximum * frame_rate);
        LOG_INF("mtmd_helper_gen_audio: ace_music plan:\n%s\n", plan.c_str());

        // the DiT condition, see format_condition() of the reference
        const auto get = [&](const char * key) { return meta.count(key) ? meta[key] : std::string(); };
        std::string cap = get("caption");
        if (cap.empty() || lower(cap) == "n/a" || lower(cap) == "none" || lower(cap) == "null") {
            cap = caption;
        }
        std::string ts = meta_text(get("timesignature"));
        if (ts != "N/A") {
            const size_t p = ts.find("time signature");
            if (p != std::string::npos) {
                ts.erase(p, 14);
            }
            ts = trim(ts);
            if (ts.empty()) {
                ts = "N/A";
            }
        }
        const std::string cap_text = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n" + cap +
            "\n\n# Metas\n- bpm: " + meta_text(get("bpm")) + "\n- timesignature: " + ts + "\n- keyscale: " + meta_text(get("keyscale")) +
            "\n- duration: " + std::to_string((int64_t) std::ceil(duration)) + " seconds\n<|endoftext|>\n";
        const std::string lyr_text = "# Languages\n" + dit_language(get("language")) + "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n";
        std::vector<llama_token> cap_ids = tokenize(cap_text);
        std::vector<llama_token> lyr_ids = tokenize(lyr_text);
        cap_ids.resize(std::min(cap_ids.size(), (size_t) n_cap_max));
        lyr_ids.resize(std::min(lyr_ids.size(), (size_t) n_lyr_max));
        std::vector<int32_t> codes(cap_ids.begin(), cap_ids.end());
        codes.insert(codes.end(), lyr_ids.begin(), lyr_ids.end());
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.codes   = codes.data();
        inp.n_codes = codes.size();
        inp.code0   = (int32_t) cap_ids.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: ace_music condition failed\n");
            return false;
        }

        begin_stage(STAGE_ABC, chat + plan + "\n<abc>\n");
        return true;
    }

    // the plan is a YAML mapping of plain scalars, a long caption folded over indented lines
    static bool parse_plan(const std::string & text, std::map<std::string, std::string> & meta) {
        const size_t b = text.find("<think>");
        const size_t e = text.find("</think>");
        const std::string body = text.substr(b == std::string::npos ? 0 : b + 7, e - (b == std::string::npos ? 0 : b + 7));
        std::string key;
        size_t start = 0;
        while (start < body.size()) {
            size_t end = body.find('\n', start);
            if (end == std::string::npos) {
                end = body.size();
            }
            const std::string line = body.substr(start, end - start);
            start = end + 1;
            if (trim(line).empty()) {
                continue;
            }
            if (!isspace((unsigned char) line[0])) {
                const size_t colon = line.find(':');
                if (colon == std::string::npos || colon == 0) {
                    return false;
                }
                key = line.substr(0, colon);
                for (char c : key) {
                    if (!isalnum((unsigned char) c) && c != '_') {
                        return false;
                    }
                }
                meta[key] = trim(line.substr(colon + 1));
            } else if (!key.empty()) {
                meta[key] += (meta[key].empty() ? "" : " ") + trim(line);
            } else {
                return false;
            }
        }
        for (auto & kv : meta) {
            std::string & v = kv.second;
            if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) {
                v = v.substr(1, v.size() - 2);
            }
            if (v == "~" || v == "null" || v == "N/A") {
                v.clear();
            }
        }
        return !meta.empty();
    }

    static bool parse_number(const std::string & s, double & out) {
        if (s.empty()) {
            return false;
        }
        char * end = nullptr;
        out = strtod(s.c_str(), &end);
        return end && *end == '\0' && std::isfinite(out);
    }

    // changes only the value of one top-level field of the plan
    static void replace_plan_field(std::string & text, const std::string & key, const std::string & value) {
        const std::string tag = "\n" + key + ":";
        const size_t p = text.find(tag);
        if (p == std::string::npos) {
            const size_t e = text.find("</think>");
            text.insert(e, key + ": " + value + "\n");
            return;
        }
        size_t v = p + tag.size();
        while (v < text.size() && text[v] == ' ') {
            v++;
        }
        const size_t eol = text.find('\n', v);
        text.replace(v, eol - v, value);
    }

    static std::string meta_text(const std::string & v) {
        const std::string t = trim(v);
        return t.empty() || t == "-1" || t == "None" || t == "none" || t == "null" || t == "N/A" ? "N/A" : t;
    }

    // always one language code: "zxx" for an instrumental, else the plan's first one
    // (the reference identifies the lyrics' language when the plan has none; this takes "en")
    std::string dit_language(const std::string & planned) const {
        std::string words;
        int depth = 0;
        for (char c : lyrics) {
            if (c == '[') {
                depth++;
            } else if (c == ']' && depth > 0) {
                depth--;
            } else if (depth == 0) {
                words += c;
            }
        }
        if (trim(words).empty()) {
            return "zxx";
        }
        std::string first = trim(planned.substr(0, planned.find(',')));
        if (!first.empty() && first != "unknown" && first != "und" && first != "zxx" && first != "None" && first != "none" &&
            first != "null" && first != "N/A") {
            return first;
        }
        LOG_WRN("mtmd_helper_gen_audio: ace_music plan names no vocal language, the DiT gets \"en\"\n");
        return "en";
    }

    // the score through its last bar line, see completed_abc_prefix() of the reference
    static std::string completed_abc_prefix(const std::string & text) {
        size_t header_end = std::string::npos;
        for (size_t p = 0; p < text.size();) {
            const size_t eol = text.find('\n', p);
            if (eol == std::string::npos) {
                break;
            }
            if (text.compare(p, 2, "K:") == 0) {
                header_end = eol + 1;
                break;
            }
            p = eol + 1;
        }
        if (header_end == std::string::npos) {
            return "";
        }
        // comments, header fields and quoted chord names can hold bar characters
        std::string notation = text.substr(header_end);
        for (size_t p = 0; p < notation.size();) {
            size_t eol = notation.find('\n', p);
            if (eol == std::string::npos) {
                eol = notation.size();
            }
            size_t q = p;
            while (q < eol && isspace((unsigned char) notation[q])) {
                q++;
            }
            if (q < eol && (notation[q] == '%' || (q + 1 < eol && isalpha((unsigned char) notation[q]) && notation[q + 1] == ':'))) {
                std::fill(notation.begin() + (ptrdiff_t) p, notation.begin() + (ptrdiff_t) eol, ' ');
            } else {
                for (size_t i = p; i < eol; i++) {
                    if (notation[i] == '"') {
                        const size_t close = notation.find('"', i + 1);
                        if (close != std::string::npos && close < eol) {
                            std::fill(notation.begin() + (ptrdiff_t) i, notation.begin() + (ptrdiff_t) close + 1, ' ');
                            i = close;
                        }
                    } else if (notation[i] == '%') {
                        std::fill(notation.begin() + (ptrdiff_t) i, notation.begin() + (ptrdiff_t) eol, ' ');
                        break;
                    }
                }
            }
            p = eol + 1;
        }
        size_t boundary = std::string::npos;
        for (size_t i = 0; i < notation.size();) {
            size_t n = 0;
            if (notation[i] == '|') {
                n = i + 1 < notation.size() && (notation[i + 1] == '|' || notation[i + 1] == ']' || notation[i + 1] == ':') ? 2 : 1;
            } else if (notation[i] == ':' && i + 1 < notation.size() && notation[i + 1] == '|') {
                n = 2;
            }
            if (n > 0) {
                boundary = i + n;
                i += n;
            } else {
                i++;
            }
        }
        if (boundary == std::string::npos) {
            return "";
        }
        bool note = false;
        for (size_t i = 0; i < boundary && !note; i++) {
            const char c = notation[i];
            note = (c >= 'A' && c <= 'G') || (c >= 'a' && c <= 'g') || c == 'z' || c == 'Z';
        }
        return note ? text.substr(0, header_end + boundary) : "";
    }

    // a music token into the DiT windows (code < 0 ends the song), the published audio into audio_pcm
    bool feed_music(int32_t code) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.codes   = code >= 0 ? &code : nullptr;
        inp.n_codes = code >= 0 ? 1 : 0;
        if (flow_steps > 0) {
            inp.n_steps = flow_steps;
        }
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: ace_music DiT window failed\n");
            return false;
        }
        if (out.n_samples > 0) {
            audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
        }
        return true;
    }

    llama_token tok_music0 = LLAMA_TOKEN_NULL; // <|00000|>
    llama_token tok_music1 = LLAMA_TOKEN_NULL; // <|32767|>
    llama_token tok_think  = LLAMA_TOKEN_NULL; // </think>
    llama_token tok_im_end = LLAMA_TOKEN_NULL;
    llama_token tok_eot    = LLAMA_TOKEN_NULL; // <|endoftext|>, the first id a score may not use

    llama_seq_id seq_id = 0;
    uint64_t    seed = 0;
    std::string caption;
    std::string lyrics;
    std::string user;
    std::string chat;
    double      max_seconds = max_song_seconds;
    float       music_temp = -1.0f; // < 0 = the stage default
    int32_t     music_top_k = 0;    // 0 = the stage default
    float       music_top_p = 0.0f; // 0 = the stage default
    int32_t     flow_steps = 0; // 0 = the model default
    std::vector<llama_token> decoded;   // the tokens of the sequence, by position
    std::vector<llama_token> pending;   // the rest of the stage prompt
    size_t      n_prefilled = 0;
    stage_type  stage = STAGE_PLAN;
    std::vector<llama_token> stage_ids; // the tokens of the stage so far
    std::string stage_text;
    int32_t     attempt = 0;
    llama_token next_tok = LLAMA_TOKEN_NULL; // sampled, not yet decoded
    std::string plan;
    int64_t     music_limit = 0;
    int64_t     n_music = 0;
    bool        music_done = false;
    bool        closed = false;
    bool        failed = false;
    int64_t     t_stage = 0;
    std::mt19937_64 rng;
    std::vector<float> h_zero;

    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream = false;
    std::vector<float> audio_pcm; // interleaved
    std::vector<char>  out_buf;
    size_t pcm_sent        = 0;
    bool   wav_header_sent = false;
};

// VoxCPM2: the backbone emits no token, mtmd turns each hidden state into a patch of AudioVAE latents
// every backbone row also goes through the residual LM inside mtmd, see mtmd_gen_code_voxcpm2()
class voxcpm2_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    // step_gen() stops at the limit of the reference, which depends on the text
    int32_t max_frames() const override { return 0; }
    bool supports_cfg() const override { return true; }
    bool supports_flow_steps() const override { return true; }

    void reset() override {
        seq_id = 0;
        pos = 0;
        rows.clear();
        voice.clear();
        prompt_pos = 0;
        n_frames = 0;
        max_len = 0;
        h_state_buf.clear();
        embd_in.clear();
        latents.clear();
        n_decoded = 0;
        gen_state.reset();
        audio_pcm.clear();
        out_buf.clear();
        pcm_sent = 0;
        wav_header_sent = false;
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id     = inp->seq_id;
        out_type   = inp->out_type;
        stream     = inp->stream;
        temp       = inp->temp;
        cfg_scale  = inp->cfg_scale;
        flow_steps = inp->flow_steps;
        if (flow_steps != 0 && (flow_steps < 2 || flow_steps > 32)) {
            LOG_ERR("mtmd_helper_gen_audio: voxcpm2 needs flow_steps in [2, 32] (0 = model default)\n");
            return 2;
        }
        if (inp->speaker_ref_text) {
            LOG_WRN("mtmd_helper_gen_audio: voxcpm2 clones the voice without its transcript, the speaker text is ignored\n");
        }
        if (!ensure_cache()) {
            return 1;
        }

        // re.sub(r"\s+", " ", text) as in VoxCPM._generate() of core.py, a leading or trailing space is kept
        std::string text;
        bool space = false;
        for (char c : std::string(inp->prompt, inp->prompt_len)) {
            const bool is_space = std::isspace((unsigned char) c);
            if (!is_space || !space) {
                text += is_space ? ' ' : c;
            }
            space = is_space;
        }
        std::vector<llama_token> ids = tokenize(text);
        if (ids.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: empty prompt\n");
            return 1;
        }
        // retry_badcase_ratio_threshold * text length + 10, capped by max_len of the reference
        max_len = std::min((int) ids.size() * 6 + 10, 4096);

        // [<|audio_prompt_start|>, voice rows, <|audio_prompt_end|>,] text, <|audio_start|>
        if (inp->speaker_ref) {
            if (!encode_speaker(inp->speaker_ref, voice)) {
                return 1;
            }
            rows.push_back({ tok_ref_start, -1 });
            for (int i = 0; i < (int) (voice.size() / n_embd); i++) {
                rows.push_back({ LLAMA_TOKEN_NULL, i });
            }
            rows.push_back({ tok_ref_end, -1 });
        }
        for (llama_token t : ids) {
            rows.push_back({ t, -1 });
        }
        rows.push_back({ tok_audio_start, -1 });

        // the residual LM reads the prompt rows, then one row per frame after the first
        max_len = std::min(max_len, n_ctx_res + 1 - (int) rows.size());
        if (max_len <= 0) {
            LOG_ERR("mtmd_helper_gen_audio: the prompt is too long for the residual LM (%d rows)\n", n_ctx_res);
            return 1;
        }
        if (rows.size() + (size_t) max_len >= llama_n_ctx_seq(lctx)) {
            LOG_WRN("mtmd_helper_gen_audio: the context may be too small for the prompt and %d frames\n", max_len);
        }
        if (!llama_memory_seq_rm(llama_get_memory(lctx), seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot reset the sequence\n");
            return 1;
        }
        return init_gen_state(inp->seed) ? 0 : 1;
    }

    // the residual LM reads every prompt row but the last, which makes the first frame
    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        const int n_prompt = (int) rows.size();
        if (prompt_pos >= n_prompt) {
            return 0;
        }
        // a batch is either text tokens or voice rows; small batches, every row outputs its hidden state
        const bool is_voice = rows[prompt_pos].voice >= 0;
        int n = 0;
        while (n < std::min(n_batch, 64) && prompt_pos + n < n_prompt && (rows[prompt_pos + n].voice >= 0) == is_voice) {
            n++;
        }

        if (is_voice) {
            decode_embd_batch batch(voice.data() + (size_t) rows[prompt_pos].voice * n_embd, n, 1, n_embd);
            batch.set_position_normal(pos, seq_id);
            std::fill(batch.logits.begin(), batch.logits.end(), 1);
            if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n)) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
                return -1;
            }
        } else {
            std::vector<llama_token> toks(n);
            for (int i = 0; i < n; i++) {
                toks[i] = rows[prompt_pos + i].tok;
            }
            llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
            if (!batch_set_tokens(batch.get(), toks.data(), n, pos, seq_id)) {
                return -1;
            }
            for (int i = 0; i < n; i++) {
                llama_batch_ext_set_output_logits(batch.get(), i, true);
            }
            if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
                return -1;
            }
        }

        // the rows go to the residual LM together, the first frame comes from the last prompt row
        const bool last = prompt_pos + n == n_prompt;
        const int  n_res = last ? n - 1 : n;
        std::vector<float> h_rows((size_t) n_res * n_embd);
        for (int i = 0; i < n_res; i++) {
            const float * h = llama_get_embeddings_ith(lctx, i);
            std::copy(h, h + n_embd, h_rows.begin() + (size_t) i * n_embd);
        }
        if (last) {
            const float * h = llama_get_embeddings_ith(lctx, n - 1);
            h_state_buf.assign(h, h + n_embd);
        }
        const float * x = is_voice ? voice.data() + (size_t) rows[prompt_pos].voice * n_embd : nullptr;
        if (n_res > 0 && !run_row(h_rows.data(), x, -1, nullptr, n_res)) {
            return -1;
        }
        pos        += n;
        prompt_pos += n;
        return n_prompt - prompt_pos;
    }

    // the hidden state of the caller is not read, the server may decode other sequences in between
    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        GGML_UNUSED(sampled);
        GGML_UNUSED(h_state_in);
        *h_state_out = nullptr;
        *out_stop    = false;
        if (n_frames >= max_len || (uint32_t) pos >= llama_n_ctx_seq(lctx)) {
            *out_stop = true;
            return 0;
        }

        mtmd_gen_out out{};
        if (!run_row(h_state_buf.data(), embd_in.empty() ? nullptr : embd_in.data(), 0, &out)) {
            return 1;
        }
        latents.insert(latents.end(), out.feats, out.feats + out.n_feats);
        n_frames++;
        *h_state_out = h_state_buf.data();

        // the frame of the stopping step is kept, see the loop of VoxCPM2Model._inference()
        if ((out.is_eos && n_frames > min_len + 1) || n_frames >= max_len) {
            *out_stop = true;
            return 0;
        }

        embd_in.assign(out.embd, out.embd + n_embd);
        decode_embd_batch batch(embd_in.data(), 1, 1, n_embd);
        batch.set_position_normal(pos, seq_id);
        batch.logits[0] = 1;
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, 1)) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return 1;
        }
        pos++;
        const float * h = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(h, h + n_embd);

        if (stream && latents.size() / n_frame - n_decoded >= stream_frames) {
            return decode_wav() ? 0 : 1;
        }
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;

        if (!stream) {
            if (flush() != 0) {
                return 1;
            }
            if (out_n_samples) {
                *out_n_samples = (int64_t) audio_pcm.size();
            }
            if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
                *out_data     = (const char *) audio_pcm.data();
                *out_data_len = audio_pcm.size() * sizeof(float);
                return 0;
            }
            out_buf.clear();
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
            *out_data     = out_buf.data();
            *out_data_len = out_buf.size();
            return 0;
        }

        // streaming: only the audio since the previous call
        const size_t n_new = audio_pcm.size() - pcm_sent;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n_new;
        }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + pcm_sent);
            *out_data_len = n_new * sizeof(float);
            pcm_sent = audio_pcm.size();
            return 0;
        }
        out_buf.clear();
        if (!wav_header_sent) {
            write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
            wav_header_sent = true;
        }
        append_wav16_pcm(out_buf, audio_pcm.data() + pcm_sent, n_new);
        pcm_sent = audio_pcm.size();
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

    int32_t flush() override {
        return decode_wav() ? 0 : 1;
    }

private:
    struct prompt_row {
        llama_token tok;   // text row
        int         voice; // row of the voice reference, -1 for a text row
    };

    bool ensure_cache() {
        if (cache_ready) {
            return true;
        }
        tok_audio_start = find_special_token(vocab, "<|audio_start|>");
        tok_ref_start   = find_special_token(vocab, "<|audio_prompt_start|>");
        tok_ref_end     = find_special_token(vocab, "<|audio_prompt_end|>");
        if (tok_audio_start == LLAMA_TOKEN_NULL || tok_ref_start == LLAMA_TOKEN_NULL || tok_ref_end == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: missing voxcpm2 audio tokens in vocab\n");
            return false;
        }

        // multi-character CJK tokens are split into single characters, see mask_multichar_chinese_tokens()
        // a token is split when its text without the SPM space (U+2581) is a CJK token of the vocab, each char maps to its plain token
        const std::string spm_space = "\xe2\x96\x81";
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        std::unordered_map<std::string, llama_token> pieces;
        for (llama_token id = 0; id < n_vocab; id++) {
            pieces.emplace(llama_vocab_get_text(vocab, id), id);
        }
        for (llama_token id = 0; id < n_vocab; id++) {
            std::string clean = llama_vocab_get_text(vocab, id);
            for (size_t i; (i = clean.find(spm_space)) != std::string::npos;) {
                clean.erase(i, spm_space.size());
            }
            if (clean.size() < 6 || !is_cjk(clean) || pieces.find(clean) == pieces.end()) {
                continue;
            }
            std::vector<llama_token> ids;
            for (size_t i = 0; i < clean.size(); i += 3) {
                auto it = pieces.find(clean.substr(i, 3));
                if (it == pieces.end()) {
                    break;
                }
                ids.push_back(it->second);
            }
            if (ids.size() * 3 == clean.size()) {
                split_cjk.emplace(id, std::move(ids));
            }
        }
        cache_ready = true;
        return true;
    }

    // chars of U+4E00..U+9FFF only, each is 3 bytes in UTF-8
    static bool is_cjk(const std::string & s) {
        if (s.empty() || s.size() % 3 != 0) {
            return false;
        }
        for (size_t i = 0; i < s.size(); i += 3) {
            const auto b0 = (unsigned char) s[i];
            const auto b1 = (unsigned char) s[i + 1];
            const auto b2 = (unsigned char) s[i + 2];
            if ((b0 & 0xF0) != 0xE0 || (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) {
                return false;
            }
            const uint32_t cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
            if (cp < 0x4E00 || cp > 0x9FFF) {
                return false;
            }
        }
        return true;
    }

    // no BOS, special tokens in the text are plain text, like tokenize() of the reference
    std::vector<llama_token> tokenize(const std::string & text) const {
        std::vector<llama_token> ids(text.size() + 16);
        const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false, false);
        if (n < 0) {
            LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
            return {};
        }
        std::vector<llama_token> out;
        for (int32_t i = 0; i < n; i++) {
            auto it = split_cjk.find(ids[i]);
            if (it != split_cjk.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
            } else {
                out.push_back(ids[i]);
            }
        }
        return out;
    }

    // backbone rows through mtmd: code0 < 0 for n_rows prompt rows, else one row and the next frame goes to out
    bool run_row(const float * h, const float * x, int32_t code0, mtmd_gen_out * out = nullptr, int n_rows = 1) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.code0   = code0;
        inp.embd    = const_cast<float *>(h);
        inp.feats   = x;
        inp.n_feats = x ? (size_t) n_rows * n_embd : 0;
        inp.n_codes = (size_t) n_rows;
        if (temp >= 0.0f) {
            inp.temp = temp;
        }
        if (flow_steps > 0) {
            inp.n_steps = flow_steps;
        }
        if (cfg_scale > 0.0f) {
            inp.cfg_scale = cfg_scale;
        }
        mtmd_gen_out tmp{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, out ? out : &tmp) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: voxcpm2 gen_code failed\n");
            return false;
        }
        return true;
    }

    // the AudioVAE decoder is causal and keeps its state, so the latents can be decoded in pieces
    bool decode_wav() {
        const size_t n_total = latents.size() / n_frame;
        while (n_decoded < n_total) {
            const size_t n = std::min(n_total - n_decoded, (size_t) 16);
            mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
            inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            inp.feats   = latents.data() + n_decoded * n_frame;
            inp.n_feats = n * n_frame;
            mtmd_gen_out out{};
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: AudioVAE decode failed\n");
                return false;
            }
            audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
            n_decoded += n;
        }
        return true;
    }

    static constexpr int    min_len       = 2;      // min_len of the reference
    static constexpr size_t n_frame       = 64 * 4; // latents of one frame, n_latent * n_patch
    static constexpr size_t stream_frames = 2;      // frames per decoder call when streaming (0.32 s)
    static constexpr int    n_ctx_res     = 8192;   // rows of the residual LM, see mtmd_graph_voxcpm2_gen::n_ctx_res

    llama_token tok_audio_start = LLAMA_TOKEN_NULL;
    llama_token tok_ref_start   = LLAMA_TOKEN_NULL;
    llama_token tok_ref_end     = LLAMA_TOKEN_NULL;
    std::unordered_map<llama_token, std::vector<llama_token>> split_cjk;
    bool cache_ready = false;

    float   temp       = -1.0f;
    float   cfg_scale  = 0.0f;
    int32_t flow_steps = 0;

    llama_seq_id seq_id = 0;
    llama_pos    pos    = 0;
    std::vector<prompt_row> rows;
    std::vector<float>      voice;      // backbone rows of the voice reference
    int prompt_pos = 0;
    int n_frames   = 0;
    int max_len    = 0;

    std::vector<float> h_state_buf; // hidden state of the last backbone row
    std::vector<float> embd_in;     // input row of the last backbone row, empty for the text row
    std::vector<float> latents;     // frame-major
    size_t n_decoded = 0;           // frames already through the decoder

    std::vector<float> audio_pcm;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    std::vector<char> out_buf;
    bool   stream          = false;
    size_t pcm_sent        = 0; // samples already returned by get_output()
    bool   wav_header_sent = false;
};

// what the pipelines of chat models with speech output share: a prompt of tokens and clip rows, replies token by token
class dialog_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    int32_t step_prompt(int32_t n_batch) override {
        GGML_ASSERT(n_batch > 0);
        if (piece_idx >= pieces.size()) {
            return 0;
        }
        // rows of text and of audio go together if the model can read them in one ubatch
        const bool mixed = mixed_prompt();
        if (mixed) {
            n_batch = std::min(n_batch, (int32_t) llama_n_ubatch(lctx));
        }
        const int n_pos_per_embd = mtmd_decode_use_mrope(mctx) ? 4 : 1;
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        std::vector<std::pair<int32_t, llama_token>> spoken; // rows of the batch
        int n = 0;
        while (piece_idx < pieces.size() && n < n_batch && (n == 0 || mixed)) {
            const piece & p = pieces[piece_idx];
            const int n_cur = std::min(n_batch - n, p.size(n_embd) - piece_off);
            for (int i = piece_off; i < piece_off + n_cur; i++) {
                const int32_t idx = p.embd.empty() ? llama_batch_ext_add_token(batch.get(), seq_id, p.tokens[(size_t) i])
                                                   : llama_batch_ext_add_embd(batch.get(), seq_id, { p.embd.data() + (size_t) i * n_embd, 1, (size_t) n_embd });
                if (idx < 0) {
                    LOG_ERR("mtmd_helper_gen_audio: failed to add a row to the batch (error %d)\n", idx);
                    return -1;
                }
                llama_pos row_pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                std::fill_n(row_pos, p.embd.empty() ? 1 : n_pos_per_embd, pos + n);
                llama_batch_ext_set_pos(batch.get(), idx, row_pos);
                if (p.spoken) {
                    llama_batch_ext_set_output_logits(batch.get(), idx, true);
                    spoken.push_back({ idx, p.tokens[(size_t) i] });
                }
                n++;
            }
            piece_off += n_cur;
            if (piece_off == p.size(n_embd)) {
                piece_idx++;
                piece_off = 0;
            }
        }
        if (piece_idx == pieces.size()) {
            llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        }
        if (!process(batch.get())) {
            LOG_ERR("mtmd_helper_gen_audio: prompt decode failed\n");
            return -1;
        }
        pos += n;
        for (const auto & [idx, token] : spoken) {
            add_spoken(token, llama_get_embeddings_ith(lctx, idx));
        }
        int remaining = -piece_off;
        for (size_t i = piece_idx; i < pieces.size(); i++) {
            remaining += pieces[i].size(n_embd);
        }
        return remaining;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;
        if (!stream && flush() != 0) {
            return 1;
        }
        // streaming: the audio of the segments finished since the previous call
        const size_t from = stream ? pcm_sent : 0;
        const size_t n    = audio_pcm.size() - from;
        if (out_n_samples) {
            *out_n_samples = (int64_t) n;
        }
        pcm_sent = audio_pcm.size();
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *out_data     = (const char *) (audio_pcm.data() + from);
            *out_data_len = n * sizeof(float);
            return 0;
        }
        out_buf.clear();
        if (!stream) {
            if (!write_wav16(out_buf, audio_pcm, info.sample_rate)) {
                LOG_ERR("mtmd_helper_gen_audio: output too large for WAV\n");
                return 1;
            }
        } else {
            if (!wav_header_sent) {
                write_wav16_header(out_buf, UINT32_MAX, info.sample_rate);
                wav_header_sent = true;
            }
            append_wav16_pcm(out_buf, audio_pcm.data() + from, n);
        }
        *out_data     = out_buf.data();
        *out_data_len = out_buf.size();
        return 0;
    }

protected:
    void reset_dialog() {
        seq_id = 0;
        pos = 0;
        pieces.clear();
        piece_idx = 0;
        piece_off = 0;
        audio_pcm.clear();
        out_buf.clear();
        logit_bias.clear();
        pcm_sent = 0;
        wav_header_sent = false;
    }

    struct piece {
        std::vector<llama_token> tokens;
        std::vector<float>       embd;
        bool                     spoken = false; // text to be spoken, see add_spoken()

        int size(int n_embd) const { return embd.empty() ? (int) tokens.size() : (int) (embd.size() / n_embd); }
    };

    // the model takes batches with both tokens and embeddings
    virtual bool mixed_prompt() const { return false; }

    // a token of the prompt that is to be spoken, and its hidden state
    virtual void add_spoken(llama_token, const float *) {}

    // only the rows marked as outputs return logits and embeddings
    bool process(llama_batch_ext * batch) {
        llama_set_embeddings_masked(lctx, true);
        const bool ok = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
        llama_set_embeddings_masked(lctx, false);
        return ok;
    }

    bool add_text(const std::string & s, bool parse_special = true) {
        std::vector<llama_token> ids(s.size() + 16);
        const int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), ids.data(), (int32_t) ids.size(), false, parse_special);
        if (n < 0) {
            LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
            return false;
        }
        ids.resize((size_t) n);
        for (llama_token t : ids) {
            add_token(t);
        }
        return true;
    }

    void add_token(llama_token t) {
        if (pieces.empty() || !pieces.back().embd.empty() || pieces.back().spoken) {
            pieces.emplace_back();
        }
        pieces.back().tokens.push_back(t);
    }

    void add_embd(std::vector<float> rows) {
        pieces.emplace_back();
        pieces.back().embd = std::move(rows);
    }

    void add_spoken_text(std::vector<llama_token> tokens) {
        pieces.emplace_back();
        pieces.back().tokens = std::move(tokens);
        pieces.back().spoken = true;
    }

    bool decode_token(llama_token token) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), &token, 1, pos, seq_id)) {
            return false;
        }
        llama_batch_ext_set_output_logits(batch.get(), 0, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        pos += 1;
        return true;
    }

    llama_seq_id seq_id = 0;
    int pos = 0;
    std::vector<piece> pieces;
    size_t piece_idx = 0;
    int    piece_off = 0;

    std::vector<float> audio_pcm;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    std::vector<char> out_buf;
    bool   stream          = false;
    size_t pcm_sent        = 0;
    bool   wav_header_sent = false;
};

// LongCat-Next: the model speaks inside its own decode loop. <longcat_audiogen_start> opens a segment, the transcript
// comes first as text tokens up to <longcat_audiotext_pad>, then one audio frame per backbone step: the depth head gives
// the codes of the frame level by level from the hidden state, the sum of their LLM rows is the next input row. A level-0
// code past the codebook ends the segment and <longcat_audiogen_end> follows; the decoder turns the segment into speech.
// ref: LongcatNextForCausalLM._sample (modeling_longcat_next.py), audio_parallel_decoding = false
class longcat_next_gen_audio_pipeline : public dialog_gen_audio_pipeline {
public:
    using dialog_gen_audio_pipeline::dialog_gen_audio_pipeline;

    // the reference stops at max_new_tokens = 2048, transcript and frames together; reading a text, every sentence
    //   may take its transcript and a full segment
    int32_t max_frames() const override { return max_steps; }

    void reset() override {
        reset_dialog();
        continuing = false;
        mode = MODE_TEXT;
        sents.clear();
        sent_idx = 0;
        sent_off = 0;
        max_steps = 2048;
        hist.clear();
        seg.clear();
        transcript.clear();
        gen_state.reset();
        h_state_buf.clear();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id = inp->seq_id;
        if (!find_tokens()) {
            return 1;
        }
        continuing = inp->n_past > 0;
        pos        = continuing ? inp->n_past : 0;
        const std::string text(inp->prompt, inp->prompt_len);

        if (continuing) {
            // the next turn of a conversation, rendered by the caller with the chat template of the model
            if (!add_text(text)) {
                return 1;
            }
            switch (inp->out_mode) {
                case MTMD_HELPER_GEN_AUDIO_OUT_AUDIO: add_token(tok_gen_start); break;
                case MTMD_HELPER_GEN_AUDIO_OUT_TEXT:  logit_bias = { { tok_gen_start, -INFINITY } }; break;
                default: break;
            }
        } else {
            // read the text aloud; with a clip, in its voice (the speech synthesis example of the model card)
            if (inp->speaker_ref) {
                std::vector<float> rows;
                if (!encode_speaker(inp->speaker_ref, rows)) {
                    return 1;
                }
                if (!add_text("<longcat_system>Replicate the voice in the audio clip to formulate an answer:<longcat_audio_start>")) {
                    return 1;
                }
                add_embd(std::move(rows));
                if (!add_text("<longcat_audio_end><longcat_user>" + std::string(tts_prefix_clip) + text + "<longcat_assistant>")) {
                    return 1;
                }
            } else if (!add_text("<longcat_user>" + std::string(tts_prefix) + text + "<longcat_assistant>")) {
                return 1;
            }
            add_token(tok_gen_start);

            // the transcripts are the sentences of the text, not sampled: left to itself the model may answer the
            //   text instead of reading it, or keep writing after it (Chinese text often gets a chat reply)
            int n_steps = 0;
            for (const std::string & s : split_sentences(text)) {
                std::vector<llama_token> ids(s.size() + 16);
                const int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), ids.data(), (int32_t) ids.size(), false, false);
                if (n < 0) {
                    LOG_ERR("mtmd_helper_gen_audio: tokenization failed\n");
                    return 1;
                }
                if (n > 0) {
                    ids.resize((size_t) n);
                    sents.push_back(std::move(ids));
                    n_steps += n + 3 + max_seg_frames;
                }
            }
            if (sents.empty()) {
                LOG_ERR("mtmd_helper_gen_audio: nothing to read\n");
                return 1;
            }
            max_steps = std::max(max_steps, n_steps);
        }
        const auto & last = pieces.back();
        mode = !last.tokens.empty() && last.tokens.back() == tok_gen_start ? MODE_TRANSCRIPT : MODE_TEXT;

        // the sampling defaults of the model, the caller can only override the temperature
        const mtmd_gen_inp def = mtmd_gen_inp_default(mctx);
        temp        = inp->temp >= 0.0f ? inp->temp : def.temp;
        top_k       = def.top_k;
        top_p       = def.top_p;
        rep_penalty = def.penalty_repeat;

        out_type = inp->out_type;
        stream   = inp->stream;
        rng.seed(inp->seed == UINT32_MAX ? std::random_device{}() : inp->seed);
        return init_gen_state(inp->seed) ? 0 : 1;
    }

    bool supports_continue() const override {
        return true;
    }

    bool next_is_text() const override {
        return mode != MODE_AUDIO;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        if (!continuing && mode != MODE_AUDIO) {
            // reading a text: each sentence is one segment, <longcat_audiogen_start> + its words + the switch row
            if (mode == MODE_TEXT) {
                if (sent_idx >= sents.size()) {
                    *out_stop    = true;
                    *h_state_out = nullptr;
                    return 0;
                }
                if (!decode_token(tok_gen_start)) {
                    return 1;
                }
                mode = MODE_TRANSCRIPT;
            } else if (sent_off < sents[sent_idx].size()) {
                if (!decode_token(sents[sent_idx][sent_off++])) {
                    return 1;
                }
            } else {
                sent_idx++;
                sent_off = 0;
                if (!decode_token(tok_text_start)) {
                    return 1;
                }
                mode = MODE_AUDIO;
            }
        } else if (mode != MODE_AUDIO && llama_vocab_is_eog(vocab, sampled)) {
            *out_stop    = true;
            *h_state_out = nullptr;
            return 0;
        } else if (mode == MODE_TEXT) {
            if (sampled == tok_gen_start) {
                mode = MODE_TRANSCRIPT;
            }
            if (!decode_token(sampled)) {
                return 1;
            }
        } else if (mode == MODE_TRANSCRIPT) {
            if (sampled == tok_text_pad) {
                // the transcript is done, <longcat_audiotext_start> opens the frames. the reference input there is the
                // n-gram embedding of token 0 plus the row of <longcat_audiotext_start>; the token row alone stands in
                LOG_DBG("mtmd_helper_gen_audio: speaking \"%s\"\n", transcript.c_str());
                transcript.clear();
                if (!decode_token(tok_text_start)) {
                    return 1;
                }
                mode = MODE_AUDIO;
            } else {
                char buf[256];
                const int n = llama_token_to_piece(vocab, sampled, buf, sizeof(buf), 0, false);
                if (n > 0) {
                    transcript.append(buf, (size_t) n);
                }
                if (!decode_token(sampled)) {
                    return 1;
                }
            }
        } else {
            std::vector<int32_t> codes;
            bool is_eos = false;
            if (!sample_frame(h_state_in, codes, &is_eos)) {
                return 1;
            }
            // the end frame counts in the penalty history too, as in the reference
            hist.insert(hist.end(), codes.begin(), codes.end());
            if (is_eos || seg.size() / depth >= (size_t) max_seg_frames) {
                // the model speaks a sentence or so per segment, then opens the next one from text mode, until the end of its turn
                if (!end_segment() || !decode_token(tok_gen_end)) {
                    return 1;
                }
                mode = MODE_TEXT;
            } else {
                // the extra class of a level is no codebook row: the decoder reads the last one instead
                for (size_t l = 0; l < depth; l++) {
                    seg.push_back(std::min(codes[l], n_class[l] - 2));
                }
                decode_embd_batch batch(fb_buf.data(), 1, 1, n_embd);
                batch.set_position_normal(pos, seq_id);
                batch.logits[0] = 1;
                if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, 1)) != 0) {
                    LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
                    return 1;
                }
                pos++;
            }
        }

        const float * he = llama_get_embeddings_ith(lctx, -1);
        h_state_buf.assign(he, he + n_embd);
        *h_state_out = h_state_buf.data();
        return 0;
    }

    // a segment cut short by the caller is decoded as it is
    int32_t flush() override {
        return end_segment() ? 0 : 1;
    }

private:
    // the reference prompts of the model card: synthesis in the voice of a clip, and plain reading
    static constexpr const char * tts_prefix_clip = "\xe7\x94\xa8\xe8\xbf\x99\xe4\xb8\xaa\xe5\xa3\xb0\xe9\x9f\xb3\xe5\x90\x88\xe6\x88\x90\xe4\xbb\xa5\xe4\xb8\x8b\xe5\x86\x85\xe5\xae\xb9\xef\xbc\x9a";
    static constexpr const char * tts_prefix      = "\xe8\xaf\xb7\xe6\x9c\x97\xe8\xaf\xbb\xe4\xbb\xa5\xe4\xb8\x8b\xe5\x86\x85\xe5\xae\xb9\xef\xbc\x9a";
    // the decoder reads at most 3000 mel frames (its sinusoid table), 4 per frame minus 1
    static constexpr int max_seg_frames = 750;
    // segments are joined with a 1200-sample crossfade (wave_concat_overlap)
    static constexpr size_t concat_overlap = 1200;

    // the sentences of a text: after . ! ? with a space or the end after them, after the full-width ends, at line
    //   breaks; runs of ends ("?!", "...") and closing quotes or brackets stay with their sentence
    static std::vector<std::string> split_sentences(const std::string & text) {
        static const char * const ends[]    = { "\xe3\x80\x82", "\xef\xbc\x81", "\xef\xbc\x9f" }; // U+3002 U+FF01 U+FF1F
        static const char * const closers[] = { "\"", "'", ")", "]", "\xe2\x80\x9d", "\xe2\x80\x99", "\xe3\x80\x8d", "\xe3\x80\x8f", "\xef\xbc\x89" };
        const auto at = [&](size_t i, const char * s) {
            return text.compare(i, std::strlen(s), s) == 0;
        };
        // length of the full-width end at i, 0 if none
        const auto wide_end = [&](size_t i) -> size_t {
            for (const char * e : ends) {
                if (at(i, e)) {
                    return std::strlen(e);
                }
            }
            return 0;
        };
        const auto ascii_end = [&](size_t i) {
            return text[i] == '.' || text[i] == '!' || text[i] == '?';
        };

        std::vector<std::string> out;
        std::string cur;
        const auto flush = [&]() {
            const size_t b = cur.find_first_not_of(" \t\r\n");
            if (b != std::string::npos) {
                out.push_back(cur.substr(b, cur.find_last_not_of(" \t\r\n") - b + 1));
            }
            cur.clear();
        };
        size_t i = 0;
        while (i < text.size()) {
            if (text[i] == '\n') {
                flush();
                i++;
                continue;
            }
            bool   wide = false;
            size_t n    = ascii_end(i) ? 1 : 0;
            if (n == 0 && (n = wide_end(i)) > 0) {
                wide = true;
            }
            if (n == 0) {
                cur += text[i++];
                continue;
            }
            size_t j = i + n;
            for (bool more = true; more && j < text.size();) {
                more = false;
                if (ascii_end(j)) {
                    j++;
                    more = true;
                } else if (const size_t w = wide_end(j)) {
                    j += w;
                    wide = more = true;
                } else {
                    for (const char * q : closers) {
                        if (at(j, q)) {
                            j += std::strlen(q);
                            more = true;
                            break;
                        }
                    }
                }
            }
            cur.append(text, i, j - i);
            i = j;
            // "3.14" or "a.b" do not end a sentence
            if (wide || i >= text.size() || std::isspace((unsigned char) text[i])) {
                flush();
            }
        }
        flush();
        return out;
    }

    // the codes of one frame, level by level; the call with every code known returns no logits, only the input row
    bool sample_frame(const float * h_state, std::vector<int32_t> & codes, bool * is_eos) {
        codes.clear();
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.embd = const_cast<float *>(h_state);
        for (size_t l = 0; ; l++) {
            inp.codes   = codes.empty() ? nullptr : codes.data();
            inp.n_codes = codes.size();
            mtmd_gen_out out{};
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: depth head failed\n");
                return false;
            }
            if (out.n_feats == 0) {
                fb_buf.assign(out.embd, out.embd + n_embd);
                break;
            }
            if (depth == 0 && n_class.size() == l) {
                n_class.push_back((int32_t) out.n_feats);
            }
            logits.assign(out.feats, out.feats + out.n_feats);
            apply_rep_penalty(l);
            codes.push_back(sample());
        }
        if (depth == 0) {
            depth = n_class.size();
        }
        if (codes.size() != depth || depth == 0) {
            LOG_ERR("mtmd_helper_gen_audio: unexpected depth head output\n");
            return false;
        }
        *is_eos = codes[0] == n_class[0] - 1;
        return true;
    }

    // RepetitionPenaltyLogitsProcessor over the codes this level took in every frame of the response so far
    void apply_rep_penalty(size_t l) {
        if (rep_penalty == 1.0f || depth == 0) {
            return;
        }
        std::vector<bool> seen(logits.size(), false);
        for (size_t f = 0; f < hist.size() / depth; f++) {
            const int32_t c = hist[f * depth + l];
            if (c >= 0 && (size_t) c < logits.size() && !seen[(size_t) c]) {
                seen[(size_t) c] = true;
                logits[(size_t) c] = logits[(size_t) c] < 0.0f ? logits[(size_t) c] * rep_penalty : logits[(size_t) c] / rep_penalty;
            }
        }
    }

    // temperature, top-k (ties at the k-th kept), top-p (the most likely codes whose mass before them is below top_p)
    int32_t sample() {
        const size_t n = logits.size();
        if (temp <= 0.0f) {
            return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        std::vector<int32_t> idx(n);
        for (size_t i = 0; i < n; i++) {
            idx[i] = (int32_t) i;
        }
        std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return logits[(size_t) a] > logits[(size_t) b]; });
        size_t n_keep = n;
        if (top_k > 0 && (size_t) top_k < n) {
            const float kth = logits[(size_t) idx[(size_t) top_k - 1]];
            n_keep = top_k;
            while (n_keep < n && logits[(size_t) idx[n_keep]] >= kth) {
                n_keep++;
            }
        }
        const double lmax = logits[(size_t) idx[0]] / temp;
        std::vector<double> prob(n_keep);
        double sum = 0.0;
        for (size_t i = 0; i < n_keep; i++) {
            prob[i] = std::exp(logits[(size_t) idx[i]] / temp - lmax);
            sum += prob[i];
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t n_p = 0;
            while (n_p < n_keep && cum / sum < top_p) {
                cum += prob[n_p];
                n_p++;
            }
            n_keep = std::max<size_t>(n_p, 1);
            sum    = cum > 0.0 ? cum : prob[0];
        }
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
        for (size_t i = 0; i < n_keep; i++) {
            r -= prob[i];
            if (r <= 0.0) {
                return idx[i];
            }
        }
        return idx[n_keep - 1];
    }

    // decodes the frames of the segment and joins them to the audio so far
    bool end_segment() {
        if (seg.empty()) {
            return true;
        }
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.codes   = seg.data();
        inp.n_codes = seg.size();
        inp.temp    = -1.0f; // unit noise of the flow matching
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: segment decode failed\n");
            return false;
        }
        seg.clear();
        const size_t ov = concat_overlap;
        if (!audio_pcm.empty() && audio_pcm.size() > ov && out.n_samples > ov) {
            // decode_save_concat2: a blend of the previous tail and the new head goes between the two
            const size_t base = audio_pcm.size() - ov;
            for (size_t i = 0; i < ov; i++) {
                const float a = 1.0f - (float) i / (ov - 1);
                audio_pcm.push_back(audio_pcm[base + i] * a + out.audio[i] * (1.0f - a));
            }
        }
        audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
        return true;
    }

    bool find_tokens() {
        tok_gen_start  = find_special_token(vocab, "<longcat_audiogen_start>");
        tok_gen_end    = find_special_token(vocab, "<longcat_audiogen_end>");
        tok_text_start = find_special_token(vocab, "<longcat_audiotext_start>");
        tok_text_pad   = find_special_token(vocab, "<longcat_audiotext_pad>");
        if (tok_gen_start == LLAMA_TOKEN_NULL || tok_gen_end == LLAMA_TOKEN_NULL ||
            tok_text_start == LLAMA_TOKEN_NULL || tok_text_pad == LLAMA_TOKEN_NULL) {
            LOG_ERR("mtmd_helper_gen_audio: missing LongCat-Next audio tokens in vocab\n");
            return false;
        }
        return true;
    }

    // MODE_TEXT: text until the model opens a segment; MODE_TRANSCRIPT: the words of the segment; MODE_AUDIO: frames
    enum gen_mode { MODE_TEXT, MODE_TRANSCRIPT, MODE_AUDIO };

    llama_token tok_gen_start  = LLAMA_TOKEN_NULL;
    llama_token tok_gen_end    = LLAMA_TOKEN_NULL;
    llama_token tok_text_start = LLAMA_TOKEN_NULL;
    llama_token tok_text_pad   = LLAMA_TOKEN_NULL;

    bool     continuing = false;
    gen_mode mode       = MODE_TEXT;

    std::vector<std::vector<llama_token>> sents; // reading a text: the transcript of each segment
    size_t  sent_idx  = 0;
    size_t  sent_off  = 0;
    int32_t max_steps = 2048;

    float   temp        = 0.0f;
    int32_t top_k       = 0;
    float   top_p       = 1.0f;
    float   rep_penalty = 1.0f;
    std::mt19937 rng;
    size_t depth = 0;             // levels of a frame, learned from the depth head
    std::vector<int32_t> n_class; // logits per level: codebook size + the extra class
    std::vector<float>   logits;
    std::vector<float>   fb_buf;
    std::vector<int32_t> hist;    // frame-major codes of the response, for the penalty
    std::vector<int32_t> seg;     // frame-major codes of the open segment
    std::string          transcript; // words of the segment being written, for the log

    std::vector<float>   h_state_buf;
};

// MiniCPM-o 5.5: the text model writes the reply, a small speech LM reads its tokens and their hidden states 10 at a time and
// makes the audio codes, a flow matching model and a vocoder turn them into 24 kHz speech in the voice of a clip.
// Reading a text: the text is the reply, it is not sampled. A chat reply (n_past > 0): the caller samples it.
// Two-way conversation (duplex): the caller decodes the rows of an audio stream, 1 s units; sample() is the decision to
//   listen or to speak and the text, step_gen() collects it and speaks at the end of the spoken part of a unit.
//   Then comes a silent part: nothing, or tool calls. A long call takes several units.
//   This is the format for tools, used without tools too: in the other one the model often speaks before it is asked something.
// ref: cap_simplex.py, cap_fc_duplex.py, fc_protocol.py, utils.py (openbmb/MiniCPM-o-5_5)
class minicpmo_gen_audio_pipeline : public dialog_gen_audio_pipeline {
public:
    using dialog_gen_audio_pipeline::dialog_gen_audio_pipeline;

    // the text ends the speech
    int32_t max_frames() const override { return 0; }

    // the state is large and holds the voice, it stays for the next request
    void reset() override {
        reset_dialog();
        mode     = MODE_READ;
        speaking = false;
        ended    = false;
        wav_open = false;
        eos_due  = false;
        held     = LLAMA_TOKEN_NULL;
        text.clear();
        text_off = 0;
        piece_tokens.clear();
        piece_hidden.clear();
        unit_step   = 0;
        unit_token  = LLAMA_TOKEN_NULL;
        turn_ended  = true;
        cut         = false;
        silent      = false;
        was_silent  = false;
        silent_step = 0;
        in_call     = false;
        call_done   = false;
        eos_owed    = false;
        if (gen_state) {
            mtmd_gen_state_reset(gen_state.get());
        }
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        seq_id = inp->seq_id;
        if (!find_tokens()) {
            return 1;
        }
        const std::string prompt(inp->prompt ? inp->prompt : "", inp->prompt_len);
        pos  = inp->n_past;
        mode = inp->duplex ? MODE_DUPLEX : inp->n_past == 0 ? MODE_READ : inp->out_mode == MTMD_HELPER_GEN_AUDIO_OUT_TEXT ? MODE_TEXT : MODE_REPLY;

        if (mode == MODE_DUPLEX && !find_duplex_tokens()) {
            return 1;
        }
        if (mode != MODE_TEXT && !set_voice(inp->speaker_ref, inp->seed)) {
            return 1;
        }
        bool ok = true;
        switch (mode) {
            case MODE_READ:
                {
                    // the zero-shot synthesis example of the model card
                    ok = add_text("<|im_start|>system\n" + std::string(read_system) + "\n<|audio_start|>");
                    add_embd(voice_rows);
                    ok = ok && add_text("<|audio_end|>\n" + std::string(read_system_end) + "<|im_end|>\n<|im_start|>user\n" + read_prefix + prompt +
                                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
                    add_token(tok_tts_bos);
                    text.resize(prompt.size() + 16);
                    const int n = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), text.data(), (int32_t) text.size(), false, false);
                    if (n <= 0) {
                        LOG_ERR("mtmd_helper_gen_audio: nothing to read\n");
                        return 1;
                    }
                    text.resize((size_t) n);
                    text_off = std::min(text.size(), n_ahead);
                    add_spoken_text({ text.begin(), text.begin() + text_off });
                } break;
            case MODE_DUPLEX:
                {
                    ok = add_text("<|im_start|>system\n" + std::string(duplex_system) + "<|audio_start|>");
                    add_embd(voice_rows);
                    const std::string tools = inp->tools ? duplex_tools + std::string(inp->tools) + duplex_tools_end : duplex_no_tools;
                    ok = ok && add_text("<|audio_end|>") && add_text((prompt.empty() ? duplex_task : prompt) + tools, false) && add_text("<|im_end|>");
                } break;
            case MODE_REPLY:
                {
                    ok = add_text(prompt);
                    add_token(tok_tts_bos);
                } break;
            case MODE_TEXT:
                {
                    ok = add_text(prompt);
                } break;
        }
        if (!ok || pieces.empty()) {
            return 1;
        }
        eos_due  = mode == MODE_REPLY;
        temp     = inp->temp;
        out_type = inp->out_type;
        stream   = inp->stream;
        return 0;
    }

    bool supports_continue() const override { return true; }

    bool next_is_text() const override {
        return mode != MODE_READ && !speaking;
    }

    bool uses_sampled() const override { return mode != MODE_READ; }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        bool stop = false;
        if (mode == MODE_DUPLEX) {
            *h_state_out = nullptr;
            if (!duplex_step(sampled, h_state_in, stop)) {
                return 1;
            }
            *out_stop = stop;
            return 0;
        }
        if (!(mode == MODE_READ ? read_step(stop) : reply_step(sampled, stop))) {
            return 1;
        }
        if (stop) {
            *out_stop    = true;
            *h_state_out = nullptr;
            return 0;
        }
        // the caller only hands it back
        h_state_buf.resize((size_t) n_embd);
        *h_state_out = h_state_buf.data();
        return 0;
    }

    // the audio of a reply that the caller cuts short, and the token that closes a spoken reply
    // two-way conversation: the model ends its turn without further speech
    int32_t flush() override {
        if (mode == MODE_DUPLEX) {
            cut = !turn_ended || unit_step > 0;
            return 0;
        }
        if (wav_open && !make_wav({}, true)) {
            return 1;
        }
        if (eos_due) {
            eos_due = false;
            if (!decode_token(tok_tts_eos)) {
                return 1;
            }
        }
        return 0;
    }

    // decode() of the reference: one of listen and speak at the start of a unit, then text up to the end of the unit
    llama_token sample() override {
        if (mode != MODE_DUPLEX) {
            return LLAMA_TOKEN_NULL;
        }
        if (silent) {
            return sample_silent();
        }
        if (cut) {
            return turn_ended ? tok_chunk_eos : unit_step == 0 ? tok_speak : tok_turn_eos;
        }
        const float * logits = llama_get_logits_ith(lctx, -1);
        if (unit_step == 0) {
            const float p_speak = 1.0f / (1.0f + std::exp(logits[tok_listen] - logits[tok_speak]));
            return !turn_ended || p_speak > speak_threshold ? tok_speak : tok_listen;
        }
        // the steps of the spoken slot in ProtocolFsm
        if (turn_ended || unit_token == tok_tts_pad || unit_step == max_unit_steps) {
            return tok_chunk_eos;
        }
        if (unit_step > 1) {
            return most_likely({ tok_turn_eos, tok_chunk_eos }, true);
        }
        return turn_was_open ? most_likely({ tok_turn_eos, tok_tts_pad }, true) : most_likely({ tok_turn_eos }, true);
    }

    bool supports_tools() const override { return true; }

    bool is_silent(const char ** tool_call) const override {
        *tool_call = call_done ? call.c_str() : nullptr;
        return was_silent;
    }

private:
    // the prompts of the model card
    static constexpr const char * read_system     = "\xe6\xa8\xa1\xe4\xbb\xbf\xe9\x9f\xb3\xe9\xa2\x91\xe6\xa0\xb7\xe6\x9c\xac\xe7\x9a\x84\xe9\x9f\xb3\xe8\x89\xb2\xe5\xb9\xb6\xe7\x94\x9f\xe6\x88\x90\xe6\x96\xb0\xe7\x9a\x84\xe5\x86\x85\xe5\xae\xb9\xe3\x80\x82";
    static constexpr const char * read_system_end = "\xe8\xaf\xb7\xe7\x94\xa8\xe8\xbf\x99\xe7\xa7\x8d\xe5\xa3\xb0\xe9\x9f\xb3\xe9\xa3\x8e\xe6\xa0\xbc\xe6\x9d\xa5\xe4\xb8\xba\xe7\x94\xa8\xe6\x88\xb7\xe6\x8f\x90\xe4\xbe\x9b\xe5\xb8\xae\xe5\x8a\xa9\xe3\x80\x82 \xe7\x9b\xb4\xe6\x8e\xa5\xe4\xbd\x9c\xe7\xad\x94\xef\xbc\x8c\xe4\xb8\x8d\xe8\xa6\x81\xe6\x9c\x89\xe5\x86\x97\xe4\xbd\x99\xe5\x86\x85\xe5\xae\xb9";
    static constexpr const char * read_prefix     = "\xe8\xaf\xb7\xe6\x9c\x97\xe8\xaf\xbb\xe4\xbb\xa5\xe4\xb8\x8b\xe5\x86\x85\xe5\xae\xb9\xe3\x80\x82 ";
    static constexpr const char * duplex_system   =
        "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. "
        "In the user_audio_slot, you receive the user's speech for the current unit. "
        "When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, make a listen decision. "
        "In the ai_non_spoken_slot, you may generate tool_call content, but you must not generate think content; if no additional action is needed, generate no_action. "
        "In the input_event_slot, you receive tool results or other independent event information. "
        "Unless there are other special requirements, you must follow these interaction principles: you should not speak while the user is speaking. "
        "You should begin replying to the user in the unit where the user finishes expressing their intent. "
        "If the user's intent can be answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. "
        "If the user's request requires a tool call to fulfill, then in that same unit you should begin generating a short filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin generating the tool call content in the ai_non_spoken_slot of that unit. "
        "Speak using the voice in the following audio.";
    static constexpr const char * duplex_tools     = "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    static constexpr const char * duplex_tools_end =
        "\n</tools>\n\n"
        "Tool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
        "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
    static constexpr const char * duplex_task      = "You are a helpful assistant.";
    // not of the model card: without it, the model often only announces a longer answer and waits for a tool that is not there,
    //   and it makes up the weather
    static constexpr const char * duplex_no_tools  =
        " You have no access to live information such as the weather, the time, the news or emails, and you say so when asked for it."
        " Nothing else has to be looked up: you know the answer yourself and say it in full right away.";
    static constexpr size_t n_piece = 10; // text tokens that the speech LM reads at a time
    static constexpr size_t n_ahead = 60; // reading: text tokens that the text model reads at a time, the first ones together with the prompt;
                                          //   mtmd_caps::gen_audio_n_outputs depends on it

    // two-way conversation; a unit has time for more than the 25 silent tokens of the model card, so a long call does not wait
    //   for the next ones
    static constexpr float speak_threshold  = 0.3f;
    static constexpr int   max_unit_steps   = 24;
    static constexpr int   max_silent_steps = 128;

    enum mode_type { MODE_READ, MODE_REPLY, MODE_TEXT, MODE_DUPLEX };

    bool find_tokens() {
        if (tok_tts_bos != LLAMA_TOKEN_NULL) {
            return true;
        }
        bool ok = true;
        const auto find = [&](const char * piece) {
            const llama_token t = find_special_token(vocab, piece);
            ok = ok && t != LLAMA_TOKEN_NULL;
            return t;
        };
        const llama_token bos = find("<|tts_bos|>");
        tok_tts_eos       = find("<|tts_eos|>");
        tok_tts_pad       = find("<|tts_pad|>");
        tok_listen        = find("<|listen|>");
        tok_speak         = find("<|speak|>");
        tok_chunk_eos     = find("<|chunk_eos|>");
        tok_chunk_tts_eos = find("<|chunk_tts_eos|>");
        tok_turn_eos      = find("<|turn_eos|>");
        tok_tool_call     = find_special_token(vocab, "<tool_call>");
        if (!ok) {
            LOG_ERR("mtmd_helper_gen_audio: missing MiniCPM-o speech tokens in vocab\n");
            return false;
        }
        tok_tts_bos = bos;
        return true;
    }

    bool find_duplex_tokens() {
        tok_tool_call_end = find_special_token(vocab, "</tool_call>");
        tok_no_action     = find_special_token(vocab, "<|no_action|>");
        tok_silent_eos    = find_special_token(vocab, "<|non_spoken_eos|>");
        tok_silent_budget = find_special_token(vocab, "<|non_spoken_budget_reached|>");
        for (llama_token t : { tok_tool_call, tok_tool_call_end, tok_no_action, tok_silent_eos, tok_silent_budget }) {
            if (t == LLAMA_TOKEN_NULL) {
                LOG_ERR("mtmd_helper_gen_audio: missing MiniCPM-o two-way tokens in vocab\n");
                return false;
            }
        }
        if (is_text.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            for (llama_token t = 0; t < n_vocab; t++) {
                const int attr = llama_vocab_get_attr(vocab, t);
                is_text.push_back(!(attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_UNUSED)));
            }
        }
        return true;
    }

    // the most likely of the given special tokens and, if asked, of all text tokens
    llama_token most_likely(std::initializer_list<llama_token> special, bool text_too) const {
        const float * logits = llama_get_logits_ith(lctx, -1);
        llama_token best = LLAMA_TOKEN_NULL;
        const auto add = [&](llama_token t) {
            if (best == LLAMA_TOKEN_NULL || logits[t] > logits[best]) {
                best = t;
            }
        };
        for (llama_token t : special) {
            add(t);
        }
        for (size_t t = 0; text_too && t < is_text.size(); t++) {
            if (is_text[t]) {
                add((llama_token) t);
            }
        }
        return best;
    }

    // the steps of the non-spoken slot in ProtocolFsm; the system turn allows no thoughts
    llama_token sample_silent() const {
        if (silent_step == max_silent_steps) {
            return tok_silent_budget;
        }
        if (in_call) {
            return call_tokens.empty() ? most_likely({}, true) : most_likely({ tok_tool_call_end }, true);
        }
        return most_likely({ silent_step == 0 && !eos_owed ? tok_no_action : tok_silent_eos, tok_tool_call }, false);
    }

    void silent_token(llama_token sampled) {
        if (sampled == tok_no_action || sampled == tok_silent_eos || sampled == tok_silent_budget) {
            eos_owed    = sampled == tok_silent_budget && !in_call;
            silent      = false;
            silent_step = 0;
            return;
        }
        silent_step++;
        if (sampled == tok_tool_call) {
            in_call = true;
            call_tokens.clear();
        } else if (sampled == tok_tool_call_end) {
            in_call   = false;
            call_done = true;
            call.resize(call_tokens.size() * 16 + 16);
            int32_t n = llama_detokenize(vocab, call_tokens.data(), (int32_t) call_tokens.size(), &call[0], (int32_t) call.size(), false, true);
            if (n < 0) {
                call.resize((size_t) -n);
                n = llama_detokenize(vocab, call_tokens.data(), (int32_t) call_tokens.size(), &call[0], (int32_t) call.size(), false, true);
            }
            call.resize((size_t) std::max(n, 0));
        } else {
            call_tokens.push_back(sampled);
        }
    }

    // clip: null for the first voice of the model
    bool set_voice(mtmd_bitmap * clip, uint32_t seed) {
        mtmd::bitmap_ptr own;
        if (!clip) {
            const char * name = mtmd_gen_audio_voice_name(mctx, 0);
            own.reset(name ? mtmd_gen_audio_get_voice(mctx, name) : nullptr);
            clip = own.get();
        }
        if (!clip) {
            LOG_ERR("mtmd_helper_gen_audio: no voice, give a clip of the speaker\n");
            return false;
        }
        const std::string data((const char *) mtmd_bitmap_get_data(clip), mtmd_bitmap_get_n_bytes(clip));
        if (voice_rows.empty() || data != voice_clip) {
            voice_clip.clear();
            if (!encode_speaker(clip, voice_rows)) {
                return false;
            }
            voice_clip = data;
        }
        if (!gen_state && !init_gen_state(seed)) {
            return false;
        }
        mtmd_gen_state_set_seed(gen_state.get(), seed);
        return mtmd_gen_state_set_voice(mctx, gen_state.get(), clip) == 0;
    }

    bool mixed_prompt() const override { return true; } // the text model is a qwen35moe

    void add_spoken(llama_token token, const float * h) override {
        piece_tokens.push_back(token);
        piece_hidden.insert(piece_hidden.end(), h, h + n_embd);
    }

    // reads the tokens of the reply, their hidden states go to the speech LM
    bool decode_reply(const llama_token * tokens, int32_t n) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        if (!batch_set_tokens(batch.get(), tokens, n, pos, seq_id)) {
            return false;
        }
        for (int32_t i = 0; i < n; i++) {
            llama_batch_ext_set_output_logits(batch.get(), i, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: decode failed\n");
            return false;
        }
        pos += n;
        for (int32_t i = 0; i < n; i++) {
            add_spoken(tokens[i], llama_get_embeddings_ith(lctx, i));
        }
        return true;
    }

    // the next codes of the piece of text; the first call for a piece hands it to the speech LM
    bool make_codes(bool start, bool last, std::vector<int32_t> & codes, bool & done) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type     = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.realtime = mode == MODE_DUPLEX;
        if (temp >= 0.0f) {
            inp.temp = temp;
        }
        const size_t n = !start ? 0 : mode == MODE_READ ? std::min(n_piece, piece_tokens.size()) : piece_tokens.size();
        if (start) {
            inp.codes   = piece_tokens.data();
            inp.n_codes = n;
            inp.feats   = piece_hidden.data();
            inp.n_feats = n * n_embd;
            inp.last    = last;
        }
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: speech LM failed\n");
            return false;
        }
        piece_tokens.erase(piece_tokens.begin(), piece_tokens.begin() + n);
        piece_hidden.erase(piece_hidden.begin(), piece_hidden.begin() + n * n_embd);
        codes.insert(codes.end(), out.codes, out.codes + out.n_codes);
        done = out.is_eos;
        return true;
    }

    bool make_wav(std::vector<int32_t> codes, bool last) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type     = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.codes    = codes.data();
        inp.n_codes  = codes.size();
        inp.last     = last;
        inp.realtime = mode == MODE_DUPLEX;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: speech decode failed\n");
            return false;
        }
        audio_pcm.insert(audio_pcm.end(), out.audio, out.audio + out.n_samples);
        wav_open = !last;
        return true;
    }

    // up to 1 s of speech of the current piece of text
    bool speak(bool start) {
        std::vector<int32_t> codes;
        bool done = false;
        if (!make_codes(start, ended, codes, done)) {
            return false;
        }
        speaking = !done;
        return make_wav(std::move(codes), done && ended);
    }

    bool read_step(bool & stop) {
        if (speaking) {
            return speak(false);
        }
        if (ended) {
            stop = true;
            return true;
        }
        if (piece_tokens.empty()) {
            const size_t n = std::min(n_ahead, text.size() - text_off);
            if (!decode_reply(text.data() + text_off, (int32_t) n)) {
                return false;
            }
            text_off += n;
        }
        ended = text_off == text.size() && piece_tokens.size() <= n_piece;
        return speak(true);
    }

    // a full piece is spoken once the token after it is known: that token is sampled from the logits of this sequence,
    //   and it tells whether the piece is the last one
    // a tool call ends the speech, the rest of the reply is text
    bool reply_step(llama_token sampled, bool & stop) {
        if (!speaking) {
            const bool eog  = llama_vocab_is_eog(vocab, sampled) || sampled == tok_tts_eos;
            const bool call = tok_tool_call != LLAMA_TOKEN_NULL && sampled == tok_tool_call;
            if (mode == MODE_TEXT) {
                stop = eog;
                return eog || decode_token(sampled);
            }
            if (!eog && !call && piece_tokens.size() < n_piece) {
                return decode_reply(&sampled, 1);
            }
            ended = eog || call;
            held  = eog ? LLAMA_TOKEN_NULL : sampled;
            if (ended && piece_tokens.empty() && !wav_open) {
                return end_speech(stop); // nothing was said
            }
            if (!speak(true)) {
                return false;
            }
        } else if (!speak(false)) {
            return false;
        }
        if (speaking) {
            return true;
        }
        return ended ? end_speech(stop) : decode_reply(&held, 1);
    }

    bool end_speech(bool & stop) {
        stop = held == LLAMA_TOKEN_NULL;
        if (stop) {
            return true;
        }
        mode    = MODE_TEXT;
        eos_due = false;
        return decode_token(held);
    }

    // sampled comes from the row of the token before it, h_state is the hidden state of that row
    // stop: the model is done with its turn
    bool duplex_step(llama_token sampled, const float * h_state, bool & stop) {
        was_silent = silent;
        call_done  = false;
        if (silent) {
            silent_token(sampled);
            return true;
        }
        if (unit_token != LLAMA_TOKEN_NULL) {
            piece_tokens.push_back(unit_token);
            piece_hidden.insert(piece_hidden.end(), h_state, h_state + n_embd);
            unit_token = LLAMA_TOKEN_NULL;
        }
        if (sampled != tok_listen && sampled != tok_chunk_eos && sampled != tok_chunk_tts_eos) {
            if (unit_step == 0) {
                turn_was_open = !turn_ended;
            }
            turn_ended = sampled == tok_turn_eos;
            if (unit_step > 0) {
                unit_token = sampled;
            }
            unit_step++;
            return true;
        }

        // the end of the spoken part of the unit
        unit_step = 0;
        silent    = true;
        if (sampled == tok_listen) {
            return true;
        }
        stop = turn_ended;
        if (cut) {
            cut = false;
            piece_tokens.clear();
            piece_hidden.clear();
            mtmd_gen_state_reset(gen_state.get());
            return true;
        }
        std::vector<int32_t> codes;
        bool done = false;
        return make_codes(true, turn_ended, codes, done) && make_wav(std::move(codes), turn_ended);
    }

    llama_token tok_tts_bos       = LLAMA_TOKEN_NULL;
    llama_token tok_tts_eos       = LLAMA_TOKEN_NULL;
    llama_token tok_tts_pad       = LLAMA_TOKEN_NULL;
    llama_token tok_listen        = LLAMA_TOKEN_NULL;
    llama_token tok_speak         = LLAMA_TOKEN_NULL;
    llama_token tok_chunk_eos     = LLAMA_TOKEN_NULL;
    llama_token tok_chunk_tts_eos = LLAMA_TOKEN_NULL;
    llama_token tok_turn_eos      = LLAMA_TOKEN_NULL;
    llama_token tok_tool_call     = LLAMA_TOKEN_NULL;
    llama_token tok_tool_call_end = LLAMA_TOKEN_NULL;
    llama_token tok_no_action     = LLAMA_TOKEN_NULL;
    llama_token tok_silent_eos    = LLAMA_TOKEN_NULL;
    llama_token tok_silent_budget = LLAMA_TOKEN_NULL;
    std::vector<bool> is_text; // per token, false for the special ones

    mode_type mode     = MODE_READ;
    bool      speaking = false; // the piece of text has more speech
    bool      ended    = false; // no text after this piece
    bool      wav_open = false; // the audio of the turn is not complete
    bool      eos_due  = false; // <|tts_eos|> is still to be decoded after the reply
    llama_token held   = LLAMA_TOKEN_NULL; // the token after the piece being spoken

    std::vector<llama_token> text;     // reading: the text
    size_t                   text_off = 0;
    std::vector<llama_token> piece_tokens;
    std::vector<float>       piece_hidden;

    std::string        voice_clip; // the clip of voice_rows
    std::vector<float> voice_rows;
    std::vector<float> h_state_buf;
    float              temp = -1.0f;

    // two-way conversation
    int          unit_step     = 0;     // tokens sampled in the spoken part of the unit
    llama_token  unit_token    = LLAMA_TOKEN_NULL; // the last text token, without its hidden state yet
    bool         turn_ended    = true;
    bool         cut           = false; // the caller stops the turn
    bool         turn_was_open = false; // the unit goes on with a turn
    bool         silent        = false; // the next token is not spoken
    bool         was_silent    = false; // the last one was not
    int          silent_step   = 0;     // tokens of the silent part of the unit
    bool         in_call       = false; // a call is being written, also over several units
    bool         call_done     = false; // the last token completed call
    bool         eos_owed      = false; // the last silent part was cut right after a call
    std::vector<llama_token> call_tokens;
    std::string              call;
};

// Moshi family (e.g. Hibiki): full duplex, the caller drives the backbone with the rows of an audio stream (mtmd_audio_stream)
// per frame: the caller decodes the stream row + h_state_out of the previous step, samples the text token from it,
// then step_gen() turns the text token and the hidden state into the codes of the frame (depformer) and decodes their audio
// h_state_out is the backbone embedding of the generated codes, to be added to the next stream row (zero before the first step)
class moshi_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    // the acoustic codes lag the semantic one by this many frames, see "delays" of the checkpoint
    static constexpr int acoustic_delay = 2;

    int32_t max_frames() const override { return 0; }

    void reset() override {
        n_step = 0;
        cb0_hist.clear();
        audio_pcm.clear();
        pcm_sent = 0;
        h_state_buf.clear();
        gen_state.reset();
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        if (inp->prompt_len > 0 || inp->speaker_ref) {
            LOG_ERR("mtmd_helper_gen_audio: the model answers an audio stream, it takes no prompt or speaker\n");
            return 2;
        }
        if (!inp->stream || inp->out_type != MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            LOG_ERR("mtmd_helper_gen_audio: the model only streams PCM\n");
            return 2;
        }
        const mtmd_gen_inp def = mtmd_gen_inp_default(mctx);
        temp  = inp->temp >= 0.0f ? inp->temp : def.temp;
        top_k = def.top_k;
        return init_gen_state(inp->seed) ? 0 : 1;
    }

    int32_t step_prompt(int32_t n_batch) override {
        GGML_UNUSED(n_batch);
        return 0;
    }

    bool next_is_text() const override {
        return true;
    }

    int32_t step_gen(llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) override {
        if (out_stop) {
            *out_stop = false;
        }
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type  = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.embd  = const_cast<float *>(h_state_in);
        inp.code0 = sampled;
        inp.top_k = top_k;
        inp.temp  = temp;
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || out.n_codes == 0) {
            LOG_ERR("mtmd_helper_gen_audio: depformer failed\n");
            return 1;
        }
        const std::vector<int32_t> codes(out.codes, out.codes + out.n_codes);
        const int n_q = (int) codes.size();
        h_state_buf.assign(out.embd, out.embd + n_embd);

        // the next row is position n_step + 1, its acoustic codes are still the initial ones at the start
        if (n_step + 1 <= acoustic_delay) {
            std::vector<int32_t> fb = codes;
            std::fill(fb.begin() + 1, fb.end(), code_initial);
            inp.codes   = fb.data();
            inp.n_codes = fb.size();
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: code embedding failed\n");
                return 1;
            }
            h_state_buf.assign(out.embd, out.embd + n_embd);
        }

        // frame f has the semantic code of step f and the acoustic codes of step f + acoustic_delay
        cb0_hist.push_back(codes[0]);
        if ((int) cb0_hist.size() > acoustic_delay) {
            std::vector<int32_t> frame = codes;
            frame[0] = cb0_hist.front();
            cb0_hist.erase(cb0_hist.begin());

            mtmd_gen_inp winp = mtmd_gen_inp_default(mctx);
            winp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            winp.codes   = frame.data();
            winp.n_codes = (size_t) n_q;
            mtmd_gen_out wout{};
            if (mtmd_gen_audio_process(mctx, gen_state.get(), &winp, &wout) != 0) {
                LOG_ERR("mtmd_helper_gen_audio: mimi decode failed\n");
                return 1;
            }
            audio_pcm.insert(audio_pcm.end(), wout.audio, wout.audio + wout.n_samples);
        }

        n_step++;
        *h_state_out = h_state_buf.data();
        return 0;
    }

    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) override {
        *out_sample_rate = info.sample_rate;
        // the audio delivered by the previous call is not needed again
        audio_pcm.erase(audio_pcm.begin(), audio_pcm.begin() + pcm_sent);
        if (out_n_samples) {
            *out_n_samples = (int64_t) audio_pcm.size();
        }
        *out_data     = (const char *) audio_pcm.data();
        *out_data_len = audio_pcm.size() * sizeof(float);
        pcm_sent = audio_pcm.size();
        return 0;
    }

    // every frame is decoded as soon as its codes are known
    int32_t flush() override {
        return 0;
    }

private:
    // the extra entry after the mimi codebook, see _get_initial_token() of the reference
    static constexpr int32_t code_initial = 2048;

    float   temp  = 0.8f;
    int32_t top_k = 250;

    int64_t n_step = 0;
    std::vector<int32_t> cb0_hist;    // semantic codes waiting for the acoustic codes of their frame
    std::vector<float>   audio_pcm;
    size_t               pcm_sent = 0;
    std::vector<float>   h_state_buf;
};

// Reverb-TTS: masked diffusion over 8 codebooks, ref: reverb_tts/sampler.py
// non-causal backbone: the prompt (text, reference frames) is decoded once,
// then each pass decodes the target frames after it and drops their kv
// main passes commit codebooks 0-1, two polish passes decide codebooks 2-7
// TODO: add the polish attention bias (+1) towards the reference frames
class reverb_gen_audio_pipeline : public mtmd_gen_audio_pipeline {
public:
    using mtmd_gen_audio_pipeline::mtmd_gen_audio_pipeline;

    // the length is estimated from the text
    int32_t max_frames() const override { return 0; }
    bool supports_speed() const override { return true; }
    // flow_steps = number of main passes
    bool supports_flow_steps() const override { return true; }

    bool check_context() const override {
        if (llama_get_causal_attn(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: reverb needs a context with non-causal attention\n");
            return false;
        }
        for (const char * tok : { "<|denoise|>", "<|lang_start|>", "<|text_start|>", "<|text_end|>" }) {
            if (find_special_token(vocab, tok) == LLAMA_TOKEN_NULL) {
                LOG_ERR("mtmd_helper_gen_audio: the vocab of the backbone has no %s token\n", tok);
                return false;
            }
        }
        return true;
    }

    void reset() override {
        pieces.clear();
        ref_rows.clear();
        n_ref = 0;
        i_piece = 0;
        i_pass = 0;
        tokens.clear();
        audio.clear();
        wav.clear();
        decoded = false;
        sent    = false;
    }

    int32_t set_input(const mtmd_helper_gen_audio_inp * inp) override {
        reset();
        if (!inp->prompt || inp->prompt_len == 0 || inp->seq_id < 0 || (uint32_t) inp->seq_id >= llama_n_seq_max(lctx)) {
            LOG_ERR("mtmd_helper_gen_audio: reverb requires a prompt\n");
            return 1;
        }
        seq_id   = inp->seq_id;
        out_type = inp->out_type;
        stream   = inp->stream;
        n_steps  = inp->flow_steps > 0 ? inp->flow_steps : n_steps_default;
        seed     = inp->seed == UINT32_MAX ? std::random_device{}() : inp->seed;

        std::string lang = inp->lang && inp->lang[0] ? inp->lang : "en";
        for (const auto & [code, name] : tts_lang_codes) {
            if (lang == name) {
                lang = code;
            }
        }
        static const char * langs[] = { "de", "en", "es", "fr", "it", "pl", "pt" };
        if (std::none_of(std::begin(langs), std::end(langs), [&](const char * l) { return lang == l; })) {
            LOG_WRN("mtmd_helper_gen_audio: reverb speaks de, en, es, fr, it, pl and pt, \"%s\" gives unpredictable output\n", lang.c_str());
        }

        // reference: frame rows, transcript ids and speaking time in frames
        std::vector<llama_token> ref_ids;
        int n_speech = 0;
        mtmd::bitmap_ptr voice;
        mtmd_bitmap * ref = inp->speaker_ref;
        if (!ref) {
            const char * name = mtmd_gen_audio_voice_name(mctx, 0);
            voice.reset(name ? mtmd_gen_audio_get_voice(mctx, name) : nullptr);
            if (!voice) {
                LOG_ERR("mtmd_helper_gen_audio: reverb needs a voice or a speaker clip with its transcript\n");
                return 1;
            }
            ref = voice.get();
        }
        mtmd::bitmap_ptr raised;
        if (mtmd_bitmap_is_voice(ref)) {
            if (inp->speaker_ref_text) {
                LOG_WRN("mtmd_helper_gen_audio: a voice has its own transcript, the speaker text is ignored\n");
            }
            const std::string name = std::string("voice.") + mtmd_bitmap_get_id(ref);
            std::vector<float> ids(mtmd_gen_audio_read_tensor(mctx, (name + ".text").c_str(), nullptr, 0));
            float speech = 0.0f;
            if (ids.empty() || mtmd_gen_audio_read_tensor(mctx, (name + ".text").c_str(), ids.data(), ids.size()) != ids.size() ||
                    mtmd_gen_audio_read_tensor(mctx, (name + ".speech").c_str(), &speech, 1) != 1) {
                LOG_ERR("mtmd_helper_gen_audio: incomplete voice \"%s\"\n", mtmd_bitmap_get_id(ref));
                return 1;
            }
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            for (float id : ids) {
                if (!(id >= 0.0f && id < (float) n_vocab)) {
                    LOG_ERR("mtmd_helper_gen_audio: invalid transcript of voice \"%s\"\n", mtmd_bitmap_get_id(ref));
                    return 1;
                }
                ref_ids.push_back((llama_token) id);
            }
            n_speech = std::isfinite(speech) ? (int) speech : 0;
        } else {
            if (!inp->speaker_ref_text || !inp->speaker_ref_text[0]) {
                LOG_ERR("mtmd_helper_gen_audio: reverb needs the transcript of the speaker clip (--tts-speaker-text)\n");
                return 1;
            }
            ref_ids = tokenize(clean_text(inp->speaker_ref_text));
            const float * pcm = (const float *) mtmd_bitmap_get_data(ref);
            const size_t  n   = mtmd_bitmap_get_n_bytes(ref) / sizeof(float);
            if (!pcm || n == 0) {
                LOG_ERR("mtmd_helper_gen_audio: empty speaker clip\n");
                return 1;
            }
            // a quiet clip makes quiet takes, see raise_quiet() of the reference
            std::vector<float> samples(pcm, pcm + n);
            if (raise_quiet(samples)) {
                raised.reset(mtmd_bitmap_init_from_audio(samples.size(), samples.data()));
                ref = raised.get();
            }
            n_speech = (int) std::nearbyint(speech_seconds(samples) * frame_rate);
        }
        if (!encode_speaker(ref, ref_rows)) {
            return 1;
        }
        n_ref = (int) (ref_rows.size() / n_embd);
        if (n_ref == 0 || ref_ids.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: empty reference\n");
            return 1;
        }
        const int pace = std::max(1, std::min(n_speech > 0 ? n_speech : n_ref, n_ref));

        // non-causal: the prompt and the target must each fit in one ubatch
        const int n_max = (int) std::min(llama_n_ubatch(lctx), llama_n_ctx_seq(lctx) / 2);
        const std::string head = "<|denoise|><|lang_start|>" + lang + "<|lang_end|><|instruct_start|>None<|instruct_end|><|text_start|>";
        const std::vector<llama_token> head_ids = tokenize(head, true);
        const llama_token text_end = find_special_token(vocab, "<|text_end|>");
        const std::string ref_text = detokenize(ref_ids);
        const std::string text = clean_text(std::string(inp->prompt, inp->prompt_len));
        if (text.empty()) {
            LOG_ERR("mtmd_helper_gen_audio: empty prompt\n");
            return 1;
        }

        const int longest = std::min(longest_frames, n_max);
        const int shortest = std::min(piece_frames, n_max);
        for (const std::string & part : split_text(text, ref_text, pace, longest, shortest)) {
            piece p;
            p.ids = head_ids;
            p.ids.insert(p.ids.end(), ref_ids.begin(), ref_ids.end());
            const std::vector<llama_token> tail = tokenize(" " + part);
            p.ids.insert(p.ids.end(), tail.begin(), tail.end());
            p.ids.push_back(text_end);
            p.n_frames = std::max(1, (int) std::nearbyint(estimate_frames(part, ref_text, pace) / inp->speed));
            if (p.n_frames > n_max) {
                LOG_WRN("mtmd_helper_gen_audio: a sentence needs %d frames, cut to %d (n_ubatch)\n", p.n_frames, n_max);
                p.n_frames = n_max;
            }
            if ((int) p.ids.size() + n_ref > n_max) {
                LOG_ERR("mtmd_helper_gen_audio: the prompt (%d rows) does not fit in n_ubatch (%d), use a shorter reference or a larger -ub\n",
                        (int) p.ids.size() + n_ref, n_max);
                return 1;
            }
            pieces.push_back(std::move(p));
        }

        if (!init_gen_state(seed)) {
            return 1;
        }
        return 0;
    }

    // one call = the prompt of a piece, or one sampler pass
    int32_t step_prompt(int32_t) override {
        if (pieces.empty()) {
            return -1;
        }
        const int n_units = n_steps + 3; // prompt, main passes, two polish passes
        if (i_piece == pieces.size()) {
            return 0;
        }
        piece & p = pieces[i_piece];
        bool ok = true;
        if (i_pass == 0) {
            ok = decode_prompt(p);
            tokens.assign((size_t) p.n_frames * n_cb, mask_code);
            rng.seed(seed + (uint32_t) i_piece);
        } else if (i_pass <= n_steps) {
            ok = main_pass(p, i_pass - 1);
        } else if (i_pass == n_steps + 1) {
            // codebooks 2-3, keep the log-probs of 4-7 for the guidance
            ok = run_pass(p, polish_first);
            for (int f = 0; ok && f < p.n_frames; f++) {
                for (int c = 2; c < 4; c++) {
                    tokens[(size_t) f * n_cb + c] = argmax(&polish_first[((size_t) f * n_cb + c) * n_code], n_code);
                }
            }
        } else {
            // codebooks 4-7: second + guidance * (second - first)
            std::vector<float> second;
            ok = run_pass(p, second);
            std::vector<float> x(n_code);
            for (int f = 0; ok && f < p.n_frames; f++) {
                for (int c = 4; c < n_cb; c++) {
                    const size_t off = ((size_t) f * n_cb + c) * n_code;
                    for (int k = 0; k < n_code; k++) {
                        x[k] = second[off + k] + polish_guidance * (second[off + k] - polish_first[off + k]);
                    }
                    tokens[(size_t) f * n_cb + c] = argmax(x.data(), n_code);
                }
            }
            p.codes = tokens;
            polish_first.clear();
        }
        if (!ok) {
            return -1;
        }
        if (++i_pass == n_units) {
            i_pass = 0;
            i_piece++;
        }
        return (int32_t) ((pieces.size() - i_piece) * n_units - i_pass);
    }

    // nothing is generated step by step
    int32_t step_gen(llama_token, const float *, const float ** h_state_out, bool * out_stop) override {
        *h_state_out = nullptr;
        *out_stop = true;
        return !pieces.empty() && i_piece == pieces.size() ? 0 : 1;
    }

    int32_t get_output(int32_t * sample_rate, const char ** data, size_t * data_len, int64_t * n_samples) override {
        *sample_rate = info.sample_rate;
        *data_len = 0;
        if (n_samples) { *n_samples = 0; }
        if (stream) {
            // the audio comes out in one chunk after flush()
            if (!decoded || sent) {
                return 0;
            }
            sent = true;
        } else if (!decode_audio()) {
            return 1;
        }
        if (n_samples) { *n_samples = audio.size(); }
        if (out_type == MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM) {
            *data = (const char *) audio.data();
            *data_len = audio.size() * sizeof(float);
        } else {
            wav.clear();
            if (!write_wav16(wav, audio, info.sample_rate)) {
                return 1;
            }
            *data = wav.data();
            *data_len = wav.size();
        }
        return 0;
    }

    int32_t flush() override {
        return decode_audio() ? 0 : 1;
    }

private:
    struct piece {
        std::vector<llama_token> ids; // prompt text, the reference frames follow
        int n_frames = 0;
        std::vector<int32_t> codes;   // [n_frames, n_cb]
    };

    // SamplerConfig of the reference
    static constexpr int   n_steps_default      = 8;
    static constexpr float remask_ratio         = 0.25f;
    static constexpr float t_shift              = 0.1f;
    static constexpr float codebook_penalty     = 5.0f;
    static constexpr float position_temperature = 5.0f;
    static constexpr float polish_guidance      = 0.5f;

    static constexpr int   n_cb      = 8;
    static constexpr int   n_code    = 1024;
    static constexpr int   mask_code = 1024;
    static constexpr float frame_rate = 25.0f;
    static constexpr int   longest_frames = 750; // longer text is split into pieces of ~piece_frames
    static constexpr int   piece_frames   = 375;
    static constexpr float end_cut        = 0.2f; // seconds, the codec can leave a noise burst at the end
    static constexpr float silence_db     = -50.0f;
    static constexpr int   wav_core       = 64;  // frames per GEN_WAV tile, plus wav_ctx on each side
    static constexpr int   wav_ctx        = 16;

    std::vector<llama_token> tokenize(const std::string & text, bool special = false) const {
        std::vector<llama_token> ids(text.size() + 16);
        const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false, special);
        ids.resize(std::max(n, 0));
        return ids;
    }

    std::string detokenize(const std::vector<llama_token> & ids) const {
        std::string out;
        char buf[256];
        for (llama_token id : ids) {
            const int32_t n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            if (n > 0) {
                out.append(buf, n);
            }
        }
        return out;
    }

    // prepare_text() without the verbalizer: no brackets, single spaces
    static std::string clean_text(const std::string & text) {
        std::string out;
        for (char c : text) {
            if (strchr("()[]{}", c)) {
                continue;
            }
            const bool space = std::isspace((unsigned char) c);
            if (space && (out.empty() || out.back() == ' ')) {
                continue;
            }
            out += space ? ' ' : c;
        }
        while (!out.empty() && out.back() == ' ') {
            out.pop_back();
        }
        return out;
    }

    // spoken weight by unicode category, see estimate_frames() of the reference
    // note: the categories are approximated for the 7 supported languages
    static float text_weight(const std::string & text) {
        float w = 0.0f;
        for (size_t i = 0; i < text.size();) {
            const unsigned char c0 = (unsigned char) text[i];
            const size_t n = c0 < 0x80 ? 1 : c0 < 0xE0 ? 2 : c0 < 0xF0 ? 3 : 4;
            uint32_t cp = n == 1 ? c0 : c0 & (0xFF >> (n + 1));
            for (size_t j = 1; j < n && i + j < text.size(); j++) {
                cp = (cp << 6) | ((unsigned char) text[i + j] & 0x3F);
            }
            i += n;
            const bool sep   = cp == 0x20 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
                               cp == 0x202F || cp == 0x205F || cp == 0x3000;
            const bool mark  = (cp >= 0x300 && cp <= 0x36F) || (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0x1DC0 && cp <= 0x1DFF) ||
                               (cp >= 0x20D0 && cp <= 0x20FF) || (cp >= 0xFE20 && cp <= 0xFE2F);
            const bool digit = (cp >= '0' && cp <= '9') || cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE) ||
                               (cp >= 0x2070 && cp <= 0x2089) || (cp >= 0x2150 && cp <= 0x218B) || (cp >= 0x2460 && cp <= 0x24FF);
            const bool punct = (cp < 0x80 && std::ispunct((int) cp)) ||
                               (cp >= 0xA1 && cp <= 0xBF && cp != 0xAA && cp != 0xAD && cp != 0xB5 && cp != 0xBA && !digit) ||
                               cp == 0xD7 || cp == 0xF7 || (cp >= 0x2010 && cp <= 0x2027) || (cp >= 0x2030 && cp <= 0x205E) ||
                               (cp >= 0x20A0 && cp <= 0x20CF) || (cp >= 0x2190 && cp <= 0x23FF);
            w += sep ? 0.2f : mark ? 0.0f : digit ? 3.5f : punct ? 0.5f : 1.0f;
        }
        return w;
    }

    // target frames: text weight at the speaking rate of the reference
    static int estimate_frames(const std::string & text, const std::string & ref_text, int ref_frames) {
        double frames = text_weight(text) / (text_weight(ref_text) / ref_frames);
        if (frames < 50.0) {
            frames = 50.0 * std::cbrt(frames / 50.0);
        }
        return std::max(1, (int) frames);
    }

    // whole text, or ~piece frames cut at sentence ends; a long sentence stays whole
    static std::vector<std::string> split_text(const std::string & text, const std::string & ref_text, int ref_frames, int longest, int piece) {
        if (estimate_frames(text, ref_text, ref_frames) <= longest) {
            return { text };
        }
        std::vector<std::string> sentences;
        size_t start = 0;
        for (size_t i = 0; i < text.size(); i++) {
            if (strchr(".!?", text[i]) && i + 1 < text.size() && text[i + 1] == ' ') {
                sentences.push_back(text.substr(start, i + 1 - start));
                start = i + 2;
            }
        }
        sentences.push_back(text.substr(start));
        std::vector<std::string> pieces;
        for (const auto & s : sentences) {
            if (!pieces.empty() && estimate_frames(pieces.back() + " " + s, ref_text, ref_frames) <= piece) {
                pieces.back() += " " + s;
            } else {
                pieces.push_back(s);
            }
        }
        return pieces;
    }

    // dBFS of each 10 ms window
    static std::vector<float> levels(const float * x, size_t n, size_t window, double scale = 1.0) {
        std::vector<float> out(n / window);
        for (size_t w = 0; w < out.size(); w++) {
            double sum = 0.0;
            for (size_t i = 0; i < window; i++) {
                const double v = x[w * window + i] * scale;
                sum += v * v;
            }
            out[w] = (float) (20.0 * std::log10(std::sqrt(sum / window) + 1e-10));
        }
        return out;
    }

    // raise_quiet(): below -40 dBFS RMS -> -20 dBFS, peak capped at 0.99
    static bool raise_quiet(std::vector<float> & x) {
        double sum = 0.0;
        float peak = 0.0f;
        for (float v : x) {
            sum += (double) v * v;
            peak = std::max(peak, std::fabs(v));
        }
        const double rms = std::sqrt(sum / x.size());
        if (rms == 0.0 || 20.0 * std::log10(rms) >= -40.0) {
            return false;
        }
        const float gain = (float) std::min(std::pow(10.0, -20.0 / 20.0) / rms, 0.99 / peak);
        for (auto & v : x) {
            v *= gain;
        }
        return true;
    }

    // speech_length(): seconds without the silent edges, pauses capped at 0.5 s
    float speech_seconds(const std::vector<float> & x) const {
        const size_t window = (size_t) info.sample_rate / 100;
        const size_t count  = x.size() / window;
        if (count == 0) {
            return (float) x.size() / info.sample_rate;
        }
        double sum = 0.0;
        for (size_t i = 0; i < count * window; i++) {
            sum += (double) x[i] * x[i];
        }
        const double rms = std::sqrt(sum / (count * window));
        const std::vector<float> level = levels(x.data(), count * window, window, 0.1 / std::max(rms, 1e-8));
        std::vector<int> loud;
        for (size_t w = 0; w < level.size(); w++) {
            if (level[w] >= silence_db) {
                loud.push_back((int) w);
            }
        }
        if (loud.empty()) {
            return (float) x.size() / info.sample_rate;
        }
        int kept = (int) loud.size();
        for (size_t i = 1; i < loud.size(); i++) {
            kept += std::min(loud[i] - loud[i - 1] - 1, 50);
        }
        const int edges = std::min(loud.front(), 10) + std::min((int) count - 1 - loud.back(), 20);
        return (kept + edges) / 100.0f;
    }

    // trim_silence(): keep 0.1 s of the silent edges; a lone sound <= 120 ms at an edge is a codec burst
    std::vector<float> trim_silence(const std::vector<float> & x) const {
        const size_t window = (size_t) info.sample_rate / 100;
        const std::vector<float> level = levels(x.data(), x.size(), window);
        std::vector<std::pair<int, int>> sounds; // [first, last] loud window, split by > 200 ms of silence
        for (int w = 0; w < (int) level.size(); w++) {
            if (level[w] < silence_db) {
                continue;
            }
            if (!sounds.empty() && w - sounds.back().second <= 20) {
                sounds.back().second = w;
            } else {
                sounds.push_back({ w, w });
            }
        }
        if (sounds.empty()) {
            return x;
        }
        auto loud_windows = [&](const std::pair<int, int> & s) {
            int n = 0;
            for (int w = s.first; w <= s.second; w++) {
                n += level[w] >= silence_db;
            }
            return n;
        };
        if (sounds.size() > 1 && loud_windows(sounds.front()) <= 12) {
            sounds.erase(sounds.begin());
        }
        if (sounds.size() > 1 && loud_windows(sounds.back()) <= 12) {
            sounds.pop_back();
        }
        const size_t a = (size_t) std::max(sounds.front().first - 10, 0) * window;
        const size_t b = (size_t) std::min(sounds.back().second + 1 + 10, (int) level.size()) * window;
        return std::vector<float>(x.begin() + a, x.begin() + b);
    }


    static int argmax(const float * x, int n) {
        return (int) (std::max_element(x, x + n) - x);
    }

    bool decode_prompt(const piece & p) {
        if (!llama_memory_seq_rm(llama_get_memory(lctx), seq_id, 0, -1)) {
            LOG_ERR("mtmd_helper_gen_audio: cannot clear the sequence\n");
            return false;
        }
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        llama_pos pos = 0;
        for (llama_token id : p.ids) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), seq_id, id);
            if (idx < 0) {
                return false;
            }
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            pos++;
        }
        for (int i = 0; i < n_ref; i++) {
            const int32_t idx = llama_batch_ext_add_embd(batch.get(), seq_id, { ref_rows.data() + (size_t) i * n_embd, 1, (size_t) n_embd });
            if (idx < 0) {
                return false;
            }
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            pos++;
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: reverb prompt decode failed\n");
            return false;
        }
        return true;
    }

    // one pass over the target, log-probs [n_frames, n_cb, n_code]
    bool run_pass(const piece & p, std::vector<float> & lp) {
        const int n = p.n_frames;
        mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.codes   = tokens.data();
        inp.n_codes = tokens.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || out.n_feats != (size_t) n * n_embd) {
            LOG_ERR("mtmd_helper_gen_audio: reverb target rows failed\n");
            return false;
        }
        const std::vector<float> rows(out.feats, out.feats + out.n_feats);

        const llama_pos pos0 = (llama_pos) (p.ids.size() + n_ref);
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        for (int i = 0; i < n; i++) {
            const int32_t   idx = llama_batch_ext_add_embd(batch.get(), seq_id, { rows.data() + (size_t) i * n_embd, 1, (size_t) n_embd });
            const llama_pos pos = pos0 + i;
            if (idx < 0) {
                return false;
            }
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            llama_batch_ext_set_output_embd(batch.get(), idx, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("mtmd_helper_gen_audio: reverb pass decode failed\n");
            return false;
        }
        std::vector<float> hidden((size_t) n * n_embd);
        for (int i = 0; i < n; i++) {
            const float * h = llama_get_embeddings_ith(lctx, i);
            if (!h) {
                return false;
            }
            std::copy(h, h + n_embd, hidden.begin() + (size_t) i * n_embd);
        }
        // drop the target kv, the next pass sees the prompt only
        llama_memory_seq_rm(llama_get_memory(lctx), seq_id, pos0, -1);

        inp = mtmd_gen_inp_default(mctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.feats   = hidden.data();
        inp.n_feats = hidden.size();
        if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || out.n_feats != (size_t) n * n_cb * (n_code + 1)) {
            LOG_ERR("mtmd_helper_gen_audio: reverb heads failed\n");
            return false;
        }
        // log_softmax over 1025 entries, the mask is never a prediction
        lp.resize((size_t) n * n_cb * n_code);
        for (size_t r = 0; r < (size_t) n * n_cb; r++) {
            const float * x = out.feats + r * (n_code + 1);
            const float mx = *std::max_element(x, x + n_code + 1);
            double sum = 0.0;
            for (int k = 0; k <= n_code; k++) {
                sum += std::exp((double) (x[k] - mx));
            }
            const float lse = mx + (float) std::log(sum);
            for (int k = 0; k < n_code; k++) {
                lp[r * n_code + k] = x[k] - lse;
            }
        }
        return true;
    }

    // commit the most confident codes of codebooks 0-1 (gumbel noise), remask the doubted ones
    bool main_pass(const piece & p, int step) {
        std::vector<float> lp;
        if (!run_pass(p, lp)) {
            return false;
        }
        const int  n    = p.n_frames;
        const bool last = step == n_steps - 1;
        auto t_at = [&](int i) {
            const double u = (double) i / n_steps;
            return t_shift * u / (1.0 - (1.0 - t_shift) * u);
        };

        // slots are codebook-major like the reference: s = c * n + f
        std::vector<int>   pred(2 * n);
        std::vector<float> conf(2 * n);
        std::vector<int>   masked, revealed;
        for (int c = 0; c < 2; c++) {
            for (int f = 0; f < n; f++) {
                const float * x = &lp[((size_t) f * n_cb + c) * n_code];
                const int s = c * n + f;
                pred[s] = argmax(x, n_code);
                conf[s] = x[pred[s]];
                (tokens[(size_t) f * n_cb + c] == mask_code ? masked : revealed).push_back(s);
            }
        }
        const int left  = (int) masked.size();
        const int quota = (int) std::ceil(2.0 * n * (t_at(step + 1) - t_at(step)));
        const int k     = last ? left : std::min(left, quota);

        // noise for every slot, in the order of the reference
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        std::vector<float> score(2 * n);
        for (int s = 0; s < 2 * n; s++) {
            const double g = -std::log(-std::log(uni(rng) + 1e-10) + 1e-10);
            score[s] = (float) ((conf[s] - codebook_penalty * (s / n)) / position_temperature + g);
        }
        std::vector<int> order = masked;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });

        std::vector<int32_t> updated(2 * n);
        for (int s = 0; s < 2 * n; s++) {
            updated[s] = tokens[(size_t) (s % n) * n_cb + s / n];
        }
        for (int i = 0; i < k; i++) {
            updated[order[i]] = pred[order[i]];
        }
        if (!last) {
            // remask the least likely held codes, remask_ratio of the new commits
            const int count = std::min((int) std::nearbyint(remask_ratio * k), (int) revealed.size());
            std::vector<int> doubt = revealed;
            auto likely = [&](int s) {
                return lp[((size_t) (s % n) * n_cb + s / n) * n_code + std::min<int32_t>(tokens[(size_t) (s % n) * n_cb + s / n], n_code - 1)];
            };
            std::stable_sort(doubt.begin(), doubt.end(), [&](int a, int b) { return likely(a) < likely(b); });
            for (int i = 0; i < count; i++) {
                updated[doubt[i]] = mask_code;
            }
        }
        for (int s = 0; s < 2 * n; s++) {
            tokens[(size_t) (s % n) * n_cb + s / n] = updated[s];
        }
        return true;
    }

    // decode in tiles with context, then end cut and trim each piece
    bool decode_audio() {
        if (decoded) {
            return true;
        }
        if (pieces.empty() || i_piece != pieces.size()) {
            return false;
        }
        const size_t hop = (size_t) info.sample_rate / (size_t) frame_rate;
        for (const auto & p : pieces) {
            std::vector<float> take;
            for (int a = 0; a < p.n_frames; a += wav_core) {
                const int lo = std::max(0, a - wav_ctx);
                const int hi = std::min(p.n_frames, a + wav_core + wav_ctx);
                const int n_core = std::min(wav_core, p.n_frames - a);
                std::vector<int32_t> codes(p.codes.begin() + (size_t) lo * n_cb, p.codes.begin() + (size_t) hi * n_cb);
                mtmd_gen_inp inp = mtmd_gen_inp_default(mctx);
                inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                inp.codes   = codes.data();
                inp.n_codes = codes.size();
                mtmd_gen_out out{};
                if (mtmd_gen_audio_process(mctx, gen_state.get(), &inp, &out) != 0 || out.n_samples != (size_t) (hi - lo) * hop) {
                    LOG_ERR("mtmd_helper_gen_audio: reverb codec decode failed\n");
                    return false;
                }
                const size_t off = (size_t) (a - lo) * hop;
                take.insert(take.end(), out.audio + off, out.audio + off + (size_t) n_core * hop);
            }
            take.resize(take.size() - std::min(take.size(), (size_t) (end_cut * info.sample_rate)));
            take = trim_silence(take);
            audio.insert(audio.end(), take.begin(), take.end());
        }
        decoded = true;
        return true;
    }

    llama_seq_id seq_id = 0;
    int      n_steps = n_steps_default;
    uint32_t seed    = 0;
    std::mt19937 rng;

    std::vector<piece> pieces;
    std::vector<float> ref_rows; // backbone rows of the reference frames
    int    n_ref   = 0;
    size_t i_piece = 0;
    int    i_pass  = 0; // 0 = prompt, then the main passes, then the two polish passes
    std::vector<int32_t> tokens;       // [n_frames, n_cb], the piece being sampled
    std::vector<float>   polish_first; // log-probs of the first polish pass

    std::vector<float> audio;
    std::vector<char>  wav;
    mtmd_helper_gen_audio_outtype out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    bool stream  = false;
    bool decoded = false;
    bool sent    = false;
};

static std::unique_ptr<mtmd_gen_audio_pipeline> make_pipeline(llama_context * lctx, mtmd_context * mctx) {
    switch (mtmd_gen_audio_get_info(mctx).type) {
        case MTMD_GEN_AUDIO_TYPE_QWEN3TTS:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new qwen3tts_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_POCKETTTS:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new pockettts_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_SOPRANO:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new soprano_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_KOKORO:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new kokoro_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_TINY_VOCA:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new tiny_voca_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_LFM3A:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new lfm3a_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_CHATTERBOX:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new chatterbox_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_DRAMA3:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new drama3_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_ZONOS3:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new zonos3_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_YUE2:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new yue2_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new music3_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_ACE_MUSIC:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new ace_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_FISH_S2:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new fish_s2_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_MOSHI:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new moshi_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_VOXCPM2:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new voxcpm2_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_LONGCAT_NEXT:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new longcat_next_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_MINICPMO:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new minicpmo_gen_audio_pipeline(lctx, mctx));
        case MTMD_GEN_AUDIO_TYPE_REVERB:
            return std::unique_ptr<mtmd_gen_audio_pipeline>(new reverb_gen_audio_pipeline(lctx, mctx));
        default:
            return nullptr;
    }
}

struct mtmd_helper_gen_audio {
    llama_context * lctx = nullptr;
    std::unique_ptr<mtmd_gen_audio_pipeline> pipeline;
};

mtmd_helper_gen_audio * mtmd_helper_gen_audio_init(struct llama_context * lctx, struct mtmd_context * mctx) {
    auto * ctx = new mtmd_helper_gen_audio();
    ctx->lctx     = lctx;
    ctx->pipeline = make_pipeline(lctx, mctx);
    if (ctx->pipeline && !ctx->pipeline->check_context()) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void mtmd_helper_gen_audio_free(mtmd_helper_gen_audio * ctx) {
    delete ctx;
}

int32_t mtmd_helper_gen_audio_max_frames(const mtmd_helper_gen_audio * ctx) {
    return ctx && ctx->pipeline ? ctx->pipeline->max_frames() : 0;
}

void mtmd_helper_gen_audio_reset(mtmd_helper_gen_audio * ctx) {
    if (ctx && ctx->pipeline) {
        ctx->pipeline->reset();
    }
}

struct mtmd_helper_gen_audio_inp mtmd_helper_gen_audio_inp_default(void) {
    mtmd_helper_gen_audio_inp inp{};
    inp.top_k    = 50;
    inp.top_p    = 1.0f;
    inp.temp     = -1.0f; // model default
    inp.seed     = UINT32_MAX; // random
    inp.speed    = 1.0f;
    inp.loudness = 0.0f;
    inp.cfg_scale  = 0.0f; // model default
    inp.flow_steps = 0;    // model default
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    return inp;
}

int32_t mtmd_helper_gen_audio_set_input(mtmd_helper_gen_audio * ctx, const mtmd_helper_gen_audio_inp * inp) {
    if (!ctx->pipeline) {
        LOG_ERR("mtmd_helper_gen_audio: unsupported or missing gen-audio pipeline\n");
        return 1;
    }
    if (inp->n_past > 0 && !ctx->pipeline->supports_continue()) {
        LOG_ERR("mtmd_helper_gen_audio: the pipeline cannot continue a sequence\n");
        return 1;
    }
    if (inp->tools && !ctx->pipeline->supports_tools()) {
        LOG_ERR("mtmd_helper_gen_audio: the model does not call tools while it speaks\n");
        return 2;
    }
    if (!std::isfinite(inp->speed) || inp->speed <= 0.0f || !std::isfinite(inp->loudness) || inp->loudness > 0.0f) {
        LOG_ERR("mtmd_helper_gen_audio: speed must be > 0 and loudness < 0 LUFS (0 = model default)\n");
        return 2;
    }
    if (inp->speed != 1.0f && !ctx->pipeline->supports_speed()) {
        LOG_ERR("mtmd_helper_gen_audio: the model does not support speed\n");
        return 2;
    }
    if (inp->loudness != 0.0f && !ctx->pipeline->supports_delivery()) {
        LOG_ERR("mtmd_helper_gen_audio: the model does not support loudness\n");
        return 2;
    }
    if (!std::isfinite(inp->cfg_scale) || inp->cfg_scale < 0.0f) {
        LOG_ERR("mtmd_helper_gen_audio: cfg_scale must be > 0 (0 = model default)\n");
        return 2;
    }
    if (inp->cfg_scale != 0.0f && !ctx->pipeline->supports_cfg()) {
        LOG_ERR("mtmd_helper_gen_audio: the model does not support cfg_scale\n");
        return 2;
    }
    if (inp->flow_steps < 0 || inp->flow_steps > 1024) {
        LOG_ERR("mtmd_helper_gen_audio: flow_steps must be in [1, 1024] (0 = model default)\n");
        return 2;
    }
    if (inp->flow_steps != 0 && !ctx->pipeline->supports_flow_steps()) {
        LOG_ERR("mtmd_helper_gen_audio: the model does not support flow_steps\n");
        return 2;
    }
    ctx->pipeline->logit_bias.clear();
    return ctx->pipeline->set_input(inp);
}

int32_t mtmd_helper_gen_audio_step_prompt(mtmd_helper_gen_audio * ctx, int32_t n_batch) {
    if (!ctx->pipeline) {
        return -1;
    }
    // the context may use a smaller n_batch than requested (e.g. clamped to n_ctx), llama_process() would fail above it
    if (n_batch <= 0 || (uint32_t) n_batch > llama_n_batch(ctx->lctx)) {
        LOG_ERR("mtmd_helper_gen_audio: n_batch must be in [1, %u], got %d\n", llama_n_batch(ctx->lctx), n_batch);
        return -1;
    }
    return ctx->pipeline->step_prompt(n_batch);
}

bool mtmd_helper_gen_audio_next_is_text(mtmd_helper_gen_audio * ctx) {
    return ctx->pipeline && ctx->pipeline->next_is_text();
}

bool mtmd_helper_gen_audio_uses_sampled(const mtmd_helper_gen_audio * ctx) {
    return !ctx->pipeline || ctx->pipeline->uses_sampled();
}

llama_token mtmd_helper_gen_audio_sample(mtmd_helper_gen_audio * ctx) {
    return ctx->pipeline ? ctx->pipeline->sample() : LLAMA_TOKEN_NULL;
}

bool mtmd_helper_gen_audio_is_silent(const mtmd_helper_gen_audio * ctx, const char ** tool_call) {
    *tool_call = nullptr;
    return ctx->pipeline && ctx->pipeline->is_silent(tool_call);
}

const llama_logit_bias * mtmd_helper_gen_audio_get_logit_bias(mtmd_helper_gen_audio * ctx, size_t * n_bias) {
    *n_bias = ctx->pipeline ? ctx->pipeline->logit_bias.size() : 0;
    return *n_bias ? ctx->pipeline->logit_bias.data() : nullptr;
}

int32_t mtmd_helper_audio_stream_get_logit_bias(const mtmd_context * mctx, const llama_model * model,
                                                llama_logit_bias * out, int32_t n_max) {
    std::vector<llama_logit_bias> bias;
    if (mtmd_gen_audio_get_info(mctx).type == MTMD_GEN_AUDIO_TYPE_LFM3A) {
        // LFM3-Audio live ASR: only <|text_end|> ends the text of a chunk, the stream adds the final <|mixed_end|>
        const llama_vocab * vocab = llama_model_get_vocab(model);
        for (const char * piece : { "<|mixed_end|>", "<|mixed_start|>", "<|audio_start|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>" }) {
            const llama_token tok = find_special_token(vocab, piece);
            if (tok != LLAMA_TOKEN_NULL) {
                bias.push_back({ tok, -INFINITY });
            }
        }
    }
    for (int32_t i = 0; i < n_max && i < (int32_t) bias.size(); i++) {
        out[i] = bias[i];
    }
    return (int32_t) bias.size();
}

int32_t mtmd_helper_gen_audio_step_gen(mtmd_helper_gen_audio * ctx, llama_token sampled,
                                       const float * h_state_in, const float ** h_state_out,
                                       bool * out_stop) {
    if (!ctx->pipeline) {
        return 1;
    }
    bool stop = false;
    const int32_t ret = ctx->pipeline->step_gen(sampled, h_state_in, h_state_out, &stop);
    if (out_stop) {
        *out_stop = stop;
    }
    return ret;
}

int32_t mtmd_helper_gen_audio_get_output(mtmd_helper_gen_audio * ctx, int32_t * out_sample_rate,
                                         const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) {
    if (!ctx->pipeline) {
        return 1;
    }
    return ctx->pipeline->get_output(out_sample_rate, out_data, out_data_len, out_n_samples);
}

int32_t mtmd_helper_gen_audio_flush(mtmd_helper_gen_audio * ctx) {
    if (!ctx->pipeline) {
        return 1;
    }
    return ctx->pipeline->flush();
}
