#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"

#include <stddef.h>
#include <stdint.h>

#include <map>
#include <memory>
#include <random>
#include <functional>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// runs the graphs of one mtmd_model on the shared backends and scheduler

enum mtmd_flash_attn_type {
    MTMD_FLASH_ATTN_TYPE_AUTO     = -1,
    MTMD_FLASH_ATTN_TYPE_DISABLED = 0,
    MTMD_FLASH_ATTN_TYPE_ENABLED  = 1,
};

struct mtmd_subctx_params {
    enum mtmd_flash_attn_type flash_attn_type;
    bool warmup;
    // the subcontext is the only user of the shared scheduler, so a graph it allocated stays allocated between calls
    bool sched_exclusive = false;
    // the largest number of tiles that are encoded together, reserved by the warmup (see mtmd_encode_tiles)
    int n_tiles = 1;
};

// the device the weights and the graphs are placed on, nullptr means CPU
ggml_backend_dev_t mtmd_select_device(bool use_gpu, ggml_backend_dev_t device);

// a meta device that splits the vision encoder of fname over devs (tensor parallel), nullptr if the model does not support it
ggml_backend_dev_t mtmd_split_device(const char * fname, const ggml_backend_dev_t * devs, size_t n_devs);

// shared by the subcontexts, not thread-safe
struct mtmd_backends {
    ggml_backend_t backend     = nullptr; // backend_cpu if no accelerator
    ggml_backend_t backend_cpu = nullptr;

    // for ggml_backend_sched_new(), backend_cpu last
    std::vector<ggml_backend_t>             ptrs;
    std::vector<ggml_backend_buffer_type_t> bufts;

    std::shared_ptr<ggml_threadpool> threadpool; // can be nullptr

    // its buffers fit the largest graph reserved by the subcontexts
    ggml_backend_sched_ptr sched;

    // what the device backend and the scheduler are made from, see release()
    ggml_backend_dev_t               device            = nullptr;
    int                              n_split           = 1; // devices of a split (multi-device) device
    int                              max_nodes         = 0;
    ggml_backend_sched_eval_callback cb_eval           = nullptr;
    void *                           cb_eval_user_data = nullptr;
    bool                             released          = false;

    size_t output_size = 0;
    std::shared_ptr<ggml_backend_buffer> output_buf;
    ggml_tallocr output_alloc = {};

    // a split encoder returns its output in host memory: the text model it feeds is split too and reads it from there
    bool device_output() const { return backend != backend_cpu && n_split == 1; }
    void reserve_output();

    // reallocations of a graph with the same size as the previous one, the GGML_SCHED_NO_REALLOC builds abort on them
    int32_t n_reallocs_unexpected = 0;

    // shapes of the last allocated graph, see alloc_graph()
    uint64_t last_graph_sig = 0;

    // a scheduler over the backends, without buffers yet
    ggml_backend_sched_ptr new_sched();

    // build a graph and allocate it in the buffers reserved by the warmup
    // the graphs change shape with the input, so a graph can need another layout than the last graph with the same size:
    // in that case its layout is planned first, the buffers only grow if the graph is bigger than the warmup graphs
    // the reserve splits the graph in place, so the graph to allocate is built again after it
    ggml_cgraph * alloc_graph(const std::function<ggml_cgraph * ()> & build);

    // device nullptr means CPU
    mtmd_backends(ggml_backend_dev_t device, int n_threads, int max_nodes,
                  ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);
    ~mtmd_backends();

    // frees the device backend and the scheduler with its compute buffers (mtmd_park); restore() makes them again, the
    //   CPU backend and the threadpool stay
    void release();
    void restore();

    std::map<ggml_backend_dev_t, size_t> get_mem_compute() const;

    mtmd_backends(const mtmd_backends &) = delete;
    mtmd_backends & operator=(const mtmd_backends &) = delete;
};

// compute the log-mel of n_frames frames, the waveform must already be padded and window must hold one whole frame
// out has the layout [n_frames, n_mel]; must not run at the same time as another pass
struct mtmd_audio_mel_config;
bool mtmd_audio_log_mel(const mtmd_audio_mel_config & config, const float * samples, const float * window, int64_t n_frames, float * out);

// reserve the compute buffer of the log-mel graph, call it during the warmup
void mtmd_audio_log_mel_reserve(const mtmd_audio_mel_config & config);

enum mtmd_subctx_gen_process {
    MTMD_SUBCTX_GEN_PROCESS_GEN_UNKNOWN,
    MTMD_SUBCTX_GEN_PROCESS_GEN_CODE, // h_state to codes
    MTMD_SUBCTX_GEN_PROCESS_GEN_WAV,  // codes to raw PCM audio
    MTMD_SUBCTX_GEN_PROCESS_TTS,        // full utterance of codes to raw PCM audio
    MTMD_SUBCTX_GEN_PROCESS_TTS_VOCODE, // internal: mel + source stft to istft input
    MTMD_SUBCTX_GEN_PROCESS_TOKENIZE,   // raw PCM audio to semantic speech tokens
    MTMD_SUBCTX_GEN_PROCESS_LATENT_IN,  // internal: flow latent rows to backbone embd rows (tiny-voca: token states to durations)
    MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, // internal: backbone hidden rows to flow velocity rows (tiny-voca: to source-filter params)
    MTMD_SUBCTX_GEN_PROCESS_RES_INP,    // internal: backbone row to residual LM input row (voxcpm2)
    MTMD_SUBCTX_GEN_PROCESS_FLOW_COND,  // internal: frame rows to flow condition rows
    MTMD_SUBCTX_GEN_PROCESS_FLOW_STEP,  // internal: one velocity pass of the flow transformer
};

// persistent state of a causal audio encoder, for streaming input (one per stream)
// it holds the sliding window of past keys/values, so each encode() call only takes the new frames
struct mtmd_subctx_enc_state {
    int32_t n_ctx  = 0; // ring slots: attention window + frames per call
    int32_t n_past = 0; // absolute position of the next frame
    int32_t n_pre  = 0; // minicpmo: mel frames of context in front of this call

    std::vector<int32_t> slot_pos;  // absolute position held by each slot, -1 if empty
    std::vector<float>   stem_tail; // last conv stem output frame, empty on a cold start

    ggml_context_ptr        ctx_data;
    ggml_backend_buffer_ptr buf;
    std::vector<ggml_tensor *> k; // per layer [n_embd_kv, n_ctx]
    std::vector<ggml_tensor *> v;

    // lfm3a: same order as list_lfm3a_state_slots(), F32 [ne0, ne1], updated in place
    std::vector<ggml_tensor *> slots;

    // nemotron transcribe: the window's normalized log-mel, cache and FIFO rows in; its speaker rows and predictions out
    std::vector<float> mel_norm;
    std::vector<float> spk_prev;
    std::vector<float> spk_chunk, spk_preds;
};

// per-sequence state of audio generation: RNG and the slots kept between GEN_WAV calls
struct mtmd_subctx_gen_state {
    uint64_t     id = 0; // no other state has it
    std::mt19937 rng;

    ggml_context_ptr        ctx_data;
    ggml_backend_buffer_ptr buf;
    std::vector<ggml_tensor *> slots; // same order as list_gen_state_slots(), [ne0, ne1]

    // clears the slots and keeps the RNG stream
    void reset() {
        if (buf) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
};

// kokoro: inputs and outputs of one graph stage, see mtmd_graph_kokoro
struct mtmd_subctx_kokoro_io {
    int stage    = 0;
    int n_tok    = 0;
    int n_frames = 0;
    int n_har    = 0;
    const std::vector<int32_t> * tokens = nullptr; // STAGE_TEXT
    const std::vector<float> *   x      = nullptr; // STAGE_F0N: shared LSTM output, STAGE_DEC: aligned text features
    const std::vector<float> *   style  = nullptr; // predictor or decoder half of the voice row
    const std::vector<float> *   f0     = nullptr; // STAGE_DEC
    const std::vector<float> *   en     = nullptr;
    const std::vector<float> *   har    = nullptr;
    std::vector<float> * out0 = nullptr; // text features, F0, or STFT coefficients
    std::vector<float> * out1 = nullptr; // STAGE_F0N: energy
};

// minicpmo speech: sizes, inputs and outputs of one graph stage, see mtmd_graph_minicpmo_gen
struct mtmd_subctx_minicpmo_io {
    int  stage    = 0;
    int  n_text   = 0;     // STAGE_LM: rows of text tokens, 0 = the row of one audio code
    int  n_hidden = 0;     // STAGE_LM: the first rows also read a hidden state of the text model
    int  n_kv     = 0;     // STAGE_LM: positions to attend to
    int  n_tok    = 0;     // STAGE_FLOW: tokens of the call, with the look-ahead
    int  n_voice  = 0;     // STAGE_FLOW: tokens of the voice in the caches, 0 = this call is the voice
    int  n_hist   = 0;     // STAGE_FLOW: tokens after the voice in the caches of the flow encoder
    bool last     = false; // STAGE_FLOW, STAGE_F0, STAGE_VOC: nothing comes after the call, no look-ahead
    int  n_mel    = 0;     // STAGE_F0, STAGE_VOC
    bool keep     = false; // more calls of this size will follow: keep the graph, see mtmd_kept_graph

    struct input {
        const char * name;
        const void * data;
        size_t       size;
    };
    struct output {
        const char *         name;
        std::vector<float> * data;
    };
    std::vector<input>  inputs;
    std::vector<output> outputs;
};

struct mtmd_output {
    std::vector<float> host;
    size_t n_elements = 0;
    ggml_context_ptr ctx;
    std::shared_ptr<ggml_backend_buffer> buf;
    ggml_tensor * tensor = nullptr;

    void release_buffer() {
        tensor = nullptr;
        buf.reset();
    }

    bool store(mtmd_backends & backends, ggml_tensor * src);
    float * data();
};

struct mtmd_subctx_encode_params {
    int n_threads = 1;
    const mtmd_image_f32_batch * imgs = nullptr;
    std::vector<float> * out_embd = nullptr;
    mtmd_output * output = nullptr;

    // for audio gen, imgs has exactly one entry: hidden state from backbone (GEN_CODE) or unused (GEN_WAV)
    mtmd_subctx_gen_process gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_UNKNOWN;

    // GEN_CODE: out_embd receives the embd to feed back to the backbone
    int32_t code0 = 0; // semantic code sampled by the backbone
    int32_t top_k = 50;
    float   top_p = 1.0f;
    std::vector<int32_t> * out_codes = nullptr; // this frame's 16 sampled codes
    std::vector<float> * out_feats = nullptr; // continuous counterpart of out_codes
    float   temp = 0.0f;                      // sampling temperature, noise scale for flow-matching decoders
    float   cfg_scale = 1.0f;                 // classifier-free guidance, 1.0 = off
    float   flow_t = 0.0f;                    // FLOW_STEP: flow-matching time, 0 = noise
    // FLOW_STEP: the part of the input that is the same in every step of a window, uploaded when the graph is built
    const std::vector<float> * feats_static = nullptr;
    // FLOW_STEP: the previous call ran a step of the same window, so the static input on the device is still this one's
    bool flow_reuse = false;
    int     n_steps   = 0;                    // steps of the flow-matching ODE solver (voxcpm2)
    bool * out_is_eos = nullptr;

    // TOKENIZE: speech embedding rows of the produced codes
    std::vector<float> * out_code_embd = nullptr;

    // GEN_WAV
    const std::vector<int32_t> * codes = nullptr;     // this frame's 16 RVQ codes
    const std::vector<float> *   feats = nullptr;     // continuous counterpart of codes
    std::vector<float> * out_audio = nullptr;         // decoded PCM samples, F32
    const mtmd_gen_ref * ref = nullptr; // TTS reference conditioning of the voice
    // TTS_VOCODE internal stage inputs
    const std::vector<float> * mel_in   = nullptr;
    const std::vector<float> * sstft_in = nullptr;
    int vocode_n_mel  = 0;
    int vocode_n_stft = 0;
    std::vector<float> * out_spec = nullptr;

    // kokoro: set by encode_kokoro() for each of its graph stages
    const mtmd_subctx_kokoro_io * kokoro = nullptr;
    float speed = 1.0f; // kokoro: the predicted durations are divided by it

    // minicpmo speech: set for each graph stage
    const mtmd_subctx_minicpmo_io * minicpmo = nullptr;

    // audio gen: state of one sequence, encode() updates it in place
    struct mtmd_subctx_gen_state * gen_state = nullptr;

    // streaming audio input, updated in place by encode()
    struct mtmd_subctx_enc_state * enc_state = nullptr;
};

// a graph that runs again and again, it stays built and allocated on a scheduler of its own
struct mtmd_kept_graph {
    std::vector<uint8_t>   meta; // the graph and its tensors
    ggml_backend_sched_ptr sched;
    ggml_cgraph *          gf       = nullptr;
    std::vector<int>       sizes;        // of its stage
    uint64_t               state_id = 0; // the graph has views of the slots of its gen state
};

struct mtmd_subcontext {
    const mtmd_model & model;
    mtmd_backends & backends;

    std::vector<uint8_t> buf_compute_meta;

    int max_nodes = 8192;
    mtmd_flash_attn_type flash_attn_type = MTMD_FLASH_ATTN_TYPE_AUTO;
    bool is_allocated = false;

    bool debug_output_embeddings = false;

    bool support_batch = false;
    int  n_tiles       = 1; // see mtmd_subctx_params

    // forget the graphs and allocation of the scheduler, which mtmd_backends::release() frees (mtmd_park)
    void release_compute() {
        kept_gf      = nullptr;
        kept_embd    = nullptr;
        is_allocated = false;
        kept_graphs.clear();
    }

    // the last minimax_music3 GEN_CODE or FLOW_STEP graph, still allocated: nothing has used the scheduler since, and
    //   what it was built for (see encode()); only kept with sched_exclusive
    bool                    sched_exclusive = false;
    ggml_cgraph *           kept_gf      = nullptr;
    ggml_tensor *           kept_embd    = nullptr;
    mtmd_subctx_gen_process kept_process = MTMD_SUBCTX_GEN_PROCESS_GEN_UNKNOWN;
    size_t                  kept_n_feats = 0;
    float                   kept_temp    = 0.0f;
    float                   kept_cfg     = 0.0f;

    // minicpmo speech, the one that was not used for the longest time makes room for a new one
    static constexpr size_t      n_kept_graphs_max = 8;
    std::vector<mtmd_kept_graph> kept_graphs;
    mtmd_kept_graph & get_kept_graph(const mtmd_subctx_encode_params & params);

    // model and backends must outlive the subcontext
    mtmd_subcontext(const mtmd_model & model, mtmd_backends & backends, const mtmd_subctx_params & params);

    bool encode(mtmd_subctx_encode_params * params);

    // reserve the compute buffers for the given batch
    void warmup(const mtmd_image_f32_batch & batch);

    // the batch the constructor warms up with (mtmd_unpark warms up with it again)
    mtmd_image_f32_batch get_dummy_batch() const;

    // TODO: remove encode_image() and always use batched version
    bool encode_image(int n_threads, const mtmd_image_f32 * img, std::vector<float> & out_vec);
    bool encode_batch(int n_threads, const mtmd_image_f32_batch * imgs, std::vector<float> & out_batch_embd, mtmd_output * output = nullptr);

    // n_frames_max is the maximum number of encoder frames per encode() call, free the result with delete
    mtmd_subctx_enc_state * enc_state_init(int32_t n_frames_max);

    // seed UINT32_MAX means random, free the result with delete
    mtmd_subctx_gen_state * gen_state_init(uint32_t seed);

private:
    // a copy of the node, as later graph builds reuse the memory of its tensor
    struct support_info_op {
        ggml_op   op;
        ggml_type type;
        int64_t   ne[GGML_MAX_DIMS];

        // true if the op runs on the accelerated backend
        bool is_accel = true;
    };

    struct support_info_tensor {
        ggml_type type;
        int64_t   ne[GGML_MAX_DIMS];
        size_t    nb[GGML_MAX_DIMS];
    };

    struct support_info_graph {
        // whether the backend supports flash attention
        bool fattn = true;
        // copies of the unsupported flash attention node and its q, k, v, for debugging
        std::vector<support_info_tensor> fattn_op;

        std::vector<support_info_op> ops;
    };

    // kokoro GEN_WAV: codes are the phoneme tokens, feats the voice row followed by the backbone state of each token
    bool encode_kokoro(mtmd_subctx_encode_params * params);

    // GEN_WAV input longer than the reserved graph: n_piece input values per graph
    bool encode_gen_wav_pieces(mtmd_subctx_encode_params * params, size_t n_piece);

    // streaming audio encoders: a clip longer than max_frames is encoded in pieces, the encoder state carried between them
    bool encode_audio_pieces(mtmd_subctx_encode_params * params, int64_t max_frames);

    // only initialize backend buffers, but do not allocate them yet
    support_info_graph reserve_compute_meta(const mtmd_image_f32_batch & batch);

    // reserve the worst-case graph of every step the model can run, besides the one of get_dummy_batch()
    // each step is reserved with reserve_step(), so that no encode() needs a bigger compute buffer than the warmup
    void warmup_steps();
    void reserve_step(const mtmd_image_f32_batch & imgs, const mtmd_subctx_encode_params & params);
};
