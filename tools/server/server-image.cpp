#include "server-image.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "log.h"

#include "../../src/unicode.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <unordered_map>

//
// CLIP tokenizer (byte-level BPE, lower case, words end with </w>)
//

struct clip_tokenizer {
    std::unordered_map<std::string, int32_t> vocab;
    std::map<std::pair<std::string, std::string>, int32_t> ranks;
    int32_t bos = -1;
    int32_t eos = -1;

    void init(const gguf_context * gguf) {
        const auto find = [&](const char * key) {
            const int64_t id = gguf_find_key(gguf, key);
            if (id < 0) {
                throw std::runtime_error(std::string("missing key ") + key);
            }
            return id;
        };
        const int64_t id_tok = find("tokenizer.ggml.tokens");
        const int64_t id_mrg = find("tokenizer.ggml.merges");
        for (size_t i = 0; i < gguf_get_arr_n(gguf, id_tok); i++) {
            vocab[gguf_get_arr_str(gguf, id_tok, i)] = (int32_t) i;
        }
        for (size_t i = 0; i < gguf_get_arr_n(gguf, id_mrg); i++) {
            const std::string merge = gguf_get_arr_str(gguf, id_mrg, i);
            const size_t pos = merge.find(' ');
            ranks[{ merge.substr(0, pos), merge.substr(pos + 1) }] = (int32_t) i;
        }
        const auto bos_it = vocab.find("<|startoftext|>") != vocab.end() ? vocab.find("<|startoftext|>") : vocab.find("<start_of_text>");
        const auto eos_it = vocab.find("<|endoftext|>")   != vocab.end() ? vocab.find("<|endoftext|>")   : vocab.find("<end_of_text>");
        if (bos_it == vocab.end() || eos_it == vocab.end()) {
            throw std::runtime_error("the CLIP vocabulary has no start or end token");
        }
        bos = bos_it->second;
        eos = eos_it->second;
    }

    void add_word(const std::string & word, std::vector<int32_t> & out) const {
        std::vector<std::string> parts;
        for (const char c : word) {
            parts.push_back(unicode_byte_to_utf8((uint8_t) c));
        }
        parts.back() += "</w>";
        while (parts.size() > 1) {
            int32_t best = INT32_MAX;
            std::pair<std::string, std::string> pair;
            for (size_t i = 0; i + 1 < parts.size(); i++) {
                const auto it = ranks.find({ parts[i], parts[i + 1] });
                if (it != ranks.end() && it->second < best) {
                    best = it->second;
                    pair = it->first;
                }
            }
            if (best == INT32_MAX) {
                break;
            }
            std::vector<std::string> merged;
            for (size_t i = 0; i < parts.size(); i++) {
                if (i + 1 < parts.size() && parts[i] == pair.first && parts[i + 1] == pair.second) {
                    merged.push_back(parts[i] + parts[i + 1]);
                    i++;
                } else {
                    merged.push_back(parts[i]);
                }
            }
            parts = std::move(merged);
        }
        for (const std::string & part : parts) {
            const auto it = vocab.find(part);
            if (it != vocab.end()) {
                out.push_back(it->second);
            }
        }
    }

    // the common cases of the clean-up done by the reference (ftfy + html.unescape)
    static std::string clean(std::string text) {
        static const std::pair<const char *, const char *> subst[] = {
            { "\xe2\x80\x98", "'" }, { "\xe2\x80\x99", "'" }, { "\xe2\x80\x9c", "\"" }, { "\xe2\x80\x9d", "\"" },
            { "&lt;", "<" }, { "&gt;", ">" }, { "&quot;", "\"" }, { "&#39;", "'" }, { "&nbsp;", " " }, { "&amp;", "&" },
        };
        for (const auto & [from, to] : subst) {
            for (size_t pos = 0; (pos = text.find(from, pos)) != std::string::npos; pos += strlen(to)) {
                text.replace(pos, strlen(from), to);
            }
        }
        return text;
    }

    std::vector<int32_t> encode(const std::string & text, size_t n_ctx) const {
        std::vector<uint32_t> cpts = unicode_cpts_normalize_nfc(unicode_cpts_from_utf8(clean(text)));
        for (uint32_t & c : cpts) {
            if (c >= 0xFF01 && c <= 0xFF5E) {
                c -= 0xFEE0; // full width forms
            }
            c = unicode_tolower(c);
        }

        const auto is_space  = [&](size_t i) { return unicode_cpt_flags_from_cpt(cpts[i]).is_whitespace; };
        const auto is_letter = [&](size_t i) { return unicode_cpt_flags_from_cpt(cpts[i]).is_letter; };
        const auto is_number = [&](size_t i) { return unicode_cpt_flags_from_cpt(cpts[i]).is_number; };

        // 's|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+
        const auto contraction = [&](size_t i) -> size_t {
            for (const char * s : { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" }) {
                const size_t n = strlen(s);
                size_t k = 0;
                while (k < n && i + k < cpts.size() && cpts[i + k] == (uint32_t) s[k]) {
                    k++;
                }
                if (k == n) {
                    return n;
                }
            }
            return 0;
        };

        std::vector<int32_t> ids = { bos };
        for (size_t i = 0; i < cpts.size(); ) {
            if (is_space(i)) {
                i++;
                continue;
            }
            size_t end = i + contraction(i);
            if (end == i) {
                if (is_letter(i)) {
                    while (end < cpts.size() && is_letter(end)) {
                        end++;
                    }
                } else if (is_number(i)) {
                    end++;
                } else {
                    while (end < cpts.size() && !is_space(end) && !is_letter(end) && !is_number(end)) {
                        end++;
                    }
                }
            }
            std::string word;
            for (; i < end; i++) {
                unicode_cpt_to_utf8(cpts[i], word);
            }
            add_word(word, ids);
        }
        ids.push_back(eos);
        if (ids.size() > n_ctx) {
            ids.resize(n_ctx);
            ids.back() = eos;
        }
        ids.resize(n_ctx, 0);
        return ids;
    }
};

//
// model
//

struct server_image_model::impl {
    ggml_backend_dev_t dev = nullptr;
    int n_threads = 1;

    ggml_backend_ptr        backend;
    ggml_context_ptr        ctx_data;
    ggml_backend_buffer_ptr buf;
    ggml_backend_park_t     parked = nullptr;
    std::map<std::string, ggml_tensor *> tensors;

    clip_tokenizer tokenizer;

    int32_t n_code = 0, n_vocab = 0, code_dim = 0, n_embd = 0;
    int32_t patch = 0, n_grid = 0, n_prompt_max = 0, n_ctx_clip = 0, n_embd_clip = 0;
    int32_t head_layers = 0, head_heads = 0, dec_layers = 0, dec_heads = 0, clip_layers = 0, clip_heads = 0;
    float mask_prob = 0.0f, state_noise = 0.0f;
    std::string prompt_template;

    // read by draw_state() on the host
    std::vector<float> codebook;
    std::vector<float> mask_emb;

    // a graph of fixed shape: built and allocated once, the values of its inputs change
    struct stage {
        ggml_context_ptr ctx;
        ggml_gallocr_ptr galloc;
        ggml_cgraph * gf = nullptr;
        std::vector<ggml_tensor *> inp;
        ggml_tensor * out = nullptr;
    };
    stage st_embed, st_head, st_text, st_dec, st_edit;

    ~impl() {
        if (parked) {
            ggml_backend_park_free(parked);
        }
    }

    void init_backend() {
        backend.reset(dev ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        if (!backend) {
            throw std::runtime_error("failed to initialize the backend");
        }
        if (ggml_backend_is_cpu(backend.get())) {
            ggml_backend_cpu_set_n_threads(backend.get(), n_threads);
        }
    }

    ggml_tensor * get(const std::string & name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("missing tensor " + name);
        }
        return it->second;
    }

    void load(const std::string & fname) {
        ggml_context * ctx = nullptr;
        gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx };
        gguf_context_ptr gguf(gguf_init_from_file(fname.c_str(), params));
        ctx_data.reset(ctx);
        if (!gguf) {
            throw std::runtime_error("failed to read " + fname);
        }

        const auto key = [&](const std::string & name) {
            const int64_t id = gguf_find_key(gguf.get(), name.c_str());
            if (id < 0) {
                throw std::runtime_error("missing key " + name);
            }
            return id;
        };
        if (std::string(gguf_get_val_str(gguf.get(), key("general.architecture"))) != "jeveration-image") {
            throw std::runtime_error("not an image model (see conversion/jeveration.py)");
        }
        const std::string p = "jeveration-image.";
        const auto u32 = [&](const char * name) { return (int32_t) gguf_get_val_u32(gguf.get(), key(p + name)); };
        n_code          = u32("n_code");
        patch           = u32("patch_size");
        n_grid          = u32("n_grid");
        n_prompt_max    = u32("max_prompt_tokens");
        head_layers     = u32("head.n_layer");
        head_heads      = u32("head.n_head");
        dec_layers      = u32("decoder.n_layer");
        dec_heads       = u32("decoder.n_head");
        clip_layers     = u32("clip.n_layer");
        clip_heads      = u32("clip.n_head");
        mask_prob       = gguf_get_val_f32(gguf.get(), key(p + "mask_prob"));
        state_noise     = gguf_get_val_f32(gguf.get(), key(p + "state_noise"));
        prompt_template = gguf_get_val_str(gguf.get(), key(p + "prompt_template"));
        tokenizer.init(gguf.get());

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            tensors[t->name] = t;
        }
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
        if (!buf) {
            throw std::runtime_error("failed to allocate the weights");
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::ifstream file(fname, std::ios::binary);
        std::vector<char> data;
        for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); i++) {
            ggml_tensor * t = get(gguf_get_tensor_name(gguf.get(), i));
            data.resize(ggml_nbytes(t));
            file.seekg((std::streamoff) (gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), i)));
            if (!file.read(data.data(), (std::streamsize) data.size())) {
                throw std::runtime_error("failed to read the data of " + fname);
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }

        const ggml_tensor * cb = get("inp.codebook");
        code_dim    = (int32_t) cb->ne[0];
        n_vocab     = (int32_t) cb->ne[1];
        n_embd      = (int32_t) get("inp.z_in.weight")->ne[1];
        n_embd_clip = (int32_t) get("clip.positional_embedding")->ne[0];
        n_ctx_clip  = (int32_t) get("clip.positional_embedding")->ne[1];
        codebook.resize(ggml_nelements(cb));
        ggml_backend_tensor_get(cb, codebook.data(), 0, ggml_nbytes(cb));
        mask_emb.resize(code_dim);
        ggml_backend_tensor_get(get("inp.mask_emb"), mask_emb.data(), 0, code_dim*sizeof(float));
    }

    //
    // graphs
    //

    static ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
        return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
    }

    ggml_tensor * linear(ggml_context * ctx, const std::string & name, ggml_tensor * x) const {
        return linear(ctx, get(name + ".weight"), get(name + ".bias"), x);
    }

    ggml_tensor * layer_norm(ggml_context * ctx, const std::string & name, ggml_tensor * x) const {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), get(name + ".weight")), get(name + ".bias"));
    }

    // qkv [3*n_embd, n]; mask nullptr: every row sees every other
    static ggml_tensor * attention(ggml_context * ctx, ggml_tensor * qkv, int64_t n_head, ggml_tensor * mask) {
        const int64_t n_state = qkv->ne[0]/3;
        const int64_t d_head  = n_state/n_head;
        const int64_t n       = qkv->ne[1];
        const size_t  es      = ggml_element_size(qkv);
        ggml_tensor * qkv_v[3];
        for (int i = 0; i < 3; i++) {
            ggml_tensor * v = ggml_view_3d(ctx, qkv, d_head, n_head, n, d_head*es, qkv->nb[1], i*n_state*es);
            qkv_v[i] = ggml_permute(ctx, v, 0, 2, 1, 3); // [d_head, n, n_head]
        }
        ggml_tensor * k = ggml_cast(ctx, qkv_v[1], GGML_TYPE_F16);
        ggml_tensor * v = ggml_cast(ctx, qkv_v[2], GGML_TYPE_F16);
        ggml_tensor * cur = ggml_flash_attn_ext(ctx, qkv_v[0], k, v, mask, 1.0f/sqrtf((float) d_head), 0.0f, 0.0f);
        return ggml_reshape_2d(ctx, cur, n_state, n);
    }

    // pre-norm transformer block of the CLIP text tower and of the decoder
    ggml_tensor * block(ggml_context * ctx, const std::string & name, ggml_tensor * x, int64_t n_head, ggml_tensor * mask, bool quick_gelu) const {
        ggml_tensor * cur = linear(ctx, name + ".attn.in_proj", layer_norm(ctx, name + ".ln_1", x));
        cur = linear(ctx, name + ".attn.out_proj", attention(ctx, cur, n_head, mask));
        x   = ggml_add(ctx, x, cur);
        cur = linear(ctx, name + ".mlp.c_fc", layer_norm(ctx, name + ".ln_2", x));
        cur = quick_gelu ? ggml_gelu_quick(ctx, cur) : ggml_gelu_erf(ctx, cur);
        cur = linear(ctx, name + ".mlp.c_proj", cur);
        return ggml_add(ctx, x, cur);
    }

    void build(stage & st, const char * name, const std::function<ggml_tensor * (ggml_context *, stage &)> & fn) {
        const size_t n_nodes = 2048;
        st = {};
        st.ctx.reset(ggml_init({ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false), nullptr, true }));
        ggml_context * ctx = st.ctx.get();
        st.gf  = ggml_new_graph_custom(ctx, n_nodes, false);
        st.out = fn(ctx, st);
        ggml_set_output(st.out);
        ggml_build_forward_expand(st.gf, st.out);
        for (int i = 0; i < ggml_graph_n_nodes(st.gf); i++) {
            const ggml_tensor * node = ggml_graph_node(st.gf, i);
            if (!ggml_backend_supports_op(backend.get(), node)) {
                throw std::runtime_error(std::string("the backend cannot run ") + ggml_op_desc(node) + " of the " + name + " graph");
            }
        }
        st.galloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        if (!ggml_gallocr_alloc_graph(st.galloc.get(), st.gf)) {
            throw std::runtime_error(std::string("failed to allocate the ") + name + " graph");
        }
    }

    static ggml_tensor * input(ggml_context * ctx, stage & st, ggml_type type, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, type, ne0, ne1);
        ggml_set_input(t);
        // an input keeps its memory until the end of the graph, it is set before every run
        ggml_set_output(t);
        st.inp.push_back(t);
        return t;
    }

    void build_graphs() {
        // z_in(state) + z_pos + t_mlp(t) + h_mlp(0)
        build(st_embed, "embed", [&](ggml_context * ctx, stage & st) {
            ggml_tensor * state = input(ctx, st, GGML_TYPE_F32, code_dim, n_code);
            ggml_tensor * sin_t = input(ctx, st, GGML_TYPE_F32, get("inp.t_mlp.0.weight")->ne[0], 1);
            ggml_tensor * sin_0 = input(ctx, st, GGML_TYPE_F32, get("inp.h_mlp.0.weight")->ne[0], 1);
            const auto mlp = [&](const std::string & name, ggml_tensor * x) {
                return linear(ctx, name + ".2", ggml_silu(ctx, linear(ctx, name + ".0", x)));
            };
            ggml_tensor * time = ggml_add(ctx, mlp("inp.t_mlp", sin_t), mlp("inp.h_mlp", sin_0));
            ggml_tensor * cur  = ggml_add(ctx, linear(ctx, "inp.z_in", state), get("inp.z_pos"));
            return ggml_add(ctx, cur, time);
        });

        // transformer over the hidden rows, its norms are modulated by the masked share of the state
        build(st_head, "head", [&](ggml_context * ctx, stage & st) {
            ggml_tensor * hidden = input(ctx, st, GGML_TYPE_F32, n_embd,   n_code);
            ggml_tensor * state  = input(ctx, st, GGML_TYPE_F32, code_dim, n_code);
            ggml_tensor * cond   = input(ctx, st, GGML_TYPE_F32, get("head.cond.0.weight")->ne[0], 1);

            cond = linear(ctx, "head.cond.2", ggml_silu(ctx, linear(ctx, "head.cond.0", cond)));
            cond = ggml_silu(ctx, cond);

            const int64_t width = get("head.pos")->ne[0];
            const auto chunk = [&](ggml_tensor * x, int i) {
                return ggml_view_2d(ctx, x, width, 1, x->nb[1], i*width*ggml_element_size(x));
            };
            const auto modulate = [&](ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
                x = ggml_norm(ctx, x, 1e-6f);
                return ggml_add(ctx, ggml_add(ctx, x, ggml_mul(ctx, x, scale)), shift);
            };

            ggml_tensor * x = ggml_add(ctx, linear(ctx, "head.inp", hidden), linear(ctx, "head.zin", state));
            x = ggml_add(ctx, x, get("head.pos"));
            for (int il = 0; il < head_layers; il++) {
                const std::string name = "head.blocks." + std::to_string(il);
                ggml_tensor * ada = linear(ctx, name + ".ada", cond);
                ggml_tensor * cur = linear(ctx, name + ".qkv", modulate(x, chunk(ada, 0), chunk(ada, 1)));
                cur = linear(ctx, name + ".proj", attention(ctx, cur, head_heads, nullptr));
                x   = ggml_add(ctx, x, ggml_mul(ctx, cur, chunk(ada, 2)));
                cur = linear(ctx, name + ".mlp.0", modulate(x, chunk(ada, 3), chunk(ada, 4)));
                cur = linear(ctx, name + ".mlp.2", ggml_gelu(ctx, cur));
                x   = ggml_add(ctx, x, ggml_mul(ctx, cur, chunk(ada, 5)));
            }
            ggml_tensor * ada = linear(ctx, "head.ada_f", cond);
            x = modulate(x, chunk(ada, 0), chunk(ada, 1));
            return ggml_add(ctx, linear(ctx, "head.code_head", linear(ctx, "head.out", x)), linear(ctx, "head.code_wide", x));
        });

        build(st_text, "text", [&](ggml_context * ctx, stage & st) {
            ggml_tensor * ids  = input(ctx, st, GGML_TYPE_I32, n_ctx_clip, 1);
            ggml_tensor * mask = input(ctx, st, GGML_TYPE_F32, n_ctx_clip, n_ctx_clip);
            ids = ggml_reshape_1d(ctx, ids, n_ctx_clip);
            ggml_tensor * x = ggml_add(ctx, ggml_get_rows(ctx, get("clip.token_embedding.weight"), ids), get("clip.positional_embedding"));
            ggml_tensor * mask_f16 = ggml_cast(ctx, mask, GGML_TYPE_F16);
            for (int il = 0; il < clip_layers; il++) {
                x = block(ctx, "clip.blk." + std::to_string(il), x, clip_heads, mask_f16, true);
            }
            return layer_norm(ctx, "clip.ln_final", x);
        });

        build(st_dec, "decoder", [&](ggml_context * ctx, stage & st) { return build_decoder(ctx, st, false); });
        if (can_edit()) {
            build(st_edit, "edit decoder", [&](ggml_context * ctx, stage & st) { return build_decoder(ctx, st, true); });
        }
    }

    bool can_edit() const {
        return tensors.count("dec.cond_task.weight") > 0;
    }

    // picture features of the source of an edit, one row per patch
    ggml_tensor * build_source(ggml_context * ctx, ggml_tensor * source, ggml_tensor * task) const {
        ggml_tensor * x = source; // [side, side, 3]
        for (const int i : { 0, 2, 4, 6 }) {
            const std::string name = "dec.cond_in." + std::to_string(i);
            ggml_tensor * bias = get(name + ".bias");
            const int pad = i == 6 ? 0 : 1;
            x = ggml_conv_2d(ctx, get(name + ".weight"), x, 2, 2, pad, pad, 1, 1);
            x = ggml_add(ctx, x, ggml_reshape_3d(ctx, bias, 1, 1, bias->ne[0]));
            if (i != 6) {
                x = ggml_gelu_erf(ctx, x);
            }
        }
        x = ggml_reshape_2d(ctx, x, x->ne[0]*x->ne[1], x->ne[2]);
        x = ggml_cont(ctx, ggml_transpose(ctx, x));
        return ggml_add(ctx, x, ggml_get_rows(ctx, get("dec.cond_task.weight"), task));
    }

    // rows: class, picture patches (all start from the mask token), codes, text
    ggml_tensor * build_decoder(ggml_context * ctx, stage & st, bool edit) const {
        ggml_tensor * codes = input(ctx, st, GGML_TYPE_I32, n_code, 1);
        ggml_tensor * text  = input(ctx, st, GGML_TYPE_F32, n_embd_clip, n_ctx_clip);
        codes = ggml_reshape_1d(ctx, codes, n_code);

        ggml_tensor * pos = get("dec.positional_embedding");
        const int64_t width = pos->ne[0];
        const int64_t n_pat = (int64_t) n_grid*n_grid;
        ggml_tensor * cls = ggml_add(ctx, ggml_view_2d(ctx, pos, width, 1, pos->nb[1], 0), get("dec.class_embedding"));
        ggml_tensor * pat = ggml_add(ctx, ggml_view_2d(ctx, pos, width, n_pat, pos->nb[1], pos->nb[1]), get("dec.mask_token"));
        ggml_tensor * lat = linear(ctx, "dec.decoder_embed", ggml_get_rows(ctx, get("dec.codebook"), codes));
        lat  = ggml_add(ctx, lat, get("dec.latent_token_positional_embedding"));
        text = ggml_add(ctx, linear(ctx, "dec.text_guidance_proj", text), get("dec.text_guidance_positional_embedding"));

        ggml_tensor * src = nullptr;
        if (edit) {
            const int64_t side = (int64_t) n_grid*patch;
            ggml_tensor * source = input(ctx, st, GGML_TYPE_F32, side, side*3);
            ggml_tensor * task   = input(ctx, st, GGML_TYPE_I32, 1, 1);
            src = build_source(ctx, ggml_reshape_3d(ctx, source, side, side, 3), ggml_reshape_1d(ctx, task, 1));
        }

        ggml_tensor * x = ggml_concat(ctx, ggml_concat(ctx, cls, pat, 1), ggml_concat(ctx, lat, text, 1), 1);
        x = layer_norm(ctx, "dec.ln_pre", x);
        for (int il = 0; il < dec_layers; il++) {
            ggml_tensor * inp = x;
            x = block(ctx, "dec.transformer." + std::to_string(il), x, dec_heads, nullptr, false);
            if (edit && (il + 1) % 4 == 0) {
                // each patch row: a share of it is replaced by a share of the source features
                const std::string name = "dec.cond_gates." + std::to_string(il/4);
                const auto rows = [&](ggml_tensor * t, int64_t first, int64_t n) {
                    return ggml_view_2d(ctx, t, width, n, t->nb[1], first*t->nb[1]);
                };
                ggml_tensor * keep = ggml_sigmoid(ctx, ggml_neg(ctx, linear(ctx, name + ".gx", rows(inp, 1, n_pat))));
                ggml_tensor * let  = ggml_sigmoid(ctx, linear(ctx, name + ".gc", src));
                ggml_tensor * hq   = ggml_add(ctx, ggml_mul(ctx, rows(x, 1, n_pat), keep), ggml_mul(ctx, linear(ctx, name + ".proj", src), let));
                x = ggml_concat(ctx, ggml_concat(ctx, rows(x, 0, 1), hq, 1), rows(x, 1 + n_pat, x->ne[1] - 1 - n_pat), 1);
            }
        }
        x = ggml_view_2d(ctx, x, width, n_pat, x->nb[1], x->nb[1]);
        x = linear(ctx, "dec.ffn.0", layer_norm(ctx, "dec.ln_post", x)); // [3*patch*patch, n_pat]

        // patches to pixels: (3*patch), patch row, grid column, grid row -> 3, column, row
        const int64_t side = (int64_t) n_grid*patch;
        x = ggml_reshape_4d(ctx, x, 3*patch, patch, n_grid, n_grid);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        x = ggml_reshape_3d(ctx, x, 3, side, side);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3)); // [side, side, 3]
        x = ggml_conv_2d(ctx, get("dec.conv_out.weight"), x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(ctx, x, ggml_reshape_3d(ctx, get("dec.conv_out.bias"), 1, 1, 3));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)); // [3, side, side]
        return ggml_clamp(ctx, x, 0.0f, 1.0f);
    }

    template <typename T>
    static void set(ggml_tensor * t, const std::vector<T> & data) {
        GGML_ASSERT(ggml_nbytes(t) == data.size()*sizeof(T));
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }

    std::vector<float> run(stage & st) {
        if (ggml_backend_graph_compute(backend.get(), st.gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("the image model failed to compute");
        }
        std::vector<float> res(ggml_nelements(st.out));
        ggml_backend_tensor_get(st.out, res.data(), 0, ggml_nbytes(st.out));
        return res;
    }

    // sines and cosines of t at frequencies 1 ... 1/10000
    static void sinusoid(float t, size_t dim, std::vector<float> & out) {
        const size_t half = dim/2;
        const size_t off  = out.size();
        out.resize(off + dim);
        for (size_t i = 0; i < half; i++) {
            const float arg = t*expf(-logf(10000.0f)*(float) i/(float) half);
            out[off + i]        = sinf(arg);
            out[off + half + i] = cosf(arg);
        }
    }
};

server_image_model::server_image_model(const std::string & fname, ggml_backend_dev_t dev, int n_threads) : pimpl(new impl) {
    pimpl->dev       = dev;
    pimpl->n_threads = n_threads;
    pimpl->init_backend();
    pimpl->load(fname);
    pimpl->build_graphs();
}

server_image_model::~server_image_model() = default;

int32_t server_image_model::n_code()       const { return pimpl->n_code; }
int32_t server_image_model::n_embd()       const { return pimpl->n_embd; }
int32_t server_image_model::size()         const { return pimpl->n_grid*pimpl->patch; }
int32_t server_image_model::n_prompt_max() const { return pimpl->n_prompt_max; }

bool    server_image_model::can_edit()     const { return pimpl->can_edit(); }

const std::string & server_image_model::prompt_template() const { return pimpl->prompt_template; }

size_t server_image_model::size_weights() const {
    return pimpl->buf ? ggml_backend_buffer_get_size(pimpl->buf.get()) : 0;
}

size_t server_image_model::size_compute() const {
    size_t res = 0;
    for (const impl::stage * st : { &pimpl->st_embed, &pimpl->st_head, &pimpl->st_text, &pimpl->st_dec, &pimpl->st_edit }) {
        res += st->galloc ? ggml_gallocr_get_buffer_size(st->galloc.get(), 0) : 0;
    }
    return res;
}

server_image_model::state server_image_model::draw_state(uint32_t seed) const {
    const impl & m = *pimpl;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float>  uniform(0.0f, 1.0f);
    std::uniform_int_distribution<int32_t> pick(0, m.n_vocab - 1);
    std::normal_distribution<float>        normal(0.0f, 1.0f);

    state st;
    st.rows.resize((size_t) m.n_code*m.code_dim);
    const float keep = sqrtf(1.0f - m.state_noise*m.state_noise);
    int32_t n_masked = 0;
    for (int32_t i = 0; i < m.n_code; i++) {
        const bool    masked = uniform(rng) < m.mask_prob;
        const int32_t code   = pick(rng);
        const float * src    = masked ? m.mask_emb.data() : m.codebook.data() + (size_t) code*m.code_dim;
        n_masked += masked;
        for (int32_t j = 0; j < m.code_dim; j++) {
            st.rows[(size_t) i*m.code_dim + j] = keep*src[j] + m.state_noise*normal(rng);
        }
    }
    st.t = (float) n_masked/(float) m.n_code;
    return st;
}

std::vector<float> server_image_model::embed(const state & st) {
    impl::stage & g = pimpl->st_embed;
    std::vector<float> sin_t, sin_0;
    impl::sinusoid(st.t, g.inp[1]->ne[0], sin_t);
    impl::sinusoid(0.0f, g.inp[2]->ne[0], sin_0);
    impl::set(g.inp[0], st.rows);
    impl::set(g.inp[1], sin_t);
    impl::set(g.inp[2], sin_0);
    return pimpl->run(g);
}

std::vector<float> server_image_model::logits(const state & st, const float * hidden) {
    impl::stage & g = pimpl->st_head;
    // the other four conditions of the reference are constants
    std::vector<float> cond;
    for (const float v : { st.t, 0.0f, 0.0f, 0.0f, 1.0f }) {
        impl::sinusoid(v, g.inp[2]->ne[0]/5, cond);
    }
    ggml_backend_tensor_set(g.inp[0], hidden, 0, ggml_nbytes(g.inp[0]));
    impl::set(g.inp[1], st.rows);
    impl::set(g.inp[2], cond);
    return pimpl->run(g);
}

std::vector<int32_t> server_image_model::sample(const std::vector<float> & logits, uint32_t seed) const {
    const size_t n_vocab = pimpl->n_vocab;
    // another stream than draw_state()
    std::seed_seq seq = { seed, 1u };
    std::mt19937 rng(seq);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    std::vector<int32_t> codes(pimpl->n_code);
    std::vector<float>   probs(n_vocab);
    for (size_t i = 0; i < codes.size(); i++) {
        const float * row = logits.data() + i*n_vocab;
        const float   max = *std::max_element(row, row + n_vocab);
        double sum = 0.0;
        for (size_t k = 0; k < n_vocab; k++) {
            probs[k] = expf(row[k] - max);
            sum += probs[k];
        }
        if (!std::isfinite(sum)) {
            throw std::runtime_error("the image model returned invalid values");
        }
        double r = uniform(rng)*sum;
        size_t k = 0;
        for (; k + 1 < n_vocab; k++) {
            r -= probs[k];
            if (r < 0.0) {
                break;
            }
        }
        codes[i] = (int32_t) k;
    }
    return codes;
}

std::vector<int32_t> server_image_model::clip_tokenize(const std::string & text) const {
    return pimpl->tokenizer.encode(text, pimpl->n_ctx_clip);
}

std::vector<float> server_image_model::encode_text(const std::string & text) {
    impl::stage & g = pimpl->st_text;
    const int32_t n = pimpl->n_ctx_clip;
    std::vector<float> mask((size_t) n*n);
    for (int32_t i = 0; i < n; i++) {
        for (int32_t j = 0; j < n; j++) {
            mask[(size_t) i*n + j] = j <= i ? 0.0f : -INFINITY;
        }
    }
    impl::set(g.inp[0], clip_tokenize(text));
    impl::set(g.inp[1], mask);
    return pimpl->run(g);
}

std::vector<float> server_image_model::decode(const std::vector<int32_t> & codes, const std::vector<float> & text) {
    impl::stage & g = pimpl->st_dec;
    impl::set(g.inp[0], codes);
    impl::set(g.inp[1], text);
    return pimpl->run(g);
}

std::vector<float> server_image_model::decode(const std::vector<int32_t> & codes, const std::vector<float> & text, const std::vector<uint8_t> & source, int32_t task) {
    impl::stage & g = pimpl->st_edit;
    const size_t n = (size_t) size()*size();
    if (!can_edit() || source.size() != n*3) {
        throw std::runtime_error("the image model cannot read this source picture");
    }
    std::vector<float> planes(n*3);
    for (size_t i = 0; i < n*3; i++) {
        planes[(i % 3)*n + i/3] = (float) source[i]/255.0f;
    }
    impl::set(g.inp[0], codes);
    impl::set(g.inp[1], text);
    impl::set(g.inp[2], planes);
    impl::set(g.inp[3], std::vector<int32_t> { task });
    return pimpl->run(g);
}

bool server_image_model::park() {
    impl & m = *pimpl;
    if (!m.buf || ggml_backend_buffer_is_host(m.buf.get())) {
        return true;
    }
    if (!m.parked) {
        // the weights do not change, the copy is kept for the next time
        m.parked = ggml_backend_park_ctx_tensors(m.ctx_data.get(), m.dev ? ggml_backend_dev_host_buffer_type(m.dev) : ggml_backend_cpu_buffer_type());
        if (!m.parked) {
            return false;
        }
    }
    m.buf.reset();
    ggml_backend_park_clear_ctx_tensors(m.ctx_data.get());
    m.st_embed = {};
    m.st_head  = {};
    m.st_text  = {};
    m.st_dec   = {};
    m.st_edit  = {};
    m.backend.reset();
    return true;
}

bool server_image_model::unpark() {
    impl & m = *pimpl;
    if (m.buf) {
        return true;
    }
    try {
        m.init_backend();
        m.buf.reset(ggml_backend_park_restore_ctx_tensors(m.parked, m.ctx_data.get(), ggml_backend_get_default_buffer_type(m.backend.get())));
        if (!m.buf) {
            return false;
        }
        ggml_backend_buffer_set_usage(m.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        m.build_graphs();
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
        return false;
    }
    return true;
}

//
// edits
//

const std::vector<server_image_task> & server_image_task::all() {
    // instructions and texts used in training, the first wording of each task
    static const std::vector<server_image_task> tasks = {
        { "edges",      "Generate an image that follows this soft edge map. {prompt}", "{prompt}", 1, true },
        { "depth",      "Generate an image with this depth map. {prompt}",             "{prompt}", 2, true },
        { "colorize",   "Colorize this black-and-white photo.", "Colorize this black-and-white photo.", 3, false },
        { "anime",      "Edit the image: Convert this image into a clean modern anime illustration, keep the same composition.",
                        "Convert this image into a clean modern anime illustration, keep the same composition.", 4, false },
        { "ghibli",     "Edit the image: Transform this photo into a Studio Ghibli style anime illustration, keep the same composition and subjects.",
                        "Transform this photo into a Studio Ghibli style anime illustration, keep the same composition and subjects.", 4, false },
        { "watercolor", "Edit the image: Repaint this entire image as a loose watercolor painting on paper: soft washes, bleeding edges, visible paper "
                        "texture, light pencil lines. Keep the same composition, people and objects in the same places.",
                        "Repaint this entire image as a loose watercolor painting on paper: soft washes, bleeding edges, visible paper "
                        "texture, light pencil lines. Keep the same composition, people and objects in the same places.", 4, false },
        { "free",       "Edit the image: {prompt}", "{prompt}", 4, true },
    };
    return tasks;
}

const server_image_task * server_image_task::find(const std::string & name) {
    for (const server_image_task & task : all()) {
        if (name == task.name) {
            return &task;
        }
    }
    return nullptr;
}

// one direction of the bicubic resize of Pillow, with its fixed point rounding: n_in samples to n_out, for n_line lines
static std::vector<uint8_t> resize_lines(const std::vector<uint8_t> & in, int32_t n_in, int32_t n_out, int32_t n_line, bool vertical) {
    const auto cubic = [](double x) {
        const double a = -0.5;
        x = std::fabs(x);
        return x < 1.0 ? ((a + 2.0)*x - (a + 3.0))*x*x + 1.0 : x < 2.0 ? (((x - 5.0)*x + 8.0)*x - 4.0)*a : 0.0;
    };
    // distance in values between two samples of a line, and between two lines
    const size_t step_in  = vertical ? (size_t) n_line*3 : 3;
    const size_t step_out = step_in;
    const size_t line_in  = vertical ? 3 : (size_t) n_in*3;
    const size_t line_out = vertical ? 3 : (size_t) n_out*3;

    std::vector<uint8_t> out((size_t) n_out*n_line*3);
    const double scale   = (double) n_in/n_out;
    const double fscale  = std::max(1.0, scale);
    const double support = 2.0*fscale;
    std::vector<double>  weights;
    std::vector<int32_t> fixed;
    for (int32_t i = 0; i < n_out; i++) {
        const double  center = (i + 0.5)*scale;
        const int32_t first  = std::max(0,    (int32_t) (center - support + 0.5));
        const int32_t last   = std::min(n_in, (int32_t) (center + support + 0.5));
        weights.clear();
        double sum = 0.0;
        for (int32_t j = first; j < last; j++) {
            weights.push_back(cubic((j - center + 0.5)/fscale));
            sum += weights.back();
        }
        fixed.clear();
        for (const double w : weights) {
            const double v = w/sum*(1 << 22);
            fixed.push_back((int32_t) (v < 0 ? v - 0.5 : v + 0.5));
        }
        for (int32_t line = 0; line < n_line; line++) {
            for (int c = 0; c < 3; c++) {
                const uint8_t * src = in.data() + line*line_in + first*step_in + c;
                int32_t acc = 1 << 21;
                for (size_t k = 0; k < fixed.size(); k++) {
                    acc += src[k*step_in]*fixed[k];
                }
                out[line*line_out + i*step_out + c] = (uint8_t) std::min(255, std::max(0, acc >> 22));
            }
        }
    }
    return out;
}

std::vector<uint8_t> server_image_prepare(const uint8_t * rgb, int32_t width, int32_t height, int32_t size, const std::string & task) {
    GGML_ASSERT(width > 0 && height > 0 && size > 0);
    std::vector<uint8_t> pic(rgb, rgb + (size_t) width*height*3);
    if (width != size || height != size) {
        const double  s = (double) size/std::min(width, height);
        const int32_t w = std::max(size, (int32_t) std::nearbyint(width*s));
        const int32_t h = std::max(size, (int32_t) std::nearbyint(height*s));
        if (w != width) {
            pic = resize_lines(pic, width, w, height, false);
        }
        if (h != height) {
            pic = resize_lines(pic, height, h, w, true);
        }
        std::vector<uint8_t> square((size_t) size*size*3);
        const int32_t left = (w - size)/2;
        const int32_t top  = (h - size)/2;
        for (int32_t y = 0; y < size; y++) {
            memcpy(square.data() + (size_t) y*size*3, pic.data() + ((size_t) (top + y)*w + left)*3, (size_t) size*3);
        }
        pic = std::move(square);
    }
    if (task == "colorize") {
        for (size_t i = 0; i < pic.size(); i += 3) {
            const double grey = std::nearbyint(0.299*pic[i] + 0.587*pic[i + 1] + 0.114*pic[i + 2]);
            pic[i] = pic[i + 1] = pic[i + 2] = (uint8_t) std::min(255.0, grey);
        }
    }
    if (task == "edges") {
        // a drawing with dark lines on a bright background is inverted
        uint64_t sum = 0;
        for (const uint8_t v : pic) {
            sum += v;
        }
        if (sum > 128*pic.size()) {
            for (uint8_t & v : pic) {
                v = 255 - v;
            }
        }
    }
    return pic;
}

//
// PNG, not compressed: the picture is made to be shown right away
//

std::string server_image_to_png(const std::vector<float> & rgb, int32_t width, int32_t height) {
    GGML_ASSERT(rgb.size() == (size_t) width*height*3);

    static const std::vector<uint32_t> crc_table = [] {
        std::vector<uint32_t> table(256);
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) {
                c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            table[i] = c;
        }
        return table;
    }();

    const auto put_u32 = [](std::string & s, uint32_t v) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            s += (char) (uint8_t) (v >> shift);
        }
    };
    std::string png("\x89PNG\r\n\x1a\n", 8);
    const auto add_chunk = [&](const char * type, const std::string & data) {
        put_u32(png, (uint32_t) data.size());
        const size_t start = png.size();
        png.append(type, 4);
        png += data;
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = start; i < png.size(); i++) {
            crc = crc_table[(crc ^ (uint8_t) png[i]) & 0xFF] ^ (crc >> 8);
        }
        put_u32(png, crc ^ 0xFFFFFFFFu);
    };

    std::string header;
    put_u32(header, (uint32_t) width);
    put_u32(header, (uint32_t) height);
    header += std::string("\x08\x02\x00\x00\x00", 5); // 8 bits, RGB
    add_chunk("IHDR", header);

    const size_t n_row = (size_t) width*3 + 1;
    std::vector<uint8_t> raw(height*n_row);
    for (int32_t y = 0; y < height; y++) {
        const float * src = rgb.data() + (size_t) y*width*3;
        uint8_t     * dst = raw.data() + y*n_row;
        *dst++ = 0; // no filter
        for (int32_t x = 0; x < width*3; x++) {
            dst[x] = (uint8_t) (std::min(1.0f, std::max(0.0f, src[x]))*255.0f + 0.5f);
        }
    }

    std::string zlib("\x78\x01", 2);
    zlib.reserve(raw.size() + raw.size()/1024 + 64);
    for (size_t i = 0; i < raw.size(); i += 65535) {
        const size_t n = std::min<size_t>(raw.size() - i, 65535);
        zlib += (char) (i + n == raw.size());
        zlib += (char) (uint8_t) (n & 0xFF);
        zlib += (char) (uint8_t) (n >> 8);
        zlib += (char) (uint8_t) (~n & 0xFF);
        zlib += (char) (uint8_t) ((~n >> 8) & 0xFF);
        zlib.append((const char *) raw.data() + i, n);
    }
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < raw.size(); ) {
        // the sums cannot overflow within 5552 bytes
        for (const size_t end = std::min(raw.size(), i + 5552); i < end; i++) {
            a += raw[i];
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    put_u32(zlib, (b << 16) | a);
    add_chunk("IDAT", zlib);
    add_chunk("IEND", "");
    return png;
}
