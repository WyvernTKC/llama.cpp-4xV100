// mean residual stream (l_out of every layer, or the stream mean of l_last on hyper-connection models) at the last prompt
// token, for two prompt sets
// usage: llama-refusal-dirs -m model.gguf --rd-a harmful.txt --rd-b harmless.txt --rd-out means.f32 [common args]
// prompt files: one fully rendered prompt per line, newlines written as \n
// output: float32 [2][n_layer][n_embd] (set a, then set b), layers without a capture stay 0
//
// --rd-io DIR --rd-io-re REGEX: also the input of every matrix multiplication whose weight name matches REGEX (the
// residual writers), at the last prompt token, one record per captured prompt (ARA in v100quant/ara.py):
//   DIR/manifest.txt         one line per weight: name kind n_in n_used (kind 0 = mul_mat, 1 = mul_mat_id)
//   DIR/<set>-<name>.f32     float32 [n_prompt][n_used][n_in] (n_used = 1 for mul_mat)
//   DIR/<set>-<name>.i32     int32 [n_prompt][n_used], the expert ids (mul_mat_id only)
//   DIR/<set>-prompts.i32    int32 [n_prompt], the line index of every captured prompt (set = a or b)
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <vector>

struct io_rec {
    int                  kind   = 0;
    int64_t              n_in   = 0;
    int64_t              n_used = 1;
    std::vector<float>   x;     // [n_used][n_in] of the last ubatch of the current prompt
    std::vector<int32_t> ids;   // [n_used]
    int                  hits = 0;
};

struct cap {
    int n_embd = 0;
    std::vector<float> sum;   // [n_layer][n_embd] of the current set
    std::vector<int>   seen;  // per layer, captures for the current prompt

    bool                          io = false;
    std::regex                    re;
    std::map<std::string, io_rec> recs;   // by weight name
};

static bool is_writer(const cap * c, const ggml_tensor * t) {
    if (!c->io || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) || t->src[0] == nullptr) {
        return false;
    }
    return std::regex_match(t->src[0]->name, c->re);
}

// the last token's input rows of a residual writer: mul_mat src1 [n_in, rows...] (the last row is the last token),
// mul_mat_id src1 [n_in, n_used or 1, n_tokens] with ids [n_used, n_tokens]
static void capture_io(cap * c, const ggml_tensor * t) {
    const ggml_tensor * x = t->src[1];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        fprintf(stderr, "rd-io: %s input is not f32 rows (type %s), skipped\n", t->src[0]->name, ggml_type_name(x->type));
        return;
    }
    io_rec & r = c->recs[t->src[0]->name];
    r.n_in = x->ne[0];
    if (t->op == GGML_OP_MUL_MAT) {
        r.kind   = 0;
        r.n_used = 1;
        r.x.resize(r.n_in);
        const size_t off = (x->ne[1] - 1) * x->nb[1] + (x->ne[2] - 1) * x->nb[2] + (x->ne[3] - 1) * x->nb[3];
        ggml_backend_tensor_get(x, r.x.data(), off, r.n_in * sizeof(float));
    } else {
        const ggml_tensor * ids = t->src[2];
        GGML_ASSERT(ids->type == GGML_TYPE_I32);
        r.kind   = 1;
        r.n_used = ids->ne[0];
        r.ids.resize(r.n_used);
        ggml_backend_tensor_get(ids, r.ids.data(), (ids->ne[1] - 1) * ids->nb[1], r.n_used * sizeof(int32_t));
        r.x.resize(r.n_used * r.n_in);
        const size_t tok = (x->ne[2] - 1) * x->nb[2];
        for (int64_t k = 0; k < r.n_used; ++k) {
            const int64_t row = x->ne[1] == 1 ? 0 : k;   // a broadcast input (ne[1] == 1) feeds every selected expert
            ggml_backend_tensor_get(x, r.x.data() + k * r.n_in, tok + row * x->nb[1], r.n_in * sizeof(float));
        }
    }
    r.hits++;
}

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto * c = (cap *) ud;
    const bool is_l_out  = strncmp(t->name, "l_out-", 6) == 0;
    // hyper-connection models (qwen4exp, deepseek4): l_last is [n_embd, n_stream, n_tokens]
    const bool is_l_last = strncmp(t->name, "l_last-", 7) == 0;
    const bool writer    = is_writer(c, t);
    if (ask) {
        return is_l_out || is_l_last || writer;
    }
    if (writer) {
        capture_io(c, t);
    }
    if (!is_l_out && !is_l_last) {
        return true;
    }
    char * end = nullptr;
    const int il = (int) strtol(t->name + (is_l_out ? 6 : 7), &end, 10);
    // views of the layer output are named "l_last-0 (reshaped)" etc.: take only the tensor itself
    if (*end != '\0' || il < 0 || (size_t) il >= c->seen.size() || t->type != GGML_TYPE_F32 || t->ne[0] != c->n_embd) {
        return true;
    }
    float * s = c->sum.data() + (size_t) il * c->n_embd;
    if (is_l_out) {
        std::vector<float> row(c->n_embd);
        ggml_backend_tensor_get(t, row.data(), (t->ne[1] - 1) * t->nb[1], c->n_embd * sizeof(float));
        for (int i = 0; i < c->n_embd; ++i) {
            s[i] += row[i];
        }
    } else {
        // mean over the streams of the last token
        const int64_t n_stream = t->ne[1];
        GGML_ASSERT(t->nb[1] == (size_t) c->n_embd * sizeof(float));
        std::vector<float> rows(n_stream * c->n_embd);
        ggml_backend_tensor_get(t, rows.data(), (t->ne[2] - 1) * t->nb[2], rows.size() * sizeof(float));
        for (int64_t k = 0; k < n_stream; ++k) {
            for (int i = 0; i < c->n_embd; ++i) {
                s[i] += rows[k * c->n_embd + i] / n_stream;
            }
        }
    }
    c->seen[il]++;
    return true;
}

static std::vector<std::string> read_prompts(const std::string & path) {
    std::vector<std::string> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        std::string p;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '\\' && i + 1 < line.size()) {
                const char n = line[i + 1];
                if (n == 'n') { p += '\n'; ++i; continue; }
                if (n == '\\') { p += '\\'; ++i; continue; }
            }
            p += line[i];
        }
        out.push_back(p);
    }
    return out;
}

static FILE * open_or_die(const std::string & path) {
    FILE * f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
    return f;
}

int main(int argc, char ** argv) {
    std::string fa, fb, fout, io_dir, io_re;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--rd-a") && i + 1 < argc) { fa = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-b") && i + 1 < argc) { fb = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-out") && i + 1 < argc) { fout = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-io") && i + 1 < argc) { io_dir = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-io-re") && i + 1 < argc) { io_re = argv[++i]; continue; }
        rest.push_back(argv[i]);
    }
    if (fa.empty() || fb.empty() || fout.empty() || io_dir.empty() != io_re.empty()) {
        fprintf(stderr, "need --rd-a, --rd-b and --rd-out (--rd-io needs --rd-io-re)\n");
        return 1;
    }
    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    cap c;
    if (!io_dir.empty()) {
        c.io = true;
        c.re = std::regex(io_re);
    }
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &c;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        return 1;
    }
    const int n_layer = llama_model_n_layer(model);
    c.n_embd = llama_model_n_embd(model);
    std::vector<float> out((size_t) 2 * n_layer * c.n_embd, 0.0f);

    const std::string files[2] = { fa, fb };
    const char * set_name[2] = { "a", "b" };
    std::vector<std::string> io_order;   // weight names in first-capture order
    for (int set = 0; set < 2; ++set) {
        auto prompts = read_prompts(files[set]);
        c.sum.assign((size_t) n_layer * c.n_embd, 0.0f);
        std::vector<int> count(n_layer, 0);
        std::map<std::string, std::pair<FILE *, FILE *>> io_files;
        std::vector<int32_t> captured;
        for (size_t k = 0; k < prompts.size(); ++k) {
            auto toks = common_tokenize(ctx, prompts[k], false, true);
            if (toks.empty() || (int) toks.size() > (int) llama_n_ctx(ctx)) {
                continue;
            }
            c.seen.assign(n_layer, 0);
            for (auto & kv : c.recs) {
                kv.second.hits = 0;
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch batch = common_batch_get_one(ctx, toks);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                fprintf(stderr, "decode failed on prompt %zu of set %d\n", k, set);
                return 1;
            }
            for (int il = 0; il < n_layer; ++il) {
                count[il] += c.seen[il];
            }
            if (c.io) {
                if (io_order.empty()) {
                    for (auto & kv : c.recs) {
                        io_order.push_back(kv.first);
                    }
                }
                for (const auto & name : io_order) {
                    io_rec & r = c.recs[name];
                    if (r.hits == 0) {
                        fprintf(stderr, "rd-io: %s not computed for prompt %zu of set %d\n", name.c_str(), k, set);
                        return 1;
                    }
                    auto & fp = io_files[name];
                    if (fp.first == nullptr) {
                        fp.first = open_or_die(io_dir + "/" + set_name[set] + "-" + name + ".f32");
                        if (r.kind == 1) {
                            fp.second = open_or_die(io_dir + "/" + set_name[set] + "-" + name + ".i32");
                        }
                    }
                    fwrite(r.x.data(), sizeof(float), r.x.size(), fp.first);
                    if (r.kind == 1) {
                        fwrite(r.ids.data(), sizeof(int32_t), r.ids.size(), fp.second);
                    }
                }
                captured.push_back((int32_t) k);
            }
            if ((k + 1) % 32 == 0) {
                fprintf(stderr, "set %d: %zu/%zu\n", set, k + 1, prompts.size());
            }
        }
        for (int il = 0; il < n_layer; ++il) {
            if (count[il] == 0) {
                continue;
            }
            for (int i = 0; i < c.n_embd; ++i) {
                out[((size_t) set * n_layer + il) * c.n_embd + i] = c.sum[(size_t) il * c.n_embd + i] / count[il];
            }
        }
        if (c.io) {
            for (auto & kv : io_files) {
                fclose(kv.second.first);
                if (kv.second.second != nullptr) {
                    fclose(kv.second.second);
                }
            }
            FILE * f = open_or_die(io_dir + "/" + set_name[set] + "-prompts.i32");
            fwrite(captured.data(), sizeof(int32_t), captured.size(), f);
            fclose(f);
        }
        fprintf(stderr, "set %d: %zu prompts, layer 0 captures %d\n", set, prompts.size(), count[0]);
    }
    if (c.io) {
        FILE * f = open_or_die(io_dir + "/manifest.txt");
        for (const auto & name : io_order) {
            const io_rec & r = c.recs[name];
            fprintf(f, "%s %d %lld %lld\n", name.c_str(), r.kind, (long long) r.n_in, (long long) r.n_used);
        }
        fclose(f);
        printf("rd-io: %zu weights\n", io_order.size());
    }
    FILE * f = fopen(fout.c_str(), "wb");
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    printf("n_layer %d n_embd %d\n", n_layer, c.n_embd);
    llama_backend_free();
    return 0;
}
