// dump the input of every MoE router (the activations that multiply ffn_gate_inp) for evenly spaced chunks of a text file
// usage: llama-router-dump -m model.gguf --rd-text calib.txt --rd-out DIR [--rd-chunks 32] [--rd-logits] [common args, -c = chunk size]
// output: DIR/x-<layer>.f32  float32 [n_tokens][n_embd]   (router input)
//         DIR/z-<layer>.f32  float32 [n_tokens][n_expert] (router logits, only with --rd-logits)
//         DIR/meta.txt       n_tokens n_embd n_chunk n_ctx
// the chunks are picked from the token stream only, so the same file gives the same tokens for every model of one vocab
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct dump {
    std::string dir;
    bool        logits = false;
    std::map<int, FILE *> fx;
    std::map<int, FILE *> fz;
    std::map<int, long long> rows;   // rows written per layer
    int         n_embd = 0;
};

static FILE * open_for(std::map<int, FILE *> & m, const std::string & dir, const char * prefix, int il) {
    auto it = m.find(il);
    if (it != m.end()) {
        return it->second;
    }
    char name[64];
    snprintf(name, sizeof(name), "/%s-%d.f32", prefix, il);
    FILE * f = fopen((dir + name).c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s%s\n", dir.c_str(), name);
        exit(1);
    }
    m[il] = f;
    return f;
}

static void write_rows(FILE * f, const ggml_tensor * t) {
    // t: [ne0, n_rows] float32, any strides
    const size_t ne0 = t->ne[0], nr = t->ne[1];
    std::vector<float> buf(ne0 * nr);
    if (t->nb[0] == sizeof(float) && t->nb[1] == ne0 * sizeof(float)) {
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
    } else {
        for (size_t r = 0; r < nr; ++r) {
            ggml_backend_tensor_get(t, buf.data() + r * ne0, r * t->nb[1], ne0 * sizeof(float));
        }
    }
    fwrite(buf.data(), sizeof(float), buf.size(), f);
}

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    const bool is_logits = strncmp(t->name, "ffn_moe_logits-", 15) == 0;
    if (ask) {
        return is_logits;
    }
    if (!is_logits) {
        return true;
    }
    auto * d = (dump *) ud;
    const int il = atoi(t->name + 15);
    const ggml_tensor * x = t->src[1];
    if (t->op != GGML_OP_MUL_MAT || !x || x->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32 || x->ne[1] != t->ne[1] ||
        (d->n_embd && x->ne[0] != d->n_embd) || x->ne[2] != 1 || x->ne[3] != 1) {
        fprintf(stderr, "layer %d: unexpected router node (op %d)\n", il, (int) t->op);
        exit(1);
    }
    write_rows(open_for(d->fx, d->dir, "x", il), x);
    if (d->logits) {
        write_rows(open_for(d->fz, d->dir, "z", il), t);
    }
    d->rows[il] += x->ne[1];
    return true;
}

int main(int argc, char ** argv) {
    std::string text, out;
    int n_chunk = 32;
    bool logits = false;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--rd-text") && i + 1 < argc) { text = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-out") && i + 1 < argc) { out = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-chunks") && i + 1 < argc) { n_chunk = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--rd-logits")) { logits = true; continue; }
        rest.push_back(argv[i]);
    }
    if (text.empty() || out.empty() || n_chunk <= 0) {
        fprintf(stderr, "need --rd-text, --rd-out and --rd-chunks > 0\n");
        return 1;
    }
    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    dump d;
    d.dir = out;
    d.logits = logits;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &d;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        return 1;
    }
    d.n_embd = llama_model_n_embd(model);
    const int n_ctx = (int) llama_n_ctx(ctx);

    std::ifstream fin(text, std::ios::binary);
    std::stringstream ss;
    ss << fin.rdbuf();
    auto toks = common_tokenize(ctx, ss.str(), false, true);
    const int n_total = (int) (toks.size() / n_ctx);
    if (n_total < 1) {
        fprintf(stderr, "%zu tokens, less than one chunk of %d\n", toks.size(), n_ctx);
        return 1;
    }
    n_chunk = std::min(n_chunk, n_total);
    fprintf(stderr, "%zu tokens, %d chunks of %d, using %d\n", toks.size(), n_total, n_ctx, n_chunk);

    common_batch batch(ctx);
    for (int c = 0; c < n_chunk; ++c) {
        const int start = (int) ((long long) c * n_total / n_chunk) * n_ctx;
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.clear();
        for (int i = 0; i < n_ctx; ++i) {
            batch.add(toks[start + i], i, 0, true);   // every token an output: the last layer must not be pruned
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(stderr, "decode failed on chunk %d\n", c);
            return 1;
        }
        if ((c + 1) % 8 == 0) {
            fprintf(stderr, "chunk %d/%d\n", c + 1, n_chunk);
        }
    }
    for (auto & kv : d.fx) { fclose(kv.second); }
    for (auto & kv : d.fz) { fclose(kv.second); }
    const long long want = (long long) n_chunk * n_ctx;
    for (auto & kv : d.rows) {
        if (kv.second != want) {
            fprintf(stderr, "layer %d: %lld rows, expected %lld\n", kv.first, kv.second, want);
            return 1;
        }
    }
    FILE * m = fopen((out + "/meta.txt").c_str(), "w");
    fprintf(m, "%lld %d %d %d %d\n", want, d.n_embd, n_chunk, n_ctx, (int) d.rows.size());
    fclose(m);
    printf("layers %zu tokens %lld n_embd %d\n", d.rows.size(), want, d.n_embd);
    llama_backend_free();
    return 0;
}
