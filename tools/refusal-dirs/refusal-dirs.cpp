// mean residual stream (l_out of every layer, or the stream mean of l_last on hyper-connection models) at the last prompt
// token, for two prompt sets
// usage: llama-refusal-dirs -m model.gguf --rd-a harmful.txt --rd-b harmless.txt --rd-out means.f32 [common args]
// prompt files: one fully rendered prompt per line, newlines written as \n
// output: float32 [2][n_layer][n_embd] (set a, then set b), layers without a capture stay 0
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct cap {
    int n_embd = 0;
    std::vector<float> sum;   // [n_layer][n_embd] of the current set
    std::vector<int>   seen;  // per layer, captures for the current prompt
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    const bool is_l_out  = strncmp(t->name, "l_out-", 6) == 0;
    // hyper-connection models (qwen4exp, deepseek4): l_last is [n_embd, n_stream, n_tokens]
    const bool is_l_last = strncmp(t->name, "l_last-", 7) == 0;
    if (ask) {
        return is_l_out || is_l_last;
    }
    if (!is_l_out && !is_l_last) {
        return true;
    }
    auto * c = (cap *) ud;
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

int main(int argc, char ** argv) {
    std::string fa, fb, fout;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--rd-a") && i + 1 < argc) { fa = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-b") && i + 1 < argc) { fb = argv[++i]; continue; }
        if (!strcmp(argv[i], "--rd-out") && i + 1 < argc) { fout = argv[++i]; continue; }
        rest.push_back(argv[i]);
    }
    if (fa.empty() || fb.empty() || fout.empty()) {
        fprintf(stderr, "need --rd-a, --rd-b and --rd-out\n");
        return 1;
    }
    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    cap c;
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
    for (int set = 0; set < 2; ++set) {
        auto prompts = read_prompts(files[set]);
        c.sum.assign((size_t) n_layer * c.n_embd, 0.0f);
        std::vector<int> count(n_layer, 0);
        for (size_t k = 0; k < prompts.size(); ++k) {
            auto toks = common_tokenize(ctx, prompts[k], false, true);
            if (toks.empty() || (int) toks.size() > (int) llama_n_ctx(ctx)) {
                continue;
            }
            c.seen.assign(n_layer, 0);
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch batch = common_batch_get_one(ctx, toks);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                fprintf(stderr, "decode failed on prompt %zu of set %d\n", k, set);
                return 1;
            }
            for (int il = 0; il < n_layer; ++il) {
                count[il] += c.seen[il];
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
        fprintf(stderr, "set %d: %zu prompts, layer 0 captures %d\n", set, prompts.size(), count[0]);
    }
    FILE * f = fopen(fout.c_str(), "wb");
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    printf("n_layer %d n_embd %d\n", n_layer, c.n_embd);
    llama_backend_free();
    return 0;
}
