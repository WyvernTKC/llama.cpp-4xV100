// find the places where a per-column scale can be folded out of a matmul's weight without changing the network
// (the AWQ / SmoothQuant rewrite), read from the model's own compute graph so it works for any architecture
//
// usage: llama-fold-map -m model.gguf --fm-out fold.json [common args, e.g. -dev none -ngl 0 -c 64 -t 32]
//
// one short decode runs with an eval callback that records every graph node (ask phase only, no tensor data is read).
// "uses" lists, for every model weight, the ops that read it ("OP:slot", through reshape/view/permute/transpose/cont of the
// weight itself), so a caller can tell which float tensors only ever feed matmuls / row gathers (those take F16).
// Two patterns are accepted; anything else is listed under "skipped" with the reason:
//   norm  y = norm(x) * w [+ b]  (RMS_NORM or NORM, w and b model weights of one row), and every consumer of y, through
//         reshape/view/cont/get_rows/cpy, is a MUL_MAT / MUL_MAT_ID with y as src1 and a model weight as src0.
//         rewrite: w /= s, b /= s, every consumer weight's columns *= s
//   glu   d = down( act(g) * u )  with u = up(x) a MUL_MAT / MUL_MAT_ID used only there (GLU op REGLU/GEGLU/SWIGLU/GEGLU_ERF/
//         GEGLU_QUICK, split or merged gate_up, or MUL(UNARY(g), u)), and the product reaching exactly one down matmul
//         (through reshape/view/cont/get_rows and per-row scalar multiplies). MUL_MAT_ID up and down must share the ids.
//         rewrite: up rows /= s (per expert), down columns *= s (per expert)
//         each group also names its gate weight (+ gate_row0 for a merged gate_up) and the activation, for GPTQ
// every weight in a group must have no other use in the graph, and must not be a view of another tensor. A weight's
// columns belong to at most one group and its rows to at most one (the up of a glu group is usually also a norm consumer:
// diag(1/s_row) W diag(s_col) is fine).
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

struct node_rec {
    const ggml_tensor * t;
    ggml_op             op;
    int32_t             params[4];
    const ggml_tensor * src[GGML_MAX_SRC];
    int64_t             ne[4];
};

struct graph_rec {
    std::vector<node_rec>                       nodes;
    std::map<const ggml_tensor *, int>          idx;
    std::map<const ggml_tensor *, std::string>  weights;   // model weight leaf -> name
    std::set<const ggml_tensor *>               views;     // weights that are views of another tensor
    bool                                        done = false;
};

static bool is_weight_tensor(const ggml_tensor * t) {
    return t && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && t->op == GGML_OP_NONE;
}

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto * g = (graph_rec *) ud;
    if (!ask || g->done) {
        return false;
    }
    if (g->idx.count(t)) {   // second graph (should not happen with one ubatch): keep the first
        g->done = true;
        return false;
    }
    node_rec r{};
    r.t  = t;
    r.op = t->op;
    memcpy(r.params, t->op_params, sizeof(r.params));
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        r.src[i] = t->src[i];
        const ggml_tensor * s = t->src[i];
        if (s && !g->idx.count(s)) {
            const ggml_tensor * base = s->view_src ? s->view_src : s;
            if (is_weight_tensor(base)) {
                g->weights[s] = s->name;
                if (s->view_src) {
                    g->views.insert(s);
                }
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        r.ne[i] = t->ne[i];
    }
    g->idx[t] = (int) g->nodes.size();
    g->nodes.push_back(r);
    return false;
}

struct analysis {
    const graph_rec & g;
    std::map<const ggml_tensor *, std::vector<std::pair<int, int>>> consumers;   // tensor -> (node, slot)

    explicit analysis(const graph_rec & g) : g(g) {
        for (int i = 0; i < (int) g.nodes.size(); ++i) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (g.nodes[i].src[s]) {
                    consumers[g.nodes[i].src[s]].push_back({ i, s });
                }
            }
        }
    }

    const node_rec * rec(const ggml_tensor * t) const {
        auto it = g.idx.find(t);
        return it == g.idx.end() ? nullptr : &g.nodes[it->second];
    }
    bool weight(const ggml_tensor * t) const { return t && g.weights.count(t) && !g.views.count(t); }
    std::string name(const ggml_tensor * t) const { auto it = g.weights.find(t); return it == g.weights.end() ? "?" : it->second; }
    size_t uses(const ggml_tensor * t) const { auto it = consumers.find(t); return it == consumers.end() ? 0 : it->second.size(); }

    // ops that keep column j of the input in column j of the output; through_scalar_mul: also MUL by a tensor with ne0 == 1
    bool transparent(const node_rec & n, int slot, int64_t ne0, bool through_scalar_mul) const {
        switch (n.op) {
            case GGML_OP_RESHAPE:
            case GGML_OP_CONT:
            case GGML_OP_DUP:
                return slot == 0 && n.ne[0] == ne0;
            case GGML_OP_CPY:
                return slot == 0 && n.ne[0] == ne0;
            case GGML_OP_GET_ROWS:
                return slot == 0 && n.ne[0] == ne0;
            case GGML_OP_VIEW: {
                const ggml_tensor * s = n.src[0];
                return slot == 0 && n.ne[0] == ne0 && n.t->nb[0] == s->nb[0] && n.t->view_offs % s->nb[1] == 0;
            }
            case GGML_OP_PERMUTE:
                return slot == 0 && n.params[0] == 0 && n.ne[0] == ne0;
            case GGML_OP_MUL: {
                if (!through_scalar_mul) {
                    return false;
                }
                const ggml_tensor * other = n.src[1 - slot];
                return other && other->ne[0] == 1 && n.ne[0] == ne0;
            }
            default:
                return false;
        }
    }

    // all non-transparent consumers reached from t; false (with why) if a consumer is not a weight matmul on src1
    bool terminals(const ggml_tensor * t, bool through_scalar_mul, std::vector<int> & out, std::string & why) const {
        std::vector<const ggml_tensor *> stack = { t };
        std::set<const ggml_tensor *> seen;
        const int64_t ne0 = t->ne[0];
        while (!stack.empty()) {
            const ggml_tensor * x = stack.back();
            stack.pop_back();
            if (!seen.insert(x).second) {
                continue;
            }
            auto it = consumers.find(x);
            if (it == consumers.end()) {
                if (x != t) {
                    continue;
                }
                why = "no consumer";
                return false;
            }
            for (auto [ci, slot] : it->second) {
                const node_rec & c = g.nodes[ci];
                if (transparent(c, slot, ne0, through_scalar_mul)) {
                    stack.push_back(c.t);
                    continue;
                }
                if ((c.op == GGML_OP_MUL_MAT || c.op == GGML_OP_MUL_MAT_ID) && slot == 1) {
                    if (!weight(c.src[0])) {
                        why = std::string("matmul ") + c.t->name + " src0 is not a plain model weight";
                        return false;
                    }
                    out.push_back(ci);
                    continue;
                }
                why = std::string("consumer ") + c.t->name + " (" + ggml_op_desc(c.t) + ")";
                return false;
            }
        }
        return true;
    }
};

static std::string jstr(const std::string & s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; }
        o += c;
    }
    return o + "\"";
}

int main(int argc, char ** argv) {
    std::string out;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--fm-out") && i + 1 < argc) { out = argv[++i]; continue; }
        rest.push_back(argv[i]);
    }
    if (out.empty()) {
        fprintf(stderr, "need --fm-out FILE\n");
        return 1;
    }
    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    graph_rec g;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &g;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        return 1;
    }
    auto toks = common_tokenize(ctx, "The quick brown fox jumps over the lazy dog, then it rests.", true, false);
    common_batch batch(ctx);
    for (size_t i = 0; i < toks.size() && i < 16; ++i) {
        batch.add(toks[i], (int) i, 0, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    g.done = true;
    fprintf(stderr, "graph: %zu nodes, %zu weights seen\n", g.nodes.size(), g.weights.size());

    analysis a(g);
    std::set<const ggml_tensor *> claimed_cols, claimed_rows;   // weights whose columns / rows a group already scales
    std::vector<std::string> norm_json, glu_json, skip_json;
    auto skip = [&](const std::string & what, const std::string & why) {
        skip_json.push_back("{\"what\": " + jstr(what) + ", \"why\": " + jstr(why) + "}");
    };
    // every use of every weight must be inside the group (no sharing with another input); side: cols or rows
    auto exclusive = [&](const std::vector<const ggml_tensor *> & ws, std::set<const ggml_tensor *> & side, std::string & why) {
        for (auto * w : ws) {
            if (side.count(w)) { why = a.name(w) + " already scaled on this side by another group"; return false; }
            if (a.uses(w) != 1) { why = a.name(w) + " has " + std::to_string(a.uses(w)) + " uses"; return false; }
        }
        return true;
    };

    // ---- norm groups
    for (const node_rec & m : g.nodes) {
        if (m.op != GGML_OP_MUL) {
            continue;
        }
        const node_rec * nrm = nullptr;
        const ggml_tensor * w = nullptr;
        for (int s = 0; s < 2; ++s) {
            const node_rec * r = a.rec(m.src[s]);
            if (r && (r->op == GGML_OP_RMS_NORM || r->op == GGML_OP_NORM) && a.weight(m.src[1 - s])) {
                nrm = r;
                w = m.src[1 - s];
            }
        }
        if (!nrm) {
            continue;
        }
        const std::string what = a.name(w);
        if (ggml_nrows(w) != 1 || w->ne[0] != nrm->ne[0]) {
            skip(what, "norm weight is not one row of the norm width");
            continue;
        }
        const ggml_tensor * start = m.t;
        const ggml_tensor * bias = nullptr;
        auto cit = a.consumers.find(m.t);
        if (cit != a.consumers.end() && cit->second.size() == 1) {
            const node_rec & c = g.nodes[cit->second[0].first];
            if (c.op == GGML_OP_ADD && a.weight(c.src[1 - cit->second[0].second]) &&
                ggml_nrows(c.src[1 - cit->second[0].second]) == 1) {
                bias = c.src[1 - cit->second[0].second];
                start = c.t;
            }
        }
        std::vector<int> term;
        std::string why;
        if (!a.terminals(start, false, term, why)) {
            skip(what, why);
            continue;
        }
        std::vector<const ggml_tensor *> cw;
        std::set<const ggml_tensor *> cws;
        for (int ci : term) {
            if (cws.insert(g.nodes[ci].src[0]).second) {
                cw.push_back(g.nodes[ci].src[0]);
            }
        }
        std::vector<const ggml_tensor *> all = { w };
        if (bias) { all.push_back(bias); }
        if (!exclusive(all, claimed_rows, why) || !exclusive(all, claimed_cols, why)) {
            skip(what, why);
            continue;
        }
        bool ok = true;
        for (auto * x : cw) {   // a consumer weight may feed several matmuls of this group, but nothing else
            size_t n_here = 0;
            for (int ci : term) { n_here += g.nodes[ci].src[0] == x; }
            if (claimed_cols.count(x) || a.uses(x) != n_here) {
                why = a.name(x) + (claimed_cols.count(x) ? " columns already scaled by another group" : " also used outside this norm");
                ok = false;
                break;
            }
        }
        if (!ok) {
            skip(what, why);
            continue;
        }
        std::string js = "{\"norm\": " + jstr(what) + ", \"bias\": " + (bias ? jstr(a.name(bias)) : "null") +
                         ", \"n\": " + std::to_string(w->ne[0]) + ", \"consumers\": [";
        for (size_t i = 0; i < cw.size(); ++i) {
            js += (i ? ", " : "") + jstr(a.name(cw[i]));
            claimed_cols.insert(cw[i]);
        }
        js += "]}";
        for (auto * x : all) { claimed_cols.insert(x); claimed_rows.insert(x); }
        norm_json.push_back(js);
    }

    // ---- glu groups
    static const std::set<int> linear_glu = { GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU_ERF,
                                              GGML_GLU_OP_GEGLU_QUICK };
    for (const node_rec & p : g.nodes) {
        const ggml_tensor * u_t = nullptr;   // the up matmul output
        const ggml_tensor * g_t = nullptr;   // the gate matmul output
        int64_t up_row0 = 0;
        int64_t gate_row0 = 0;
        int64_t n_ff = p.ne[0];
        std::string kind;
        std::string act_name;
        if (p.op == GGML_OP_GLU) {
            if (!linear_glu.count(p.params[0])) {
                if (p.params[0] != GGML_GLU_OP_SWIGLU_OAI && p.params[0] != GGML_GLU_OP_SWIGLU_CLAMP) {
                    continue;
                }
                skip(p.t->name, "GLU variant is not linear in the up operand");
                continue;
            }
            static const std::map<int, const char *> glu_act = {
                { GGML_GLU_OP_REGLU, "relu" }, { GGML_GLU_OP_GEGLU, "gelu" }, { GGML_GLU_OP_SWIGLU, "silu" },
                { GGML_GLU_OP_GEGLU_ERF, "gelu_erf" }, { GGML_GLU_OP_GEGLU_QUICK, "gelu_quick" } };
            act_name = glu_act.at(p.params[0]);
            g_t = p.src[0];
            if (p.src[1]) {
                u_t = p.src[1];
                kind = "split";
            } else {
                u_t = p.src[0];
                up_row0 = p.params[1] ? 0 : n_ff;
                gate_row0 = p.params[1] ? n_ff : 0;
                kind = "merged";
            }
        } else if (p.op == GGML_OP_MUL) {
            for (int s = 0; s < 2; ++s) {
                const node_rec * act = a.rec(p.src[s]);
                const node_rec * up = a.rec(p.src[1 - s]);
                if (act && act->op == GGML_OP_UNARY && up && (up->op == GGML_OP_MUL_MAT || up->op == GGML_OP_MUL_MAT_ID) &&
                    act->ne[0] == up->ne[0] && act->ne[0] == p.ne[0]) {
                    const node_rec * gate = a.rec(act->src[0]);
                    if (gate && (gate->op == GGML_OP_MUL_MAT || gate->op == GGML_OP_MUL_MAT_ID)) {
                        u_t = up->t;
                        g_t = gate->t;
                        kind = "mul";
                        act_name = ggml_unary_op_name((ggml_unary_op) act->params[0]);
                        for (char & c : act_name) {
                            c = (char) tolower((unsigned char) c);
                        }
                    }
                }
            }
            if (!u_t) {
                continue;
            }
        } else {
            continue;
        }
        const node_rec * u = a.rec(u_t);
        if (!u || (u->op != GGML_OP_MUL_MAT && u->op != GGML_OP_MUL_MAT_ID)) {
            skip(p.t->name, "up operand is not a matmul output");
            continue;
        }
        if (!a.weight(u->src[0])) {
            skip(p.t->name, "up weight is not a plain model weight");
            continue;
        }
        if (a.uses(u_t) != 1) {
            skip(p.t->name, "up output has other consumers");
            continue;
        }
        std::vector<int> term;
        std::string why;
        if (!a.terminals(p.t, true, term, why)) {
            skip(p.t->name, why);
            continue;
        }
        if (term.size() != 1) {
            skip(p.t->name, std::to_string(term.size()) + " down matmuls");
            continue;
        }
        const node_rec & d = g.nodes[term[0]];
        if ((u->op == GGML_OP_MUL_MAT_ID) != (d.op == GGML_OP_MUL_MAT_ID) || (u->op == GGML_OP_MUL_MAT_ID && u->src[2] != d.src[2])) {
            skip(p.t->name, "up and down do not use the same expert ids");
            continue;
        }
        const ggml_tensor * wu = u->src[0];
        const ggml_tensor * wd = d.src[0];
        if (wd->ne[0] != n_ff || wu->ne[2] != wd->ne[2] || wu->ne[1] < up_row0 + n_ff) {
            skip(p.t->name, "up/down shapes do not line up");
            continue;
        }
        if (!exclusive({ wu }, claimed_rows, why) || !exclusive({ wd }, claimed_cols, why)) {
            skip(p.t->name, why);
            continue;
        }
        claimed_rows.insert(wu);
        claimed_cols.insert(wd);
        // the gate weight (null if it is not a plain model weight): GPTQ needs it to rebuild the down inputs
        const node_rec * gr = a.rec(g_t);
        const ggml_tensor * wg = gr && (gr->op == GGML_OP_MUL_MAT || gr->op == GGML_OP_MUL_MAT_ID) && a.weight(gr->src[0]) ?
                                 gr->src[0] : nullptr;
        glu_json.push_back("{\"up\": " + jstr(a.name(wu)) + ", \"up_row0\": " + std::to_string(up_row0) + ", \"n_ff\": " +
                           std::to_string(n_ff) + ", \"down\": " + jstr(a.name(wd)) + ", \"experts\": " +
                           std::to_string(u->op == GGML_OP_MUL_MAT_ID ? wu->ne[2] : 0) + ", \"kind\": " + jstr(kind) +
                           ", \"gate\": " + (wg ? jstr(a.name(wg)) : std::string("null")) + ", \"gate_row0\": " +
                           std::to_string(gate_row0) + ", \"act\": " + jstr(act_name) + "}");
    }

    // terminal uses of every weight
    std::map<std::string, std::set<std::string>> uses;
    std::map<const ggml_tensor *, std::string> derived;   // reshape/view/... of a weight -> the weight's name
    auto base_of = [&](const ggml_tensor * t) -> std::string {
        if (!t) {
            return "";
        }
        auto d = derived.find(t);
        if (d != derived.end()) {
            return d->second;
        }
        const ggml_tensor * b = t;
        while (b->view_src) {
            b = b->view_src;
        }
        return is_weight_tensor(b) ? std::string(b->name) : std::string();
    };
    for (const auto & n : g.nodes) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const std::string b = base_of(n.src[s]);
            if (b.empty()) {
                continue;
            }
            const bool same_data = n.op == GGML_OP_RESHAPE || n.op == GGML_OP_VIEW || n.op == GGML_OP_PERMUTE ||
                                   n.op == GGML_OP_TRANSPOSE || n.op == GGML_OP_CONT;
            if (same_data && s == 0) {
                derived[n.t] = b;
                continue;
            }
            uses[b].insert(std::string(ggml_op_name(n.op)) + ":" + std::to_string(s));
        }
    }

    FILE * f = fopen(out.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", out.c_str());
        return 1;
    }
    char arch[128] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    fprintf(f, "{\"arch\": %s, \"nodes\": %zu,\n \"norm\": [\n", jstr(arch).c_str(), g.nodes.size());
    for (size_t i = 0; i < norm_json.size(); ++i) { fprintf(f, "  %s%s\n", norm_json[i].c_str(), i + 1 < norm_json.size() ? "," : ""); }
    fprintf(f, " ],\n \"glu\": [\n");
    for (size_t i = 0; i < glu_json.size(); ++i) { fprintf(f, "  %s%s\n", glu_json[i].c_str(), i + 1 < glu_json.size() ? "," : ""); }
    fprintf(f, " ],\n \"skipped\": [\n");
    for (size_t i = 0; i < skip_json.size(); ++i) { fprintf(f, "  %s%s\n", skip_json[i].c_str(), i + 1 < skip_json.size() ? "," : ""); }
    fprintf(f, " ],\n \"uses\": {\n");
    size_t k = 0;
    for (const auto & [name, ops] : uses) {
        std::string js = "  " + jstr(name) + ": [";
        size_t j = 0;
        for (const auto & o : ops) {
            js += (j++ ? ", " : "") + jstr(o);
        }
        fprintf(f, "%s]%s\n", js.c_str(), ++k < uses.size() ? "," : "");
    }
    fprintf(f, " }\n}\n");
    fclose(f);
    printf("norm groups %zu, glu groups %zu, skipped %zu\n", norm_json.size(), glu_json.size(), skip_json.size());
    llama_backend_free();
    return 0;
}
