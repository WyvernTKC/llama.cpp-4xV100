#include "common.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <random>
#include <tuple>
#include <utility>


// GGML_OP_ROPE + GGML_OP_VIEW + GGML_OP_SET_ROWS
struct test_rope_set_rows : public test_case {
    const ggml_type type;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne_a;
    int mode;
    const int n_dims;
    const bool yarn;
    const bool truncate;
    const ggml_type type_a; // type of the rope input
    const int n_ctx{512};

    std::string vars() override {
        std::string s = VARS_TO_STR7(type, type_idx, ne_a, mode, n_dims, yarn, truncate);
        if (type_a != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_a);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ROPE_SET_ROWS";
    }

    double max_nmse_err() override {
        if (type_a != GGML_TYPE_BF16) {
            return 1e-7;
        }
        // into F16 the reference rounds the BF16 rope result to BF16 first, the fused rope + set_rows does not
        // otherwise the limit of a BF16 test_rope: the angle error n_ctx*FLT_EPSILON can flip a BF16 rounding
        return type == GGML_TYPE_F16 ? 1e-5 : n_ctx * FLT_EPSILON / 128.0;
    }

    bool run_whole_graph() override { return true; }

    test_rope_set_rows(ggml_type type,
            ggml_type type_idx,
            std::array<int64_t, 4> ne_a,
            int mode,
            int n_dims = 128, bool yarn = false, bool truncate = true,
            ggml_type type_a = GGML_TYPE_F32)
        : type(type), type_idx(type_idx), ne_a(ne_a), mode(mode), n_dims(n_dims), yarn(yarn), truncate(truncate), type_a(type_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, ne_a[0], ne_a[1], ne_a[2], 1);
        ggml_set_name(a, "a");

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        const float fs = yarn ? 1.0f/256 : 1.4245f;
        const float ef = yarn ? 1.0f : 0.7465f;
        const float af = yarn ? 1.0f : 1.4245f;
        const int n_ctx_orig = yarn ? 4096 : 0;
        const float freq_base = yarn ? 1000000.0f : 10000.0f;
        const float beta_fast = yarn ? 32.0f : 1.0f;
        ggml_tensor * freq = nullptr;

        ggml_tensor * rope = nullptr;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            }
        } else if (yarn) {
            rope = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
        } else {
            rope = ggml_rope(ctx, a, pos, n_dims, mode);
        }
        ggml_rope_set_truncate(rope, truncate);

        ggml_tensor * view = ggml_view_2d(ctx, rope, ne_a[0] * ne_a[1], ne_a[2], rope->nb[2], 0);

        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type, ne_a[0] * ne_a[1], ne_a[2] * ne_a[3], 1, 1);
        ggml_set_name(dst, "dst");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, ne_a[2], 1, 1);
        ggml_set_name(row_idxs, "row_idxs");

        ggml_tensor * out = ggml_set_rows(ctx, dst, view, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "row_idxs") == 0) {
                if (ggml_is_view_op(t->op)) {
                    continue;
                }
                init_set_rows_row_ids(t, ne_a[2]);
            } else if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = yarn ? 4096 + i * 67 : rand() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }
};

// GGML_OP_RMS_NORM with optional GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW and GGML_OP_SET_ROWS
struct test_rms_norm_mul_rope : public test_case {
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool mul;
    const bool rope;
    const bool set_rows;
    const bool broadcast; // multiply by a 1D [ne0] weight, as model norm weights are
    const ggml_type set_rows_type;
    int mode;
    const int n_rot; // rotated channels, 0 for all of them
    const int n_offs; // ggml_rope_set_offset: the rotated channels start here
    const bool reshape; // norm [ne0, ne2] rows, reshaped to [ne0, 1, ne2] before the rope (ne1 must be 1)
    const bool yarn;
    const bool truncate;
    const ggml_type type; // type of a, the weights are F32
    const std::string layout;
    const ggml_op reused_op; // reuse RMS_NORM as the weight or MUL as the frequency factors
    const ggml_type type_cast; // the rope result is cast to this type, GGML_TYPE_COUNT = no cast
    const bool ff; // rope freq factors

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ROPE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        std::string res = VARS_TO_STR9(ne, eps, multi_add, mul, rope, set_rows, broadcast, mode, set_rows_type);
        if (n_rot != 0) {
            res += "," + VARS_TO_STR1(n_rot);
        }
        if (n_offs != 0 || reshape) {
            res += "," + VARS_TO_STR2(n_offs, reshape);
        }
        if (yarn || !truncate) {
            res += "," + VARS_TO_STR2(yarn, truncate);
        }
        if (type != GGML_TYPE_F32) {
            res += "," + VAR_TO_STR(type);
        }
        if (layout != "contiguous") {
            res += ",layout=" + layout;
        }
        if (reused_op != GGML_OP_NONE) {
            res += ",reuse=" + std::string(ggml_op_name(reused_op));
        }
        if (type_cast != GGML_TYPE_COUNT) {
            res += "," + VAR_TO_STR(type_cast);
        }
        if (ff) {
            res += "," + VAR_TO_STR(ff);
        }
        return res;
    }

    test_rms_norm_mul_rope(std::array<int64_t, 4> ne, float eps = 1e-6f, bool multi_add = false,
                           bool set_rows = false, bool broadcast = false, int mode = GGML_ROPE_TYPE_NORMAL,
                           bool mul = true, bool rope = true, ggml_type set_rows_type = GGML_TYPE_F16,
                           bool yarn = false, bool truncate = true, ggml_type type = GGML_TYPE_F32,
                           int n_rot = 0, const std::string & layout = "contiguous", ggml_op reused_op = GGML_OP_NONE,
                           ggml_type type_cast = GGML_TYPE_COUNT, bool ff = false, int n_offs = 0, bool reshape = false)
        : ne(ne), eps(eps), multi_add(multi_add), mul(mul), rope(rope), set_rows(set_rows), broadcast(broadcast),
          set_rows_type(set_rows_type), mode(mode), n_rot(n_rot), n_offs(n_offs), reshape(reshape), yarn(yarn),
          truncate(truncate), type(type), layout(layout), reused_op(reused_op), type_cast(type_cast), ff(ff) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!reshape || (ne[1] == 1 && broadcast && !multi_add && layout == "contiguous"));
        ggml_tensor * a;
        if (reshape) {
            a = ggml_new_tensor_4d(ctx, type, ne[0], ne[2], 1, ne[3]);
        } else if (layout == "unaligned") {
            const size_t row_size = ggml_row_size(type, ne[0]);
            ggml_tensor * base = ggml_new_tensor_1d(ctx, type, ne[0] * ne[1] * ne[2] * ne[3] + 1);
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                             row_size, row_size * ne[1], row_size * ne[1] * ne[2], ggml_type_size(type));
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
        }

        ggml_tensor * b = nullptr;
        ggml_tensor * c = nullptr;
        ggml_tensor * w = nullptr;

        if (multi_add || (mul && !broadcast)) {
            b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        }
        if (multi_add) {
            c = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        }
        if (mul && reused_op != GGML_OP_RMS_NORM) {
            if (layout == "unaligned") {
                ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0] + 2);
                w = ggml_view_1d(ctx, base, ne[0], 2 * sizeof(float));
            } else if (layout == "transposed_weight") {
                ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, ne[0]);
                w = ggml_transpose(ctx, ggml_view_2d(ctx, base, 1, ne[0], base->nb[1], 0));
            } else {
                w = broadcast ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]) : b;
            }
            // Keep weight views outside the RMS_NORM + MUL fusion pattern.
            if (gf && ggml_is_view_op(w->op)) {
                ggml_build_forward_expand(gf, w);
            }
        }

        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }

        a = ggml_rms_norm(ctx, a, eps);

        if (mul) {
            a = ggml_mul(ctx, a, reused_op == GGML_OP_RMS_NORM ? a : w);
        }

        if (reshape) {
            a = ggml_reshape_4d(ctx, a, ne[0], 1, ne[2], ne[3]);
        }

        if (rope) {
            const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
            const bool unaligned_rope = layout == "unaligned_rope";
            const int64_t n_pos = ne[2] * (is_mrope ? 4 : 1);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos + unaligned_rope);
            const int n_ctx_orig = yarn ? 4096 : 0;
            const float freq_base = yarn ? 1000000.0f : 10000.0f;
            const float freq_scale = yarn ? 1.0f/256 : 1.0f;
            const float ext_factor = yarn ? 1.0f : 0.0f;

            const int n_dims = n_rot != 0 ? n_rot : (int) ne[0];
            ggml_tensor * freq = reused_op == GGML_OP_MUL ? a : nullptr;
            if (ff) {
                freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
                ggml_set_name(freq, "freq_factors");
            }
            if (unaligned_rope) {
                pos = ggml_view_1d(ctx, pos, n_pos, sizeof(int32_t));
                // The CPU reference builds its frequency cache for the full head.
                ggml_tensor * freq_base_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0] / 2 + 2);
                ggml_set_name(freq_base_tensor, "freq_factors");
                freq = ggml_view_1d(ctx, freq_base_tensor, ne[0] / 2, 2 * sizeof(float));
                ggml_set_name(freq, "freq_factors");
                // Keep the views outside the fusion pattern.
                if (gf) {
                    ggml_build_forward_expand(gf, pos);
                    ggml_build_forward_expand(gf, freq);
                }
            }

            if (is_mrope) {
                // a partial rotation takes the Qwen3.5 text sections, whose pairs fill n_dims = 64
                int sections[4] = { n_dims/3, n_dims/3, n_dims/3, 0 };
                if (n_rot != 0) {
                    sections[0] = 11; sections[1] = 11; sections[2] = 10;
                }
                a = ggml_rope_multi(ctx, a, pos, freq, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            } else if (yarn || freq) {
                a = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            } else {
                a = ggml_rope(ctx, a, pos, n_rot != 0 ? n_rot : ne[0], mode);
            }
            if (n_offs != 0) {
                a = ggml_rope_set_offset(a, n_offs);
            }
            ggml_rope_set_truncate(a, truncate);
        }

        if (type_cast != GGML_TYPE_COUNT) {
            a = ggml_cast(ctx, a, type_cast);
        }

        if (set_rows) {
            ggml_tensor * view = ggml_view_2d(ctx, a, ne[0] * ne[1], ne[2], a->nb[2], 0);

            ggml_tensor * dst = ggml_new_tensor_2d(ctx, set_rows_type, ne[0] * ne[1], ne[2] * 2);
            ggml_set_name(dst, "dst");

            ggml_tensor * row_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ne[2]);
            ggml_set_name(row_idxs, "row_idxs");

            a = ggml_set_rows(ctx, dst, view, row_idxs);
        }

        ggml_set_name(a, "out");
        return a;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                init_set_rows_row_ids(t, ne[2] * 2);
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = yarn ? 127 + i * 67 : rand() % 512;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "freq_factors") == 0 || reused_op == GGML_OP_MUL) {
                init_tensor_uniform(t, 0.9f, 1.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        if (type == GGML_TYPE_BF16) {
            // the fused kernel rounds to BF16 once, the CPU rounds after each op
            return 1e-4;
        }
        if (ne[0] == 8192) {
            return 5e-6;
        }
        // large positions amplify the difference between the GPU and CPU trig functions
        if (ne[2] > 8192) {
            return 1e-5;
        }
        return test_case::max_nmse_err();
    }
};

// The attention output gate of qwen35 and the output projection: the gate, the second half of each head of the Q
//   projection, made contiguous, its sigmoid times the attention output, read by an MMVQ matmul (at one token the
//   gate kernel writes the q8_1 copy of its output)
struct test_attn_gate_mul_mat : public test_case {
    const int64_t hs;
    const int64_t nh;
    const int64_t nb;
    const ggml_type type_w;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ATTN_GATE_MUL_MAT";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR4(hs, nh, nb, type_w);
    }

    test_attn_gate_mul_mat(int64_t hs = 256, int64_t nh = 4, int64_t nb = 1, ggml_type type_w = GGML_TYPE_Q8_0)
        : hs(hs), nh(nh), nb(nb), type_w(type_w) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * qf   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*hs, nh, nb);
        ggml_tensor * attn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hs*nh, nb);
        ggml_tensor * wo   = ggml_new_tensor_2d(ctx, type_w, hs*nh, 512);

        ggml_tensor * gate = ggml_view_3d(ctx, qf, hs, nh, nb, qf->nb[1], qf->nb[2], hs*ggml_element_size(qf));
        gate = ggml_cont_2d(ctx, gate, hs*nh, nb);
        ggml_tensor * cur = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate));
        ggml_tensor * out = ggml_mul_mat(ctx, wo, cur);
        ggml_set_name(out, "out");
        return out;
    }
};

// The norms and ropes of the Q, K and V of an attention layer, adjacent as gemma4 and qwen35 build them: the Q rms_norm,
//   mul and rope; the K the same into a cache; the V a plain rms_norm into a cache (gemma4) or, with v_store, stored as
//   it is between the Q and the K (qwen35)
struct test_qkv_norm_rope : public test_case {
    const int64_t hs;
    const int64_t nh_q;
    const int64_t nh_kv;
    const int64_t nb;
    const int rope_mode;
    const int n_dims;
    const bool ff;
    const bool with_v;
    const ggml_type type_cache;
    const bool v_store;

    ggml_tensor * q_out = nullptr;
    ggml_tensor * k_out = nullptr;
    ggml_tensor * v_out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "QKV_NORM_ROPE";
    }

    bool run_whole_graph() override { return true; }

    // a quantized cache: values next to a rounding step of q8_0 come out one step apart
    double max_nmse_err() override {
        return ggml_is_quantized(type_cache) ? 5e-6 : test_case::max_nmse_err();
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (v_out != nullptr) {
            return { q_out, k_out, v_out };
        }
        return { q_out, k_out };
    }

    std::string vars() override {
        std::string res = VARS_TO_STR9(hs, nh_q, nh_kv, nb, rope_mode, n_dims, ff, with_v, type_cache);
        if (v_store) {
            res += "," + VARS_TO_STR1(v_store);
        }
        return res;
    }

    test_qkv_norm_rope(int64_t hs = 256, int64_t nh_q = 8, int64_t nh_kv = 4, int64_t nb = 1,
            int rope_mode = GGML_ROPE_TYPE_NEOX, int n_dims = 256, bool ff = false, bool with_v = true,
            ggml_type type_cache = GGML_TYPE_F16, bool v_store = false)
        : hs(hs), nh_q(nh_q), nh_kv(nh_kv), nb(nb), rope_mode(rope_mode), n_dims(n_dims), ff(ff), with_v(with_v),
          type_cache(type_cache), v_store(v_store) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const bool is_mrope = rope_mode & GGML_ROPE_TYPE_MROPE;

        ggml_tensor * q   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hs, nh_q,  nb);
        ggml_tensor * k   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hs, nh_kv, nb);
        ggml_tensor * wq  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hs);
        ggml_tensor * wk  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hs);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb*(is_mrope ? 4 : 1));
        ggml_tensor * ffs = ff ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2) : nullptr;
        if (ffs != nullptr) {
            ggml_set_name(ffs, "ff");
        }

        const auto rope = [&](ggml_tensor * a) {
            if (is_mrope) {
                int sections[4] = { 11, 11, 10, 0 };
                return ggml_rope_multi(ctx, a, pos, ffs, n_dims, sections, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }
            return ggml_rope_ext(ctx, a, pos, ffs, n_dims, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };

        q_out = rope(ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), wq));
        ggml_set_name(q_out, "q_out");

        ggml_tensor * kr = rope(ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-6f), wk));
        ggml_tensor * kc = ggml_new_tensor_2d(ctx, type_cache, hs*nh_kv, 2*nb);
        ggml_tensor * ki = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, nb);
        k_out = ggml_set_rows(ctx, kc, ggml_view_2d(ctx, kr, hs*nh_kv, nb, kr->nb[2], 0), ki);
        ggml_set_name(k_out, "k_out");

        if (with_v) {
            ggml_tensor * v  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hs, nh_kv, nb);
            ggml_tensor * vn = v_store ? v : ggml_rms_norm(ctx, v, 1e-6f);
            ggml_tensor * vc = ggml_new_tensor_2d(ctx, type_cache, hs*nh_kv, 2*nb);
            ggml_tensor * vi = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, nb);
            v_out = ggml_set_rows(ctx, vc, ggml_view_2d(ctx, vn, hs*nh_kv, nb, vn->nb[2], 0), vi);
            ggml_set_name(v_out, "v_out");
        }

        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, q_out);
            if (v_store && v_out != nullptr) {
                ggml_build_forward_expand(gf, v_out);
            }
            ggml_build_forward_expand(gf, k_out);
            if (v_out != nullptr) {
                ggml_build_forward_expand(gf, v_out);
            }
        }
        return v_out != nullptr ? v_out : k_out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                init_set_rows_row_ids(t, 2*nb);
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (int32_t & value : data) {
                    value = rand() % 512;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "ff") == 0) {
                init_tensor_uniform(t, 1.0f, 4.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// The attention rotation of a quantized K/V cache as llama_mul_mat_hadamard builds it (RESHAPE, MUL_MAT with the
// Hadamard hint, RESHAPE) after an optional RMS_NORM (* weight) and ROPE, then optionally stored with VIEW + SET_ROWS
// into a cache of set_rows_type, or read by a MUL_MAT with a weight of type w_type (the attention output)
struct test_attn_rot : public test_case {
    const std::array<int64_t, 3> ne; // head size, heads, tokens
    const bool norm;
    const bool mul;
    const bool rope;
    const int mode;
    const int n_rot;
    const ggml_type set_rows_type; // GGML_TYPE_COUNT: no SET_ROWS
    const ggml_type w_type;        // GGML_TYPE_COUNT: no MUL_MAT after the rotation
    const bool view_in;            // the input is a view of a wider tensor, as a projection of a fused QKV

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ATTN_ROT";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        const std::string sr = set_rows_type == GGML_TYPE_COUNT ? "none" : ggml_type_name(set_rows_type);
        const std::string wt = w_type        == GGML_TYPE_COUNT ? "none" : ggml_type_name(w_type);
        return VARS_TO_STR7(ne, norm, mul, rope, mode, n_rot, view_in) + ",set_rows=" + sr + ",w=" + wt;
    }

    test_attn_rot(std::array<int64_t, 3> ne, bool norm, bool mul, bool rope, int mode, int n_rot,
                  ggml_type set_rows_type = GGML_TYPE_COUNT, ggml_type w_type = GGML_TYPE_COUNT, bool view_in = false)
        : ne(ne), norm(norm), mul(mul), rope(rope), mode(mode), n_rot(n_rot), set_rows_type(set_rows_type),
          w_type(w_type), view_in(view_in) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (view_in) {
            ggml_tensor * qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0]*(ne[1] + 2), ne[2]);
            ggml_set_name(qkv, "qkv");
            a = ggml_view_3d(ctx, qkv, ne[0], ne[1], ne[2], ne[0]*sizeof(float), qkv->nb[1], ne[0]*sizeof(float));
        } else {
            a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        }
        ggml_set_name(a, "a");

        if (norm) {
            a = ggml_rms_norm(ctx, a, 1e-6f);
            if (mul) {
                ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
                ggml_set_name(w, "norm_w");
                a = ggml_mul(ctx, a, w);
            }
        }

        if (rope) {
            const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne[2] * (is_mrope ? 4 : 1));
            ggml_set_name(pos, "pos");
            if (is_mrope) {
                int sections[4] = { (int) ne[0]/6, (int) ne[0]/6, (int) ne[0]/2 - 2*((int) ne[0]/6), 0 };
                a = ggml_rope_multi(ctx, a, pos, nullptr, ne[0], sections, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            } else {
                a = ggml_rope_ext(ctx, a, pos, nullptr, ne[0], mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }
        }

        ggml_tensor * rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_rot, n_rot);
        ggml_set_name(rot, "rot");

        ggml_tensor * r = ggml_is_contiguous(a) ? ggml_reshape_2d(ctx, a, n_rot, ggml_nelements(a)/n_rot)
                                                : ggml_cont_2d(ctx, a, n_rot, ggml_nelements(a)/n_rot);
        r = ggml_mul_mat(ctx, rot, r);
        ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
        a = ggml_reshape_3d(ctx, r, ne[0], ne[1], ne[2]);

        if (set_rows_type != GGML_TYPE_COUNT) {
            ggml_tensor * view = ggml_view_2d(ctx, a, ne[0]*ne[1], ne[2], a->nb[2], 0);

            ggml_tensor * dst = ggml_new_tensor_2d(ctx, set_rows_type, ne[0]*ne[1], ne[2]*2);
            ggml_set_name(dst, "dst");

            ggml_tensor * row_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ne[2]);
            ggml_set_name(row_idxs, "row_idxs");

            a = ggml_set_rows(ctx, dst, view, row_idxs);
        } else if (w_type != GGML_TYPE_COUNT) {
            a = ggml_reshape_2d(ctx, a, ne[0]*ne[1], ne[2]);
            ggml_tensor * w = ggml_new_tensor_2d(ctx, w_type, ne[0]*ne[1], 256);
            ggml_set_name(w, "w");
            a = ggml_mul_mat(ctx, w, a);
        }

        ggml_set_name(a, "out");
        return a;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                init_set_rows_row_ids(t, ne[2] * 2);
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (int32_t & value : data) {
                    value = rand() % 512;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "rot") == 0) {
                std::vector<float> data(ggml_nelements(t));
                const float scale = 1.0f / sqrtf((float) n_rot);
                for (int64_t r = 0; r < n_rot; r++) {
                    for (int64_t i = 0; i < n_rot; i++) {
                        int pop = 0;
                        for (int64_t v = r & i; v; v >>= 1) {
                            pop += v & 1;
                        }
                        data[r*n_rot + i] = pop % 2 == 0 ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        // a value of the CPU a rounding away from the backend's can land in the next quant
        if (w_type != GGML_TYPE_COUNT || (set_rows_type != GGML_TYPE_COUNT && ggml_is_quantized(set_rows_type))) {
            return 5e-4;
        }
        return test_case::max_nmse_err();
    }
};

// GGML_OP_CPY x n_copies: windows of n_cols columns into slots, like the conv windows a recurrent layer keeps for
//   rollback (one per slot, each a column further back). The CUDA backend runs such a run as one launch unless
//   the slots overlap, which slot_stride < 1 makes them do.
struct test_cpy_run : public test_case {
    const int64_t n_cols;
    const int64_t n_rows;
    const int64_t n_tok;
    const int     n_copies;
    const float   slot_stride; // in slots

    std::string vars() override {
        return VARS_TO_STR5(n_cols, n_rows, n_tok, n_copies, slot_stride);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CPY_RUN";
    }

    bool run_whole_graph() override { return true; }

    test_cpy_run(int64_t n_cols = 3, int64_t n_rows = 2560, int64_t n_tok = 6, int n_copies = 6, float slot_stride = 1.0f)
        : n_cols(n_cols), n_rows(n_rows), n_tok(n_tok), n_copies(n_copies), slot_stride(slot_stride) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols + n_tok, n_rows);
        ggml_set_name(src, "src");
        const int64_t slot = n_cols*n_rows;
        const int64_t step = std::max<int64_t>(1, (int64_t) (slot_stride*slot));
        ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, step*(n_copies - 1) + slot);
        ggml_set_name(dst, "dst");

        for (int s = 0; s < n_copies; s++) {
            ggml_tensor * win = ggml_view_2d(ctx, src, n_cols, n_rows, src->nb[1], (n_tok - s)*sizeof(float));
            // a flat slot, as the rollback writes it: a copy of the same shape would go to cudaMemcpy2D instead
            ggml_tensor * out = ggml_view_1d(ctx, dst, slot, s*step*sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, win, out));
        }

        ggml_tensor * out = ggml_scale(ctx, dst, 1.0f);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE (+ GGML_UNARY_OP_RELU + GGML_OP_SQR + GGML_OP_MUL_MAT)
struct test_softcap : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float softcap;
    const bool ffn; // the feed-forward of NemoChonk: relu, sqr and a quantized matmul that reads the result

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SOFTCAP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return ffn ? VARS_TO_STR4(type, ne, softcap, ffn) : VARS_TO_STR3(type, ne, softcap);
    }

    double max_nmse_err() override {
        return ffn ? 5e-4 : 1e-7;
    }

    test_softcap(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float softcap = 30.0f, bool ffn = false)
        : type(type), ne(ne), softcap(softcap), ffn(ffn) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, a, 1.0f / softcap)), softcap);
        if (ffn) {
            out = ggml_sqr(ctx, ggml_relu(ctx, out));
            out = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne[0], 64), out);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// The gated delta net of NemoChonk between its convolution and its output projection: r steps per token, whose inputs are
//   rows of the convolution output x (l2 norms of q and k, pads, the gates of two products) and the gated, normed rows of
//   the last step. split: the steps are views concatenated one by one, as with -sm tensor
struct test_gdn_steps : public test_case {
    const int64_t d;
    const int64_t d_v;
    const int64_t H;
    const int64_t r;
    const int64_t T;
    const bool    split;
    const bool    clamp;

    std::vector<ggml_tensor *> outs;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_STEPS";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }

    double max_nmse_err() override {
        return 5e-4; // the output projection
    }

    std::string vars() override {
        return VARS_TO_STR7(d, d_v, H, r, T, split, clamp);
    }

    test_gdn_steps(int64_t d = 128, int64_t d_v = 64, int64_t H = 6, int64_t r = 3, int64_t T = 4, bool split = true, bool clamp = false)
        : d(d), d_v(d_v), H(H), r(r), T(T), split(split), clamp(clamp) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H*(d + r*(d + d_v)), T);
        ggml_tensor * alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * beta  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r*H, T);
        ggml_tensor * gate  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_v*H, T);
        ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * w     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_v*H);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, H, 1);
        ggml_set_name(a, "a");
        ggml_set_name(state, "state");

        const auto part = [&](int64_t offset, int64_t width, int64_t steps) {
            if (!split) {
                return ggml_view_4d(ctx, x, width, H, steps, T, width*x->nb[0], width*H*x->nb[0], x->nb[1], offset*x->nb[0]);
            }
            ggml_tensor * cur = nullptr;
            for (int64_t i = 0; i < steps; ++i) {
                ggml_tensor * step = ggml_view_4d(ctx, x, width, H, 1, T, width*x->nb[0], x->nb[1], x->nb[1], (offset + i*width*H)*x->nb[0]);
                cur = cur ? ggml_concat(ctx, cur, step, 2) : step;
            }
            return cur;
        };
        const auto l2_norm = [&](ggml_tensor * t) { return ggml_scale(ctx, ggml_rms_norm(ctx, t, 1e-6f/d), 1.0f/sqrtf(d)); };

        ggml_tensor * q = ggml_pad_ext(ctx, l2_norm(part(0, d, 1)), 0, 0, 0, 0, r - 1, 0, 0, 0);
        ggml_tensor * k = l2_norm(part(H*d, d, r));
        ggml_tensor * v = ggml_pad(ctx, part(H*d*(1 + r), d_v, r), d - d_v, 0, 0, 0);
        ggml_tensor * b = beta;
        if (split) {
            for (int64_t i = 0; i < r; ++i) {
                ggml_tensor * step = ggml_view_3d(ctx, beta, H, 1, T, beta->nb[1], beta->nb[1], i*H*beta->nb[0]);
                b = i ? ggml_concat(ctx, b, step, 1) : step;
            }
        }
        b = ggml_sigmoid(ctx, b);
        ggml_tensor * g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        if (clamp) {
            g = ggml_clamp(ctx, g, -1.0f, 0.0f);
        }
        g = ggml_pad(ctx, ggml_reshape_3d(ctx, g, H, 1, T), 0, r - 1, 0, 0);

        ggml_tensor * out = ggml_gated_delta_net_ext(ctx,
                ggml_reshape_4d(ctx, q, d, H, T*r, 1), ggml_reshape_4d(ctx, k, d, H, T*r, 1), ggml_reshape_4d(ctx, v, d, H, T*r, 1),
                ggml_reshape_4d(ctx, g, 1, H, T*r, 1), ggml_reshape_4d(ctx, b, 1, H, T*r, 1), state,
                nullptr, nullptr, nullptr, nullptr, false);
        outs = { q, k, v, g, b };

        // the last step of every token
        const size_t nb1 = d*sizeof(float);
        out = ggml_view_4d(ctx, out, d_v, H, 1, T, nb1, nb1*H, nb1*H*r, (r - 1)*nb1*H);
        out = ggml_cont_2d(ctx, out, d_v*H, T);
        out = ggml_mul(ctx, out, ggml_silu(ctx, gate));
        out = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, out, d_v, H, T), 1e-6f);
        out = ggml_mul(ctx, ggml_reshape_2d(ctx, out, d_v*H, T), w);
        outs.push_back(out);
        out = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, d_v*H, 256), out);
        outs.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -2.0f, -0.1f);
            } else if (strcmp(t->name, "state") == 0) {
                init_tensor_uniform(t, -0.1f, 0.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// A write into the hyper-connection streams of NemoChonk and what reads them next: x = mixed + w*u (u: one update or the sum
//   of two), the product with the next mix, and one or two reads with their norm, each with a matmul after it. keep: x is
//   read once more later on
struct test_stream_mix : public test_case {
    const int64_t n;
    const int64_t n_stream;
    const int64_t T;
    const bool    two_updates;
    const bool    next;
    const int64_t n_reads;
    const bool    keep;

    std::vector<ggml_tensor *> outs;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "STREAM_MIX";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }

    double max_nmse_err() override {
        return 5e-4; // the matmuls after the reads
    }

    std::string vars() override {
        return VARS_TO_STR7(n, n_stream, T, two_updates, next, n_reads, keep);
    }

    test_stream_mix(int64_t n = 3072, int64_t n_stream = 3, int64_t T = 4, bool two_updates = true, bool next = true, int64_t n_reads = 2, bool keep = false)
        : n(n), n_stream(n_stream), T(T), two_updates(two_updates), next(next), n_reads(n_reads), keep(keep) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * mixed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_stream, n*T);
        ggml_tensor * u     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * u2    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * w     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_stream);
        ggml_tensor * mix   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_stream, n_stream);

        if (two_updates) {
            u = ggml_add(ctx, u, u2);
        }
        ggml_tensor * x = ggml_add(ctx, mixed, ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w, 1, n_stream), ggml_reshape_2d(ctx, u, 1, n*T)));
        outs.clear();
        ggml_tensor * out = nullptr;
        if (next) {
            ggml_tensor * m = ggml_mul_mat(ctx, mix, x);
            outs.push_back(m);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, m);
            }
            out = ggml_sum(ctx, m);
        }
        std::vector<ggml_tensor *> reads;
        for (int64_t j = 0; j < n_reads; ++j) {
            ggml_tensor * rw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_stream);
            ggml_tensor * nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            ggml_tensor * rd = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, rw, x), n, T);
            rd = ggml_mul(ctx, ggml_rms_norm(ctx, rd, 1e-6f), nw);
            outs.push_back(rd);
            reads.push_back(rd);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, rd);
            }
        }
        for (ggml_tensor * rd : reads) {
            ggml_tensor * mm = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n, 64), rd);
            outs.push_back(mm);
            mm  = ggml_sum(ctx, mm);
            out = out ? ggml_add(ctx, out, mm) : mm;
        }
        if (keep) {
            ggml_tensor * sc = ggml_scale(ctx, x, 0.5f);
            outs.push_back(sc);
            out = ggml_add(ctx, out, ggml_sum(ctx, sc));
        }
        ggml_set_name(out, "out");
        outs.push_back(out);
        return out;
    }
};

// GGML_OP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;
    const bool broadcast;
    const bool                   affine;
    const bool                   bias;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override { return VARS_TO_STR6(type, ne, eps, broadcast, affine, bias); }

    test_norm_mul_add(ggml_type              type      = GGML_TYPE_F32,
                      std::array<int64_t, 4> ne        = { 128, 2, 1, 1 },
                      float                  eps       = 1e-5f,
                      bool                   broadcast = false,
                      bool                   affine    = false,
                      bool                   bias      = true) :
        type(type),
        ne(ne),
        eps(eps),
        broadcast(broadcast),
        affine(affine),
        bias(bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], ne[1] * 2, ne[2] * 2, ne[3] * 2};
        const std::array<int64_t, 4> row = {ne[0], 1, 1, 1};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        std::array<int64_t, 4> affine_dims = { ne[0], 1, 1, 1 };
        ggml_tensor *          w           = ggml_new_tensor(ctx, type, 4, affine ? affine_dims.data() : ne.data());
        ggml_tensor *          b           = ggml_new_tensor(ctx, type, 4, affine ? affine_dims.data() : ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_norm(ctx, a, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = bias ? ggml_add(ctx, m, b) : m;
        ggml_set_name(out, "out");
        return out;
    }
};

// MUL_MAT up and gate with a bias row each into a split GLU, then (with_down) the down MUL_MAT: the CUDA backend folds the
//   two bias ADDs into the GLU when the matmuls run on cuBLAS (ggml_cuda_try_fuse_glu_bias), with the f16 copy for the down
//   matmul. Weights are plain leaves (a param weight would sit between the fused nodes).
struct test_glu_bias_ffn : public test_case {
    const ggml_glu_op op;
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t n_tokens;
    const bool with_down;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GLU_BIAS_FFN";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 5e-4; }

    std::string vars() override {
        return std::string("op=") + ggml_glu_op_name(op) + "," + VARS_TO_STR4(n_embd, n_ff, n_tokens, with_down);
    }

    test_glu_bias_ffn(ggml_glu_op op = GGML_GLU_OP_SWIGLU, int64_t n_embd = 256, int64_t n_ff = 512, int64_t n_tokens = 64,
            bool with_down = true)
        : op(op), n_embd(n_embd), n_ff(n_ff), n_tokens(n_tokens), with_down(with_down) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, n_ff);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, n_ff);
        ggml_tensor * bu = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_ff);
        ggml_tensor * bg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_ff);
        ggml_set_name(h, "h");

        ggml_tensor * up   = ggml_add(ctx, ggml_mul_mat(ctx, wu, h), bu);
        ggml_tensor * gate = ggml_add(ctx, ggml_mul_mat(ctx, wg, h), bg);
        ggml_tensor * out  = ggml_glu_split(ctx, gate, up, op);
        if (with_down) {
            ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_ff, n_embd);
            out = ggml_mul_mat(ctx, wd, out);
        }
        ggml_set_name(out, "out");
        return out;
    }
};
// GGML_OP_NORM/RMS_NORM + GGML_OP_SCALE
struct test_norm_scale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool rms;
    const float scale;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, rms, scale);
    }

    test_norm_scale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f,
            bool rms = false,
            float scale = 1.5f)
        : type(type), ne(ne), eps(eps), rms(rms), scale(scale) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return rms ? "RMS_NORM_SCALE" : "NORM_SCALE";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * n = rms ? ggml_rms_norm(ctx, a, eps) : ggml_norm(ctx, a, eps);
        ggml_tensor * out = ggml_scale(ctx, n, scale);
        ggml_set_name(out, "out");

        return out;
    }
};

// The alpha and beta projections of a gated delta net layer and what follows them, in the node order the qwen35
//   graph has: MUL_MAT(alpha) RESHAPE ADD(dt) SOFTPLUS MUL(a) RESHAPE, MUL_MAT(beta) RESHAPE SIGMOID. At up to 8
//   tokens the CUDA backend can run them as one GEMV. With rows_qkv the qkv and z projections of the same input
//   follow, expanded together, which at one token go into that launch too.
struct test_gdn_gate : public test_case {
    const ggml_type type;
    const int64_t n_embd;
    const int64_t n_head;
    const int64_t n_tokens; // per sequence
    const int64_t n_seqs;
    const int64_t rows_qkv;
    const int64_t rows_z;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_GATE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR7(type, n_embd, n_head, n_tokens, n_seqs, rows_qkv, rows_z);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_gdn_gate(ggml_type type = GGML_TYPE_F16, int64_t n_embd = 5120, int64_t n_head = 12, int64_t n_tokens = 1,
            int64_t n_seqs = 1, int64_t rows_qkv = 0, int64_t rows_z = 0)
        : type(type), n_embd(n_embd), n_head(n_head), n_tokens(n_tokens), n_seqs(n_seqs), rows_qkv(rows_qkv), rows_z(rows_z) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cur     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens*n_seqs);
        ggml_tensor * w_alpha = ggml_new_tensor_2d(ctx, type, n_embd, n_head);
        ggml_tensor * w_beta  = ggml_new_tensor_2d(ctx, type, n_embd, n_head);
        ggml_tensor * dt      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
        ggml_tensor * a       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
        ggml_set_name(cur, "cur");
        ggml_set_name(w_alpha, "w_alpha");
        ggml_set_name(w_beta, "w_beta");
        ggml_set_name(dt, "dt");
        ggml_set_name(a, "a");

        ggml_tensor * alpha = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_alpha, cur), n_head, n_tokens, n_seqs);
        ggml_tensor * gate  = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        gate = ggml_reshape_4d(ctx, gate, 1, n_head, n_tokens, n_seqs);
        ggml_set_name(gate, "gate");

        ggml_tensor * beta = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, w_beta, cur), 1, n_head, n_tokens, n_seqs);
        beta = ggml_sigmoid(ctx, beta);
        ggml_set_name(beta, "beta");

        // the delta net reads the gate ahead of beta
        ggml_tensor * out = ggml_add(ctx, gate, beta);
        ggml_set_name(out, "out");
        if (rows_qkv == 0) {
            return out;
        }

        ggml_tensor * w_qkv = ggml_new_tensor_2d(ctx, type, n_embd, rows_qkv);
        ggml_tensor * w_z   = ggml_new_tensor_2d(ctx, type, n_embd, rows_z);
        ggml_set_name(w_qkv, "w_qkv");
        ggml_set_name(w_z, "w_z");
        ggml_tensor * qkv = ggml_mul_mat(ctx, w_qkv, cur);
        ggml_tensor * z   = ggml_mul_mat(ctx, w_z, cur);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, gate);
            ggml_build_forward_expand(gf, beta);
            ggml_build_forward_expand(gf, qkv);
            ggml_build_forward_expand(gf, z);
        }
        // the node after z does not read it
        out = ggml_concat(ctx, ggml_concat(ctx, ggml_reshape_2d(ctx, out, n_head, n_tokens*n_seqs), ggml_scale(ctx, qkv, 0.5f), 0), z, 0);
        ggml_set_name(out, "out_qkvz");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // spread the dot products over the softplus threshold and both tails of the sigmoid
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// The projections of test_gdn_gate in one launch and the convolution of qkv after them, build_conv_state of one sequence
//   and one token, which that launch runs in the epilogue of the qkv rows
struct test_gdn_qkv_conv : public test_case {
    const ggml_type type;
    const int64_t n_embd;
    const int64_t n_head;
    const int64_t rows_qkv;
    const int64_t rows_z;
    const int64_t K;        // rollback slots, n_rs_seq + 1
    const int32_t src_row;  // the cache row of the start state
    const int64_t kv_head;  // the cell the slots store to

    static constexpr int64_t d_conv  = 4;
    static constexpr int64_t n_cells = 3;

    std::vector<ggml_tensor *> outs;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_QKV_CONV";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }

    std::string vars() override {
        return VARS_TO_STR8(type, n_embd, n_head, rows_qkv, rows_z, K, src_row, kv_head);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_gdn_qkv_conv(ggml_type type = GGML_TYPE_Q8_0, int64_t n_embd = 2048, int64_t n_head = 8, int64_t rows_qkv = 2048,
            int64_t rows_z = 1024, int64_t K = 1, int32_t src_row = 1, int64_t kv_head = 1)
        : type(type), n_embd(n_embd), n_head(n_head), rows_qkv(rows_qkv), rows_z(rows_z), K(K), src_row(src_row),
          kv_head(kv_head) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cur     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
        ggml_tensor * w_alpha = ggml_new_tensor_2d(ctx, type, n_embd, n_head);
        ggml_tensor * w_beta  = ggml_new_tensor_2d(ctx, type, n_embd, n_head);
        ggml_tensor * w_qkv   = ggml_new_tensor_2d(ctx, type, n_embd, rows_qkv);
        ggml_tensor * w_z     = ggml_new_tensor_2d(ctx, type, n_embd, rows_z);
        ggml_tensor * dt      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
        ggml_tensor * a       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
        ggml_tensor * w_conv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, rows_qkv);
        ggml_tensor * cache   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (d_conv - 1)*rows_qkv, n_cells*K);
        ggml_tensor * ids     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_name(cur, "cur");
        ggml_set_name(cache, "cache");
        ggml_set_name(ids, "ids");

        ggml_tensor * alpha = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_alpha, cur), n_head, 1, 1);
        ggml_tensor * gate  = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        gate = ggml_reshape_4d(ctx, gate, 1, n_head, 1, 1);
        ggml_set_name(gate, "gate");

        ggml_tensor * beta = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, w_beta, cur), 1, n_head, 1, 1);
        beta = ggml_sigmoid(ctx, beta);
        ggml_set_name(beta, "beta");

        ggml_tensor * qkv = ggml_mul_mat(ctx, w_qkv, cur);
        ggml_tensor * z   = ggml_mul_mat(ctx, w_z, cur);
        ggml_set_name(z, "z");

        // build_conv_state after the projections, its slot copies before the convolution
        ggml_tensor * states     = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cache, ids), d_conv - 1, rows_qkv, 1);
        ggml_tensor * conv_input = ggml_concat(ctx, states, ggml_transpose(ctx, ggml_reshape_3d(ctx, qkv, rows_qkv, 1, 1)), 0);
        ggml_tensor * silu       = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_input, w_conv));
        ggml_set_name(silu, "silu");
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, gate);
            ggml_build_forward_expand(gf, beta);
            ggml_build_forward_expand(gf, qkv);
            ggml_build_forward_expand(gf, z);
            for (int64_t s = 0; s <= std::min<int64_t>(1, K - 1); ++s) {
                ggml_tensor * win = ggml_view_3d(ctx, conv_input, d_conv - 1, rows_qkv, 1, conv_input->nb[1], conv_input->nb[2],
                        ggml_row_size(conv_input->type, 1 - s));
                ggml_tensor * dst = ggml_view_2d(ctx, cache, (d_conv - 1)*rows_qkv, 1, cache->nb[1], (s*n_cells + kv_head)*cache->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, win, dst));
            }
            ggml_build_forward_expand(gf, silu);
        }

        // the cache after the slot copies
        ggml_tensor * cache_out = ggml_scale(ctx, cache, 1.0f);
        ggml_set_name(cache_out, "cache_out");
        outs = { gate, beta, z, silu, cache_out };
        return cache_out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "ids") == 0) {
                ggml_backend_tensor_set(t, &src_row, 0, sizeof(src_row));
            } else {
                init_tensor_uniform(t, -1.0f, 1.0f);
            }
        }
    }
};

// GGML_OP_ADD + GGML_OP_UNARY(SOFTPLUS) + GGML_OP_MUL with a row each: the gate of a gated delta net layer,
//   softplus(alpha + dt) * a
struct test_add_softplus_mul : public test_case {
    const std::array<int64_t, 4> ne;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_SOFTPLUS_MUL";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR1(ne);
    }

    test_add_softplus_mul(std::array<int64_t, 4> ne = {48, 6, 1, 1})
        : ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_set_name(x, "x");
        ggml_set_name(b, "b");
        ggml_set_name(a, "a");

        ggml_tensor * sum = ggml_add(ctx, x, b);
        ggml_tensor * out = ggml_mul(ctx, ggml_softplus(ctx, sum), a);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // around the softplus threshold of 20 as well as small values
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -25.0f, 25.0f);
        }
    }
};

// The gate and beta of a gated delta net layer as qwen35 builds them: softplus(alpha + dt) * a, a reshape, then
//   sigmoid(beta); with merged both are views of the rows of one projection [2*H, T] (ssm_beta_alpha), else each the
//   reshape of a projection of its own
struct test_gdn_gate_beta : public test_case {
    const int64_t H;
    const int64_t T;
    const bool    merged;

    ggml_tensor * g_out = nullptr;
    ggml_tensor * b_out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_GATE_BETA";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { g_out, b_out }; }

    std::string vars() override {
        return VARS_TO_STR3(H, T, merged);
    }

    test_gdn_gate_beta(int64_t H = 12, int64_t T = 5, bool merged = true)
        : H(H), T(T), merged(merged) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * alpha;
        ggml_tensor * beta;
        if (merged) {
            ggml_tensor * ba = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*H, T);
            ggml_set_name(ba, "ba");
            beta  = ggml_view_4d(ctx, ba, 1, H, T, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1]*T, 0);
            alpha = ggml_view_3d(ctx, ba, H, T, 1, ba->nb[1], ba->nb[1]*T, ggml_row_size(ba->type, H));
        } else {
            beta  = ggml_reshape_4d(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T), 1, H, T, 1);
            alpha = ggml_reshape_3d(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T), H, T, 1);
        }
        g_out = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        ggml_set_name(g_out, "g_out");
        ggml_tensor * g4 = ggml_reshape_4d(ctx, g_out, 1, H, T, 1);
        b_out = ggml_sigmoid(ctx, beta);
        ggml_set_name(b_out, "b_out");
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, g4);
            ggml_build_forward_expand(gf, b_out);
        }
        // one output that reads both, so that each is computed whatever graph is built
        return ggml_add(ctx, g4, b_out);
    }

    void initialize_tensors(ggml_context * ctx) override {
        // around the softplus threshold of 20, small values and both tails of the sigmoid
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -25.0f, 25.0f);
        }
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_ADD (+ GGML_OP_MUL)
struct test_rms_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool post_mul;
    const bool alias_rms_input;
    const int  weight_broadcast;
    const ggml_type type_w;   // type of b and d, GGML_TYPE_COUNT -> same as a
    const ggml_type type_add; // type of c, GGML_TYPE_COUNT -> same as b
    const bool swap;          // the norm chain is the second operand of MUL and ADD
    const bool has_add;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        std::string s = VARS_TO_STR8(type, ne, eps, broadcast, multi_add, post_mul, alias_rms_input, weight_broadcast);
        if (type_w != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_w);
        }
        if (type_add != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_add);
        }
        if (swap) {
            s += "," + VAR_TO_STR(swap);
        }
        if (!has_add) {
            s += "," + VAR_TO_STR(has_add);
        }
        return s;
    }

    test_rms_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false, bool multi_add = false, bool post_mul = false,
            bool alias_rms_input = false, int weight_broadcast = 0, ggml_type type_w = GGML_TYPE_COUNT,
            ggml_type type_add = GGML_TYPE_COUNT, bool swap = false, bool has_add = true)
        : type(type), ne(ne), eps(eps), broadcast(broadcast), multi_add(multi_add), post_mul(post_mul),
          alias_rms_input(alias_rms_input), weight_broadcast(weight_broadcast), type_w(type_w), type_add(type_add),
          swap(swap), has_add(has_add) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        const ggml_type tw = type_w   == GGML_TYPE_COUNT ? type : type_w;
        const ggml_type ta = type_add == GGML_TYPE_COUNT ? tw   : type_add;

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = weight_broadcast > 0 ? ggml_new_tensor_2d(ctx, tw, ne[0], weight_broadcast) : ggml_new_tensor(ctx, tw, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, ta, 4, ne.data());
        ggml_tensor * d = nullptr;

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");
        ggml_set_param(c);
        ggml_set_name(c, "c");

        // Use a, b and c early, so we don't end up with an OP_NONE between rms_norm and mul
        a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        if (post_mul) {
            d = ggml_new_tensor_1d(ctx, tw, 1);
            ggml_set_param(d);
            ggml_set_name(d, "d");
            a = ggml_add(ctx, a, d);
        }
        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }
        ggml_tensor * norm = ggml_rms_norm(ctx, a, eps);
        ggml_tensor * mul  = swap ? ggml_mul(ctx, b, norm) : ggml_mul(ctx, norm, b);
        ggml_tensor * out  = !has_add ? mul : (alias_rms_input ? ggml_add_inplace(ctx, a, mul) : (swap ? ggml_add(ctx, c, mul) : ggml_add(ctx, mul, c)));
        if (post_mul) {
            out = ggml_mul(ctx, out, d);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    double max_nmse_err() override {
        // fused ops round to BF16 once, the CPU rounds after each op
        if (type == GGML_TYPE_BF16) {
            return 1e-4;
        }
        return test_case::max_nmse_err();
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_RMS_NORM + GGML_OP_SCALE (l2 norm written as rms_norm plus a scalar scale)
struct test_rms_norm_scale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const float scale;
    const float bias;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_SCALE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, scale, bias);
    }

    test_rms_norm_scale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, float scale = 0.125f, float bias = 0.0f)
        : type(type), ne(ne), eps(eps), scale(scale), bias(bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_scale_bias(ctx, ggml_rms_norm(ctx, a, eps), scale, bias);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }
};

// GGML_OP_RMS_NORM + GGML_OP_SCALE + GGML_OP_MUL (rms_norm(x) * s * w, the gemma4 router input)
struct test_rms_norm_scale_mul : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const float scale;
    const bool weight_first; // a full weight as the first operand of the mul instead of a broadcast row

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_SCALE_MUL";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, scale, weight_first);
    }

    test_rms_norm_scale_mul(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, float scale = 0.125f, bool weight_first = false)
        : type(type), ne(ne), eps(eps), scale(scale), weight_first(weight_first) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");
        // a leaf, as a model weight: a param would add an OP_NONE node between the scale and the mul
        ggml_tensor * w = weight_first ? ggml_new_tensor(ctx, type, 4, ne.data()) : ggml_new_tensor_1d(ctx, type, ne[0]);
        ggml_set_name(w, "w");

        ggml_tensor * n   = ggml_scale(ctx, ggml_rms_norm(ctx, a, eps), scale);
        ggml_tensor * out = weight_first ? ggml_mul(ctx, w, n) : ggml_mul(ctx, n, w);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }
};

// GGML_OP_MUL_MAT of one row right after another of the same input (a MoE router and a shared expert gate)
struct test_mul_mat_sibling_row : public test_case {
    const int64_t k;
    const int64_t rows;
    const int64_t n_tokens;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_SIBLING_ROW";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR3(k, rows, n_tokens);
    }

    test_mul_mat_sibling_row(int64_t k = 2048, int64_t rows = 256, int64_t n_tokens = 1)
        : k(k), rows(rows), n_tokens(n_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // leaves, as model weights and a layer input: a param would add an OP_NONE node between the two
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        ggml_tensor * w_s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
        ggml_set_name(w, "w");
        ggml_set_name(w_s, "w_s");
        ggml_set_name(x, "x");

        // the add visits the router first and then the gate, so the two are adjacent
        ggml_tensor * logits = ggml_mul_mat(ctx, w, x);
        ggml_tensor * gate   = ggml_mul_mat(ctx, w_s, x);
        ggml_tensor * out    = ggml_add(ctx, logits, gate);
        ggml_set_name(out, "out");

        return out;
    }
};

// Two or three MUL_MATs of one input, expanded together as qwen35 does with the qkv and z projections of a gated delta
//   net layer and the Q, K and V projections of an attention layer
struct test_mul_mat_sibling_rows : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t rows_a;
    const int64_t rows_b;
    const int64_t rows_c; // 0: two
    const int64_t n_tokens;
    const int64_t rows_d; // > 0: a fourth (mmvf takes three siblings)
    const bool    joined; // only the CONCATs along the rows read the products, [q|k|v] ahead of a convolution

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_SIBLING_ROWS";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return joined     ? VARS_TO_STR7(type, k, rows_a, rows_b, rows_c, n_tokens, joined) :
               rows_d > 0 ? VARS_TO_STR7(type, k, rows_a, rows_b, rows_c, n_tokens, rows_d) :
                            VARS_TO_STR6(type, k, rows_a, rows_b, rows_c, n_tokens);
    }

    test_mul_mat_sibling_rows(ggml_type type = GGML_TYPE_Q8_0, int64_t k = 2048, int64_t rows_a = 2048, int64_t rows_b = 1024,
            int64_t rows_c = 0, int64_t n_tokens = 1, int64_t rows_d = 0, bool joined = false)
        : type(type), k(k), rows_a(rows_a), rows_b(rows_b), rows_c(rows_c), n_tokens(n_tokens), rows_d(rows_d), joined(joined) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, type, k, rows_a);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, type, k, rows_b);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
        ggml_set_name(wa, "wa");
        ggml_set_name(wb, "wb");
        ggml_set_name(x, "x");

        ggml_tensor * a = ggml_mul_mat(ctx, wa, x);
        ggml_tensor * b = ggml_mul_mat(ctx, wb, x);
        ggml_tensor * c = nullptr;
        if (rows_c > 0) {
            ggml_tensor * wc = ggml_new_tensor_2d(ctx, type, k, rows_c);
            ggml_set_name(wc, "wc");
            c = ggml_mul_mat(ctx, wc, x);
        }
        ggml_tensor * d = nullptr;
        if (rows_d > 0) {
            ggml_tensor * wd = ggml_new_tensor_2d(ctx, type, k, rows_d);
            ggml_set_name(wd, "wd");
            d = ggml_mul_mat(ctx, wd, x);
        }
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, a);
            ggml_build_forward_expand(gf, b);
            if (c) {
                ggml_build_forward_expand(gf, c);
            }
            if (d) {
                ggml_build_forward_expand(gf, d);
            }
        }
        // the node after them reads only the first one
        ggml_tensor * out = ggml_concat(ctx, joined ? a : ggml_scale(ctx, a, 0.5f), b, 0);
        if (c) {
            out = ggml_concat(ctx, out, c, 0);
        }
        if (d) {
            out = ggml_concat(ctx, out, d, 0);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// One-token MUL_MATs of one input with weights of different types next to each other, as hy_v4_flash builds the latent
//   projections and the gate of its attention and the products of its MoE input
struct test_mul_mat_vec_group : public test_case {
    const std::vector<std::pair<ggml_type, int64_t>> mats; // type and rows
    const int64_t k;
    const int reader; // the product that a second matmul reads, -1: none
    const bool glu;   // the last two are the gate and up of a SWIGLU, which is then the last product

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_VEC_GROUP";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        std::string s = VARS_TO_STR3(k, reader, glu);
        for (const auto & m : mats) {
            s += std::string(",") + ggml_type_name(m.first) + ":" + std::to_string(m.second);
        }
        return s;
    }

    test_mul_mat_vec_group(std::vector<std::pair<ggml_type, int64_t>> mats, int64_t k = 3072, int reader = -1, bool glu = false)
        : mats(std::move(mats)), k(k), reader(reader), glu(glu) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        std::vector<ggml_tensor *> prods;
        for (const auto & m : mats) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, m.first, k, m.second);
            ggml_format_name(w, "w%zu", prods.size());
            prods.push_back(ggml_mul_mat(ctx, w, x));
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, prods.back());
            }
        }
        if (glu) {
            ggml_tensor * up = prods.back();
            prods.pop_back();
            prods.back() = ggml_swiglu_split(ctx, prods.back(), up);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, prods.back());
            }
        }
        // the node after them reads only the first one
        ggml_tensor * out = ggml_scale(ctx, prods[0], 0.5f);
        for (size_t i = 1; i < prods.size(); i++) {
            out = ggml_concat(ctx, out, prods[i], 0);
        }
        if (reader >= 0) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, prods[reader]->ne[0], 512);
            ggml_set_name(w, "w_reader");
            out = ggml_concat(ctx, out, ggml_mul_mat(ctx, w, prods[reader]), 0);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// The sum of two one-token products with inputs of their own, as the output of a latent MoE and its shared expert
struct test_mul_mat_sum2 : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t k_a;
    const int64_t k_b;
    const int64_t rows;
    const bool    swapped; // the second one is the first operand of the ADD

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_SUM2";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR6(type_a, type_b, k_a, k_b, rows, swapped);
    }

    test_mul_mat_sum2(ggml_type type_a = GGML_TYPE_Q8_0, ggml_type type_b = GGML_TYPE_Q8_0, int64_t k_a = 1536, int64_t k_b = 512,
            int64_t rows = 3072, bool swapped = false)
        : type_a(type_a), type_b(type_b), k_a(k_a), k_b(k_b), rows(rows), swapped(swapped) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * xa = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_a, 1);
        ggml_tensor * xb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_b, 1);
        ggml_tensor * a  = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type_a, k_a, rows), ggml_scale(ctx, xa, 0.5f));
        ggml_tensor * b  = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type_b, k_b, rows), xb);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, a);
            ggml_build_forward_expand(gf, b);
        }
        ggml_tensor * out = swapped ? ggml_add(ctx, b, a) : ggml_add(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// a gate and an up projection of the same input and the GLU that reads both (a shared expert): one token fuses the gate,
//   2-4 tokens run the two as sibling rows of one mmvq launch with the GLU after it
struct test_mul_mat_sibling_glu : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t rows;
    const int64_t n_tokens;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_SIBLING_GLU";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return down ? VARS_TO_STR5(type, k, rows, n_tokens, down) : VARS_TO_STR4(type, k, rows, n_tokens);
    }

    const bool down; // and the down projection that reads the GLU

    test_mul_mat_sibling_glu(ggml_type type = GGML_TYPE_Q8_0, int64_t k = 2560, int64_t rows = 160, int64_t n_tokens = 4,
            bool down = false)
        : type(type), k(k), rows(rows), n_tokens(n_tokens), down(down) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * wu = ggml_new_tensor_2d(ctx, type, k, rows);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx, type, k, rows);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
        ggml_set_name(wu, "wu");
        ggml_set_name(wg, "wg");
        ggml_set_name(x, "x");

        ggml_tensor * up   = ggml_mul_mat(ctx, wu, x);
        ggml_tensor * gate = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * out  = ggml_swiglu_split(ctx, gate, up);
        if (down) {
            // the GLU writes the q8_1 copy of its rows at the padded stride (160 columns of a split shared expert)
            ggml_tensor * wd = ggml_new_tensor_2d(ctx, type, rows, 256);
            ggml_set_name(wd, "wd");
            out = ggml_mul_mat(ctx, wd, out);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// FLASH_ATTN_EXT and the matmul that reads its output, the output projection of an attention layer: at one token the
//   combine of a KV split writes the q8_1 copy of the output
struct test_flash_attn_ext_mul_mat : public test_case {
    const int64_t hs;
    const int64_t nh;
    const int64_t nr2;
    const int64_t kv;
    const ggml_type type_KV;
    const ggml_type type_w;
    const int64_t nb;
    const bool gated; // the output gated as sigmoid(gate) * attn, the gate the second half of each head of q (qwen35)

    ggml_tensor * gated_node = nullptr;
    ggml_tensor * out_node   = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FLASH_ATTN_EXT_MUL_MAT";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (gated_node) {
            return { gated_node, out_node };
        }
        return {};
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        std::string s = VARS_TO_STR7(hs, nh, nr2, kv, type_KV, type_w, nb);
        if (gated) {
            s += "," + VARS_TO_STR1(gated);
        }
        return s;
    }

    test_flash_attn_ext_mul_mat(int64_t hs = 256, int64_t nh = 2, int64_t nr2 = 4, int64_t kv = 512,
            ggml_type type_KV = GGML_TYPE_F16, ggml_type type_w = GGML_TYPE_Q8_0, int64_t nb = 1, bool gated = false)
        : hs(hs), nh(nh), nr2(nr2), kv(kv), type_KV(type_KV), type_w(type_w), nb(nb), gated(gated) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*nr2, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_KV, hs, kv, nh, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_KV, hs, kv, nh, 1);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, 1);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(m, "m");

        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        ggml_tensor * x  = ggml_reshape_2d(ctx, fa, hs*nh*nr2, nb);
        if (gated) {
            ggml_tensor * q_full = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*hs, nh*nr2, nb);
            ggml_set_name(q_full, "q_full");
            ggml_tensor * gate = ggml_view_3d(ctx, q_full, hs, nh*nr2, nb, q_full->nb[1], q_full->nb[2], hs*ggml_element_size(q_full));
            gate = ggml_cont_2d(ctx, gate, hs*nh*nr2, nb);
            x = ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
            ggml_set_name(x, "gated");
            gated_node = x;
        }
        ggml_tensor * w  = ggml_new_tensor_2d(ctx, type_w, hs*nh*nr2, 512);
        ggml_set_name(w, "w");

        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, "out");
        out_node = out;
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_MUL_MAT + GGML_OP_UNARY(SIGMOID) + GGML_OP_MUL + GGML_OP_ADD (acc + sigmoid(g) * (w*x), the gated shared expert of qwen35moe)
struct test_mul_mat_sigmoid_add : public test_case {
    const ggml_type type;
    const int64_t k;
    const int64_t rows;
    const int64_t n_tokens;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_SIGMOID_ADD";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR4(type, k, rows, n_tokens);
    }

    test_mul_mat_sigmoid_add(ggml_type type = GGML_TYPE_Q8_0, int64_t k = 512, int64_t rows = 2048, int64_t n_tokens = 1)
        : type(type), k(k), rows(rows), n_tokens(n_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, type, k, rows);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
        ggml_tensor * g   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
        ggml_tensor * acc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, n_tokens);
        ggml_set_name(w, "w");
        ggml_set_name(x, "x");
        ggml_set_name(g, "g");
        ggml_set_name(acc, "acc");

        ggml_tensor * mm  = ggml_mul_mat(ctx, w, x);
        ggml_tensor * out = ggml_add(ctx, acc, ggml_mul(ctx, mm, ggml_sigmoid(ctx, g)));
        ggml_set_name(out, "out");

        return out;
    }
};

// The FFN of a Qwen3.5-MoE layer in the order the model builds it: the shared expert's gate/up GLU, the routed experts'
// gate/up GLU, down projection and weighted sum, then the shared expert's down projection gated by sigmoid(g) and added.
// type_sh: the shared expert's type (a mixed file: q4 experts, q8_0 shared expert)
struct test_moe_shexp : public test_case {
    const ggml_type type;
    const int n_mats;
    const int n_used;
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t n_tokens;
    const ggml_type type_sh;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_SHEXP";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR7(type, n_mats, n_used, n_embd, n_ff, n_tokens, type_sh);
    }

    test_moe_shexp(ggml_type type = GGML_TYPE_Q8_0, int n_mats = 16, int n_used = 8, int64_t n_embd = 2048,
            int64_t n_ff = 128, int64_t n_tokens = 1, ggml_type type_sh = GGML_TYPE_COUNT)
        : type(type), n_mats(n_mats), n_used(n_used), n_embd(n_embd), n_ff(n_ff), n_tokens(n_tokens),
          type_sh(type_sh == GGML_TYPE_COUNT ? type : type_sh) {}

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, false);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_tensor * ids       = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * weights   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tokens);
        ggml_tensor * g         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
        ggml_tensor * up_exps   = ggml_new_tensor_3d(ctx, type, n_embd, n_ff, n_mats);
        ggml_tensor * gate_exps = ggml_new_tensor_3d(ctx, type, n_embd, n_ff, n_mats);
        ggml_tensor * down_exps = ggml_new_tensor_3d(ctx, type, n_ff, n_embd, n_mats);
        ggml_tensor * up_sh     = ggml_new_tensor_2d(ctx, type_sh, n_embd, n_ff);
        ggml_tensor * gate_sh   = ggml_new_tensor_2d(ctx, type_sh, n_embd, n_ff);
        ggml_tensor * down_sh   = ggml_new_tensor_2d(ctx, type_sh, n_ff, n_embd);
        ggml_set_name(x, "x");
        ggml_set_name(ids, "ids");
        ggml_set_name(weights, "weights");
        ggml_set_name(g, "g");

        ggml_tensor * act_sh = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, gate_sh, x), ggml_mul_mat(ctx, up_sh, x));
        ggml_set_name(act_sh, "act_sh");
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, act_sh);
        }

        ggml_tensor * xr  = ggml_reshape_3d(ctx, x, n_embd, 1, n_tokens);
        ggml_tensor * act = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate_exps, xr, ids), ggml_mul_mat_id(ctx, up_exps, xr, ids));
        ggml_tensor * weighted = ggml_mul(ctx, ggml_mul_mat_id(ctx, down_exps, act, ids), weights);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, weighted);
        }
        std::vector<ggml_tensor *> views(n_used);
        for (int e = 0; e < n_used; ++e) {
            views[e] = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], e*weighted->nb[1]);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[e]);
            }
        }
        ggml_tensor * moe_out = views[0];
        for (int e = 1; e < n_used; ++e) {
            moe_out = ggml_add(ctx, moe_out, views[e]);
        }
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, moe_out);
        }

        ggml_tensor * out = ggml_add(ctx, moe_out, ggml_mul(ctx, ggml_mul_mat(ctx, down_sh, act_sh), ggml_sigmoid(ctx, g)));
        ggml_set_name(out, "out");
        return out;
    }
};

// The down projection of a gemma4 MoE layer with one weight scale per expert, then the weighted sum of the experts: a
// backend may apply the scale in the sum, read at the expert ids (skip: some ids are -1, no expert)
struct test_moe_down_scale : public test_case {
    const ggml_type type;
    const int n_mats;
    const int n_used;
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t n_tokens;
    const bool skip;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_DOWN_SCALE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR7(type, n_mats, n_used, n_embd, n_ff, n_tokens, skip);
    }

    test_moe_down_scale(ggml_type type = GGML_TYPE_Q8_0, int n_mats = 16, int n_used = 8, int64_t n_embd = 256,
            int64_t n_ff = 128, int64_t n_tokens = 1, bool skip = false)
        : type(type), n_mats(n_mats), n_used(n_used), n_embd(n_embd), n_ff(n_ff), n_tokens(n_tokens), skip(skip) {}

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * act       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_used, n_tokens);
        ggml_tensor * ids_all   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n_tokens);
        ggml_tensor * weights   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tokens);
        ggml_tensor * down_exps = ggml_new_tensor_3d(ctx, type, n_ff, n_embd, n_mats);
        ggml_tensor * scale     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats);
        ggml_set_name(act, "act");
        ggml_set_name(ids_all, "ids");
        ggml_set_name(weights, "weights");
        ggml_set_name(down_exps, "down_exps");
        ggml_set_name(scale, "scale");

        // the first n_used of a sort of all experts, as the top-k router gives them
        ggml_tensor * ids      = ggml_view_2d(ctx, ids_all, n_used, n_tokens, ids_all->nb[1], 0);
        ggml_tensor * down     = ggml_mul_mat_id_ext(ctx, down_exps, act, ids, scale, nullptr);
        ggml_tensor * weighted = ggml_mul(ctx, down, weights);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, weighted);
        }
        std::vector<ggml_tensor *> views(n_used);
        for (int e = 0; e < n_used; ++e) {
            views[e] = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], e*weighted->nb[1]);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[e]);
            }
        }
        ggml_tensor * out = views[0];
        for (int e = 1; e < n_used; ++e) {
            out = ggml_add(ctx, out, views[e]);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_UNARY + GGML_OP_MUL (rms_norm(x) * w * op(z), build_norm_gated)
struct test_rms_norm_gated : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const ggml_unary_op op;
    const int64_t mm_rows; // > 0: a matmul of mm_type reads the output as one row, as ssm_out does
    const ggml_type mm_type;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_GATED";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(type, ne) + ",op=" + ggml_unary_op_name(op) + ",mm_rows=" + std::to_string(mm_rows) +
            (mm_type != GGML_TYPE_Q8_0 ? std::string(",mm_type=") + ggml_type_name(mm_type) : std::string());
    }

    double max_nmse_err() override {
        return mm_rows > 0 ? 5e-4 : 1e-7;
    }

    test_rms_norm_gated(ggml_type type = GGML_TYPE_F32, std::array<int64_t, 4> ne = {128, 12, 1, 1},
            ggml_unary_op op = GGML_UNARY_OP_SILU, int64_t mm_rows = 0, ggml_type mm_type = GGML_TYPE_Q8_0)
        : type(type), ne(ne), op(op), mm_rows(mm_rows), mm_type(mm_type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor_1d(ctx, type, ne[0]);
        ggml_tensor * z = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(x, "x");
        ggml_set_name(w, "w");
        ggml_set_name(z, "z");

        ggml_tensor * normed = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
        ggml_tensor * gate   = op == GGML_UNARY_OP_SILU ? ggml_silu(ctx, z) : ggml_sigmoid(ctx, z);
        ggml_tensor * out    = ggml_mul(ctx, normed, gate);
        ggml_set_name(out, "out");

        if (mm_rows > 0) {
            ggml_tensor * wo = ggml_new_tensor_2d(ctx, mm_type, ne[0]*ne[1], mm_rows);
            ggml_set_name(wo, "wo");
            out = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, out, ne[0]*ne[1], ne[2]*ne[3]));
            ggml_set_name(out, "out_mm");
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, t->type != GGML_TYPE_F32 ? -1.f : -10.f, t->type != GGML_TYPE_F32 ? 1.f : 10.f);
        }
    }
};

// the attention output gate of qwen35: the gate is the second half of each head of the q projection [2*D*H, T], made
//   contiguous, then op(gate) * attn. pad adds columns to each token of the projection, so the gate rows no longer
//   follow each other at one stride
struct test_cont_unary_mul : public test_case {
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_tokens;
    const ggml_unary_op op;
    const int64_t pad;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONT_UNARY_MUL";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(head_dim, n_head, n_tokens, pad) + ",op=" + ggml_unary_op_name(op);
    }

    test_cont_unary_mul(int64_t head_dim = 256, int64_t n_head = 4, int64_t n_tokens = 1,
            ggml_unary_op op = GGML_UNARY_OP_SIGMOID, int64_t pad = 0)
        : head_dim(head_dim), n_head(n_head), n_tokens(n_tokens), op(op), pad(pad) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*head_dim*n_head + pad, n_tokens);
        ggml_tensor * attn   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim*n_head, n_tokens);
        ggml_set_name(q_full, "q_full");
        ggml_set_name(attn,   "attn");

        ggml_tensor * gate = ggml_view_3d(ctx, q_full, head_dim, n_head, n_tokens,
            ggml_element_size(q_full)*head_dim*2, q_full->nb[1], ggml_element_size(q_full)*head_dim);
        gate = ggml_cont_2d(ctx, gate, head_dim*n_head, n_tokens);
        gate = op == GGML_UNARY_OP_SIGMOID ? ggml_sigmoid(ctx, gate) : ggml_silu(ctx, gate);

        ggml_tensor * out = ggml_mul(ctx, attn, gate);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_RMS_NORM + MUL over n_rows rows read as one row by a quantized matmul (qwen4exp's grouped hyper-connection
//   norm: the norm writes the q8_1 copy the matmul reads), or as n_rows tokens (a speculative verify batch)
struct test_rms_norm_mul_mm : public test_case {
    const int64_t n;
    const int64_t n_rows;
    const int64_t n_out;
    const bool    as_tokens;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_MM";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 5e-4; }

    std::string vars() override {
        return as_tokens ? VARS_TO_STR4(n, n_rows, n_out, as_tokens) : VARS_TO_STR3(n, n_rows, n_out);
    }

    test_rms_norm_mul_mm(int64_t n = 2560, int64_t n_rows = 4, int64_t n_out = 320, bool as_tokens = false)
        : n(n), n_rows(n_rows), n_out(n_out), as_tokens(as_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_rows);
        ggml_set_name(x, "x");
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_rows);
        ggml_set_name(w, "w");

        ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
        if (!as_tokens) {
            xn = ggml_reshape_2d(ctx, xn, n*n_rows, 1);
        }

        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, xn->ne[0], n_out);
        ggml_set_name(m, "m");
        ggml_tensor * out = ggml_mul_mat(ctx, m, xn);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_SCALE + SILU (qwen4exp hyper-connection), optionally read by a quantized matmul (the q8_1 copy at one row)
struct test_scale_silu : public test_case {
    const int64_t n;
    const int64_t n_rows;
    const float   s;
    const float   b;
    const bool    with_mm;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SCALE_SILU";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return with_mm ? 5e-4 : 1e-7; }

    std::string vars() override {
        return VARS_TO_STR5(n, n_rows, s, b, with_mm);
    }

    test_scale_silu(int64_t n = 320, int64_t n_rows = 1, float s = 0.25f, float b = 0.0f, bool with_mm = false)
        : n(n), n_rows(n_rows), s(s), b(b), with_mm(with_mm) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_rows);
        ggml_set_name(x, "x");

        ggml_tensor * out = ggml_silu(ctx, ggml_scale_bias(ctx, x, s, b));
        if (with_mm) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n, 256);
            ggml_set_name(w, "w");
            out = ggml_mul_mat(ctx, w, out);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_UNARY(SIGMOID) + GGML_OP_MUL + GGML_OP_ADD: the gated shared expert of qwen35moe added to the routed experts
struct test_sigmoid_mul_add : public test_case {
    const int64_t n;
    const int64_t n_tokens;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SIGMOID_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(n, n_tokens);
    }

    test_sigmoid_mul_add(int64_t n = 2048, int64_t n_tokens = 4) : n(n), n_tokens(n_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * g    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
        ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_tokens);
        ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_tokens);
        ggml_set_name(g,    "g");
        ggml_set_name(x,    "x");
        ggml_set_name(base, "base");

        ggml_tensor * out = ggml_add(ctx, base, ggml_mul(ctx, x, ggml_sigmoid(ctx, g)));
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_MUL + GGML_OP_UNARY(SIGMOID) + GGML_OP_SCALE, the forget gate of bailingmoe3 (m per head); with pre a SCALE
//   by pre before the sigmoid, the decay gate of GLM-5.3's KDA layers (lb * sigmoid(-(g * A)))
struct test_mul_sigmoid_scale : public test_case {
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> ne_m;
    const float s;
    const float b;
    const float pre;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_SIGMOID_SCALE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(ne, ne_m, s, b, pre);
    }

    test_mul_sigmoid_scale(std::array<int64_t, 4> ne = { 128, 32, 1, 1 }, std::array<int64_t, 4> ne_m = { 1, 32, 1, 1 },
                           float s = -5.0f, float b = 0.0f, float pre = 0.0f)
        : ne(ne), ne_m(ne_m), s(s), b(b), pre(pre) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * m = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_m.data());
        ggml_set_name(x, "x");
        ggml_set_name(m, "m");

        ggml_tensor * cur = ggml_mul(ctx, x, m);
        if (pre != 0.0f) {
            cur = ggml_scale(ctx, cur, pre);
        }
        ggml_tensor * out = ggml_scale_bias(ctx, ggml_sigmoid(ctx, cur), s, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_ADD + GGML_OP_ADD (fused residual chain)
struct test_add_add : public test_case {
    const ggml_type type;
    const ggml_type type_addend;
    const std::array<int64_t, 4> ne;
    const bool broadcast;
    const bool view; // non-contiguous a via view_4d

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, type_addend, ne, broadcast, view);
    }

    test_add_add(ggml_type type = GGML_TYPE_F32,
            ggml_type type_addend = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool broadcast = false,
            bool view = false)
        : type(type), type_addend(type_addend), ne(ne), broadcast(broadcast), view(view) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], 1, 1, 1};

        ggml_tensor * a;
        if (view) {
            std::array<int64_t, 4> parent = { ne[0] * 3, ne[1] * 2, ne[2], ne[3] };
            a = ggml_new_tensor(ctx, type, 4, parent.data());
            ggml_set_name(a, "a_parent");
            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * b = ggml_new_tensor(ctx, type_addend, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, type_addend, 4, broadcast ? broadcast_dims.data() : ne.data());

        ggml_set_name(b, "b");
        ggml_set_name(c, "c");

        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, a, b), c);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        // Fused ADDs can keep FP32 intermediates while the CPU rounds each ADD to FP16/BF16.
        if (type == GGML_TYPE_F16) {
            return 1e-6;
        }
        if (type == GGML_TYPE_BF16) {
            return 1e-4;
        }
        return test_case::max_nmse_err();
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM (fused operation)
struct test_add_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, eps, broadcast);
    }

    test_add_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");

        // ADD operation followed by RMS_NORM
        ggml_tensor * add_result = ggml_add(ctx, a, b);
        ggml_set_name(add_result, "add_result");

        ggml_tensor * out = ggml_rms_norm(ctx, add_result, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM + GGML_OP_MUL, the residual add ahead of the next layer's norm: the sum is used
//   again later, so a fused kernel has to keep writing it
//   With gated, the sum is (a + c * sigmoid(g)) + b: the sigmoid-gated shared expert of a qwen35moe layer added to the
//   routed experts, then the residual, in the node order of the model
struct test_add_rms_norm_mul : public test_case {
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool gated;
    const int64_t mm_rows; // > 0: a q8_0 matmul reads the norm instead of the next residual add

    ggml_tensor * sum = nullptr;
    ggml_tensor * out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM_MUL";
    }

    bool run_whole_graph() override { return true; }

    // the residual form also checks the sum, which the next layer reads again
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (mm_rows > 0) {
            return {};
        }
        return { sum, out };
    }

    std::string vars() override {
        return VARS_TO_STR4(ne, eps, gated, mm_rows);
    }

    double max_nmse_err() override {
        return mm_rows > 0 ? 5e-4 : 1e-7;
    }

    test_add_rms_norm_mul(std::array<int64_t, 4> ne = {64, 5, 4, 3}, float eps = 1e-6f, bool gated = false, int64_t mm_rows = 0)
        : ne(ne), eps(eps), gated(gated), mm_rows(mm_rows) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_name(w, "w");

        ggml_tensor * x = a;
        if (gated) {
            ggml_tensor * c = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
            ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, ne[1], ne[2], ne[3]);
            ggml_set_name(c, "c");
            ggml_set_name(g, "g");
            x = ggml_add(ctx, a, ggml_mul(ctx, c, ggml_sigmoid(ctx, g)));
        }

        sum = ggml_add(ctx, x, b);
        ggml_set_name(sum, "sum");
        ggml_tensor * n = ggml_mul(ctx, ggml_rms_norm(ctx, sum, eps), w);
        ggml_set_name(n, "norm");

        if (mm_rows > 0) {
            ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne[0], mm_rows);
            ggml_set_name(wq, "wq");
            out = ggml_mul_mat(ctx, wq, n);
            ggml_set_name(out, "out");
            return out;
        }

        // the next residual reads the sum again
        out = ggml_add(ctx, n, sum);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// gemma's sandwich norms: y = rms_norm(x) * w1 + r (* s, the layer output scale: 1 = one value, 2 = one per column)
//   and rms_norm(y) * w2, the next block's pre-norm; y is read again by the next residual add
struct test_rms_norm_add_rms_norm : public test_case {
    const std::array<int64_t, 4> ne;
    const int scale;
    const float eps1;
    const float eps2;
    const int64_t mm_rows; // > 0: a q8_0 matmul reads the second norm
    const bool pre;        // x is the sum of two norms (the post-norms of a gemma4 MoE block)
    const float scale2;    // != 0: rms_norm(y) * scale2 * w2, the router input of a gemma4 MoE block

    ggml_tensor * y  = nullptr;
    ggml_tensor * n2 = nullptr;
    ggml_tensor * mm = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_ADD_RMS_NORM";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (mm != nullptr) {
            return { y, n2, mm };
        }
        return { y, n2 };
    }

    std::string vars() override {
        std::string v = VARS_TO_STR5(ne, scale, eps1, eps2, mm_rows);
        if (pre) {
            v += "," + VARS_TO_STR1(pre);
        }
        if (scale2 != 0.0f) {
            v += "," + VARS_TO_STR1(scale2);
        }
        return v;
    }

    double max_nmse_err() override {
        return mm_rows > 0 ? 5e-4 : 1e-7;
    }

    test_rms_norm_add_rms_norm(std::array<int64_t, 4> ne = {64, 5, 4, 3}, int scale = 0, float eps1 = 1e-6f, float eps2 = 1e-6f,
            int64_t mm_rows = 0, bool pre = false, float scale2 = 0.0f)
        : ne(ne), scale(scale), eps1(eps1), eps2(eps2), mm_rows(mm_rows), pre(pre), scale2(scale2) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x;
        if (pre) {
            ggml_tensor * a  = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
            ggml_tensor * b  = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
            ggml_tensor * wa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            ggml_tensor * wb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            ggml_set_name(a,  "a");
            ggml_set_name(b,  "b");
            ggml_set_name(wa, "wa");
            ggml_set_name(wb, "wb");
            x = ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), wa), ggml_mul(ctx, ggml_rms_norm(ctx, b, 1e-5f), wb));
        } else {
            x = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        }
        ggml_tensor * r  = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * w1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_tensor * w2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_set_name(x,  "x");
        ggml_set_name(r,  "r");
        ggml_set_name(w1, "w1");
        ggml_set_name(w2, "w2");

        y = ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, eps1), w1), r);
        if (scale != 0) {
            ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, scale == 1 ? 1 : ne[0]);
            ggml_set_name(s, "s");
            y = ggml_mul(ctx, y, s);
        }
        ggml_set_name(y, "y");
        ggml_tensor * n2_in = ggml_rms_norm(ctx, y, eps2);
        if (scale2 != 0.0f) {
            n2_in = ggml_scale(ctx, n2_in, scale2);
        }
        n2 = ggml_mul(ctx, n2_in, w2);
        ggml_set_name(n2, "n2");
        // both are compared, so no other fusion may elide them
        ggml_set_output(y);
        ggml_set_output(n2);

        if (mm_rows > 0) {
            ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne[0], mm_rows);
            ggml_set_name(wq, "wq");
            mm = ggml_mul_mat(ctx, wq, n2);
            ggml_set_name(mm, "out");
            return mm;
        }

        ggml_tensor * out = ggml_add(ctx, n2, y);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_UNARY(RELU) + GGML_OP_SQR (fused operation)
struct test_relu_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RELU_SQR";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_relu_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * r = ggml_relu(ctx, a);
        ggml_set_name(r, "relu");

        ggml_tensor * out = ggml_sqr(ctx, r);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_MUL + GGML_OP_ADD + GGML_OP_UNARY(SIGMOID) + GGML_OP_SCALE (fused operation), the DeepSeek V4
// hyper-connection coefficients: a column slice of the mixes times a weight scalar plus a weight vector.
// MUL_MAT(w, RMS_NORM(x)), one token and a few f32 rows (DeepSeek-V4's hyper-connection mixes: 24 rows of 4 x 5120), or
//   q8_0 rows (GLM-5.3's); with hc the x of the norm is the DSV4_HC_POST (with comb) of hc streams of ncols/hc before it
struct test_rms_norm_mul_mat : public test_case {
    const int64_t   ncols;
    const int64_t   nrows;
    const ggml_type type;
    const int64_t   hc;

    ggml_tensor * post = nullptr;
    ggml_tensor * out  = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_MAT";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (post) {
            return { post, out };
        }
        return {};
    }

    std::string vars() override {
        return VARS_TO_STR4(ncols, nrows, type, hc);
    }

    // the scale meets the sum instead of each value; a q8_0 w meets the f32 x where the reference quantizes x
    double max_nmse_err() override { return type == GGML_TYPE_F32 ? 1e-6 : 5e-4; }

    test_rms_norm_mul_mat(int64_t ncols = 20480, int64_t nrows = 24, ggml_type type = GGML_TYPE_F32, int64_t hc = 0)
        : ncols(ncols), nrows(nrows), type(type), hc(hc) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x;
        if (hc > 0) {
            ggml_tensor * cur      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols/hc, 1);
            ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols/hc, hc, 1);
            ggml_tensor * p        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, 1);
            ggml_tensor * comb     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, 1);
            ggml_set_name(cur, "cur");
            ggml_set_name(residual, "residual");
            ggml_set_name(p, "p");
            ggml_set_name(comb, "comb");
            post = ggml_dsv4_hc_post(ctx, cur, residual, p, comb);
            ggml_set_name(post, "post");
            ggml_set_output(post);
            x = ggml_reshape_2d(ctx, post, ncols, 1);
        } else {
            x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, 1);
            ggml_set_name(x, "x");
        }
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, ncols, nrows);
        ggml_set_name(w, "w");
        ggml_tensor * norm = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_set_name(norm, "norm");
        out = ggml_mul_mat(ctx, w, norm);
        ggml_set_name(out, "out");
        return out;
    }
};

// The gate and the delta of an engram (hy_v4_flash, build_engram) added to the hyper-connection streams x [n, hc, nt], kv [n, hc + 1, nt] its keys
//   and value without their bias
static ggml_tensor * build_test_engram(ggml_context * ctx, ggml_tensor * x, ggml_tensor * valid, ggml_tensor * kv,
        const std::function<ggml_tensor * (const char *, int64_t, int64_t, int64_t)> & input, ggml_tensor ** p_gate = nullptr) {
    const float   eps = 1.1920929e-07f;
    const int64_t n   = x->ne[0];
    const int64_t hc  = x->ne[1];
    const int64_t nt  = x->ne[2];
    kv = ggml_add(ctx, kv, input("kv_b", n, hc + 1, 1));
    ggml_tensor * key   = ggml_cont(ctx, ggml_view_3d(ctx, kv, n, hc, nt, kv->nb[1], kv->nb[2], 0));
    ggml_tensor * value = ggml_cont(ctx, ggml_view_3d(ctx, kv, n, 1,  nt, kv->nb[1], kv->nb[2], hc*kv->nb[1]));

    ggml_tensor * dot = ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), ggml_rms_norm(ctx, key, eps)), input("gate_w", n, hc, 1));
    dot = ggml_scale(ctx, ggml_sum_rows(ctx, dot), 1.0f/sqrtf((float) n));
    ggml_tensor * mag  = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx, ggml_step(ctx, ggml_neg(ctx, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul(ctx, mag, sign));

    ggml_tensor * signal = ggml_mul(ctx, ggml_rms_norm(ctx, value, eps), input("gamma", n, 1, 1));
    ggml_tensor * scale  = ggml_add(ctx, ggml_repeat_4d(ctx, gate, n, hc, nt, 1), input("hc_scale", n, hc, 1));
    ggml_tensor * delta  = ggml_mul(ctx, ggml_repeat_4d(ctx, signal, n, hc, nt, 1), scale);
    ggml_tensor * any    = ggml_step(ctx, ggml_sum_rows(ctx, ggml_reshape_2d(ctx, valid, 16, nt)));
    delta = ggml_mul(ctx, delta, ggml_reshape_3d(ctx, any, 1, 1, nt));
    if (p_gate != nullptr) {
        *p_gate = gate;
    }
    return ggml_add(ctx, x, delta);
}

// DeepSeek-V4 / GLM-5.3 between two blocks, one token: DSV4_HC_POST -> RMS_NORM -> MUL_MAT (the 24 mixes, f32 or q8_0
//   rows) -> the stream weights (MUL -> ADD -> SIGMOID -> SCALE of a slice of the mixes) -> DSV4_HC_PRE -> RMS_NORM -> MUL,
//   and with mm a q8_0 matmul of that. With fold the combine's post weights (the same chain, 2*sigmoid) and comb
//   (DSV4_HC_COMB) come from the mixes of the block before, as the model builds them.
// identity (hy_v4_flash): no comb and 8 mixes, the post weights with a second SCALE; 2: the input of the combine is an
//   RMS_NORM * weight as well
struct test_dsv4_hc_post_pre : public test_case {
    const int64_t   n_embd;
    const ggml_type type;
    const bool      pre_out;
    const bool      mm;
    const bool      fold;
    const int       identity;
    const bool      engram; // one between the combine and the norm

    ggml_tensor * post   = nullptr;
    ggml_tensor * mixes  = nullptr;
    ggml_tensor * pre    = nullptr;
    ggml_tensor * normed = nullptr;
    ggml_tensor * out    = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST_PRE";
    }

    bool run_whole_graph() override { return true; }

    // the scale and base are model weights, and the fusion only accepts views of constant tensors
    bool use_weight_context() override { return true; }

    std::string vars() override {
        return VARS_TO_STR7(n_embd, type, pre_out, mm, fold, identity, engram);
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        std::vector<ggml_tensor *> nodes = { post, mixes };
        if (pre_out) {
            nodes.push_back(pre);
        }
        nodes.push_back(normed);
        if (mm) {
            nodes.push_back(out);
        }
        return nodes;
    }

    double max_nmse_err() override { return type == GGML_TYPE_F32 && !mm ? 1e-6 : 5e-4; }

    // the mixes at the size of a model's (|mix| ~ 1): with w in [-1, 1] they are ~70, the stream weights' sigmoids sit
    //   on their steep part or saturate, and the reference's q8_0 copy of the normed x moves them by percent
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(ggml_get_name(t), "w") == 0) {
                init_tensor_uniform(t, -0.02f, 0.02f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    test_dsv4_hc_post_pre(int64_t n_embd = 4096, ggml_type type = GGML_TYPE_Q8_0, bool pre_out = false, bool mm = true,
            bool fold = false, int identity = 0, bool engram = false)
        : n_embd(n_embd), type(type), pre_out(pre_out), mm(mm), fold(fold), identity(identity), engram(engram) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_ASSERT(ctx_weights);
        const int64_t hc     = 4;
        const int64_t n_mix  = identity ? 2*hc : (2 + hc)*hc;

        ggml_tensor * cur      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, 1);
        ggml_set_name(cur, "cur");
        ggml_set_name(residual, "residual");
        if (identity == 2) {
            ggml_tensor * w_cur = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_embd);
            ggml_set_name(w_cur, "w_cur");
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), w_cur);
        }
        ggml_tensor * p;
        ggml_tensor * comb;
        if (fold) {
            ggml_tensor * mixes_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_mix, 1);
            ggml_tensor * scale_prev = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, 3);
            ggml_tensor * base_prev  = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mix);
            ggml_set_name(mixes_prev, "mixes_prev");
            ggml_set_name(scale_prev, "scale_prev");
            ggml_set_name(base_prev,  "base_prev");
            p = ggml_mul(ctx, ggml_view_2d(ctx, mixes_prev, hc, 1, mixes_prev->nb[1], hc*sizeof(float)),
                ggml_view_1d(ctx, scale_prev, 1, sizeof(float)));
            p = ggml_add(ctx, p, ggml_view_1d(ctx, base_prev, hc, hc*sizeof(float)));
            p = ggml_scale(ctx, ggml_sigmoid(ctx, p), 2.0f);
            if (identity) {
                p    = ggml_scale_bias(ctx, p, 1.0f, 1e-6f);
                comb = nullptr;
            } else {
                comb = ggml_dsv4_hc_comb(ctx, mixes_prev, scale_prev, base_prev, 1e-6f, 20);
            }
        } else {
            p = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, 1);
            ggml_set_name(p, "p");
            comb = nullptr;
            if (!identity) {
                comb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, 1);
                ggml_set_name(comb, "comb");
            }
        }
        post = ggml_dsv4_hc_post(ctx, cur, residual, p, comb);
        if (engram) {
            ggml_tensor * valid = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            ggml_tensor * kv    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd*(hc + 1), 1);
            ggml_set_name(valid, "valid");
            ggml_set_name(kv,    "kv");
            post = build_test_engram(ctx, post, valid, ggml_reshape_3d(ctx, kv, n_embd, hc + 1, 1),
                [&](const char * name, int64_t ne0, int64_t ne1, int64_t ne2) {
                    ggml_tensor * t = ggml_new_tensor_3d(ctx_weights, GGML_TYPE_F32, ne0, ne1, ne2);
                    ggml_set_name(t, name);
                    return t;
                });
        }
        ggml_set_name(post, "post");
        ggml_set_output(post);

        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, type, n_embd*hc, n_mix);
        ggml_set_name(w, "w");
        mixes = ggml_mul_mat(ctx, w, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, post, n_embd*hc, 1), 1e-6f));
        ggml_set_name(mixes, "mixes");
        ggml_set_output(mixes);

        ggml_tensor * scale = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, 3);
        ggml_tensor * base  = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mix);
        ggml_set_name(scale, "scale");
        ggml_set_name(base,  "base");
        ggml_tensor * wts = ggml_mul(ctx, ggml_view_2d(ctx, mixes, hc, 1, mixes->nb[1], 0), ggml_view_1d(ctx, scale, 1, 0));
        wts = ggml_add(ctx, wts, ggml_view_1d(ctx, base, hc, 0));
        wts = ggml_sigmoid(ctx, wts);
        wts = ggml_scale_bias(ctx, wts, 1.0f, 1e-6f);

        pre = ggml_dsv4_hc_pre(ctx, post, wts);
        ggml_set_name(pre, "pre");
        if (pre_out) {
            ggml_set_output(pre);
        }
        ggml_tensor * w_norm = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_embd);
        ggml_set_name(w_norm, "w_norm");
        normed = ggml_mul(ctx, ggml_rms_norm(ctx, pre, 1e-6f), w_norm);
        ggml_set_name(normed, "normed");
        out = normed;
        if (!mm) {
            return normed;
        }
        ggml_set_output(normed);
        ggml_tensor * wq = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, 64);
        ggml_set_name(wq, "wq");
        out = ggml_mul_mat(ctx, wq, normed);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_mul_add_sigmoid_scale : public test_case {
    const int64_t n_tokens;
    const int64_t off; // first mixes column of the slice, -1 for the head (whole mixes, no views)
    const float s;
    const float b;
    const int64_t n_embd; // > 0: the block after it, DSV4_HC_PRE of streams of n_embd with these weights, RMS_NORM, MUL
    const int     mm;     // 1: and a q8_0 matmul of the norm

    ggml_tensor * pre  = nullptr;
    ggml_tensor * norm = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_ADD_SIGMOID_SCALE";
    }

    bool run_whole_graph() override { return true; }

    // the scale and base are model weights, and the fusion only accepts views of constant tensors
    bool use_weight_context() override { return true; }

    std::string vars() override {
        std::string str = VARS_TO_STR4(n_tokens, off, s, b);
        if (n_embd > 0) {
            str += "," + VARS_TO_STR2(n_embd, mm);
        }
        return str;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (n_embd <= 0) {
            return {};
        }
        if (mm) {
            return { pre, norm, out_node };
        }
        return { pre, out_node };
    }

    double max_nmse_err() override { return mm ? 5e-4 : 1e-7; }

    ggml_tensor * out_node = nullptr;

    test_mul_add_sigmoid_scale(int64_t n_tokens = 1, int64_t off = 0, float s = 1.0f, float b = 0.0f, int64_t n_embd = 0,
            int mm = 0)
        : n_tokens(n_tokens), off(off), s(s), b(b), n_embd(n_embd), mm(mm) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_ASSERT(ctx_weights);
        const int64_t hc = 4;

        ggml_tensor * x;
        ggml_tensor * m;
        ggml_tensor * a;
        if (off < 0) {
            x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
            m = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, 1);
            a = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, hc);
            ggml_set_name(x, "mixes");
            ggml_set_name(m, "scale");
            ggml_set_name(a, "base");
        } else {
            ggml_tensor * mixes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (2 + hc)*hc, n_tokens);
            ggml_tensor * scale = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, 3);
            ggml_tensor * base  = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, (2 + hc)*hc);
            ggml_set_name(mixes, "mixes");
            ggml_set_name(scale, "scale");
            ggml_set_name(base,  "base");
            x = ggml_view_2d(ctx, mixes, hc, n_tokens, mixes->nb[1], off*sizeof(float));
            m = ggml_view_1d(ctx, scale, 1, (off/hc)*sizeof(float));
            a = ggml_view_1d(ctx, base, hc, off*sizeof(float));
        }

        ggml_tensor * out = ggml_mul(ctx, x, m);
        out = ggml_add(ctx, out, a);
        out = ggml_sigmoid(ctx, out);
        out = ggml_scale_bias(ctx, out, s, b);
        ggml_set_name(out, "out");
        out_node = out;
        if (n_embd <= 0) {
            return out;
        }

        // the block after it: the streams mixed with these weights, the block norm
        ggml_tensor * streams = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_tensor * w_norm  = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_embd);
        ggml_set_name(streams, "streams");
        ggml_set_name(w_norm,  "w_norm");
        pre = ggml_dsv4_hc_pre(ctx, streams, out);
        ggml_set_name(pre, "pre");
        ggml_set_output(pre);
        norm = ggml_mul(ctx, ggml_rms_norm(ctx, pre, 1e-6f), w_norm);
        ggml_set_name(norm, "norm");
        out_node = norm;
        if (!mm) {
            return norm;
        }
        ggml_set_output(norm);
        ggml_tensor * wq = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, 64);
        ggml_set_name(wq, "wq");
        out_node = ggml_mul_mat(ctx, wq, norm);
        ggml_set_name(out_node, "mm");
        return out_node;
    }
};

// GGML_OP_UNARY(GELU|SILU|SIGMOID|SOFTPLUS) + GGML_OP_MUL (fused operation).
struct test_unary_mul : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool swap;          // unary result is the second MUL operand
    const std::string layout; // operand layout, see build_graph()
    const std::string tail;   // extra consumer past the MUL, see build_graph()

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return std::string(ggml_unary_op_name(op)) + "_MUL";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // the fused kernel elides the rounding of the unary result that the CPU chain
        // performs; relax the tolerance to match that drift
        switch (type) {
            case GGML_TYPE_F16:  return 5e-5;
            case GGML_TYPE_BF16: return 1e-4;
            // gelu shader uses exp form, CPU uses tanhf
            default:             return op == GGML_UNARY_OP_GELU ? 5e-7 : 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, swap, layout, tail);
    }

    test_unary_mul(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2},
            bool swap = false,
            std::string layout = "packed",
            std::string tail = "")
        : op(op), type(type), ne(ne), swap(swap), layout(std::move(layout)), tail(std::move(tail)) {}

    // `ne` viewed out of a wider tensor: rows stay contiguous, but the stride exceeds the width
    ggml_tensor * padded(ggml_context * ctx, const char * name, int64_t mul0, int64_t off0) {
        std::array<int64_t, 4> ne_w = ne;
        ne_w[0] *= mul0;
        ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
        ggml_set_name(base, name);
        return ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                            base->nb[1], base->nb[2], base->nb[3], off0 * base->nb[0]);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = nullptr; // unary source
        ggml_tensor * b = nullptr; // other MUL operand

        if (layout == "packed") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "pad_unary") {
            a = padded(ctx, "a", 3, 0);
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "pad_other") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = padded(ctx, "b", 3, 0);
        } else if (layout == "halves") {
            // the shape the Conformer audio encoders build: one tensor split in two
            std::array<int64_t, 4> ne_w = ne;
            ne_w[0] *= 2;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
            ggml_set_name(base, "base");
            b = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3], 0);
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3],
                             ne[0] * base->nb[0]);
        } else if (layout == "strided_dim1") {
            // contiguous rows but a strided dim 1: not ggml_is_contiguous_1, must not fuse
            std::array<int64_t, 4> ne_w = ne;
            ne_w[1] *= 3;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
            ggml_set_name(base, "a");
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "bcast") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = ggml_new_tensor_4d(ctx, type, ne[0], 1, 1, 1);
        } else if (layout == "rep_ne0") {
            // repeat on dim 0
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            std::array<int64_t, 4> ne_b = ne;
            ne_b[0] /= 4;
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
        } else if (layout == "view_mid") {
            // VIEW between UNARY and MUL
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = nullptr;
        } else if (layout == "gate") {
            // small gate on src1
            const std::array<int64_t, 4> ne_gate = { 1, ne[1], ne[2], ne[3] };
            a = ggml_new_tensor(ctx, type, 4, ne_gate.data());
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else {
            GGML_ABORT("unknown layout %s", layout.c_str());
        }
        if (a != nullptr) {
            ggml_set_name(a, "a");
        }
        if (b != nullptr) {
            ggml_set_name(b, "b");
        }

        ggml_tensor * u = ggml_unary(ctx, a, op);
        ggml_set_name(u, "unary");

        // a broadcasting operand can only be the second one
        const bool second = layout == "gate" || (swap && layout != "bcast" && layout != "view_mid");
        if (layout == "view_mid") {
            std::array<int64_t, 4> ne_base = ne;
            ne_base[0] *= 2;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_base.data());
            ggml_set_name(base, "base");
            b = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                             base->nb[1], base->nb[2], base->nb[3], 0);
            ggml_set_name(b, "b");
        }
        ggml_tensor * out = second ? ggml_mul(ctx, b, u) : ggml_mul(ctx, u, b);

        if (tail == "reuse") {
            // a second read of the unary result must block the fusion
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, u);
        } else if (tail == "consumer") {
            // fusion still applies; catches a dispatcher that skips one node too many
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, b);
        } else if (!tail.empty()) {
            GGML_ABORT("unknown tail %s", tail.c_str());
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ADD + GGML_OP_UNARY(SILU|SIGMOID|SOFTPLUS) + GGML_OP_MUL with the ADD's bias and
// the MUL's scale broadcast over dim 0: the delta-net alpha gate, softplus(alpha + dt) * a_coeff.
struct test_add_unary_mul : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool swap;          // unary result is the second MUL operand
    const std::string layout; // bias/scale layout, see build_graph()
    const std::string tail;   // extra consumer past the MUL, see build_graph()

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_" + std::string(ggml_unary_op_name(op)) + "_MUL";
    }
    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        switch (type) {
            // f16 never fuses (the kernel is f32-only), so this bound is the unfused
            // chain's own f16 rounding drift, as in test_unary_mul
            case GGML_TYPE_F16: return 5e-5;
            // gelu never fuses either, and the backends' exp form drifts from the CPU's tanhf
            default:            return op == GGML_UNARY_OP_GELU ? 5e-7 : 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, swap, layout, tail);
    }

    test_add_unary_mul(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {32, 7, 1, 1},
            bool swap = false,
            std::string layout = "bcast",
            std::string tail = "")
        : op(op), type(type), ne(ne), swap(swap), layout(std::move(layout)), tail(std::move(tail)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        std::array<int64_t, 4> ne_v = { ne[0], 1, 1, 1 };
        if (layout == "bcast") {
            // one ne0 row each, broadcast over the outer dims, which is the alpha-gate form
        } else if (layout == "same_shape") {
            // no broadcast at all; fuses only while the activation is a single row
            ne_v = ne;
        } else if (layout == "rep_ne0") {
            // repeat on dim 0, which bias[col] cannot address, so this must not fuse
            ne_v[0] = ne[0] / 4;
        } else {
            GGML_ABORT("unknown layout %s", layout.c_str());
        }

        ggml_tensor * bias = ggml_new_tensor(ctx, type, 4, ne_v.data());
        ggml_set_name(bias, "bias");

        ggml_tensor * scale = ggml_new_tensor(ctx, type, 4, ne_v.data());
        ggml_set_name(scale, "scale");

        ggml_tensor * s = ggml_add(ctx, a, bias);
        ggml_set_name(s, "add");

        ggml_tensor * u = ggml_unary(ctx, s, op);
        ggml_set_name(u, "unary");

        // a broadcasting operand can only be the second one, so swap needs same-shape operands
        ggml_tensor * out = swap ? ggml_mul(ctx, scale, u) : ggml_mul(ctx, u, scale);

        if (tail == "reuse") {
            // a second read of the add result must block the fusion
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, s);
        } else if (tail == "consumer") {
            // fusion still applies; catches a dispatcher that skips one node too many
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, scale);
        } else if (!tail.empty()) {
            GGML_ABORT("unknown tail %s", tail.c_str());
        }
        ggml_set_name(out, "out");

        return out;
    }
};

struct test_unary_scale_fusion : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float in_scale;
    const float in_bias;
    const float out_scale;
    const float out_bias;
    const std::string mode_str;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "UNARY_SCALE_FUSION";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        if (type == GGML_TYPE_F16 || (mode_str == "lower" && is_htp_backend(backend))) {
            return 5e-5;
        }
        return 1e-6;
    }

    std::string vars() override {
        std::string op_name = ggml_unary_op_name(op);
        return VARS_TO_STR8(op_name, type, ne, in_scale, in_bias, out_scale, out_bias, mode_str);
    }

    test_unary_scale_fusion(
            ggml_unary_op op,
            ggml_type type,
            std::array<int64_t, 4> ne,
            float in_scale,
            float in_bias,
            float out_scale,
            float out_bias,
            std::string mode_str = "pre_post")
        : op(op), type(type), ne(ne),
          in_scale(in_scale), in_bias(in_bias),
          out_scale(out_scale), out_bias(out_bias),
          mode_str(std::move(mode_str)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = (mode_str == "lower")
            ? ggml_new_tensor_4d(ctx, type, ne[0], 1, 1, 1)
            : ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * cur = a;
        if (mode_str == "lower") {
            ggml_tensor * b_shape = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b_shape, "b_shape");
            cur = ggml_repeat(ctx, cur, b_shape);
            ggml_set_name(cur, "rep");
        }
        if (mode_str == "pre" || mode_str == "pre_post" || mode_str == "lower" || mode_str == "glu_guard") {
            cur = (in_bias != 0.0f) ? ggml_scale_bias(ctx, cur, in_scale, in_bias) : ggml_scale(ctx, cur, in_scale);
            ggml_set_name(cur, "scale_in");
        }
        cur = ggml_unary(ctx, cur, op);
        ggml_set_name(cur, "unary");
        if (mode_str == "post" || mode_str == "pre_post" || mode_str == "lower") {
            cur = (out_bias != 0.0f) ? ggml_scale_bias(ctx, cur, out_scale, out_bias) : ggml_scale(ctx, cur, out_scale);
            ggml_set_name(cur, "scale_out");
        }
        if (mode_str == "glu_guard") {
            ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            cur = ggml_mul(ctx, cur, b);
        } else if (mode_str == "lower") {
            ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            cur = ggml_add(ctx, cur, b);
        }
        ggml_set_name(cur, "out");
        return cur;
    }
};

// SNAKE activation fusion: y = x + sin(a*x)^2 * inv_b
// CUDA backend matches the naive 5-op chain (mul, sin, sqr, mul, add)
// and dispatches a single fused kernel.
// the situ activation of the Inkling 2 experts on the halves of a merged gate_up, as build_moe_ffn builds it
struct test_situ : public test_case {
    const std::array<int64_t, 3> ne; // n_ff, n_expert_used, n_tokens
    const float beta;
    const float lb;
    const ggml_type type;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SITU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, beta, lb);
    }

    // the unfused BF16 chain rounds after each of its 9 ops, the fused kernel once: NMSE ~9e-6
    double max_nmse_err() override {
        return type == GGML_TYPE_F32 ? test_case::max_nmse_err() : 5e-5;
    }

    test_situ(std::array<int64_t, 3> ne = {1152, 8, 1}, float beta = 4.0f, float lb = 25.0f, ggml_type type = GGML_TYPE_F32)
        : ne(ne), beta(beta), lb(lb), type(type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * gu = ggml_new_tensor_3d(ctx, type, 2*ne[0], ne[1], ne[2]);
        ggml_set_name(gu, "gate_up");
        gu = ggml_scale(ctx, gu, 1.0f);

        ggml_tensor * g = ggml_view_3d(ctx, gu, ne[0], ne[1], ne[2], gu->nb[1], gu->nb[2], 0);
        ggml_tensor * u = ggml_view_3d(ctx, gu, ne[0], ne[1], ne[2], gu->nb[1], gu->nb[2], ne[0]*gu->nb[0]);

        ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, g, 1.0f/beta)), beta);
        act = ggml_mul(ctx, act, ggml_sigmoid(ctx, g));
        u = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 1.0f/lb)), lb);
        ggml_tensor * out = ggml_mul(ctx, act, u);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -40.0f, 40.0f);
        }
    }
};

// the row L2 clip of Inkling 2: [x*w ->] l2_norm(x, t)*t [-> *f with one f per token]
struct test_l2_clip : public test_case {
    const std::array<int64_t, 4> ne;
    const bool  with_w;
    const bool  with_f;
    const float thr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "L2_CLIP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(ne, with_w, with_f, thr);
    }

    test_l2_clip(std::array<int64_t, 4> ne = {128, 24, 3, 1}, bool with_w = true, bool with_f = false, float thr = 22.6f)
        : ne(ne), with_w(with_w), with_f(with_f), thr(thr) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_set_name(a, "a");
        ggml_tensor * cur = ggml_scale(ctx, a, 1.0f);
        if (with_w) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1]);
            ggml_set_name(w, "w");
            cur = ggml_mul(ctx, cur, w);
        }
        cur = ggml_scale(ctx, ggml_l2_norm(ctx, cur, thr), thr);
        if (with_f) {
            ggml_tensor * f = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, ne[2], ne[3]);
            ggml_set_name(f, "f");
            cur = ggml_mul(ctx, cur, f);
        }
        ggml_set_name(cur, "out");
        return cur;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // rows with norms both below and above the threshold
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -4.0f, 4.0f);
        }
    }
};

// the relative-position bias of Inkling 2: w padded with zero rows, times r, minus one sink value per column
struct test_rel_bias : public test_case {
    const int64_t K;
    const int64_t n_rows;
    const int     n_pad;
    const int64_t n_head;
    const int64_t n_tokens;
    const int     n_pad_before; // zero rows before w, which the fusion does not handle
    const int     n_pad_k;      // zero columns after the K values of w, which the fusion does not handle

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "REL_BIAS";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR7(K, n_rows, n_pad, n_head, n_tokens, n_pad_before, n_pad_k);
    }

    test_rel_bias(int64_t K = 16, int64_t n_rows = 1024, int n_pad = 1, int64_t n_head = 24, int64_t n_tokens = 1, int n_pad_before = 0, int n_pad_k = 0)
        : K(K), n_rows(n_rows), n_pad(n_pad), n_head(n_head), n_tokens(n_tokens), n_pad_before(n_pad_before), n_pad_k(n_pad_k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_rows);
        ggml_set_name(w, "w");
        ggml_tensor * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K + n_pad_k, n_head, n_tokens);
        ggml_set_name(r, "r");
        ggml_tensor * s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_head, n_tokens);
        ggml_set_name(s, "s");

        ggml_tensor * out = ggml_sub(ctx, ggml_mul_mat(ctx, ggml_pad_ext(ctx, w, 0, n_pad_k, n_pad_before, n_pad, 0, 0, 0, 0), r), s);
        ggml_set_name(out, "out");
        return out;
    }
};

// the causal short conv of Inkling 2 as convolve() builds it: CONCAT(past, cur^T), the state store (a CPY of the last
// columns, or SET_ROWS of the windows of n_slots rollback slots), SSM_CONV, the optional input-dependent taps of H heads,
// the residual ADD and SCALE, and an optional residual add after it. with in_place, past is read from the state cell it
// is stored to, as when the recurrent states are read in place from the cache
struct test_short_conv : public test_case {
    const int64_t C, Ts, S, H, n_slots;
    const bool    res;
    const int64_t K; // the conv width
    const bool    in_place;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SHORT_CONV";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR8(C, Ts, S, H, n_slots, res, K, in_place);
    }

    test_short_conv(int64_t C = 1024, int64_t Ts = 1, int64_t S = 1, int64_t H = 0, int64_t n_slots = 0, bool res = false, int64_t K = 4,
            bool in_place = false)
        : C(C), Ts(Ts), S(S), H(H), n_slots(n_slots), res(res), K(K), in_place(in_place) {}

    // the inputs only: the rollback windows are an overlapping view
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_NONE && t->view_src == NULL) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();
        const int64_t K1 = K - 1;
        const int64_t T  = Ts*S;

        ggml_tensor * hist = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K1, C + 64, S);
        ggml_tensor * cur  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T), 0.5f);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, C);
        ggml_set_name(hist, "hist");

        ggml_tensor * dyn = nullptr;
        if (H) {
            dyn = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K*H, T), 1.0f);
            if (gf) {
                ggml_build_forward_expand(gf, dyn);
            }
        }

        const int64_t n_planes = std::max<int64_t>(1, n_slots);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K1*(C + 64), S*n_planes);
        ggml_set_name(state, "state");
        const size_t row_size = state->nb[1];

        ggml_tensor * past = in_place ?
            ggml_view_3d(ctx, state, K1, C, S, K1*sizeof(float), row_size, 32*K1*sizeof(float)) :
            ggml_view_3d(ctx, hist, K1, C, S, hist->nb[1], hist->nb[2], 32*hist->nb[1]);

        ggml_tensor * x = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, Ts, S)), 0);

        ggml_tensor * st;
        if (n_slots == 0) {
            ggml_tensor * tail = ggml_view_3d(ctx, x, K1, C, S, x->nb[1], x->nb[2], Ts*sizeof(float));
            ggml_tensor * cell = ggml_view_2d(ctx, state, K1*C, S, row_size, 32*K1*sizeof(float));
            st = ggml_cpy(ctx, tail, cell);
        } else {
            const int64_t kw = std::min(Ts, n_slots);
            ggml_tensor * order = ggml_arange(ctx, 0.0f, (float) n_slots, 1.0f);
            order = ggml_cast(ctx, ggml_scale_bias(ctx, order, -1.0f, (float) (n_slots - 1)), GGML_TYPE_I32);
            order = ggml_view_1d(ctx, order, kw, (n_slots - kw)*sizeof(int32_t));
            ggml_tensor * windows = ggml_view_4d(ctx, x, K1, kw, C, S, sizeof(float), x->nb[1], x->nb[2], (Ts - (kw - 1))*sizeof(float));
            ggml_tensor * slots = ggml_view_4d(ctx, state, K1, n_slots, C, S, S*row_size, K1*sizeof(float), row_size, 32*K1*sizeof(float));
            st = ggml_set_rows(ctx, slots, windows, order);
        }
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }
        verify.push_back(st);

        ggml_tensor * out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, w), C, T);
        if (dyn) {
            ggml_tensor * d3 = ggml_reshape_3d(ctx, dyn, K, H, T);
            for (int64_t lag = 0; lag < K; ++lag) {
                ggml_tensor * tap    = ggml_view_3d(ctx, d3, 1, H, T, d3->nb[1], d3->nb[2], lag*d3->nb[0]);
                ggml_tensor * window = ggml_view_3d(ctx, x, Ts, C, S, x->nb[1], x->nb[2], (K1 - lag)*x->nb[0]);
                window = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, window)), C/H, H, T);
                out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_mul(ctx, window, tap), C, T));
            }
        }
        out = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f/sqrtf((float) ((H ? 2 : 1)*K + 1)));
        if (res) {
            out = ggml_add(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T), out);
        }
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }
};

// the depth mix of Inkling 2 as mix() builds it: states = [stack; rms_norm(cur)], softmax of the scores against Q queries,
// the weighted sum as [n, Q, T]; shared_norm: the norm of cur also has another use, so it is computed before the mix
// mm: the weighted sum is a mul_mat over a transposed copy of the states, as for BF16 states, else an OUT_PROD
struct test_depth_mix : public test_case {
    const int64_t n, B, Q, T;
    const bool    shared_norm;
    const int64_t cur_pad;
    const int64_t cur_off;
    const ggml_type type_in;  // stack and cur
    const ggml_type type_out; // the result
    const bool      mm;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DEPTH_MIX";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR10(type_in, type_out, mm, n, B, Q, T, shared_norm, cur_pad, cur_off);
    }

    test_depth_mix(int64_t n = 2304, int64_t B = 8, int64_t Q = 1, int64_t T = 1, bool shared_norm = false, int64_t cur_pad = 0,
                    int64_t cur_off = 0, ggml_type type_in = GGML_TYPE_F32, ggml_type type_out = GGML_TYPE_F32, bool mm = false)
        : n(n), B(B), Q(Q), T(T), shared_norm(shared_norm), cur_pad(cur_pad), cur_off(cur_off), type_in(type_in), type_out(type_out), mm(mm) {
        // OUT_PROD reads and writes F32
        GGML_ASSERT(mm || (type_in == GGML_TYPE_F32 && type_out == GGML_TYPE_F32));
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();
        ggml_tensor * stack = ggml_new_tensor_3d(ctx, type_in, n, B, T);
        ggml_tensor * cur   = ggml_new_tensor_2d(ctx, type_in, n + cur_pad, T);
        ggml_tensor * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, Q);
        ggml_set_name(stack, "stack");
        ggml_set_name(cur, "cur");

        // the rows of cur are cur_pad elements apart and start cur_off elements into the row (cur_off <= cur_pad)
        ggml_tensor * cur_rows = cur_pad == 0 ? ggml_reshape_3d(ctx, cur, n, 1, T) :
            ggml_view_3d(ctx, cur, n, 1, T, cur->nb[1], cur->nb[1], cur_off * ggml_type_size(type_in));

        ggml_tensor * norm = ggml_rms_norm(ctx, cur_rows, 1e-6f);
        if (shared_norm) {
            ggml_tensor * other = ggml_scale(ctx, norm, 2.0f);
            if (gf) {
                ggml_build_forward_expand(gf, other);
            }
            verify.push_back(other);
        }

        ggml_tensor * states  = ggml_concat(ctx, stack, norm, 1);
        ggml_tensor * queries = T == 1 ? query : ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, Q, T));
        ggml_tensor * scores  = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, states, queries), nullptr, 1.0f/sqrtf((float) n), 0.0f);
        ggml_tensor * out     = nullptr;
        if (mm) {
            const ggml_type prev = ggml_get_compute_type(ctx);
            ggml_set_compute_type(ctx, type_out);
            out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, states)), scores);
            ggml_set_compute_type(ctx, prev);
        } else {
            out = ggml_out_prod(ctx, states, ggml_transpose(ctx, scores));
        }
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -3.0f, 3.0f);
        }
    }
};

// the loop controller of Inkling 2 as control() builds it: one rms_norm of [cur; msg], the rank r down projection, the gain
// and forget projections and (cur - tanh(forget)*cur) + tanh(gain)*msg
struct test_loop_ctrl : public test_case {
    const int64_t n, r, T;
    const int views; // 1: msg is a strided view of one row of a [n, 4, T] tensor as mix_query() makes it, 2: cur is one too
    const bool in_place;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LOOP_CTRL";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return in_place; }

    std::string vars() override {
        return VARS_TO_STR5(n, r, T, views, in_place);
    }

    test_loop_ctrl(int64_t n = 2304, int64_t r = 64, int64_t T = 1, int views = 0, bool in_place = false) :
        n(n), r(r), T(T), views(views), in_place(in_place) {}

    double max_nmse_err() override {
        return 5e-3;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = views ? ggml_scale(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 4, T), 1.0f) : nullptr;
        auto query = [&](int j) {
            return ggml_view_2d(ctx, x, n, T, x->nb[2], j*x->nb[1]);
        };
        auto rows = [&](ggml_tensor * t) {
            return ggml_view_3d(ctx, t, n, 1, T, t->nb[1], t->nb[1], 0);
        };

        // in a model dst lands on cur because ggml-alloc reuses its buffer, which is hard to reproduce here,
        // so in_place makes SUB a view of cur instead, which ggml_can_fuse_subgraph allows only for a weight
        ggml_tensor * cur = in_place ? ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, n, T) :
            views == 2 ? query(1) : ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T), 1.0f);
        ggml_tensor * msg = views >= 1 ? query(2) : ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T), 1.0f);
        ggml_tensor * wd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*n, r);
        ggml_tensor * wg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        ggml_tensor * wf  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        ggml_set_name(cur, "cur");
        ggml_set_name(msg, "msg");

        ggml_tensor * gate = ggml_concat(ctx, rows(cur), rows(msg), 1);
        gate = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, gate, 1e-6f), 2*n, T);
        gate = ggml_mul_mat(ctx, wd, gate);

        ggml_tensor * gain   = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, gate));
        ggml_tensor * forget = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, gate));

        ggml_tensor * fc  = ggml_mul(ctx, forget, cur);
        ggml_tensor * gm  = ggml_mul(ctx, gain, msg);
        ggml_tensor * out = in_place ? ggml_add_inplace(ctx, ggml_sub_inplace(ctx, cur, fc), gm) : ggml_add(ctx, ggml_sub(ctx, cur, fc), gm);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.5f, 0.5f);
        }
    }
};

struct test_snake_fuse : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;   // [T, C, D2, D3]
    const int axis;                    // the dim of x that a and inv_b follow

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SNAKE_FUSE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // BF16 epsilon ~ 7.8e-3, F16 epsilon ~ 9.7e-4: relax tolerance to match
        // the natural roundoff drift between the naive CPU chain and the fused
        // CUDA kernel. F32 keeps the default tight bound.
        switch (type) {
            case GGML_TYPE_BF16: return 5e-3;
            case GGML_TYPE_F16:  return 5e-5;
            default:             return 1e-7;
        }
    }

    std::string vars() override {
        return axis == 1 ? VARS_TO_STR2(type, ne) : VARS_TO_STR3(type, ne, axis);
    }

    test_snake_fuse(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {256, 192, 1, 1}, int axis = 1)
        : type(type), ne(ne), axis(axis) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(x, "x");

        std::array<int64_t, 4> ne_a = { 1, 1, 1, 1 };
        ne_a[axis] = ne[axis];

        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * inv_b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_a.data());
        ggml_set_name(inv_b, "inv_b");

        // exact 5-op chain that BigVGAN / Vocos frontends emit
        ggml_tensor * ax     = ggml_mul(ctx, x, a);
        ggml_tensor * sin_ax = ggml_sin(ctx, ax);
        ggml_tensor * sin_sq = ggml_sqr(ctx, sin_ax);
        ggml_tensor * scaled = ggml_mul(ctx, sin_sq, inv_b);
        ggml_tensor * out    = ggml_add(ctx, x, scaled);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // x in [-pi, pi] to exercise sin periodicity, params in default [-1, 1]
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name == "x") {
                init_tensor_uniform(t, -3.14159f, 3.14159f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL -> ADD -> SIGMOID -> SCALE of the pre/post weights, used by HC_PRE and HC_POST
struct test_dsv4_hc_weights : public test_case {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    add_self;   // ADD(m, m) of the MUL output, must not be fused
    const bool    pre_shared; // the HC_PRE weights have another use, so HC_PRE must not compute them

    test_dsv4_hc_weights(int64_t n_embd = 31, int64_t n_tokens = 17, bool add_self = false, bool pre_shared = false)
        : n_embd(n_embd), n_tokens(n_tokens), add_self(add_self), pre_shared(pre_shared) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_WEIGHTS";
    }

    std::string vars() override {
        return VARS_TO_STR4(n_embd, n_tokens, add_self, pre_shared);
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        constexpr int64_t n_hc  = 4;
        constexpr int64_t n_mix = (2 + n_hc)*n_hc;

        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens);
        ggml_tensor * mixes = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_mix, n_tokens), 0.5f);
        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_tensor * base  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mix);

        ggml_tensor * w[2];
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cur = ggml_view_2d(ctx, mixes, n_hc, n_tokens, mixes->nb[1], i*n_hc*sizeof(float));
            cur  = ggml_mul(ctx, cur, ggml_view_1d(ctx, scale, 1, i*sizeof(float)));
            cur  = ggml_add(ctx, cur, add_self ? cur : ggml_view_1d(ctx, base, n_hc, i*n_hc*sizeof(float)));
            cur  = ggml_sigmoid(ctx, cur);
            w[i] = i == 0 ? ggml_scale_bias(ctx, cur, 1.0f, 0.25f) : ggml_scale(ctx, cur, 2.0f);
        }

        ggml_tensor * comb = ggml_dsv4_hc_comb(ctx, mixes, scale, base, 1e-6f, 4);
        ggml_tensor * out  = ggml_dsv4_hc_post(ctx, ggml_dsv4_hc_pre(ctx, x, w[0]), x, w[1], comb);
        if (pre_shared) {
            out = ggml_add(ctx, out, ggml_sum(ctx, w[0]));
        }
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_chain : public test_case {
    const ggml_type wtype;
    const int64_t   n_embd;
    const int64_t   n_tokens;
    const bool      gated_pre;
    const bool      identity_post;

    test_dsv4_hc_chain(ggml_type wtype = GGML_TYPE_Q4_0, int64_t n_embd = 96, int64_t n_tokens = 1,
                       bool gated_pre = true, bool identity_post = true)
        : wtype(wtype), n_embd(n_embd), n_tokens(n_tokens), gated_pre(gated_pre), identity_post(identity_post) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST";
    }

    std::string vars() override {
        return VARS_TO_STR5(wtype, n_embd, n_tokens, gated_pre, identity_post);
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 5e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        constexpr int64_t n_hc    = 4;
        constexpr int64_t n_vocab = 64;

        ggml_tensor * tok_embd   = ggml_new_tensor_2d(ctx, wtype, n_embd, n_vocab);
        ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_tensor * embd       = ggml_get_rows(ctx, tok_embd, inp_tokens);
        ggml_tensor * res_hc     = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, embd, n_embd, 1, n_tokens), n_embd, n_hc, n_tokens, 1);

        for (int l = 0; l < 2; ++l) {
            ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_hc);
            ggml_tensor * xn     = ggml_mul(ctx, ggml_rms_norm(ctx, res_hc, 1e-5f), w_norm);
            ggml_tensor * xn_2d  = ggml_reshape_2d(ctx, xn, n_hc * n_embd, n_tokens);

            ggml_tensor * mixed = nullptr;
            if (gated_pre) {
                ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, wtype, n_hc * n_embd, n_hc * n_embd);
                ggml_tensor * gate   = ggml_mul_mat(ctx, w_gate, xn_2d);
                mixed = ggml_dsv4_hc_pre_gated(ctx, xn, ggml_reshape_3d(ctx, gate, n_embd, n_hc, n_tokens), 1.0f / (float) n_hc);
            } else {
                ggml_tensor * w_pre = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc);
                ggml_tensor * pre_w = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_pre, xn_2d));
                mixed = ggml_dsv4_hc_pre(ctx, xn, pre_w);
            }

            ggml_tensor * w_blk   = ggml_new_tensor_2d(ctx, wtype, n_embd, n_embd);
            ggml_tensor * blk_out = ggml_mul_mat(ctx, w_blk, mixed);

            ggml_tensor * w_post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc);
            ggml_tensor * post_w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w_post, xn_2d), 1.0f / (float) n_hc)), 2.0f);

            ggml_tensor * comb_w = nullptr;
            if (!identity_post) {
                ggml_tensor * w_comb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc * n_hc);
                comb_w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, ggml_mul_mat(ctx, w_comb, xn_2d)), n_hc, n_hc, n_tokens);
            }

            res_hc = ggml_dsv4_hc_post(ctx, blk_out, res_hc, post_w, comb_w);
        }

        ggml_set_name(res_hc, "out");
        return res_hc;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = (int32_t) (i % 64);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else {
                init_tensor_uniform(t, -0.1f, 0.1f);
            }
        }
    }
};

// GGML_OP_SSM_CONV + GGML_OP_ADD (channel-wise bias, optional) + GGML_OP_UNARY(SILU) (fused operation)
struct test_ssm_conv_bias_silu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool fuse_bias;
    const bool reshape; // silu of the output reshaped to [d_inner, n_tokens] (bailingmoe3)
    const bool non_cont;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_BIAS_SILU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        std::string s = VARS_TO_STR5(type, ne_a, ne_b, fuse_bias, non_cont);
        if (reshape) {
            s += "," + VARS_TO_STR1(reshape);
        }
        return s;
    }

    double max_nmse_err() override {
        // the fused kernel rounds the result once, the CPU after each op
        return type != GGML_TYPE_F32 ? 1e-4 : test_case::max_nmse_err();
    }

    test_ssm_conv_bias_silu(ggml_type type, std::array<int64_t, 4> ne_a, std::array<int64_t, 4> ne_b,
            bool fuse_bias, bool reshape = false, bool non_cont = false)
        : type(type), ne_a(ne_a), ne_b(ne_b), fuse_bias(fuse_bias), reshape(reshape), non_cont(non_cont) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (non_cont) {
            ggml_tensor * a_full = ggml_new_tensor_4d(ctx, type, ne_a[0], ne_a[1], 2 * ne_a[2], ne_a[3]);
            ggml_set_name(a_full, "a_full");
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a_full->nb[1], 2 * a_full->nb[2], a_full->nb[2]);
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_tensor * b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_b.data());
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);

        if (fuse_bias) {
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out->ne[0]);
            ggml_set_name(bias, "bias");
            out = ggml_add(ctx, out, bias);
        }

        if (reshape) {
            out = ggml_reshape_2d(ctx, out, out->ne[0], out->ne[1] * out->ne[2]);
        }
        out = ggml_silu(ctx, out);

        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONCAT(conv_state, transpose(x), 0) + optional GGML_OP_CPY(state_out) + GGML_OP_SSM_CONV + optional GGML_OP_UNARY(SILU)
struct test_ssm_conv_concat_fusion : public test_case {
    const ggml_type type;
    const int64_t   d_conv;
    const int64_t   d_inner;
    const int64_t   n_t;
    const int64_t   n_s;
    const bool      use_silu;
    const bool      has_state_cpy;

    ggml_tensor * conv_out_node  = nullptr;
    ggml_tensor * state_out_node = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_CONCAT_FUSION";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR7(type, d_conv, d_inner, n_t, n_s, use_silu, has_state_cpy);
    }

    test_ssm_conv_concat_fusion(ggml_type type, int64_t d_conv, int64_t d_inner, int64_t n_t, int64_t n_s,
                                bool use_silu, bool has_state_cpy)
        : type(type), d_conv(d_conv), d_inner(d_inner), n_t(n_t), n_s(n_s),
          use_silu(use_silu), has_state_cpy(has_state_cpy) {}

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 1e-4 : test_case::max_nmse_err(backend);
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (has_state_cpy && state_out_node) {
            return { conv_out_node, state_out_node };
        }
        return { conv_out_node };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t s_cols = d_conv - 1;

        ggml_tensor * state = ggml_new_tensor_3d(ctx, type, s_cols, d_inner, n_s);
        ggml_set_name(state, "state");

        ggml_tensor * x_raw = ggml_new_tensor_3d(ctx, type, d_inner, n_t, n_s);
        ggml_set_name(x_raw, "x_raw");

        // Feed rms_norm output into concat/ssm_conv so internal activations can be lowered while state stays F32
        ggml_tensor * x = ggml_rms_norm(ctx, x_raw, 1e-5f);
        ggml_set_name(x, "x");

        ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, d_conv, d_inner);
        ggml_set_name(weight, "weight");

        ggml_tensor * conv_x = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0);
        ggml_set_name(conv_x, "conv_x");

        if (has_state_cpy) {
            const int64_t mem_size = n_s + 2;
            const int64_t kv_head  = 1;

            ggml_tensor * last = ggml_view_3d(ctx, conv_x,
                    s_cols, d_inner, n_s,
                    conv_x->nb[1], conv_x->nb[2],
                    ggml_row_size(conv_x->type, n_t));
            ggml_set_name(last, "conv_x_tail");

            ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, s_cols * d_inner, mem_size);
            ggml_set_name(cache, "cache");

            ggml_tensor * cell = ggml_view_2d(ctx, cache,
                    s_cols * d_inner, n_s,
                    cache->nb[1], kv_head * cache->nb[1]);
            ggml_set_name(cell, "cell");

            state_out_node = ggml_cpy(ctx, last, cell);
            ggml_set_name(state_out_node, "state_cpy");
            ggml_build_forward_expand(gf, state_out_node);
        }

        ggml_tensor * out = ggml_ssm_conv(ctx, conv_x, weight);
        ggml_set_name(out, "conv_raw");

        if (use_silu) {
            out = ggml_silu(ctx, out);
            ggml_set_name(out, "conv_silu");
        }

        // Consume conv output via rms_norm so conv output is an internal activation
        conv_out_node = ggml_rms_norm(ctx, out, 1e-5f);
        ggml_set_name(conv_out_node, "out");
        return conv_out_node;
    }
};

struct test_ssm_scan_rollback : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K;

    std::string vars() override {
        return VARS_TO_STR8(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_ROLLBACK";
    }

    bool run_whole_graph() override {
        return true;
    }

    double max_err() override {
        return 1e-6;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            result = std::max(result, (double) fabsf(a[i]));
            result = std::max(result, (double) fabsf(b[i]));
        }
        return result;
    }

    test_ssm_scan_rollback(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 64,
            int64_t n_head  = 16,
            int64_t n_group = 2,
            int64_t n_seq_tokens = 8,
            int64_t n_seqs = 2,
            int64_t K = 3)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);

        ggml_tensor * full = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);

        const int64_t y_elems     = head_dim * n_head * n_seq_tokens * n_seqs;
        const int64_t state_elems = d_state  * head_dim * n_head      * n_seqs;

        ggml_tensor * out = nullptr;
        for (int64_t slot = 0; slot < K; ++slot) {
            const int64_t prefix_tokens = n_seq_tokens - slot;

            ggml_tensor * x_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, x,  head_dim, n_head,  prefix_tokens, n_seqs, x->nb[1],  x->nb[2],  x->nb[3],  0));
            ggml_tensor * dt_prefix = ggml_cont(ctx, ggml_view_3d(ctx, dt, n_head,   prefix_tokens, n_seqs, dt->nb[1], dt->nb[2], 0));
            ggml_tensor * B_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, B,  d_state,  n_group, prefix_tokens, n_seqs, B->nb[1],  B->nb[2],  B->nb[3],  0));
            ggml_tensor * C_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, C,  d_state,  n_group, prefix_tokens, n_seqs, C->nb[1],  C->nb[2],  C->nb[3],  0));

            ggml_tensor * prefix = ggml_ssm_scan(ctx, s, x_prefix, dt_prefix, A, B_prefix, C_prefix, ids, /*K=*/1);

            ggml_tensor * full_state   = ggml_view_1d(ctx, full,   state_elems, (y_elems + slot*state_elems)*ggml_element_size(full));
            ggml_tensor * prefix_state = ggml_view_1d(ctx, prefix, state_elems, (head_dim*n_head*prefix_tokens*n_seqs)*ggml_element_size(prefix));
            ggml_tensor * diff         = ggml_sum(ctx, ggml_sqr(ctx, ggml_sub(ctx, full_state, prefix_state)));

            out = out == nullptr ? diff : ggml_add(ctx, out, diff);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (ggml_is_view_op(t->op)) {
                continue;
            } else if (t->ne[1] == n_head && t->ne[2] == 1) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_SSM_SCAN + GGML_OP_CPY (recurrent cache fusion)
struct test_ssm_scan_cache_fusion : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K; // snapshot slot count (1 = final state only)

    ggml_tensor * cpy_node = nullptr;

    std::string vars() override {
        return VARS_TO_STR8(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K);
    }

    test_ssm_scan_cache_fusion(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 128, int64_t head_dim = 64, int64_t n_head = 16, int64_t n_group = 2,
            int64_t n_seq_tokens = 4, int64_t n_seqs = 1, int64_t K = 4)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t D         = d_state * head_dim * n_head;
        const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

        // more cache rows per slot than seqs and a non-zero first row, so a wrong slot stride or offset shows up
        const int64_t mem_size = n_seqs + 2;
        const int64_t kv_head  = 1;

        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);
        ggml_set_name(A,   "A");
        ggml_set_name(ids, "ids");

        ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);
        ggml_set_name(out, "ssm_out");

        // snapshot tail view [D, n_seqs, n_written]
        ggml_tensor * src = ggml_view_3d(ctx, out,
                D, n_seqs, n_written,
                ggml_row_size(out->type, D),
                ggml_row_size(out->type, D * n_seqs),
                ggml_row_size(out->type, ggml_nelements(x)));

        // recurrent cache view [D, n_seqs, n_written]
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, D, mem_size * n_written);
        ggml_set_name(cache, "cache");
        ggml_tensor * dst = ggml_view_3d(ctx, cache,
                D, n_seqs, n_written,
                cache->nb[1],
                mem_size * cache->nb[1],
                kv_head * cache->nb[1]);

        ggml_tensor * cpy = ggml_cpy(ctx, src, dst);
        ggml_set_name(cpy, "ssm_cache_cpy");
        cpy_node = cpy;

        // read the cpy output so that neither the scan nor the cpy is the graph output (cont, since the cache view is strided)
        ggml_tensor * res = ggml_sum(ctx, ggml_cont(ctx, cpy));
        return res;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_CACHE_FUSION";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { cpy_node }; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "ids") == 0) {
                std::vector<int32_t> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data[i] = i;
                }
                ggml_backend_tensor_set(t, data.data(), 0, t->ne[0] * sizeof(int32_t));
            } else if (strcmp(t->name, "A") == 0) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else if (strcmp(t->name, "cache") == 0) {
                init_tensor_uniform(t, 0.0f, 0.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// the conv state of a recurrent layer, then silu(ssm_conv), with the nodes in the order of the CUDA graph_optimize
// replay: the window columns gathered from the history, the new columns appended and stored back (build_conv_state_replay)
// else:   the state concatenated with the new columns, the last columns stored back (build_conv_state)
struct test_ssm_conv_state_chain : public test_case {
    const int64_t   C, Ts, S;
    const bool      replay;
    const bool      keep; // replay: store the new columns behind the window, else only the last window
    const ggml_type type; // type of x and the conv (F32 with replay), the state is F32
    // check only the stored window, which is exact for every type
    const bool      store_only;

    static constexpr int64_t n_conv = 3;
    static constexpr int64_t n_hist = n_conv + 4;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_STATE_CHAIN";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        std::string s = VARS_TO_STR5(C, Ts, S, replay, keep);
        if (type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type);
        }
        if (store_only) {
            s += "," + VAR_TO_STR(store_only);
        }
        return s;
    }

    double max_nmse_err() override {
        // the fused kernel rounds the result once, the CPU after each op
        return type != GGML_TYPE_F32 && !store_only ? 1e-4 : test_case::max_nmse_err();
    }

    test_ssm_conv_state_chain(int64_t C = 1024, int64_t Ts = 4, int64_t S = 1, bool replay = true, bool keep = true,
            ggml_type type = GGML_TYPE_F32, bool store_only = false)
        : C(C), Ts(Ts), S(S), replay(replay), keep(keep), type(type), store_only(store_only) {}

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != NULL) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // the window of each sequence starts at another column
                std::vector<int32_t> cols(n_conv*S);
                for (int64_t i = 0; i < n_conv*S; ++i) {
                    cols[i] = (int32_t) ((i/n_conv) % (n_hist - n_conv + 1) + i % n_conv);
                }
                ggml_backend_tensor_set(t, cols.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t n_cols = replay ? n_hist : n_conv;

        // the cells of the ubatch start at cell 1
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C*n_cols, S + 2);
        ggml_tensor * x     = ggml_new_tensor_3d(ctx, type, C, Ts, S);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, C);
        ggml_set_name(state, "state");

        ggml_tensor * rows = ggml_view_2d(ctx, state, C*n_cols, S, state->nb[1], state->nb[1]);

        ggml_tensor * conv_x;
        ggml_tensor * st;
        if (replay) {
            ggml_tensor * cols = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_conv, S);
            ggml_tensor * hist = ggml_reshape_3d(ctx, rows, C, n_hist, S);
            ggml_tensor * cat  = ggml_concat(ctx, ggml_get_rows(ctx, hist, cols), x, 1);

            const int64_t n_dst = keep ? n_conv + Ts : n_conv;
            GGML_ASSERT(n_dst <= n_hist);

            ggml_tensor * tail     = ggml_view_3d(ctx, cat, C, n_dst, S, cat->nb[1], cat->nb[2], (n_conv + Ts - n_dst)*cat->nb[1]);
            ggml_tensor * hist_all = ggml_reshape_3d(ctx, state, C, n_hist, S + 2);
            ggml_tensor * hist_dst = ggml_view_3d(ctx, hist_all, C, n_dst, S, hist_all->nb[1], hist_all->nb[2], hist_all->nb[2]);
            st     = ggml_cpy(ctx, tail, hist_dst);
            conv_x = ggml_cont(ctx, ggml_transpose(ctx, cat));
        } else {
            // the transpose before the cast, in the node order of the CUDA graph_optimize
            ggml_tensor * xt = ggml_transpose(ctx, x);
            if (gf) {
                ggml_build_forward_expand(gf, xt);
            }
            // the concat reads the state as the type of x
            ggml_tensor * win = ggml_reshape_3d(ctx, rows, n_conv, C, S);
            if (type != GGML_TYPE_F32) {
                win = ggml_cast(ctx, win, type);
            }
            conv_x = ggml_concat(ctx, win, xt, 0);

            ggml_tensor * last = ggml_view_3d(ctx, conv_x, n_conv, C, S, conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, Ts));
            ggml_tensor * cell = ggml_view_2d(ctx, state, n_conv*C, S, state->nb[1], state->nb[1]);
            st = ggml_cpy(ctx, last, cell);
        }
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }
        verify.push_back(st);

        ggml_tensor * out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_x, w));
        ggml_set_name(out, "out");
        if (!store_only) {
            verify.push_back(out);
        }
        return out;
    }
};

// build_conv_state + GGML_OP_SSM_CONV + silu of one sequence, in the node order of the model: the conv state is
//   GET_ROWS of a cache, concatenated with the transposed new tokens, a CPY stores a window of the concat to each
//   rollback slot, and the convolution reads the concat. Checks the silu output and the whole cache. With n_conv 3 the
//   row holds the states of three convolutions, each a view of the GET_ROWS, and the silu reads a reshape (bailingmoe3).
struct test_ssm_conv_state : public test_case {
    const int64_t nr;       // channels
    const int64_t n_t;      // tokens
    const int64_t K;        // rollback slots, n_rs_seq + 1
    const int32_t src_row;  // the cache row of the start state
    const int64_t kv_head;  // the cell the slots store to
    const int64_t n_conv;   // convolutions of one cache row
    const bool    short_conv; // LFM2: kernel width 3, x = (b*x)^T and gate*conv instead of the silu
    const int64_t d_conv;

    static constexpr int64_t n_cells = 3;

    std::vector<ggml_tensor *> silu;
    ggml_tensor * cache_out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_STATE";
    }

    std::string vars() override {
        std::string v = VARS_TO_STR5(nr, n_t, K, src_row, kv_head);
        if (n_conv > 1) {
            v += "," + VARS_TO_STR1(n_conv);
        }
        if (short_conv) {
            v += "," + VARS_TO_STR1(short_conv);
        }
        return v;
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        std::vector<ggml_tensor *> out = silu;
        out.push_back(cache_out);
        return out;
    }

    test_ssm_conv_state(int64_t nr = 256, int64_t n_t = 1, int64_t K = 1, int32_t src_row = 1, int64_t kv_head = 1,
                        int64_t n_conv = 1, bool short_conv = false)
        : nr(nr), n_t(n_t), K(K), src_row(src_row), kv_head(kv_head), n_conv(n_conv), short_conv(short_conv),
          d_conv(short_conv ? 3 : 4) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t css = (d_conv - 1)*nr;
        const int64_t row = n_conv*css;
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row, n_cells*K);
        ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_name(cache, "cache");
        ggml_set_name(ids,   "ids");

        ggml_tensor * state_row = ggml_get_rows(ctx, cache, ids);
        silu.clear();
        for (int64_t c = 0; c < n_conv; ++c) {
            ggml_tensor * x    = nullptr;
            ggml_tensor * gate = nullptr;
            if (short_conv) {
                // b, c and x of one in projection, as the LFM2 short conv reads them
                ggml_tensor * bcx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3*nr, n_t, 1);
                ggml_format_name(bcx, "bcx%d", (int) c);
                ggml_tensor * b  = ggml_view_3d(ctx, bcx, nr, n_t, 1, bcx->nb[1], bcx->nb[2], 0);
                gate             = ggml_view_3d(ctx, bcx, nr, n_t, 1, bcx->nb[1], bcx->nb[2], nr*sizeof(float));
                ggml_tensor * xx = ggml_view_3d(ctx, bcx, nr, n_t, 1, bcx->nb[1], bcx->nb[2], 2*nr*sizeof(float));
                x = ggml_mul(ctx, b, xx);
            } else {
                x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, n_t, 1);
                ggml_format_name(x, "x%d", (int) c);
            }
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, nr);
            ggml_format_name(w, "w%d", (int) c);

            ggml_tensor * states = n_conv == 1 ? ggml_reshape_3d(ctx, state_row, d_conv - 1, nr, 1) :
                ggml_view_3d(ctx, state_row, d_conv - 1, nr, 1, (d_conv - 1)*sizeof(float), row*sizeof(float), c*css*sizeof(float));
            ggml_tensor * conv_input = ggml_concat(ctx, states, ggml_transpose(ctx, x), 0);

            // slot s holds the window that ends s tokens before the last
            const int64_t n_slots = std::min<int64_t>(n_t, K - 1);
            for (int64_t s = 0; s <= n_slots; ++s) {
                ggml_tensor * win = ggml_view_3d(ctx, conv_input, d_conv - 1, nr, 1, conv_input->nb[1], conv_input->nb[2],
                        ggml_row_size(conv_input->type, n_t - s));
                ggml_tensor * dst = ggml_view_2d(ctx, cache, css, 1, cache->nb[1],
                        (s*n_cells + kv_head)*cache->nb[1] + c*css*sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, win, dst));
            }

            ggml_tensor * conv = ggml_ssm_conv(ctx, conv_input, w);
            if (n_conv > 1) {
                conv = ggml_reshape_2d(ctx, conv, nr, n_t);
            }
            silu.push_back(short_conv ? ggml_mul(ctx, gate, conv) : ggml_silu(ctx, conv));
            ggml_format_name(silu.back(), "silu%d", (int) c);
        }
        // the convolutions after all slot copies, as in the model
        for (ggml_tensor * t : silu) {
            ggml_build_forward_expand(gf, t);
        }

        // the cache after the slot copies
        cache_out = ggml_scale(ctx, cache, 1.0f);
        ggml_set_name(cache_out, "cache_out");
        return cache_out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "ids") == 0) {
                ggml_backend_tensor_set(t, &src_row, 0, sizeof(src_row));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// build_conv_state_replay of one sequence (rs_replay) and the convolution after it: the window is the channels-first
//   history of the cell from column n_rep on (after the kept pending tokens), the new tokens are appended, and the last
//   n_dst columns go back to the history row of kv_head. CUDA runs it in one launch at the CONCAT.
struct test_ssm_conv_replay : public test_case {
    const int64_t nr;      // channels
    const int64_t n_t;     // tokens
    const int64_t n_dst;   // 3 (commit the window) or 3 + n_t (keep the new tokens pending)
    const int32_t n_rep;   // kept pending tokens replayed before the window
    const int32_t src_row; // the cache row the history comes from
    const int64_t kv_head; // the cell the history columns go to

    static constexpr int64_t n_hist  = 3 + 6; // the window and n_rs_seq + 1 = 6 pending columns
    static constexpr int64_t n_cells = 3;

    ggml_tensor * silu      = nullptr;
    ggml_tensor * cache_out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_REPLAY";
    }

    std::string vars() override {
        return VARS_TO_STR6(nr, n_t, n_dst, n_rep, src_row, kv_head);
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { silu, cache_out }; }

    test_ssm_conv_replay(int64_t nr = 2560, int64_t n_t = 1, int64_t n_dst = 3, int32_t n_rep = 0, int32_t src_row = 1,
                         int64_t kv_head = 1)
        : nr(nr), n_t(n_t), n_dst(n_dst), n_rep(n_rep), src_row(src_row), kv_head(kv_head) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cache    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nr*n_hist, n_cells);
        ggml_tensor * ids      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * win_cols = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 1);
        ggml_tensor * x        = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, n_t, 1);
        ggml_tensor * w        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nr);
        ggml_set_name(cache,    "cache");
        ggml_set_name(ids,      "ids");
        ggml_set_name(win_cols, "win_cols");
        ggml_set_name(x,        "x");
        ggml_set_name(w,        "w");

        ggml_tensor * row  = ggml_get_rows(ctx, cache, ids);
        ggml_tensor * hist = ggml_reshape_3d(ctx, row, nr, n_hist, 1);
        ggml_tensor * cols = ggml_concat(ctx, ggml_get_rows(ctx, hist, win_cols), x, 1);

        ggml_tensor * tail     = ggml_view_3d(ctx, cols, nr, n_dst, 1, cols->nb[1], cols->nb[2], (3 + n_t - n_dst)*cols->nb[1]);
        ggml_tensor * hist_all = ggml_reshape_3d(ctx, cache, nr, n_hist, n_cells);
        ggml_tensor * hist_dst = ggml_view_3d(ctx, hist_all, nr, n_dst, 1, hist_all->nb[1], hist_all->nb[2], kv_head*hist_all->nb[2]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, hist_dst));

        silu = ggml_silu(ctx, ggml_ssm_conv(ctx, ggml_cont(ctx, ggml_transpose(ctx, cols)), w));
        ggml_set_name(silu, "silu");
        ggml_build_forward_expand(gf, silu);

        // the cache after the history columns went back
        cache_out = ggml_scale(ctx, cache, 1.0f);
        ggml_set_name(cache_out, "cache_out");
        return cache_out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "ids") == 0) {
                ggml_backend_tensor_set(t, &src_row, 0, sizeof(src_row));
            } else if (strcmp(t->name, "win_cols") == 0) {
                const int32_t c[3] = { n_rep, n_rep + 1, n_rep + 2 };
                ggml_backend_tensor_set(t, c, 0, sizeof(c));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// the gated delta net of a recurrent layer and its inputs (build_recurrent_attn), with the nodes in the order of the
// CUDA graph_optimize: q, k = rms_norm + scale of the conv output, the gate = softplus(alpha + dt)*a, beta = sigmoid
// of its logits, the gdn, then the store of the new state and, with replay rollback, of the inputs
struct test_gdn_prologue : public test_case {
    const int64_t head_count; // k heads
    const int     v_repeat;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    replay;
    const bool    keep;
    const bool    merged; // beta and alpha are the rows of one matmul

    const ggml_type type_conv; // type of the conv output, so of q, k and v
    const int       pend_cell; // >= 0: the pending rows are GET_ROWS of that cell of the caches, as build_rs gathers them

    static constexpr int64_t S      = 128;
    static constexpr int64_t n_pend = 4;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_PROLOGUE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        std::string s = VARS_TO_STR7(head_count, v_repeat, n_seq_tokens, n_seqs, replay, keep, merged);
        if (type_conv != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_conv);
        }
        if (pend_cell >= 0) {
            s += "," + VAR_TO_STR(pend_cell);
        }
        return s;
    }

    test_gdn_prologue(int64_t head_count = 2, int v_repeat = 2, int64_t n_seq_tokens = 4, int64_t n_seqs = 1, bool replay = true, bool keep = true, bool merged = false,
            ggml_type type_conv = GGML_TYPE_F32, int pend_cell = -1)
        : head_count(head_count), v_repeat(v_repeat), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), replay(replay), keep(keep), merged(merged), type_conv(type_conv),
          pend_cell(pend_cell) {
        GGML_ASSERT(pend_cell < 0 || (replay && n_seqs == 1));
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t T   = n_seq_tokens;
        const float   eps = 1e-6f;

        ggml_tensor * conv  = ggml_new_tensor_3d(ctx, type_conv, (2*H_k + H)*S, T, n_seqs);
        ggml_tensor * ba    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*H, T*n_seqs);
        ggml_tensor * am    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * bm    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_pend,   n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H,   n_pend,   n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   2*n_pend, n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        // the caches, the cells of the ubatch start at cell 1
        ggml_tensor * cs    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*S*H,        n_seqs + 1);
        ggml_tensor * spk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H_k*n_pend, n_seqs + 1);
        ggml_tensor * spv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H*n_pend,   n_seqs + 1);
        ggml_tensor * spgb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H*2*n_pend,   n_seqs + 1);
        ggml_set_name(a,     "a");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");
        ggml_set_name(cs,    "cache_s");
        ggml_set_name(spk,   "cache_pk");
        ggml_set_name(spv,   "cache_pv");
        ggml_set_name(spgb,  "cache_pgb");

        // the pending rows of the cell pend_cell, which the stores below write when it is 1: GET_ROWS, a view of the rows of
        //   the ubatch, the cpy of the extra states (no rows here), as build_rs with gathered
        if (pend_cell >= 0) {
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(ids, "pend_ids");
            const auto gather = [&](ggml_tensor * cache, const ggml_tensor * like) {
                ggml_tensor * all = ggml_get_rows(ctx, cache, ids);
                ggml_tensor * ext = ggml_cpy(ctx, ggml_view_2d(ctx, all, all->ne[0], 0, all->nb[1], n_seqs*all->nb[1]),
                                                  ggml_view_2d(ctx, cache, cache->ne[0], 0, cache->nb[1], (1 + n_seqs)*cache->nb[1]));
                if (gf) {
                    ggml_build_forward_expand(gf, ext);
                }
                return ggml_reshape_4d(ctx, ggml_view_2d(ctx, all, all->ne[0], n_seqs, all->nb[1], 0), like->ne[0], like->ne[1], like->ne[2], n_seqs);
            };
            pk  = gather(spk,  pk);
            pv  = gather(spv,  pv);
            pgb = gather(spgb, pgb);
        }

        const size_t row = ggml_row_size(conv->type, S);

        ggml_tensor * q_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], 0);
        ggml_tensor * k_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], H_k*row);
        ggml_tensor * v     = ggml_view_4d(ctx, conv, S, H,   T, n_seqs, row, conv->nb[1], conv->nb[2], 2*H_k*row);

        ggml_tensor * alpha;
        ggml_tensor * beta;
        if (merged) {
            beta  = ggml_view_4d(ctx, ba, 1, H, T, n_seqs, ggml_element_size(ba), ba->nb[1], ba->nb[1]*T, 0);
            alpha = ggml_view_3d(ctx, ba, H, T, n_seqs, ba->nb[1], ba->nb[1]*T, ggml_row_size(ba->type, H));
        } else {
            beta  = ggml_reshape_4d(ctx, bm, 1, H, T, n_seqs);
            alpha = ggml_reshape_3d(ctx, am, H, T, n_seqs);
        }

        ggml_tensor * state = ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]);
        state = ggml_reshape_4d(ctx, state, S, S, H, n_seqs);

        ggml_tensor * q = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * k = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        g = ggml_reshape_4d(ctx, g, 1, H, T, n_seqs);
        ggml_tensor * b = ggml_sigmoid(ctx, beta);
        if (gf) {
            for (ggml_tensor * t : { q_raw, k_raw, v, alpha, beta, state, q, k, g, b }) {
                ggml_build_forward_expand(gf, t);
            }
        }

        ggml_tensor * out = replay
            ? ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, pk, pv, pgb, n_rep, keep)
            : ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, nullptr, nullptr, nullptr, nullptr, false);

        const auto add_store = [&](ggml_tensor * src, ggml_tensor * dst) {
            ggml_tensor * st = ggml_cpy(ctx, src, dst);
            if (gf) {
                ggml_build_forward_expand(gf, st);
            }
            verify.push_back(st);
        };

        add_store(ggml_view_2d(ctx, out, S*S*H, n_seqs, ggml_row_size(out->type, S*S*H), ggml_row_size(out->type, S*H*T*n_seqs)),
                  ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]));

        const int64_t n_st = std::min(T, n_pend);
        const auto store = [&](ggml_tensor * x, ggml_tensor * cache, int64_t n_slots, int64_t t0) {
            ggml_tensor * c = ggml_reshape_4d(ctx, cache, x->ne[0], x->ne[1], n_slots, n_seqs + 1);
            add_store(ggml_view_4d(ctx, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0),
                      ggml_view_4d(ctx, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3], c->nb[3] + t0*c->nb[2]));
        };
        if (replay) {
            store(k, spk,  n_pend,   0);
            store(v, spv,  n_pend,   0);
            store(g, spgb, 2*n_pend, 0);
            store(b, spgb, 2*n_pend, n_pend);
        }

        ggml_tensor * attn = ggml_view_4d(ctx, out, S, H, T, n_seqs, ggml_row_size(out->type, S), ggml_row_size(out->type, S*H), ggml_row_size(out->type, S*H*T), 0);
        attn = ggml_dup(ctx, attn);
        ggml_set_name(attn, "attn");
        verify.push_back(attn);
        return attn;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t H = head_count * v_repeat;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != nullptr) {
                continue;
            }
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -2.0f, -0.1f);
            } else if (strcmp(t->name, "cache_s") == 0) {
                init_tensor_uniform(t, -0.1f, 0.1f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = std::uniform_int_distribution<int32_t>(1, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "pend_ids") == 0) {
                const int32_t cell = pend_cell;
                ggml_backend_tensor_set(t, &cell, 0, sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0 || strcmp(t->name, "cache_pk") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_gb") == 0 || strcmp(t->name, "cache_pgb") == 0) {
                // the gates < 0, then the betas in [0, 1]
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                    data[i] = (i/H) % (2*n_pend) < n_pend ? -2.0f*u(rng) - 1e-4f : u(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET + GGML_OP_CPY (recurrent cache fusion)
struct test_gated_delta_net_cache_fusion : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool gather; // the state is GET_ROWS of a cache, as build_rs makes it
    const bool l2_rms; // q and k normalized as build_gdn_l2_norm does (rms_norm + scale), which CUDA folds in
    const bool replay; // the op first replays pending tokens, keep as build_recurrent_attn_replay sets it
    const bool    kda;
    const int64_t n_slots; // >0: use GET_ROWS(state_cache, s_copy) with non-zero slot index

    ggml_tensor * cpy_node      = nullptr;
    ggml_tensor * attn_out_node = nullptr;

    static constexpr int64_t n_cells = 3;
    static constexpr int64_t n_pend  = 4;

    std::string vars() override {
        std::string s = VARS_TO_STR6(type, head_count, head_size, n_seq_tokens, n_seqs, gather);
        if (l2_rms) {
            s += "," + VARS_TO_STR1(l2_rms);
        }
        if (replay) {
            s += "," + VARS_TO_STR1(replay);
        }
        if (kda) {
            s += "," + VAR_TO_STR(kda);
        }
        if (n_slots > 0) {
            s += "," + VAR_TO_STR(n_slots);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 64) {
            return 2e-2;
        }
        return is_htp_backend(backend) ? 1e-4 : test_case::max_nmse_err(backend);
    }

    test_gated_delta_net_cache_fusion(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 2, int64_t n_seqs = 1,
            bool gather = false, bool l2_rms = false, bool replay = false, bool kda = false, int64_t n_slots = 0)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          gather(gather), l2_rms(l2_rms), replay(replay), kda(kda), n_slots(n_slots) {
        GGML_ASSERT(!gather || n_slots == 0);
    }

    // the chunked prefill of CUDA rounds its tensor core operands to f16
    double max_nmse_err() override {
        return head_size == 128 && n_seq_tokens >= 128 ? 1e-6 : 1e-7;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S_v = head_size;
        const int64_t H_v = head_count;
        const int64_t H_k = head_count;
        const int64_t D   = S_v * S_v * H_v;

        ggml_tensor * q = ggml_new_tensor_4d(ctx, type, head_size, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type, head_size, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type, head_size, H_v, n_seq_tokens, n_seqs);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");

        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, H_v, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, H_v, n_seq_tokens, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");

        ggml_tensor * state = nullptr;
        if (gather) {
            ggml_tensor * states = ggml_new_tensor_2d(ctx, type, D, n_cells);
            ggml_tensor * ids    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(states, "states");
            ggml_set_name(ids,    "ids");
            state = ggml_reshape_4d(ctx, ggml_get_rows(ctx, states, ids), head_size, head_size, H_v, n_seqs);
        } else if (n_slots > 0) {
            ggml_tensor * state_cache = ggml_new_tensor_2d(ctx, type, D, n_slots);
            ggml_tensor * s_copy      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(state_cache, "state_cache");
            ggml_set_name(s_copy,      "s_copy");
            ggml_tensor * states_all  = ggml_get_rows(ctx, state_cache, s_copy);
            ggml_tensor * states_view = ggml_view_2d(ctx, states_all, D, n_seqs, states_all->nb[1], 0);
            state = ggml_reshape_4d(ctx, states_view, head_size, head_size, H_v, n_seqs);
            ggml_set_name(state, "state");
        } else {
            state = ggml_new_tensor_4d(ctx, type, head_size, head_size, H_v, n_seqs);
            ggml_set_name(state, "state");
        }

        if (l2_rms) {
            const float n = head_size;
            q = ggml_scale(ctx, ggml_rms_norm(ctx, q, 1e-6f/n), 1.0f/sqrtf(n));
            k = ggml_scale(ctx, ggml_rms_norm(ctx, k, 1e-6f/n), 1.0f/sqrtf(n));
        } else {
            q = ggml_l2_norm(ctx, q, 1e-6f);
            k = ggml_l2_norm(ctx, k, 1e-6f);
        }

        // replay: the pending tokens of the cells, as build_recurrent_attn_replay gathers them
        ggml_tensor * pk    = nullptr;
        ggml_tensor * pv    = nullptr;
        ggml_tensor * pgb   = nullptr;
        ggml_tensor * n_rep = nullptr;
        bool          keep  = false;
        if (replay) {
            pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, H_k, n_pend,   n_seqs);
            pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, H_v, n_pend,   n_seqs);
            pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,         H_v, 2*n_pend, n_seqs);
            n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(pk,    "pend_k");
            ggml_set_name(pv,    "pend_v");
            ggml_set_name(pgb,   "pend_gb");
            ggml_set_name(n_rep, "n_rep");
            keep = n_seq_tokens >= 2 && n_seq_tokens <= n_pend;
        }

        ggml_tensor * gdn_out = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pk, pv, pgb, n_rep, keep);
        ggml_set_name(gdn_out, "gdn_out");

        // attn scores view (first part of the gdn output)
        ggml_tensor * attn = ggml_view_4d(ctx, gdn_out,
                S_v, H_v, n_seq_tokens, n_seqs,
                ggml_row_size(gdn_out->type, S_v),
                ggml_row_size(gdn_out->type, S_v * H_v),
                ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens), 0);
        ggml_set_name(attn, "attn");

        // state tail view [D, n_seqs]
        const int64_t attn_score_elems = S_v * H_v * n_seq_tokens * n_seqs;
        ggml_tensor * src = ggml_view_2d(ctx, gdn_out,
                D, n_seqs,
                ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, attn_score_elems));

        // recurrent cache view [D, n_seqs]
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, D, n_seqs);
        ggml_set_name(cache, "cache");
        ggml_tensor * dst = ggml_view_2d(ctx, cache,
                D, n_seqs,
                ggml_row_size(cache->type, D), 0);

        ggml_tensor * cpy = ggml_cpy(ctx, src, dst);
        ggml_set_name(cpy, "gdn_cache_cpy");
        cpy_node = cpy;

        if (replay) {
            // the scores of the new tokens after the replay, read after the cpy as the model reads them
            attn_out_node = ggml_cont(ctx, attn);
            ggml_set_name(attn_out_node, "attn_cont");
            return ggml_add(ctx, ggml_sum(ctx, cpy), ggml_sum(ctx, attn_out_node));
        }

        ggml_tensor * attn_out = ggml_dup(ctx, attn);
        ggml_set_name(attn_out, "attn_out");
        ggml_set_output(attn_out);
        attn_out_node = attn_out;

        // read both cpy and attn_out so that cpy immediately follows gdn_out and attn view is live
        ggml_tensor * out = ggml_add(ctx, ggml_sum(ctx, cpy), ggml_sum(ctx, attn_out));
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GATED_DELTA_NET_CACHE_FUSION";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { cpy_node, attn_out_node }; }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        const uint64_t S_v = head_size;
        const uint64_t H_v = head_count;
        const uint64_t T   = n_seq_tokens;
        const uint64_t B   = n_seqs;
        return (4ull*S_v + 2ull*S_v*S_v) * H_v * T * B;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "ids") == 0) {
                // a cell other than 0, distinct per sequence
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = (int32_t) ((i + 1) % n_cells);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "n_rep") == 0) {
                // a few kept tokens, a different count per sequence
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = (int32_t) ((n_pend - 1 + (int64_t) i) % (n_pend + 1));
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::mt19937 rng(0x6d4f);
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/head_size; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < head_size; ++j) { data[i*head_size + j] = u(rng); n2 += data[i*head_size + j]*data[i*head_size + j]; }
                    for (int64_t j = 0; j < head_size; ++j) { data[i*head_size + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_v") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // [1, H_v, 2*n_pend, n_seqs]: the gates (< 0) of the pending tokens, then their betas in [0, 1]
                std::vector<float> data(ggml_nelements(t));
                std::mt19937 rng(0x6d50);
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                    const int64_t r = (i / t->ne[1]) % (2*n_pend);
                    data[i] = r < n_pend ? -20.0f*u(rng) - 1e-4f : u(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "s_copy") == 0) {
                std::vector<int32_t> ids(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    ids[i] = (int32_t) ((2 + i) % n_slots);
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ids.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "cache") == 0) {
                init_tensor_uniform(t, 0.0f, 0.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// RWKV7 output preparation: per-head norm, affine transform, RKV correction,
// and optional gate. CUDA fuses this graph without adding a public ggml op.
struct test_rwkv7_output : public test_case {
    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_tokens;
    const bool    gate;
    const bool    broadcast_affine;
    const bool    internal_norm_weight;

    test_rwkv7_output(int64_t head_count,
                      int64_t head_size,
                      int64_t n_tokens,
                      bool    gate,
                      bool    broadcast_affine     = false,
                      bool    internal_norm_weight = false) :
        head_count(head_count),
        head_size(head_size),
        n_tokens(n_tokens),
        gate(gate),
        broadcast_affine(broadcast_affine),
        internal_norm_weight(internal_norm_weight) {
        GGML_ASSERT(!broadcast_affine || (n_tokens % 2 == 0 && head_count * head_size % 2 == 0));
        GGML_ASSERT(!internal_norm_weight || (head_count == 1 && n_tokens == 1));
    }

    std::string vars() override {
        return VARS_TO_STR6(head_count, head_size, n_tokens, gate, broadcast_affine, internal_norm_weight);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RWKV7_OUTPUT";
    }

    bool run_whole_graph() override { return true; }

    // time_mix_ln, time_mix_ln_b and time_mix_r_k are model weights in the real
    // graph. Allocating them in the weight context keeps the reshape of r_k a
    // view of a constant tensor, which is what ggml_can_fuse_subgraph requires
    // before the CUDA backend will elide the intermediate nodes.
    bool use_weight_context() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_ASSERT(ctx_weights);

        const int64_t C   = head_count * head_size;
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, head_count, n_tokens);
        ggml_tensor * k   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, head_count, n_tokens);
        ggml_tensor * r   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, head_count, n_tokens);
        ggml_tensor * r_k = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, C);
        ggml_tensor * v   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, head_count, n_tokens);

        ggml_tensor * cur         = ggml_norm(ctx, x, 64e-5f);
        ggml_tensor * norm_weight = internal_norm_weight ?
                                        cur :
                                        (broadcast_affine ? ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, C / 2, 2) :
                                                            ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, C));
        ggml_tensor * norm_bias   = broadcast_affine ? ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, C / 2, 2) :
                                                       ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, C);
        cur                       = ggml_reshape_2d(ctx, cur, C, n_tokens);
        cur                       = ggml_add(ctx, ggml_mul(ctx, cur, norm_weight), norm_bias);

        ggml_tensor * rk =
            ggml_sum_rows(ctx, ggml_mul(ctx, ggml_mul(ctx, k, r), ggml_reshape_2d(ctx, r_k, head_size, head_count)));
        cur = ggml_add(ctx, cur, ggml_reshape_2d(ctx, ggml_mul(ctx, v, rk), C, n_tokens));

        if (gate) {
            ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, n_tokens);
            cur             = ggml_mul(ctx, cur, g);
        }
        return cur;
    }
};

// The gate and up projections of an expert FFN, two MUL_MAT_ID of the same activations and ids, then the activations
// written in place and read by a third: a backend that keeps the expert lists and the quantized activations of the
// first for the second must not keep them past the write
struct test_mul_mat_id_shared_src1 : public test_case {
    const ggml_type type_a;
    const int n_mats;
    const int n_used;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_SHARED_SRC1";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR6(type_a, n_mats, n_used, m, n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_id_shared_src1(ggml_type type_a = GGML_TYPE_Q8_0, int n_mats = 16, int n_used = 4, int64_t m = 64,
                                int64_t n = 256, int64_t k = 256)
        : type_a(type_a), n_mats(n_mats), n_used(n_used), m(m), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * as[3];
        for (ggml_tensor *& a : as) {
            a = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        }
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);

        ggml_tensor * b0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n);
        ggml_tensor * b  = ggml_scale(ctx, b0, 1.0f);

        ggml_tensor * gate = ggml_mul_mat_id(ctx, as[0], b, ids);
        ggml_tensor * up   = ggml_mul_mat_id(ctx, as[1], b, ids);
        ggml_tensor * bs   = ggml_scale_inplace(ctx, b, 0.5f);
        ggml_tensor * last = ggml_mul_mat_id(ctx, as[2], bs, ids);

        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, gate, up), last);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats);
    }
};

// a MUL_MAT of an input and a MUL_MAT_ID of the same rows reshaped to [k, 1, n] (a shared expert and the routed experts
//   of one norm): the q8_1 copy of the first serves the second, also at several tokens
struct test_mul_mat_id_shared_rows : public test_case {
    const ggml_type type_a;
    const int64_t n;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_SHARED_ROWS";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(type_a, n);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_id_shared_rows(ggml_type type_a = GGML_TYPE_Q8_0, int64_t n = 4) : type_a(type_a), n(n) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int n_mats = 16, n_used = 4;
        const int64_t m = 64, k = 512;
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        ggml_tensor * b0  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * b   = ggml_scale(ctx, b0, 1.0f);
        ggml_tensor * sh  = ggml_mul_mat(ctx, w, b);
        ggml_tensor * moe = ggml_mul_mat_id(ctx, as, ggml_reshape_3d(ctx, b, k, 1, n), ids);
        ggml_tensor * out = ggml_add(ctx, moe, ggml_reshape_3d(ctx, sh, m, 1, n));
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, 16);
    }
};

// GGML_OP_MUL_MAT_ID + GGML_OP_ADD or GGML_OP_MUL
struct test_mul_mat_id_fusion : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const uint32_t o; // number of outputs
    const bool mul;
    const bool skip; // set some ids to a negative value

    std::string vars() override {
        return VARS_TO_STR11(type_a, type_b, n_mats, n_used, b, m, n, k, o, mul, skip);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id_fusion(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32, uint32_t o = 1, bool mul = false, bool skip = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), o(o), mul(mul), skip(skip) {
            GGML_ASSERT(n_used <= n_mats);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        auto build_mul_mat_id = [&](ggml_tensor * a) {
            ggml_tensor * s = ggml_needs_scale(type_a) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats) : nullptr;
            return ggml_mul_mat_id_ext(ctx, a, b, ids, s, nullptr);
        };

        ggml_tensor * out = build_mul_mat_id(as);
        ggml_set_name(out, "out");

        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * a2 = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
            ggml_tensor * out2 = build_mul_mat_id(a2);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        if (mul) {
            std::array<int64_t, 4> ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ne[0] = 1;
            ggml_tensor * m = ggml_new_tensor(ctx, out->type, 4, ne.data());
            out = ggml_mul(ctx, out, m);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_FUSION";
    }
};

struct test_mul_mat_id_shared : public test_case {
    const ggml_type type;
    const int64_t n;
    const bool skip; // set some ids to a negative value
    const ggml_type type_dst;
    ggml_tensor * routed = nullptr;
    ggml_tensor * shared = nullptr;

    test_mul_mat_id_shared(ggml_type type, int64_t n, bool skip = false, ggml_type type_dst = GGML_TYPE_F32) :
        type(type), n(n), skip(skip), type_dst(type_dst) {}

    std::string vars() override {
        std::string s = VARS_TO_STR3(type, n, skip);
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_ID_SHARED"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { routed, shared }; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, n);
        ggml_tensor * input_ids = ggml_reshape_3d(ctx, input, 512, 1, n);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, n);
        ggml_set_name(ids, "ids");
        ggml_tensor * up = ggml_new_tensor_3d(ctx, type, 512, 128, 8);
        ggml_tensor * gate = ggml_new_tensor_3d(ctx, type, 512, 128, 8);
        ggml_tensor * shared_up = ggml_new_tensor_2d(ctx, type, 512, 128);
        ggml_tensor * shared_gate = ggml_new_tensor_2d(ctx, type, 512, 128);
        ggml_set_compute_type(ctx, type_dst);
        routed = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate, input_ids, ids), ggml_mul_mat_id(ctx, up, input_ids, ids));
        shared = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, shared_gate, input), ggml_mul_mat(ctx, shared_up, input));
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        return ggml_add(ctx, routed, ggml_reshape_3d(ctx, shared, 128, 1, n));
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, 8, skip);
    }
};

// MUL_MATs on one src1 as consecutive nodes, which a backend can run as one grouped mat-vec
struct test_mul_mat_group : public test_case {
    // weight rows of each MUL_MAT: the odd ones end in a partial block where a block has more than one row
    static constexpr int64_t rows[] = { 96, 33, 64, 64, 160, 7, 256, 65, 96, 33 };

    const std::vector<ggml_type> types; // weight type of each MUL_MAT
    const int64_t     k;
    const int64_t     n;
    const bool        other_src1; // the last MUL_MAT reads another src1
    const bool        view_mid;   // the middle MUL_MAT reads a view of a wider weight, so its row stride differs from the others
    const std::string tail;       // "swiglu": the last two feed a SWIGLU (gate/up fusion), "bias": the last one feeds a bias ADD (bias fusion)
    std::vector<ggml_tensor *> outs;

    test_mul_mat_group(std::vector<ggml_type> types, int64_t k, int64_t n, bool other_src1 = false, bool view_mid = false, std::string tail = "none")
        : types(std::move(types)), k(k), n(n), other_src1(other_src1), view_mid(view_mid), tail(std::move(tail)) {
        GGML_ASSERT(this->types.size() >= 2 && this->types.size() <= std::size(rows));
        GGML_ASSERT(!view_mid || (this->types.size() >= 3 && !other_src1));
    }

    std::string vars() override {
        std::string ts;
        for (size_t i = 0; i < types.size(); ++i) {
            ts += (i > 0 ? "," : "") + std::string(ggml_type_name(types[i]));
        }
        return "types=[" + ts + "]," + VARS_TO_STR5(k, n, other_src1, view_mid, tail);
    }

    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_GROUP"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(x, "x");

        const size_t nm = types.size();
        ggml_tensor * w_view = nullptr;
        if (view_mid) {
            ggml_tensor * wide = ggml_new_tensor_2d(ctx, types[nm/2], k + ggml_blck_size(types[nm/2]), rows[nm/2]);
            w_view = ggml_view_2d(ctx, wide, k, rows[nm/2], wide->nb[1], 0);
            // the VIEW node goes first so that the MUL_MATs stay consecutive nodes
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, w_view);
            }
        }
        outs.clear();
        for (size_t i = 0; i < nm; ++i) {
            ggml_tensor * src1 = other_src1 && i == nm - 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n) : x;
            ggml_tensor * w    = w_view && i == nm/2 ? w_view : ggml_new_tensor_2d(ctx, types[i], k, rows[i]);
            outs.push_back(ggml_mul_mat(ctx, w, src1));
            // expanded one at a time so that the MUL_MATs are consecutive nodes
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, outs.back());
            }
        }

        if (tail == "swiglu") {
            ggml_tensor * out = ggml_swiglu_split(ctx, outs[nm - 2], outs[nm - 1]);
            outs.resize(nm - 2);
            outs.push_back(out);
        } else if (tail == "bias") {
            outs.back() = ggml_add(ctx, outs.back(), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows[nm - 1], n));
        }
        return outs.back();
    }
};

// top_k over rows like log-probabilities: distinct negative values, fewer
// than k +inf (none for k = 1, so the expected indices are unique) and many
// -inf (masked tokens)
struct test_top_k_inf : public test_top_k {
    // lives in fusion.cpp, unlike its base test
    test_group group(ggml_tensor *) override { return TEST_GROUP_FUSION; }

    test_top_k_inf(std::array<int64_t, 4> ne, int k)
        : test_top_k(GGML_TYPE_F32, ne, k, false) {}

    std::string vars() override {
        return test_top_k::vars() + ",inf=1";
    }

    // compare only the output: the input holds infinities, which err() would
    // read as indices
    bool run_whole_graph() override { return true; }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<float> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data[i] = -1.0f - i;
                }
                std::shuffle(data.begin(), data.end(), rng);
                const int n_pinf = k / 2;
                for (int i = 0; i < t->ne[0]; i++) {
                    if (i < n_pinf) {
                        data[i] = INFINITY;
                    } else if (i % 3 == 0) {
                        data[i] = -INFINITY;
                    }
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
            }
        }
    }
};

// MoE router pattern: MUL_MAT[prec=F32] -> SOFT_MAX -> ARGSORT -> VIEW
struct test_moe_router_prec_f32 : public test_case {
    const int64_t k_dim;
    const int64_t n_exp;
    const int64_t n_tok;
    const int64_t top_k;

    test_moe_router_prec_f32(int64_t k_dim = 128, int64_t n_exp = 64, int64_t n_tok = 4, int64_t top_k = 8)
        : k_dim(k_dim), n_exp(n_exp), n_tok(n_tok), top_k(top_k) {}

    std::string vars() override {
        return VARS_TO_STR4(k_dim, n_exp, n_tok, top_k);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ARGSORT";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_exp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_tok);
        ggml_set_name(w, "gate_inp_w");
        ggml_set_name(x, "ffn_norm");

        ggml_tensor * logits = ggml_mul_mat(ctx, w, x);
        ggml_prec_set_acc(logits, GGML_PREC_F32);
        ggml_set_name(logits, "router_logits");

        ggml_tensor * probs = ggml_soft_max(ctx, logits);
        ggml_set_name(probs, "router_probs");

        ggml_tensor * sorted = ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC);
        ggml_set_name(sorted, "router_sorted");

        ggml_tensor * top = ggml_view_2d(ctx, sorted, top_k, n_tok, sorted->nb[1], 0);
        ggml_tensor * out = ggml_cont(ctx, top);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "gate_inp_w") == 0) {
                std::vector<float> data(k_dim * n_exp, 0.0f);
                for (int64_t r = 0; r < n_exp; ++r) {
                    data[r * k_dim + (r % k_dim)] = 1.0f + 0.03125f * (float) (r + 1);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (strcmp(t->name, "ffn_norm") == 0) {
                std::vector<float> data(k_dim * n_tok);
                for (int64_t tok = 0; tok < n_tok; ++tok) {
                    for (int64_t c = 0; c < k_dim; ++c) {
                        data[tok * k_dim + c] = 1.0f + 0.015625f * (float) ((c + tok * 7) % k_dim);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t), 0);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t);
            }
        }
    }
};

// Two-block pre-norm FFN residual chain: rms_norm -> mul -> mul_mat -> silu -> mul_mat -> add
struct test_ffn_residual_fusion : public test_case {
    const ggml_type wtype;
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t n_tok;

    test_ffn_residual_fusion(ggml_type wtype = GGML_TYPE_Q4_0, int64_t n_embd = 128, int64_t n_ff = 256, int64_t n_tok = 4)
        : wtype(wtype), n_embd(n_embd), n_ff(n_ff), n_tok(n_tok) {}

    std::string vars() override {
        return VARS_TO_STR4(wtype, n_embd, n_ff, n_tok);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 5e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * nw0  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_tensor * wu0  = ggml_new_tensor_2d(ctx, wtype, n_embd, n_ff);
        ggml_tensor * wd0  = ggml_new_tensor_2d(ctx, wtype, n_ff, n_embd);
        ggml_tensor * nw1  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_tensor * wu1  = ggml_new_tensor_2d(ctx, wtype, n_embd, n_embd);

        ggml_tensor * cur0 = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-5f), nw0);
        cur0 = ggml_silu(ctx, ggml_mul_mat(ctx, wu0, cur0));
        cur0 = ggml_mul_mat(ctx, wd0, cur0);
        ggml_tensor * res0 = ggml_add(ctx, cur0, inpL);

        ggml_tensor * cur1 = ggml_mul(ctx, ggml_rms_norm(ctx, res0, 1e-5f), nw1);
        cur1 = ggml_mul_mat(ctx, wu1, cur1);
        ggml_tensor * out = ggml_add(ctx, cur1, res0);
        ggml_set_name(out, "out");
        return out;
    }
};

// qwen4exp QSA indexer top-k fusion: expand per-block scores to cells, add the f16 mask, top-k.
struct test_topk_qsa : public test_case {
    const int64_t n_blocks;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const int     width;
    ggml_tensor * out {};

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_QSA";
    }

    std::string vars() override {
        return VARS_TO_STR6(n_blocks, n_kv, n_tps, n_stream, width, tied);
    }

    const bool tied;
    test_topk_qsa(int64_t n_blocks = 512, int64_t n_kv = 2048, int64_t n_tps = 2, int64_t n_stream = 1, int width = 1500, bool tied = false)
        : n_blocks(n_blocks), n_kv(n_kv), n_tps(n_tps), n_stream(n_stream), width(width), tied(tied) {}

    double max_err() override { return 0.0; }
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, n_stream);
        ggml_set_name(score, "score");
        ggml_tensor * cell_blk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_stream);
        ggml_set_name(cell_blk, "cell_blk");
        ggml_tensor * kq_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv, n_tps, n_stream);
        ggml_set_name(kq_mask, "kq_mask");

        ggml_tensor * a = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
        ggml_tensor * e = ggml_get_rows(ctx, a, cell_blk);
        e = ggml_cont(ctx, ggml_permute(ctx, e, 1, 0, 2, 3));
        ggml_tensor * m = ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        e = ggml_add(ctx, e, ggml_reshape_3d(ctx, m, n_kv, n_tps, n_stream));
        out = ggml_top_k(ctx, e, width);
        ggml_set_name(out, "out");
        return out;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { out }; }

    // distinct mask ramp + small scores keep every cell value unique, so no top-k ties
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) { data[i] = tied ? (int32_t) ((i % n_kv) * n_blocks / n_kv) : rand() % n_blocks; }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    for (int64_t i = 0; i < n_kv; i++) {
                        data[r * n_kv + i] = ggml_fp32_to_fp16(tied ? 0.0f : (float) i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t, 0.0f, 0.5f);
            }
        }
    }

    // top-k output order is unspecified; compare as a set of indices
    double err(const float * a, const float * b, size_t n) override {
        std::vector<int32_t> ia(n), ib(n);
        double diff = 0.0;
        for (size_t i = 0; i < n; i++) {
            ia[i] = (int32_t) a[i];
            ib[i] = (int32_t) b[i];
            diff += std::fabs(a[i] - ia[i]) + std::fabs(b[i] - ib[i]);
        }
        return diff + jdst(ia.data(), ib.data(), n);
    }
};

enum MoeGatingFunc {
    GATING_FUNC_SOFTMAX,
    GATING_FUNC_SIGMOID,
    GATING_FUNC_SOFTMAX_WEIGHT,
    GATING_FUNC_SQRT_SOFTPLUS,
};

struct test_topk_moe : public test_case {
    const std::array<int64_t, 4> ne;
    const int n_expert_used;
    const bool with_norm;
    const bool bias_probs;
    const MoeGatingFunc gating_func;
    const float scale_w;
    const int n_groups;     // grouped routing (DeepSeek-V3) when > 1
    const int n_group_used;
    ggml_tensor * logits {};
    ggml_tensor * exp_probs_b {};
    const bool norm_bias;
    ggml_tensor * weights {};
    ggml_tensor * selected_experts {};

    test_topk_moe(std::array<int64_t, 4> ne              = { 10, 5, 1, 1 },
                  int                    n_expert_used   = 1,
                  bool                   with_norm       = false,
                  bool                   bias_probs      = false,
                  MoeGatingFunc          gating_func     = GATING_FUNC_SOFTMAX,
                  float                  scale_w         = 0.0f,
                  int                    n_groups        = 1,
                  int                    n_group_used    = 1,
                  bool                   norm_bias       = false) :
        ne(ne),
        n_expert_used(n_expert_used),
        with_norm(with_norm),
        bias_probs(bias_probs),
        gating_func(gating_func),
        scale_w(scale_w),
        n_groups(n_groups),
        n_group_used(n_group_used),
        norm_bias(norm_bias) {
        GGML_ASSERT(n_expert_used <= ne[0]);
        GGML_ASSERT(ne[0] % n_groups == 0 && n_group_used <= n_groups);
        GGML_ASSERT(!norm_bias || with_norm);
    }

    std::string vars() override {
        std::string s = VARS_TO_STR6(ne, n_expert_used, with_norm, bias_probs, gating_func, scale_w);
        if (norm_bias) {
            s += "," + VARS_TO_STR1(norm_bias);
        }
        if (n_groups > 1) {
            s += "," + VARS_TO_STR2(n_groups, n_group_used);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_MOE";
    }

    bool run_whole_graph() override { return true; }

    // the selection scores (probs plus bias) of a row are a random permutation of a grid, and the experts of
    // the n_group_used best groups move up by half a step, so every expert and group decision is one step
    // apart; the logits are the inverse of the gating function at these scores
    void initialize_tensors(ggml_context * ctx) override {
        const int  n_expert        = ne[0];
        const int  n_exp_per_group = n_expert / n_groups;
        const bool softmax         = gating_func == GATING_FUNC_SOFTMAX;

        // softmax probs sum to one, so its grid step and bias scale with 1/n_expert
        const double step = softmax ? 1.0 / ((double) n_expert * n_expert) : 0.5 / n_expert;
        const double bmax = softmax ? 0.125 / n_expert : 0.2;

        std::default_random_engine             rng(std::random_device{}());
        std::uniform_real_distribution<double> dist(-bmax, bmax);

        std::vector<float> bias(n_expert, 0.0f);
        if (exp_probs_b) {
            for (float & v : bias) {
                v = dist(rng);
            }
            ggml_backend_tensor_set(exp_probs_b, bias.data(), 0, ggml_nbytes(exp_probs_b));
        }

        std::vector<int> perm(n_expert);
        for (int i = 0; i < n_expert; ++i) {
            perm[i] = i;
        }

        std::vector<double> rank(n_expert);
        std::vector<int>    score(n_groups);
        std::vector<int>    order(n_groups);
        std::vector<float>  x(ggml_nelements(logits));
        for (int64_t r = 0; r < ggml_nrows(logits); ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int i = 0; i < n_expert; ++i) {
                rank[i] = perm[i];
            }

            if (n_groups > 1) {
                for (int g = 0; g < n_groups; ++g) {
                    const int * grp = perm.data() + g*n_exp_per_group;
                    int         r0  = -1;
                    int         r1  = -1;
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        if (grp[i] > r0) {
                            r1 = r0;
                            r0 = grp[i];
                        } else if (grp[i] > r1) {
                            r1 = grp[i];
                        }
                    }
                    score[g] = r0 + r1;
                    order[g] = g;
                }
                std::sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
                for (int k = 0; k < n_group_used; ++k) {
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        rank[order[k]*n_exp_per_group + i] += 0.5;
                    }
                }
            }

            // probs = scores - bias, with softmax probs shifted to sum to one
            double c = 0.25;
            if (softmax) {
                double sum = 0.0;
                for (int i = 0; i < n_expert; ++i) {
                    sum += rank[i]*step - bias[i];
                }
                c = (1.0 - sum) / n_expert;
            }

            float * row = x.data() + r*n_expert;
            for (int i = 0; i < n_expert; ++i) {
                const double p = c + rank[i]*step - bias[i];
                row[i] = gating_func == GATING_FUNC_SOFTMAX       ? std::log(p) :
                         gating_func == GATING_FUNC_SIGMOID       ? std::log(p / (1.0 - p)) :
                         gating_func == GATING_FUNC_SQRT_SOFTPLUS ? std::log(std::expm1(p*p)) :
                                                                    p;
            }
        }
        ggml_backend_tensor_set(logits, x.data(), 0, ggml_nbytes(logits));

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const ggml_tensor * src = t->view_src ? t->view_src : t;
            if (src != logits && src != exp_probs_b) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int n_expert = ne[0];
        const int n_tokens = ne[1];

        logits      = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        exp_probs_b = nullptr;
        ggml_tensor * probs            =
            (gating_func == GATING_FUNC_SOFTMAX) ? ggml_soft_max(ctx, logits) :
            (gating_func == GATING_FUNC_SIGMOID) ? ggml_sigmoid(ctx, logits) :
            (gating_func == GATING_FUNC_SQRT_SOFTPLUS) ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : logits;
        ggml_set_name(probs, "probs");

        ggml_tensor * selection_probs = probs;
        if (bias_probs) {
            exp_probs_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            ggml_set_name(exp_probs_b, "exp_probs_b");
            selection_probs = ggml_add(ctx, probs, exp_probs_b);
            ggml_set_name(selection_probs, "selection_probs");
        }

        if (n_groups > 1) {
            // as build_moe_ffn: keep the n_group_used groups with the largest sum of their top 2
            const int64_t n_exp_per_group = n_expert / n_groups;
            ggml_tensor * groups = ggml_reshape_3d(ctx, selection_probs, n_exp_per_group, n_groups, n_tokens);
            ggml_tensor * scores = ggml_argsort_top_k(ctx, groups, 2);
            scores = ggml_get_rows(ctx, ggml_reshape_4d(ctx, groups, 1, groups->ne[0], groups->ne[1], groups->ne[2]), scores);
            scores = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, scores, scores->ne[1], scores->ne[2], scores->ne[3]));
            scores = ggml_reshape_2d(ctx, scores, scores->ne[1], scores->ne[2]);
            ggml_tensor * kept = ggml_argsort_top_k(ctx, scores, n_group_used);
            selection_probs = ggml_get_rows(ctx, groups, kept);
            selection_probs = ggml_set_rows(ctx, ggml_fill(ctx, groups, -INFINITY), selection_probs, kept);
            selection_probs = ggml_reshape_2d(ctx, selection_probs, n_expert, n_tokens);
        }

        selected_experts = ggml_argsort_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        ggml_set_name(selected_experts, "selected_experts");

        weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), selected_experts); // [1, n_expert_used, n_tokens]
        ggml_set_name(weights, "weights");

        if (gating_func == GATING_FUNC_SOFTMAX_WEIGHT) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            weights = ggml_soft_max(ctx, weights);  // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (with_norm) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]
            ggml_set_name(weights_sum, "weights_sum");

            if (norm_bias) {
                weights_sum = ggml_scale_bias(ctx, weights_sum, 1.0f, 1e-20f);
            } else {
                weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5, INFINITY);
            }
            weights = ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (scale_w) {
            weights = ggml_scale(ctx, weights, scale_w);
        }

        ggml_set_name(weights, "weights");
        return weights;
    }
    // Verify two outputs
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { selected_experts, weights }; }

    // allow output in arbitrary order
    double err(const float * a, const float * b, size_t n) override {
        std::vector<float> a2(n);
        std::vector<float> b2(n);
        for (size_t i = 0; i < n; ++i) {
            a2[i] = a[i];
            b2[i] = b[i];
        }
        std::sort(a2.begin(), a2.end());
        std::sort(b2.begin(), b2.end());
        return nmse(a2.data(), b2.data(), n);
    }
};

// The topk_moe of one token's router logits right after the f32 router and the one-row shared expert gate of the same
//   input (qwen35moe), with an unrelated MUL_MAT of that input between (its shared expert's projections): the expert
//   selection runs in the router's launch
// n_layers > 1 repeats it with other weights, so the next launches reuse the slots of mul_mat_vec_f_router.
struct test_router_topk_moe : public test_case {
    const int64_t       k;
    const int64_t       n_expert;
    const int           n_expert_used;
    const bool          with_norm;
    const MoeGatingFunc gating_func;
    const float         scale_w;
    const int           n_layers;
    std::vector<ggml_tensor *> outs;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ROUTER_TOPK_MOE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }

    std::string vars() override {
        return VARS_TO_STR7(k, n_expert, n_expert_used, with_norm, gating_func, scale_w, n_layers);
    }

    test_router_topk_moe(int64_t k = 2048, int64_t n_expert = 256, int n_expert_used = 8, bool with_norm = true,
            MoeGatingFunc gating_func = GATING_FUNC_SOFTMAX, float scale_w = 0.0f, int n_layers = 1)
        : k(k), n_expert(n_expert), n_expert_used(n_expert_used), with_norm(with_norm), gating_func(gating_func),
          scale_w(scale_w), n_layers(n_layers) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");

        outs.clear();
        ggml_tensor * weights = nullptr;
        for (int il = 0; il < n_layers; il++) {
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_expert);
            ggml_tensor * w_s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
            ggml_tensor * w_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 64);

            ggml_tensor * logits = ggml_mul_mat(ctx, w, x);
            ggml_tensor * gate   = ggml_mul_mat(ctx, w_s, x);
            ggml_tensor * shexp  = ggml_mul_mat(ctx, w_x, x);
            ggml_set_name(gate, "gate");
            ggml_set_name(shexp, "shexp");
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, logits);
                ggml_build_forward_expand(gf, gate);
                ggml_build_forward_expand(gf, shexp);
            }

            ggml_tensor * probs = gating_func == GATING_FUNC_SIGMOID ? ggml_sigmoid(ctx, logits) : ggml_soft_max(ctx, logits);
            ggml_tensor * selected_experts = ggml_argsort_top_k(ctx, probs, n_expert_used);
            ggml_set_name(selected_experts, "selected_experts");
            weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, 1), selected_experts);
            if (with_norm) {
                weights = ggml_reshape_2d(ctx, weights, n_expert_used, 1);
                ggml_tensor * weights_sum = ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 6.103515625e-5, INFINITY);
                weights = ggml_reshape_3d(ctx, ggml_div(ctx, weights, weights_sum), 1, n_expert_used, 1);
            }
            if (scale_w) {
                weights = ggml_scale(ctx, weights, scale_w);
            }
            ggml_set_name(weights, "weights");
            if (mode == MODE_TEST && il + 1 < n_layers) {
                ggml_build_forward_expand(gf, selected_experts);
                ggml_build_forward_expand(gf, weights);
            }
            outs.insert(outs.end(), { selected_experts, weights, gate, shexp });
        }
        return weights;
    }

    // logits of order one: a sigmoid that saturates at 1 makes ties that the two backends break apart
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            const float r = strcmp(t->name, "x") == 0 ? 1.0f : 2.0f/sqrtf((float) k);
            init_tensor_uniform(t, -r, r);
        }
    }

    // allow output in arbitrary order
    double err(const float * a, const float * b, size_t n) override {
        std::vector<float> a2(a, a + n);
        std::vector<float> b2(b, b + n);
        std::sort(a2.begin(), a2.end());
        std::sort(b2.begin(), b2.end());
        return nmse(a2.data(), b2.data(), n);
    }
};

// The same selection with a bias where the router comes before quantized projections of its input (hy_v4_flash): the latent down
//   projection of the experts and the gate and up of the shared expert with its SWIGLU
struct test_router_topk_moe_latent : public test_router_topk_moe {
    const ggml_type type_down;
    const ggml_type type_shexp;
    const bool      bias;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ROUTER_TOPK_MOE_LATENT";
    }

    std::string vars() override {
        return test_router_topk_moe::vars() + "," + VARS_TO_STR3(type_down, type_shexp, bias);
    }

    // that of a quantized MUL_MAT for the readers of the projections, that of F32 for the selection
    double max_nmse_err() override { return 5e-4; }
    double err(const float * a, const float * b, size_t n) override {
        return (int) n == n_expert_used ? test_router_topk_moe::err(a, b, n) * (5e-4/1e-7) : nmse(a, b, n);
    }

    test_router_topk_moe_latent(int64_t k, int64_t n_expert, int n_expert_used, bool with_norm, MoeGatingFunc gating_func, float scale_w,
            int n_layers, ggml_type type_down, ggml_type type_shexp, bool bias)
        : test_router_topk_moe(k, n_expert, n_expert_used, with_norm, gating_func, scale_w, n_layers), type_down(type_down),
          type_shexp(type_shexp), bias(bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        const auto expand = [&](ggml_tensor * t) {
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, t);
            }
            return t;
        };
        outs.clear();
        ggml_tensor * out = nullptr;
        for (int il = 0; il < n_layers; il++) {
            ggml_tensor * logits = expand(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_expert), x));
            ggml_tensor * down   = expand(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type_down,  k, 1536), x));
            ggml_tensor * gate   = expand(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type_shexp, k, 384), x));
            ggml_tensor * up     = expand(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type_shexp, k, 384), x));
            ggml_tensor * shexp  = expand(ggml_swiglu_split(ctx, gate, up));
            ggml_set_name(shexp, "shexp");

            ggml_tensor * probs = gating_func == GATING_FUNC_SIGMOID ? ggml_sigmoid(ctx, logits) :
                ggml_sqrt(ctx, ggml_softplus(ctx, logits));
            ggml_tensor * sel = bias ? ggml_add(ctx, probs, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert)) : probs;
            ggml_tensor * selected_experts = ggml_argsort_top_k(ctx, sel, n_expert_used);
            ggml_set_name(selected_experts, "selected_experts");
            ggml_tensor * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, 1), selected_experts);
            if (with_norm) {
                weights = ggml_reshape_2d(ctx, weights, n_expert_used, 1);
                ggml_tensor * weights_sum = ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 6.103515625e-5, INFINITY);
                weights = ggml_reshape_3d(ctx, ggml_div(ctx, weights, weights_sum), 1, n_expert_used, 1);
            }
            if (scale_w) {
                weights = ggml_scale(ctx, weights, scale_w);
            }
            ggml_set_name(weights, "weights");
            expand(selected_experts);
            expand(weights);
            // the readers of the projections after the selection
            ggml_tensor * down_r = expand(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1536, 512), down));
            out = expand(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 384, 512), shexp));
            outs.insert(outs.end(), { selected_experts, weights, down_r, out });
        }
        return out;
    }
};

// The whole latent MoE of hy_v4_flash at one token: the router, the experts' input and the shared expert from the same input, the
//   experts, their weighted sum, and the sum of the two output projections. The layers share the experts and have routers of
//   their own, so that the next launch reuses the slots and flags of the one before with other experts
struct test_moe_latent_chain : public test_router_topk_moe {
    const int64_t   n_in;
    const int64_t   n_ff;
    const ggml_type type_gu;
    const ggml_type type_down;
    const ggml_type type_shexp; // the output projection of the shared expert
    const bool      clamp;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_LATENT_CHAIN";
    }

    std::string vars() override {
        return test_router_topk_moe::vars() + "," + VARS_TO_STR6(n_in, n_ff, type_gu, type_down, type_shexp, clamp);
    }

    double max_nmse_err() override { return 1e-3; }
    double err(const float * a, const float * b, size_t n) override { return nmse(a, b, n); }

    test_moe_latent_chain(int64_t k, int64_t n_expert, int n_expert_used, bool with_norm, MoeGatingFunc gating_func, float scale_w,
            int n_layers, int64_t n_in, int64_t n_ff, ggml_type type_gu, ggml_type type_down, ggml_type type_shexp, bool clamp = false)
        : test_router_topk_moe(k, n_expert, n_expert_used, with_norm, gating_func, scale_w, n_layers), n_in(n_in), n_ff(n_ff), type_gu(type_gu),
          type_down(type_down), type_shexp(type_shexp), clamp(clamp) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        const auto expand = [&](ggml_tensor * t) {
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, t);
            }
            return t;
        };
        ggml_tensor * w_gate = ggml_new_tensor_3d(ctx, type_gu,   n_in, n_ff, n_expert);
        ggml_tensor * w_up   = ggml_new_tensor_3d(ctx, type_gu,   n_in, n_ff, n_expert);
        ggml_tensor * w_down = ggml_new_tensor_3d(ctx, type_down, n_ff, n_in, n_expert);
        ggml_tensor * w_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n_in);
        ggml_tensor * w_sg   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n_ff);
        ggml_tensor * w_su   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n_ff);
        ggml_tensor * w_out  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_in, k);
        ggml_tensor * w_sd   = ggml_new_tensor_2d(ctx, type_shexp, n_ff, k);
        ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
        outs.clear();
        ggml_tensor * out = nullptr;
        for (int il = 0; il < n_layers; il++) {
            ggml_tensor * logits = expand(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_expert), x));
            ggml_tensor * cur    = expand(ggml_mul_mat(ctx, w_in, x));
            ggml_tensor * gate_s = expand(ggml_mul_mat(ctx, w_sg, x));
            ggml_tensor * up_s   = expand(ggml_mul_mat(ctx, w_su, x));
            ggml_tensor * shexp  = expand(ggml_swiglu_split(ctx, gate_s, up_s));

            ggml_tensor * probs = gating_func == GATING_FUNC_SIGMOID ? ggml_sigmoid(ctx, logits) :
                ggml_sqrt(ctx, ggml_softplus(ctx, logits));
            ggml_tensor * selected_experts = ggml_argsort_top_k(ctx, ggml_add(ctx, probs, bias), n_expert_used);
            ggml_tensor * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, 1), selected_experts);
            if (with_norm) {
                weights = ggml_reshape_2d(ctx, weights, n_expert_used, 1);
                ggml_tensor * weights_sum = ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 1e-12f, INFINITY);
                weights = ggml_reshape_3d(ctx, ggml_div(ctx, weights, weights_sum), 1, n_expert_used, 1);
            }
            if (scale_w) {
                weights = ggml_scale(ctx, weights, scale_w);
            }
            expand(weights);

            cur = ggml_reshape_3d(ctx, cur, n_in, 1, 1);
            ggml_tensor * up   = expand(ggml_mul_mat_id(ctx, w_up,   cur, selected_experts));
            ggml_tensor * gate = expand(ggml_mul_mat_id(ctx, w_gate, cur, selected_experts));
            ggml_tensor * glu  = clamp ? ggml_swiglu_clamp(ctx, gate, up, 0.25f) : ggml_swiglu_split(ctx, gate, up);
            ggml_tensor * experts = ggml_mul(ctx, ggml_mul_mat_id(ctx, w_down, glu, selected_experts), weights);
            ggml_tensor * sum = ggml_view_2d(ctx, experts, n_in, 1, experts->nb[2], 0);
            for (int i = 1; i < n_expert_used; i++) {
                sum = ggml_add(ctx, sum, ggml_view_2d(ctx, experts, n_in, 1, experts->nb[2], i*experts->nb[1]));
            }
            out = expand(ggml_add(ctx, ggml_mul_mat(ctx, w_out, sum), ggml_mul_mat(ctx, w_sd, shexp)));
            outs.push_back(out);
        }
        return out;
    }
};

// The attention mask of the qwen4exp QSA top-k (build_attn_qsa): the KQ mask filled with -inf, the picked cells set
//   through a view as rows of one, the KQ mask added back
struct test_qsa_topk_mask : public test_case {
    const ggml_type type;
    const int64_t   n_kv;
    const int64_t   n_top_k;
    const int64_t   n_tps;
    const int64_t   n_stream;
    const bool      zeros;  // the picked cells are set from a FILL of zeros, as the model does; else from an input
    const bool      inf;    // fill with -inf and put -inf in the KQ mask, as the model does: only the positions of the
                            //   infinities are checked then, so the other cases fill with a finite value

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "QSA_TOPK_MASK";
    }

    std::string vars() override {
        return VARS_TO_STR7(type, n_kv, n_top_k, n_tps, n_stream, zeros, inf);
    }

    bool run_whole_graph() override { return true; }

    test_qsa_topk_mask(ggml_type type = GGML_TYPE_F16, int64_t n_kv = 256, int64_t n_top_k = 64, int64_t n_tps = 1,
            int64_t n_stream = 1, bool zeros = true, bool inf = false)
        : type(type), n_kv(n_kv), n_top_k(n_top_k), n_tps(n_tps), n_stream(n_stream), zeros(zeros), inf(inf) {}

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "idx") == 0) {
                // distinct cells per row
                std::vector<int32_t> v(ggml_nelements(t));
                std::vector<int32_t> perm(n_kv);
                for (int64_t r = 0; r < (int64_t) v.size()/n_top_k; r++) {
                    for (int64_t c = 0; c < n_kv; c++) {
                        perm[c] = (int32_t) c;
                    }
                    std::shuffle(perm.begin(), perm.end(), rng);
                    std::copy_n(perm.begin(), n_top_k, v.begin() + r*n_top_k);
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "kq") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_int_distribution<int> dist(0, 3);
                for (float & v : f) {
                    const int r = dist(rng);
                    v = r == 0 ? (inf ? -INFINITY : -8.0f) : r == 1 ? -1.5f : 0.0f;
                }
                if (t->type == GGML_TYPE_F16) {
                    std::vector<ggml_fp16_t> h(f.size());
                    ggml_fp32_to_fp16_row(f.data(), h.data(), (int64_t) f.size());
                    ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
                } else {
                    ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * kq = ggml_new_tensor_4d(ctx, type, n_kv, n_tps, 1, n_stream);
        ggml_set_name(kq, "kq");
        ggml_tensor * idx = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, n_top_k, n_tps, n_stream);
        ggml_set_name(idx, "idx");

        ggml_tensor * vals = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, n_top_k, n_tps, n_stream);
        ggml_set_name(vals, "vals");
        if (zeros) {
            vals = ggml_fill(ctx, vals, 0.0f);
        }

        ggml_tensor * all = ggml_fill(ctx, kq, inf ? -INFINITY : -60.0f);
        all = ggml_view_4d(ctx, all, 1, all->ne[0], all->ne[1], all->ne[3], all->nb[0], all->nb[1], all->nb[2], 0);
        ggml_tensor * picked = ggml_set_rows(ctx, all, vals, idx);
        picked = ggml_view_4d(ctx, picked, picked->ne[1], picked->ne[2], 1, picked->ne[3], picked->nb[2], picked->nb[3],
                picked->nb[3], 0);
        ggml_tensor * out = ggml_add(ctx, picked, kq);
        ggml_set_name(out, "out");
        return out;
    }
};

// The scores of the qwen4exp QSA indexer as its unfused branch builds them: the heads' block scores rectified and summed,
//   the block bias added, expanded to the cells through each cell's block, and the f16 KQ mask added as f32
struct test_qsa_cell_scores : public test_case {
    const int64_t n_blocks;
    const int64_t n_h;
    const int64_t n_tps;
    const int64_t n_stream;
    const int64_t ratio;       // cells per block
    const bool    computed;    // the scores come out of an op in the graph, so the output may reuse their memory
    const bool    inf_mask;    // the mask holds -inf (its positions are checked, the values only where all are finite)

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "QSA_CELL_SCORES";
    }

    std::string vars() override {
        return VARS_TO_STR7(n_blocks, n_h, n_tps, n_stream, ratio, computed, inf_mask);
    }

    bool run_whole_graph() override { return true; }

    test_qsa_cell_scores(int64_t n_blocks = 64, int64_t n_h = 4, int64_t n_tps = 1, int64_t n_stream = 1,
            int64_t ratio = 4, bool computed = false, bool inf_mask = false)
        : n_blocks(n_blocks), n_h(n_h), n_tps(n_tps), n_stream(n_stream), ratio(ratio), computed(computed),
          inf_mask(inf_mask) {}

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "cell_blk") == 0) {
                // every cell in its block, the last block short
                std::vector<int32_t> v(ggml_nelements(t));
                const int64_t n_kv = t->ne[0];
                for (int64_t i = 0; i < (int64_t) v.size(); i++) {
                    v[i] = (int32_t) ((i % n_kv)/ratio);
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "mask") == 0) {
                std::vector<ggml_fp16_t> v(ggml_nelements(t));
                std::uniform_int_distribution<int> dist(0, 3);
                for (auto & m : v) {
                    const int r = dist(rng);
                    m = ggml_fp32_to_fp16(r == 0 ? (inf_mask ? -INFINITY : -8.0f) : r == 1 ? -2.5f : 0.0f);
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_kv = n_blocks*ratio - ratio/2;

        ggml_tensor * score = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_blocks, n_h, n_tps, n_stream);
        ggml_set_name(score, "score");
        if (computed) {
            score = ggml_scale(ctx, score, 1.5f);
            ggml_set_name(score, "score_scaled");
        }
        ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, n_stream);
        ggml_set_name(bias, "bias");
        ggml_tensor * cell_blk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_stream);
        ggml_set_name(cell_blk, "cell_blk");
        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tps, 1, n_stream);
        ggml_set_name(mask, "mask");

        ggml_tensor * relu = ggml_relu(ctx, score);
        ggml_tensor * summed = nullptr;
        for (int64_t h = 0; h < n_h; ++h) {
            ggml_tensor * slice = ggml_view_3d(ctx, relu, n_blocks, n_tps, n_stream, relu->nb[2], relu->nb[3], h*relu->nb[1]);
            summed = summed ? ggml_add(ctx, summed, slice) : ggml_cont(ctx, slice);
        }
        summed = ggml_add(ctx, summed, bias);

        ggml_tensor * expanded = ggml_get_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, summed, 1, 0, 2, 3)), cell_blk);
        expanded = ggml_cont(ctx, ggml_permute(ctx, expanded, 1, 0, 2, 3));

        ggml_tensor * maskf = ggml_cast(ctx, mask, GGML_TYPE_F32);
        ggml_tensor * out = ggml_add(ctx, expanded, ggml_reshape_3d(ctx, maskf, n_kv, n_tps, n_stream));
        ggml_set_name(out, "out");
        return out;
    }
};

// The DeepSeek-V4 compressor as llama_model_deepseek4::graph builds it from its state: the rows of CONCAT(state, cur)
//   (the overlap form with a zero row for the values and a -inf row for the scores appended) gathered by index, each
//   block's window transposed, SOFT_MAX of the scores weighting the values, SUM_ROWS. The scores' current rows come out
//   of an ADD between the two halves, as the model's position bias does.
struct test_dsv4_compress : public test_case {
    const bool    overlap;
    const int64_t hd;
    const int64_t r;
    const int64_t nb;
    const int64_t ns; // state rows
    const int64_t nt; // current rows

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_COMPRESS";
    }

    std::string vars() override {
        return VARS_TO_STR6(overlap, hd, r, nb, ns, nt);
    }

    bool run_whole_graph() override { return true; }

    test_dsv4_compress(bool overlap = true, int64_t hd = 512, int64_t r = 4, int64_t nb = 1, int64_t ns = 8, int64_t nt = 1)
        : overlap(overlap), hd(hd), r(r), nb(nb), ns(ns), nt(nt) {}

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strncmp(t->name, "idx", 3) == 0) {
                // any row of the concat, the appended one included
                std::vector<int32_t> v(ggml_nelements(t));
                std::uniform_int_distribution<int32_t> dist(0, (int32_t) (ns + nt - (overlap ? 0 : 1)));
                for (auto & x : v) {
                    x = dist(rng);
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (strncmp(t->name, "score", 5) == 0) {
                init_tensor_uniform(t, -3.0f, 3.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * half(ggml_context * ctx, ggml_tensor * state, ggml_tensor * cur, ggml_tensor * idx, bool neg_inf) {
        ggml_tensor * src = ggml_concat(ctx, state, cur, 1);
        if (!overlap) {
            ggml_tensor * rows = ggml_get_rows(ctx, src, idx);
            rows = ggml_reshape_3d(ctx, rows, hd, r, nb);
            return ggml_cont(ctx, ggml_permute(ctx, rows, 1, 0, 2, 3));
        }
        ggml_tensor * row = ggml_view_1d(ctx, src, src->ne[0], 0);
        row = neg_inf ? ggml_scale_bias(ctx, row, 0.0f, -INFINITY) : ggml_scale(ctx, row, 0.0f);
        row = ggml_reshape_2d(ctx, row, src->ne[0], 1);
        src = ggml_concat(ctx, src, row, 1);

        const int64_t n_read = r*nb;
        ggml_tensor * rows = ggml_get_rows(ctx, src, idx);
        ggml_tensor * prev = ggml_cont(ctx, ggml_view_2d(ctx, rows, hd, n_read, rows->nb[1], 0));
        prev = ggml_reshape_3d(ctx, prev, hd, r, nb);
        ggml_tensor * next = ggml_cont(ctx, ggml_view_2d(ctx, rows, hd, n_read, rows->nb[1],
                n_read*rows->nb[1] + ggml_row_size(rows->type, hd)));
        next = ggml_reshape_3d(ctx, next, hd, r, nb);
        ggml_tensor * window = ggml_concat(ctx, prev, next, 1);
        return ggml_cont(ctx, ggml_permute(ctx, window, 1, 0, 2, 3));
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t W = overlap ? 2*hd : hd;
        const int64_t n_idx = overlap ? 2*r*nb : r*nb;

        ggml_tensor * state_kv    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, ns);
        ggml_tensor * cur_kv      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, nt);
        ggml_tensor * state_score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, ns);
        ggml_tensor * score_mm    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, nt);
        ggml_tensor * score_ape   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, nt);
        ggml_tensor * idx         = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_idx);
        ggml_set_name(state_kv,    "state_kv");
        ggml_set_name(cur_kv,      "cur_kv");
        ggml_set_name(state_score, "score_state");
        ggml_set_name(score_mm,    "score_mm");
        ggml_set_name(score_ape,   "score_ape");
        ggml_set_name(idx,         "idx");

        ggml_tensor * values = half(ctx, state_kv, cur_kv, idx, false);
        ggml_tensor * scores = half(ctx, state_score, ggml_add(ctx, score_mm, score_ape), idx, true);

        ggml_tensor * out = ggml_sum_rows(ctx, ggml_mul(ctx, values, ggml_soft_max(ctx, scores)));
        ggml_set_name(out, "out");
        return out;
    }
};

// GET_ROWS of a float matrix followed by the SET_ROWS of the gathered rows into a state (DeepSeek-V4's persisted
//   compressor rows) or by the ADD of them to a matrix (its position bias). n_cols2 > 0: a second GET_ROWS -> SET_ROWS
//   pair of that width with the same indices, as the compressor persists its kv and score rows, both results compared.
struct test_get_rows_fused : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst; // the SET_ROWS destination
    const int64_t   n_cols;
    const int64_t   n_src;    // rows of the source
    const int64_t   n_k;      // rows gathered
    const int64_t   n_dst;    // rows of the destination
    const bool      add;
    const bool      idx64;    // i64 SET_ROWS indices
    const int64_t   n_cols2;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return add ? "GET_ROWS_ADD" : "GET_ROWS_SET_ROWS";
    }

    std::string vars() override {
        return VARS_TO_STR9(type_src, type_dst, n_cols, n_src, n_k, n_dst, add, idx64, n_cols2);
    }

    bool run_whole_graph() override { return true; }

    test_get_rows_fused(ggml_type type_src = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32, int64_t n_cols = 1024,
            int64_t n_src = 1, int64_t n_k = 1, int64_t n_dst = 8, bool add = false, bool idx64 = true, int64_t n_cols2 = 0)
        : type_src(type_src), type_dst(type_dst), n_cols(n_cols), n_src(n_src), n_k(n_k), n_dst(n_dst), add(add),
          idx64(idx64), n_cols2(n_cols2) {}

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "gidx") == 0) {
                std::vector<int32_t> v(ggml_nelements(t));
                std::uniform_int_distribution<int32_t> dist(0, (int32_t) n_src - 1);
                for (auto & x : v) {
                    x = dist(rng);
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "sidx") == 0) {
                // distinct destination rows
                std::vector<int64_t> perm(n_dst);
                for (int64_t i = 0; i < n_dst; i++) {
                    perm[i] = i;
                }
                std::shuffle(perm.begin(), perm.end(), rng);
                if (t->type == GGML_TYPE_I64) {
                    ggml_backend_tensor_set(t, perm.data(), 0, ggml_nbytes(t));
                } else {
                    std::vector<int32_t> v(n_k);
                    for (int64_t i = 0; i < n_k; i++) {
                        v[i] = (int32_t) perm[i];
                    }
                    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src  = ggml_new_tensor_2d(ctx, type_src, n_cols, n_src);
        ggml_tensor * gidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_k);
        ggml_set_name(src,  "src");
        ggml_set_name(gidx, "gidx");
        ggml_tensor * rows = ggml_get_rows(ctx, src, gidx);
        ggml_tensor * out;
        if (add) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols, n_k);
            ggml_set_name(a, "a");
            out = ggml_add(ctx, a, rows);
        } else {
            ggml_tensor * dst  = ggml_new_tensor_2d(ctx, type_dst, n_cols, n_dst);
            ggml_tensor * sidx = ggml_new_tensor_1d(ctx, idx64 ? GGML_TYPE_I64 : GGML_TYPE_I32, n_k);
            ggml_set_name(dst,  "dst");
            ggml_set_name(sidx, "sidx");
            out = ggml_set_rows(ctx, dst, rows, sidx);
            if (n_cols2 > 0) {
                ggml_tensor * src2 = ggml_new_tensor_2d(ctx, type_src, n_cols2, n_src);
                ggml_tensor * dst2 = ggml_new_tensor_2d(ctx, type_dst, n_cols2, n_dst);
                ggml_set_name(src2, "src2");
                ggml_set_name(dst2, "dst2");
                ggml_tensor * out2 = ggml_set_rows(ctx, dst2, ggml_get_rows(ctx, src2, gidx), sidx);
                // f32 destinations, no op between the two pairs
                out = ggml_concat(ctx, out, out2, 0);
            }
        }
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_moe_reduce : public test_case {
    const int64_t n_embd;
    const int64_t n_expert_used;
    const int64_t n_tokens;
    const bool unaligned_experts;
    const bool with_expert_scale;
    const bool interleaved_views_adds;
    const ggml_type type; // type of the experts (the MUL_MAT_ID result)
    const int64_t n_expert_table; // > 0: the scales gathered from a table of this many by expert ids (build_lora_mm_id)

    test_moe_reduce(
            int64_t n_embd, int64_t n_expert_used, int64_t n_tokens,
            bool unaligned_experts = false, bool with_expert_scale = false, bool interleaved_views_adds = false,
            ggml_type type = GGML_TYPE_F32, int64_t n_expert_table = 0) :
        n_embd(n_embd), n_expert_used(n_expert_used), n_tokens(n_tokens),
        unaligned_experts(unaligned_experts), with_expert_scale(with_expert_scale),
        interleaved_views_adds(interleaved_views_adds), type(type), n_expert_table(n_expert_table) {}

    std::string vars() override {
        std::string s = VARS_TO_STR6(n_embd, n_expert_used, n_tokens, unaligned_experts, with_expert_scale, interleaved_views_adds);
        if (type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type);
        }
        if (n_expert_table > 0) {
            s += "," + VARS_TO_STR1(n_expert_table);
        }
        return s;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "ids") == 0) {
                std::vector<int32_t> ids(ggml_nelements(t));
                std::uniform_int_distribution<int32_t> dist(0, (int32_t) n_expert_table - 1);
                for (auto & id : ids) {
                    id = dist(rng);
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_REDUCE";
    }

    double max_nmse_err() override {
        // BF16: the fused CUDA kernel rounds the F32 sum once, the CPU rounds every product and partial sum
        return type == GGML_TYPE_BF16 ? 1e-4 : test_case::max_nmse_err();
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * experts;
        if (unaligned_experts) {
            const size_t ts = ggml_type_size(type);
            ggml_tensor * storage = ggml_new_tensor_1d(
                ctx, type, n_embd * n_expert_used * n_tokens + 1);
            ggml_set_name(storage, "experts_storage");
            experts = ggml_view_3d(ctx, storage, n_embd, n_expert_used, n_tokens,
                n_embd * ts, n_embd * n_expert_used * ts, ts);
        } else {
            experts = ggml_new_tensor_3d(ctx, type, n_embd, n_expert_used, n_tokens);
        }
        ggml_set_name(experts, "experts");
        ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
        ggml_set_name(weights, "weights");

        ggml_tensor * scaled = experts;
        if (with_expert_scale && n_expert_table > 0) {
            // as build_lora_mm_id, with the ids a view of a sort of all experts
            ggml_tensor * table = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert_table);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_table, n_tokens);
            ggml_set_name(table, "table");
            ggml_set_name(ids,   "ids");
            ggml_tensor * ids_used = ggml_view_2d(ctx, ids, n_expert_used, n_tokens, ids->nb[1], 0);
            ggml_tensor * s = ggml_reshape_3d(ctx, table, 1, n_expert_table, 1);
            s = ggml_repeat_4d(ctx, s, 1, n_expert_table, n_tokens, 1);
            s = ggml_get_rows(ctx, s, ids_used);
            scaled = ggml_mul(ctx, experts, s);
            ggml_set_name(scaled, "scaled_experts");
        } else if (with_expert_scale) {
            ggml_tensor * expert_scale = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
            ggml_set_name(expert_scale, "expert_scale");
            scaled = ggml_mul(ctx, experts, expert_scale);
            ggml_set_name(scaled, "scaled_experts");
        }

        ggml_tensor * weighted = ggml_mul(ctx, scaled, weights);
        ggml_set_name(weighted, "weighted_experts");

        std::vector<ggml_tensor *> views(n_expert_used);
        for (int64_t expert = 0; expert < n_expert_used; ++expert) {
            views[expert] = ggml_view_2d(
                ctx, weighted, n_embd, n_tokens, weighted->nb[2], expert * weighted->nb[1]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[expert]);
            }
        }

        ggml_tensor * out = views[0];
        for (int64_t expert = 1; expert < n_expert_used; ++expert) {
            out = ggml_add(ctx, out, views[expert]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
        }
        ggml_set_name(out, "moe_reduce");
        return out;
    }
};

// Matmuls of a batch that read one input, as the q/k/v projections of a norm do, then the same input written in place
// and read again: the converted input a backend keeps for the second matmul must not survive the write
struct test_mul_mat_shared_src1 : public test_case {
    const ggml_type type;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_SHARED_SRC1";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, m, n, k) + (range ? ",range=1" : "");
    }

    const bool range; // result GGML_PREC_BF16, input rows past the F16 range next to rows inside it

    test_mul_mat_shared_src1(ggml_type type = GGML_TYPE_F16, int64_t m = 256, int64_t n = 512, int64_t k = 256, bool range = false)
        : type(type), m(m), n(n), k(k), range(range) {}

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (range && strcmp(t->name, "a") == 0) {
                init_tensor_uniform_rows(t, 6e4f, 2e5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    // as test_mul_mat; a stale input for the last two matmuls doubles half of the sum
    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * w[4];
        for (ggml_tensor *& wi : w) {
            wi = ggml_new_tensor_2d(ctx, type, k, m);
        }

        ggml_tensor * x  = ggml_add(ctx, a, b);
        ggml_tensor * y0 = ggml_mul_mat(ctx, w[0], x);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w[1], x);
        ggml_tensor * xs = ggml_scale_inplace(ctx, x, 0.5f);
        ggml_tensor * y2 = ggml_mul_mat(ctx, w[2], xs);
        ggml_tensor * y3 = ggml_mul_mat(ctx, w[3], ggml_reshape_2d(ctx, xs, k, n));
        if (range) {
            ggml_set_name(a, "a");
            for (ggml_tensor * y : {y0, y1, y2, y3}) {
                ggml_prec_set_acc(y, GGML_PREC_BF16);
            }
        }

        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y0, y1), ggml_add(ctx, y2, y3));
        ggml_set_name(out, "out");
        return out;
    }
};

// The GLU of an FFN and its down projection, then the GLU output written in place and read by a second matmul: a
// backend that writes the converted input of the down projection with the GLU must not keep it past the write
struct test_glu_mul_mat : public test_case {
    const ggml_type type;
    const ggml_glu_op glu_op;
    const bool split;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GLU_MUL_MAT";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR6(type, glu_op, split, m, n, k) + (range ? ",range=1" : "");
    }

    const bool range; // result GGML_PREC_BF16, GLU rows past the F16 range next to rows inside it

    test_glu_mul_mat(ggml_type type = GGML_TYPE_F16, ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, bool split = true,
                     int64_t m = 256, int64_t n = 512, int64_t k = 256, bool range = false)
        : type(type), glu_op(glu_op), split(split), m(m), n(n), k(k), range(range) {}

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (range && strcmp(t->name, "a") == 0) {
                init_tensor_uniform_rows(t, 300.0f, 1000.0f);
            } else if (range && strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -200.0f, 200.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    // as test_mul_mat; a stale input for the second matmul doubles half of the sum
    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * g;
        if (split) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
            g = ggml_glu_split(ctx, a, b, glu_op);
        } else {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*k, n);
            ggml_set_name(a, "a");
            g = ggml_glu(ctx, a, glu_op, false);
        }
        ggml_tensor * w0 = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type, k, m);

        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, g);
        ggml_tensor * gs = ggml_scale_inplace(ctx, g, 0.5f);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, gs);
        if (range) {
            ggml_prec_set_acc(y0, GGML_PREC_BF16);
            ggml_prec_set_acc(y1, GGML_PREC_BF16);
        }

        ggml_tensor * out = ggml_add(ctx, y0, y1);
        ggml_set_name(out, "out");
        return out;
    }
};

// A matvec whose output another matvec reads: a gate/up GLU before its down projection, or MLA's V up-projection per head
//   (permuted and made contiguous, as in build_attn_mha) before the output projection. One token on CUDA: the first
//   matvec writes the q8_1 copy of its output (ggml_cuda_mmvq_q8_args).
struct test_mul_mat_q8_1_chain : public test_case {
    const ggml_type type;
    const bool    mla;
    const int64_t k;  // the input, the latent per head with mla
    const int64_t ff; // the rows, per head with mla
    const int64_t nh; // the heads with mla
    const int64_t nb; // the tokens
    const bool    gated; // sigmoid(gate) times the output of the first one

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_Q8_1_CHAIN";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return gated ? VARS_TO_STR7(type, mla, k, ff, nh, nb, gated) : VARS_TO_STR6(type, mla, k, ff, nh, nb);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_q8_1_chain(ggml_type type = GGML_TYPE_Q8_0, bool mla = false, int64_t k = 1024, int64_t ff = 1536,
            int64_t nh = 1, int64_t nb = 1, bool gated = false)
        : type(type), mla(mla), k(k), ff(ff), nh(nh), nb(nb), gated(gated) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cur;
        if (mla) {
            ggml_tensor * kqv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, nh, nb);
            ggml_tensor * wv  = ggml_new_tensor_3d(ctx, type, k, ff, nh);
            cur = ggml_mul_mat(ctx, wv, ggml_permute(ctx, kqv, 0, 2, 1, 3));
            cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
            cur = ggml_reshape_2d(ctx, cur, ff*nh, nb);
        } else {
            ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, nb);
            ggml_tensor * wu   = ggml_new_tensor_2d(ctx, type, k, ff);
            ggml_tensor * wg   = ggml_new_tensor_2d(ctx, type, k, ff);
            ggml_tensor * up   = ggml_mul_mat(ctx, wu, x);
            ggml_tensor * gate = ggml_mul_mat(ctx, wg, x);
            cur = ggml_swiglu_split(ctx, gate, up);
        }
        if (gated) {
            // computed before the first matvec, as a leaf is
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cur->ne[0], nb);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, cur);
            }
            cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, gate));
        }
        ggml_tensor * wo  = ggml_new_tensor_2d(ctx, type, cur->ne[0], 512);
        ggml_tensor * out = ggml_mul_mat(ctx, wo, cur);
        ggml_set_name(out, "out");
        return out;
    }
};

// Weight scale modes: 0 = none unless required, 1 = scalar, 2 = per expert (per row for dense), 3 = per row and expert.
static ggml_tensor * moe_mul_mat(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids, int scale) {
    if (scale == 0 && ggml_needs_scale(w->type)) {
        scale = 1;
    }
    ggml_tensor * scale_w = nullptr;
    ggml_tensor * scale_a = nullptr;
    if (scale == 1) {
        scale_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    } else if (scale == 2) {
        scale_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ids ? w->ne[2] : w->ne[1]);
    } else if (scale == 3) {
        scale_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[1], w->ne[2]);
    }
    if (scale_w) {
        scale_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    }
    return ids ? ggml_mul_mat_id_ext(ctx, w, x, ids, scale_w, scale_a) : ggml_mul_mat_ext(ctx, w, x, scale_w, scale_a);
}

// The MoE down projection and expert sum as llama-graph builds them.
struct test_moe_down_sum : public test_case {
    const ggml_type type;
    const int n_mats, n_used;
    const int64_t m, k;
    const int bias;     // per-expert biases (ADD_ID) before the routing weights, as in gpt-oss: 1 a bias tensor, 2 the projection itself
    const int64_t n;    // tokens
    const int scale;    // weight scales, see moe_mul_mat
    const int w_layout; // the routing weights: 0 is [1, n_used, n], 1 is [2, n_used/2, n] (broadcast), 2 is a view at byte offset 4
    const int64_t up;   // > 0: the rows of a projection that reads the sum (a latent MoE)

    std::string vars() override {
        std::string s = VARS_TO_STR9(type, n_mats, n_used, m, k, bias, n, scale, w_layout);
        return up > 0 ? s + "," + VAR_TO_STR(up) : s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_DOWN_SUM";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_moe_down_sum(ggml_type type = GGML_TYPE_Q4_K, int n_mats = 32, int n_used = 8, int64_t m = 256, int64_t k = 512,
                      int bias = 0, int64_t n = 1, int scale = 0, int w_layout = 0, int64_t up = 0)
        : type(type), n_mats(n_mats), n_used(n_used), m(m), k(k), bias(bias), n(n), scale(scale), w_layout(w_layout), up(up) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor_3d(ctx, type, k, m, n_mats);
        ggml_tensor * act = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n);
        // Match the top-k ID view, with n_used slots per token and an n_mats row stride.
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        if (n_mats != n_used) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        }
        ggml_tensor * w = nullptr;
        if (w_layout == 1) {
            w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, n_used / 2, n);
        } else if (w_layout == 2) {
            ggml_tensor * w_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_used * n + 1);
            w = ggml_view_3d(ctx, w_all, 1, n_used, n, sizeof(float), n_used * sizeof(float), sizeof(float));
        } else {
            w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n);
        }
        ggml_tensor * mm = moe_mul_mat(ctx, a, act, ids, scale);
        if (bias) {
            GGML_ASSERT(bias == 1 || (n_used == n_mats && n == 1));
            mm = ggml_add_id(ctx, mm, bias == 2 ? mm : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats), ids);
        }
        ggml_tensor * experts = ggml_mul(ctx, mm, w);
        std::vector<ggml_tensor *> views(n_used);
        for (int e = 0; e < n_used; ++e) {
            views[e] = ggml_view_2d(ctx, experts, m, n, experts->nb[2], e * experts->nb[1]);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[e]);
            }
        }
        ggml_tensor * out = views[0];
        for (int e = 1; e < n_used; ++e) {
            out = ggml_add(ctx, out, views[e]);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
        }
        if (up > 0) {
            out = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, m, up), out);
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats);
    }
};

enum mul_mat_add_mode {
    MUL_MAT_ADD_MM_RES,     // mm + res
    MUL_MAT_ADD_RES_MM,     // res + mm
    MUL_MAT_ADD_ROW,        // mm + a one-row res, which a same-shape fusion must leave alone
    MUL_MAT_ADD_RES_INPLACE, // res += mm
    MUL_MAT_ADD_B_INPLACE,   // b += mm: the sum overwrites the mat-mul input (m == k)
    MUL_MAT_ADD_MM_MM,       // mm2 + mm: the residual is itself a mat-mul output, so both operands are MUL_MAT
};

static std::string var_to_str(mul_mat_add_mode mode) {
    switch (mode) {
        case MUL_MAT_ADD_MM_RES:      return "mm+res";
        case MUL_MAT_ADD_RES_MM:      return "res+mm";
        case MUL_MAT_ADD_ROW:         return "mm+row";
        case MUL_MAT_ADD_RES_INPLACE: return "res+=mm";
        case MUL_MAT_ADD_B_INPLACE:   return "b+=mm";
        case MUL_MAT_ADD_MM_MM:       return "mm2+mm";
    }
    return "unknown";
}

// mul_mat followed by an add of a residual, which backends may fuse into the mat-mul
struct test_mul_mat_add : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const mul_mat_add_mode mode;
    const ggml_type type_dst; // type of the mat-mul results
    const ggml_type type_res; // type of the residual

    test_mul_mat_add(ggml_type type_a, int64_t m, int64_t n, int64_t k, mul_mat_add_mode mode = MUL_MAT_ADD_MM_RES,
            ggml_type type_dst = GGML_TYPE_F32, ggml_type type_res = GGML_TYPE_F32)
        : type_a(type_a), m(m), n(n), k(k), mode(mode), type_dst(type_dst), type_res(type_res) {
        GGML_ASSERT(mode != MUL_MAT_ADD_B_INPLACE || m == k);
    }

    std::string vars() override {
        std::string s = VARS_TO_STR5(type_a, m, n, k, mode);
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        if (type_res != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_res);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ADD";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, type_a,        k, m);
        ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * res = ggml_new_tensor_2d(ctx, type_res, m, mode == MUL_MAT_ADD_ROW ? 1 : n);

        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * mm  = ggml_mul_mat(ctx, a, b);
        ggml_tensor * out = nullptr;
        switch (mode) {
            case MUL_MAT_ADD_MM_RES:
            case MUL_MAT_ADD_ROW:         out = ggml_add(ctx, mm, res);         break;
            case MUL_MAT_ADD_RES_MM:      out = ggml_add(ctx, res, mm);         break;
            case MUL_MAT_ADD_RES_INPLACE: out = ggml_add_inplace(ctx, res, mm); break;
            case MUL_MAT_ADD_B_INPLACE:   out = ggml_add_inplace(ctx, b, mm);   break;
            case MUL_MAT_ADD_MM_MM:
                {
                    ggml_tensor * a2  = ggml_new_tensor_2d(ctx, type_a, k, m);
                    ggml_tensor * mm2 = ggml_mul_mat(ctx, a2, b);
                    out = ggml_add(ctx, mm2, mm);
                } break;
        }
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        ggml_set_name(out, "out");

        return out;
    }
};

// A mul_mat followed by a chain of elementwise ops (bias, activation, gate, ...), which a backend
// may fuse into the mat-mul. Each entry of ops is one of:
// - add, sub, mul, div: x op o, with a new operand o; rsub and rdiv compute o - x and o / x
// - scale, reshape, or the name of a unary op
// - the name of a GLU op (split form), with x as the activated input, or with a "b:" prefix as
//   the multiplier
// - set_rows or set_rows_f32 (last): store the columns of x as rows of an f16 or f32 tensor
struct test_mul_mat_epilogue : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::vector<std::string> ops;
    const ggml_type type_operand;
    const bool broadcast; // the operands have one column, which is broadcast to all n
    // The weight scale: 0 none, 1 one value, 2 one per row, 3 one per row in a strided view. The
    // mat-vec applies 1 and 2 before the epilogue; 3 is applied by a later dispatch.
    const int weight_scale;

    test_mul_mat_epilogue(ggml_type type_a, int64_t m, int64_t n, int64_t k, std::vector<std::string> ops,
                          ggml_type type_operand = GGML_TYPE_F32, bool broadcast = false, int weight_scale = 0)
        : type_a(type_a), m(m), n(n), k(k), ops(std::move(ops)), type_operand(type_operand), broadcast(broadcast),
          weight_scale(weight_scale) {}

    std::string vars() override {
        std::string chain;
        for (const std::string & op : ops) {
            chain += (chain.empty() ? "" : "+") + op;
        }
        return VARS_TO_STR8(type_a, m, n, k, chain, type_operand, broadcast, weight_scale);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_EPILOGUE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // The same tolerances as MUL_MAT: src1 may be quantized to FP4 on Blackwell, or converted to FP8 on backends
        // with native FP8.
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    void initialize_tensors(ggml_context * ctx) override {
        // The rounding error of the mat-mul (e.g. of f16 weights) grows with the size of its results,
        // and exp turns it into a relative error of the same size. So with exp the inputs are smaller,
        // which keeps the results near 1.
        const float range = std::find(ops.begin(), ops.end(), "exp") != ops.end() ? 0.25f : 1.0f;
        const bool rdiv = std::find(ops.begin(), ops.end(), "rdiv") != ops.end();
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                // distinct destination rows for set_rows
                std::vector<int64_t> rows(ggml_nelements(t));
                for (size_t i = 0; i < rows.size(); ++i) {
                    rows[i] = 2 * i + 1;
                }
                ggml_backend_tensor_set(t, rows.data(), 0, ggml_nbytes(t));
                continue;
            }
            // keep the operands away from zero, since some ops divide by them
            if (strncmp(t->name, "operand", 7) == 0) {
                init_tensor_uniform(t, 0.5f, 1.0f);
            } else if (rdiv) {
                // The matmul is the denominator. Positive inputs prevent cancellation.
                init_tensor_uniform(t, 0.125f, 0.25f);
            } else {
                init_tensor_uniform(t, -range, range);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * s = nullptr;
        if (weight_scale == 1) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (weight_scale == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (weight_scale == 3) {
            // every other float of a [2, m] tensor (from the start, since Vulkan binds the scale unaligned)
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, m);
            s = ggml_view_2d(ctx, s, 1, m, s->nb[1], 0);
            s = ggml_permute(ctx, s, 1, 0, 2, 3);
        }
        ggml_tensor * x = ggml_mul_mat_ext(ctx, a, b, s, nullptr);

        for (const std::string & op : ops) {
            if (op == "reshape") {
                // [m, n] -> [m, 1, n], like the GDN gate projections
                x = ggml_reshape_3d(ctx, x, x->ne[0], 1, ggml_nelements(x) / x->ne[0]);
                continue;
            }
            if (op == "sqr") {
                x = ggml_sqr(ctx, x);
                continue;
            }
            if (op == "scale") {
                x = ggml_scale_bias(ctx, x, 0.75f, 0.25f);
                continue;
            }
            if (op == "set_rows" || op == "set_rows_f32") {
                ggml_tensor * dst  = ggml_new_tensor_4d(ctx, op == "set_rows" ? GGML_TYPE_F16 : GGML_TYPE_F32,
                                                        x->ne[0], 2 * x->ne[1] + 1, x->ne[2], x->ne[3]);
                ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, x->ne[1], x->ne[2], x->ne[3]);
                x = ggml_set_rows(ctx, dst, x, rows);
                continue;
            }
            ggml_unary_op unary = GGML_UNARY_OP_COUNT;
            for (int u = 0; u < GGML_UNARY_OP_COUNT; ++u) {
                std::string name = ggml_unary_op_name((ggml_unary_op) u);
                std::transform(name.begin(), name.end(), name.begin(), ::tolower);
                if (name == op) {
                    unary = (ggml_unary_op) u;
                }
            }
            if (unary != GGML_UNARY_OP_COUNT) {
                x = ggml_unary(ctx, x, unary);
                continue;
            }
            const bool x_is_b = op.rfind("b:", 0) == 0;
            const std::string glu_name = x_is_b ? op.substr(2) : op;
            ggml_glu_op glu = GGML_GLU_OP_COUNT;
            for (int g = 0; g < GGML_GLU_OP_COUNT; ++g) {
                std::string name = ggml_glu_op_name((ggml_glu_op) g);
                std::transform(name.begin(), name.end(), name.begin(), ::tolower);
                if (name == glu_name) {
                    glu = (ggml_glu_op) g;
                }
            }
            if (glu != GGML_GLU_OP_COUNT) {
                ggml_tensor * o = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, x->ne);
                ggml_set_name(o, "glu_operand");
                ggml_tensor * a = x_is_b ? o : x;
                ggml_tensor * b = x_is_b ? x : o;
                x = glu == GGML_GLU_OP_SWIGLU_OAI ? ggml_swiglu_oai(ctx, a, b, 1.702f, 7.0f) : ggml_glu_split(ctx, a, b, glu);
                continue;
            }
            int64_t ne[GGML_MAX_DIMS] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
            if (broadcast) {
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    ne[d] = 1;
                }
            }
            ggml_tensor * o = ggml_new_tensor(ctx, type_operand, GGML_MAX_DIMS, ne);
            ggml_set_name(o, "operand");
            if      (op == "add")  { x = ggml_add(ctx, x, o); }
            else if (op == "sub")  { x = ggml_sub(ctx, x, o); }
            else if (op == "mul")  { x = ggml_mul(ctx, x, o); }
            else if (op == "div")  { x = ggml_div(ctx, x, o); }
            else if (op == "rsub") { x = ggml_sub(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), GGML_TYPE_F32), x); }
            else if (op == "rdiv") { x = ggml_div(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), GGML_TYPE_F32), x); }
            else { GGML_ABORT("unknown op %s", op.c_str()); }
        }
        ggml_set_name(x, "out");
        return x;
    }
};

// An OUT_PROD followed by elementwise ops a backend may fuse into it, as in the depth mix of Inkling 2:
// [n, Q, T] = states [n, k, T] times the transposed scores [k, Q, T]. With query, the ops follow a strided
// view of one query's output instead. Each entry of ops is scale, tanh, or mul or add with a new operand.
struct test_out_prod_epilogue : public test_case {
    const bool query;
    const std::vector<std::string> ops;

    test_out_prod_epilogue(bool query, std::vector<std::string> ops)
        : query(query), ops(std::move(ops)) {}

    std::string vars() override {
        std::string chain;
        for (const std::string & op : ops) {
            chain += (chain.empty() ? "" : "+") + op;
        }
        return VARS_TO_STR2(query, chain);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "OUT_PROD_EPILOGUE";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n = 64, k = 6, Q = 3, T = 5;
        ggml_tensor * states = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, k, T);
        ggml_tensor * scores = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, Q, T);
        ggml_tensor * x = ggml_out_prod(ctx, states, ggml_transpose(ctx, scores));
        if (query) {
            x = ggml_view_2d(ctx, x, n, T, x->nb[2], x->nb[1]);
        }

        for (const std::string & op : ops) {
            if (op == "scale") {
                x = ggml_scale(ctx, x, 0.5f);
            } else if (op == "tanh") {
                x = ggml_tanh(ctx, x);
            } else {
                ggml_tensor * o = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, x->ne);
                ggml_set_name(o, "operand");
                x = op == "mul" ? ggml_mul(ctx, x, o) : ggml_add(ctx, x, o);
            }
        }
        ggml_set_name(x, "out");
        return x;
    }
};

// Mat-vecs whose result is split into parts (slices, permutations) that are processed and stored
// separately, as when a fused projection is split up afterwards. A backend may fuse each part's ops
// into the mat-vec.
struct test_mul_mat_branches : public test_case {
    const ggml_type type_a;
    const int64_t n;
    const std::string pattern;
    std::vector<ggml_tensor *> outputs;

    test_mul_mat_branches(ggml_type type_a, int64_t n, std::string pattern)
        : type_a(type_a), n(n), pattern(std::move(pattern)) {}

    std::string vars() override { return VARS_TO_STR3(type_a, n, pattern); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_BRANCHES";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }

    double max_nmse_err() override {
        // with a quantized a, the CPU also quantizes b, which shows with k = 256 (also unfused)
        return ggml_is_quantized(type_a) ? 2e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t k = 256;
        outputs.clear();
        auto output = [&](ggml_tensor * t, const char * name) {
            ggml_set_name(t, name);
            outputs.push_back(t);
            ggml_build_forward_expand(gf, t);
            return t;
        };
        if (pattern == "permute") {
            // per-head projections [m, n, h] made contiguous as [m, h, n] (MLA)
            const int64_t m = 64, h = 6;
            ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, k, m, h);
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, h);
            ggml_tensor * x = ggml_mul_mat(ctx, a, b);
            return output(ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)), "out");
        }
        const int64_t m = 160;
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * x = ggml_mul_mat(ctx, a, b);
        const size_t f = sizeof(float);
        if (pattern == "slices") {
            // split like Mamba-2's in_proj into z | xbc | dt, where xbc is read by an op that
            // can't be fused
            output(ggml_cont(ctx, ggml_view_2d(ctx, x, 64, n, x->nb[1], 0)), "z");
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            output(ggml_add(ctx, ggml_cont(ctx, ggml_view_2d(ctx, x, 16, n, x->nb[1], 144 * f)), bias), "dt");
            return output(ggml_sin(ctx, ggml_view_2d(ctx, x, 80, n, x->nb[1], 64 * f)), "out");
        }
        if (pattern == "heads") {
            // per-head slices of a [128 + 32, n] projection, viewed as strided [32, 4, n] and made contiguous
            output(ggml_cont(ctx, ggml_view_3d(ctx, x, 32, 4, n, 32 * f, x->nb[1], 0)), "q");
            return output(ggml_cont(ctx, ggml_view_2d(ctx, x, 32, n, x->nb[1], 128 * f)), "out");
        }
        if (pattern == "cpy") {
            // copied into a strided f16 view of a bigger tensor, like a cache
            ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * m, n + 1);
            ggml_tensor * view  = ggml_view_2d(ctx, cache, m, n, cache->nb[1], m * ggml_type_size(GGML_TYPE_F16));
            ggml_tensor * o     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_cpy(ctx, ggml_add(ctx, x, o), view), "out");
        }
        if (pattern == "inplace") {
            // an in-place op, whose output is a view of x
            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_add_inplace(ctx, ggml_scale(ctx, x, 0.5f), o), "out");
        }
        if (pattern == "cpy_transposed") {
            // copied into a transposed view
            ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, m);
            return output(ggml_cpy(ctx, x, ggml_transpose(ctx, dst)), "out");
        }
        if (pattern == "concat_conv") {
            // the conv input of a Mamba or GDN layer: the state, followed by xbc transposed, along dim 0
            ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 128);
            ggml_tensor * xbc   = ggml_transpose(ctx, ggml_view_2d(ctx, x, 128, n, x->nb[1], 0));
            return output(ggml_concat(ctx, state, xbc, 0), "out");
        }
        if (pattern == "concat_rows") {
            // x first, then the other rows; x is the bigger part, so some threads copy nothing
            ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, 2);
            ggml_tensor * o    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_concat(ctx, ggml_add(ctx, x, o), rows, 1), "out");
        }
        if (pattern == "multi_use") {
            // a value that is also read by another node, so it is stored and also processed further
            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            ggml_tensor * y = ggml_add(ctx, x, o);
            output(ggml_mul(ctx, y, o), "z");
            return output(ggml_sin(ctx, y), "out");
        }
        GGML_ABORT("unknown pattern %s", pattern.c_str());
    }
};

// Graphs where fusing nodes would be wrong or tricky, mostly because outputs share memory with inputs
// or with each other. A backend must give the same result as without fusion, or not fuse.
struct test_epilogue_alias : public test_case {
    const std::string mode;
    std::vector<ggml_tensor *> outputs;

    test_epilogue_alias(std::string mode) : mode(std::move(mode)) {}

    std::string vars() override { return VARS_TO_STR1(mode); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "EPILOGUE_ALIAS";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        outputs.clear();
        ggml_tensor * out = nullptr;
        if (mode == "scatter") {
            // set_rows(b, relu(a) * b, reversed rows) writes rows of b that other threads still read.
            // With many long rows, the threads that write the last rows run before the ones that read
            // them, so the race shows.
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 64);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 64);
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 64);
            ggml_set_name(ids, "ids");
            out = ggml_set_rows(ctx, b, ggml_mul(ctx, ggml_relu(ctx, a), b), ids);
        } else if (mode == "double_store") {
            // two copies into the same tensor; the second copy's values must remain
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
            ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * c = ggml_cpy(ctx, ggml_view_1d(ctx, x, 64, x->nb[1]), d);
            out = ggml_cpy(ctx, ggml_view_1d(ctx, x, 64, 0), c);
        } else if (mode == "empty_concat") {
            // an empty anchor
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 0, 4);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
            out = ggml_concat(ctx, ggml_relu(ctx, a), b, 0);
        } else if (mode == "reshape_rms") {
            // add, reshape to one row, rms_norm: the add's rows differ from the norm's row
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1024);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1024);
            ggml_tensor * x = ggml_scale(ctx, ggml_reshape_1d(ctx, ggml_add(ctx, a, b), 512 * 1024), 0.5f);
            out = ggml_rms_norm(ctx, x, 1e-6f);
        } else if (mode == "concat_rms") {
            // add, concat, rms_norm: the concat makes the norm's row longer than the add's
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            out = ggml_rms_norm(ctx, ggml_concat(ctx, ggml_add(ctx, a, b), c, 0), 1e-6f);
        } else if (mode == "inplace_branch") {
            // one branch scales x in place, and another branch then reads x, which must be the scaled value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * y = ggml_relu(ctx, ggml_scale_inplace(ctx, x, 5.0f));
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_scale(ctx, x, 3.0f);
        } else if (mode == "inplace_reader") {
            // a branch scales x in place, and a later node reads x, which must be the scaled value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * y = ggml_relu(ctx, ggml_scale_inplace(ctx, x, 5.0f));
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_sum_rows(ctx, x);
        } else if (mode == "empty_concat_operand") {
            // a concat whose other part is empty (only Vulkan validation shows a wrong binding)
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 0);
            out = ggml_concat(ctx, ggml_relu(ctx, a), b, 0);
        } else if (mode == "empty_view_concat") {
            // an empty view of the anchor's value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            out = ggml_concat(ctx, ggml_view_1d(ctx, x, 0, 0), b, 0);
        } else if (mode == "matvec_cpy_misaligned" || mode == "matvec_id_cpy_misaligned") {
            // a mat-vec's result copied to a view at an unaligned byte offset
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 1);
            ggml_tensor * x = nullptr;
            if (mode == "matvec_cpy_misaligned") {
                x = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64), b);
            } else {
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
                ggml_set_name(ids, "ids");
                x = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 64, 4), b, ids);
                ggml_set_name(x->src[0], "copy_weights");
                ggml_set_name(b, "copy_input");
            }
            ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 65);
            out = ggml_cpy(ctx, x, ggml_view_1d(ctx, d, 64, sizeof(float)));
        } else if (mode == "rope_ff_alias") {
            // rope's result copied over its own frequency factors, which every row reads. With many
            // rows, some threads read them after others have overwritten them, so the race shows.
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 64, 64);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64);
            ggml_tensor * ff  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128 * 64 * 64);
            ggml_set_name(pos, "pos");
            ggml_set_name(ff, "ff");
            ggml_tensor * r = ggml_rope_ext(ctx, x, pos, ff, 128, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            out = ggml_cpy(ctx, r, ff);
        } else if (mode == "branch_store_operand") {
            // in graph order, y reads b before the copy overwrites it; the copy's branch is found first
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * v = ggml_scale(ctx, x, 2.0f);
            ggml_build_forward_expand(gf, v);
            ggml_tensor * y = ggml_mul(ctx, x, b);
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_cpy(ctx, v, b);
        } else if (mode == "permuted_view") {
            // An in-place add into a permuted tensor ends the trunk, so a view of the result's memory
            // isn't a range of the trunk's elements. The view has a reader outside the fusion.
            ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * x = ggml_add_inplace(ctx, ggml_permute(ctx, t, 0, 2, 1, 3), ggml_add(ctx, a, b));
            ggml_tensor * v = ggml_view_1d(ctx, x, 1024, 0);
            out = ggml_scale(ctx, v, 2.0f);
            ggml_build_forward_expand(gf, out);
            ggml_tensor * y = ggml_sum_rows(ctx, v);
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
        }
        ggml_set_name(out, "out");
        outputs.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue; // e.g. a copy's result: initializing it would overwrite the tensor it views
            }
            if (t->type == GGML_TYPE_I64) {
                std::vector<int64_t> ids(t->ne[0]);
                for (int64_t i = 0; i < t->ne[0]; ++i) {
                    ids[i] = t->ne[0] - 1 - i;
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_I32) {
                // an expert id, or a position
                std::vector<int32_t> v(ggml_nelements(t), strcmp(t->name, "pos") == 0 ? 3 : 1);
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "copy_weights") == 0 || strcmp(t->name, "copy_input") == 0) {
                // The input selects column zero. Each weight row produces its exact 1-based row number.
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (int64_t row = 0; row < ggml_nrows(t); ++row) {
                    data[row * t->ne[0]] = float(row + 1);
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "ff") == 0) {
                init_tensor_uniform(t, 1.0f, 2.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_mul_mat_fusion : public test_case {
    const ggml_type type;
    const ggml_glu_op glu_op;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const bool use_id;
    const int n_mats;
    const int n_used;
    const bool b;        // broadcast b matrix (only for use_id)
    const bool with_bias;
    const bool with_gate;
    const bool with_lane_scale;
    std::array<int64_t, 2> batch_dims;
    const bool skip; // set some ids to a negative value (only for use_id)
    const ggml_type type_b; // type of the input
    const ggml_type type_dst; // type of the mat-mul results

    enum gate_up_variant { NORMAL, GATE_OUTPUT, MERGED_GATE_READER, GATE_ONLY, MERGED_GATE_ONLY, GATE_AS_SCALE, ZERO_EXPERT_STRIDE };
    struct gate_up_options {
        int experts, used;
        bool bias = false;
        int scale = 0;
        gate_up_variant variant = NORMAL;
    };
    bool gate_up_only = false;
    int scale = 0;
    gate_up_variant variant = NORMAL;
    std::vector<ggml_tensor *> verify;

    test_mul_mat_fusion(ggml_type type, ggml_glu_op op, int64_t m, int64_t n, int64_t k,
                        bool use_id = false, int n_mats = 1, int n_used = 1, bool b = false, bool with_bias = false, bool with_gate = true,
                        bool with_lane_scale = false, std::array<int64_t, 2> batch_dims = {4, 2}, bool skip = false,
                        ggml_type type_b = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32)
    : type(type), glu_op(op), m(m), n(n), k(k), use_id(use_id), n_mats(n_mats), n_used(n_used), b(b), with_bias(with_bias),
        with_gate(with_gate), with_lane_scale(with_lane_scale), batch_dims(batch_dims), skip(skip), type_b(type_b), type_dst(type_dst) {
        if (use_id) {
            GGML_ASSERT(n_used <= n_mats);
        }
    }

    test_mul_mat_fusion(ggml_type type, ggml_glu_op op, int64_t tokens, int64_t rows, int64_t k, gate_up_options opts)
        : test_mul_mat_fusion(type, op, tokens, rows, k, opts.experts > 0, opts.experts, opts.used, opts.experts > 0,
                              opts.bias, true, false, {1, 1}) {
        gate_up_only = true;
        scale = opts.scale;
        variant = opts.variant;
    }

    std::string vars() override {
        std::string s = VARS_TO_STR14(type, glu_op, m, n, k, use_id, n_mats, n_used, b, with_bias, with_gate, with_lane_scale, batch_dims, skip);
        if (type_b != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_b);
        }
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        if (gate_up_only) {
            s += ",gate_up_only=1," + VARS_TO_STR2(scale, variant);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return !gate_up_only && use_id && (with_lane_scale || ggml_needs_scale(type)); }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * ffn_gate, ggml_tensor * ffn_up) {
        ggml_tensor * out = nullptr;
        if (with_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                out = ggml_swiglu_oai(ctx, ffn_gate, ffn_up, alpha, limit);
            } else if (glu_op == GGML_GLU_OP_SWIGLU_CLAMP) {
                const float limit = gate_up_only ? 7.0f : 10.0f;
                out                   = ggml_swiglu_clamp(ctx, ffn_gate, ffn_up, limit);
            } else {
                out = ggml_glu_split(ctx, ffn_gate, ffn_up, glu_op);
            }
        }
        return out;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = build_graph_impl(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        return out;
    }

    ggml_tensor * build_graph_impl(ggml_context * ctx, ggml_context * ctx_weights) {
        ggml_tensor * ids = nullptr;
        ggml_tensor * cur;
        if (use_id) {
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, m);
            ggml_set_name(ids, "ids");
            if (n_mats != n_used) {
                ids = ggml_view_2d(ctx, ids, n_used, m, ids->nb[1], 0);
            }
            cur = ggml_new_tensor_3d(ctx, type_b, k, b ? 1 : n_used, m);
            ggml_set_name(cur, "cur");
        } else {
            cur = ggml_new_tensor_4d(ctx, type_b, k, m, batch_dims[0], batch_dims[1]);
        }

        auto weights = [&](int64_t rows) {
            if (!use_id) {
                return ggml_new_tensor_4d(ctx, type, k, rows, batch_dims[0], batch_dims[1]);
            }
            ggml_tensor * w = ggml_new_tensor_3d(ctx, type, k, rows, n_mats);
            if (variant == ZERO_EXPERT_STRIDE) {
                GGML_ASSERT(n_mats == 1 && n_used == 1);
                w = ggml_view_3d(ctx, w, k, rows, 1, w->nb[1], 0, 0);
            }
            return w;
        };
        auto project = [&](ggml_tensor * w, ggml_tensor * gate_scale = nullptr) {
            ggml_tensor * mm;
            if (gate_scale) {
                mm = ggml_mul_mat_id_ext(ctx, w, cur, ids, gate_scale, nullptr);
            } else if (gate_up_only) {
                mm = moe_mul_mat(ctx, w, cur, ids, scale);
            } else {
                ggml_tensor * sw = nullptr;
                if (with_lane_scale || ggml_needs_scale(type)) {
                    sw = ggml_new_tensor_1d(ids ? ctx_weights : ctx, GGML_TYPE_F32, ids ? n_mats : 1);
                }
                mm = ids ? ggml_mul_mat_id_ext(ctx, w, cur, ids, sw, nullptr) : ggml_mul_mat_ext(ctx, w, cur, sw, nullptr);
            }
            if (with_bias) {
                if (ids) {
                    mm = ggml_add_id(ctx, mm, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_mats), ids);
                } else {
                    mm = ggml_add(ctx, mm, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n, 1, batch_dims[0], batch_dims[1]));
                }
            }
            return mm;
        };

        ggml_tensor * gate = nullptr;
        ggml_tensor * up;
        if (variant == MERGED_GATE_READER || variant == MERGED_GATE_ONLY) {
            ggml_tensor * gu = project(weights(2 * n));
            gate = ggml_view_3d(ctx, gu, n, n_used, m, gu->nb[1], gu->nb[2], 0);
            up   = ggml_view_3d(ctx, gu, n, n_used, m, gu->nb[1], gu->nb[2], n * gu->nb[0]);
        } else {
            ggml_tensor * gate_w = with_gate ? weights(n) : nullptr;
            ggml_tensor * up_w = weights(n);
            gate = with_gate ? project(gate_w) : nullptr;
            up = project(up_w, variant == GATE_AS_SCALE ? gate : nullptr);
        }
        ggml_tensor * out = with_gate ? build_gate(ctx, gate, up) : up;
        if (variant == GATE_OUTPUT) {
            ggml_set_output(gate);
            verify = { gate, out };
        } else if (variant == MERGED_GATE_READER) {
            out = ggml_add(ctx, out, ggml_scale(ctx, gate, 0.5f));
        } else if (variant == GATE_ONLY || variant == MERGED_GATE_ONLY) {
            if (mode == MODE_TEST) {
                ggml_build_forward_order(gf, out);
            }
            return gate;
        }
        if (!gate_up_only) {
            if (ids) {
                out = ggml_mul(ctx, out, ggml_new_tensor_3d(ctx, out->type, 1, n_used, m));
            } else {
                out = ggml_add(ctx, out, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n, 1, batch_dims[0], batch_dims[1]));
            }
        }
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (!use_id) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
                init_tensor_uniform(t);
            }
        } else {
            init_mul_mat_id_tensors(ctx, n_mats, skip);
            if (variant == ZERO_EXPERT_STRIDE) {
                const int32_t skip_id = -1;
                ggml_backend_tensor_set(ggml_get_tensor(ctx, "ids"), &skip_id, 0, sizeof(skip_id));
            }
        }
    }

    double max_nmse_err() override {
        return gate_up_only ? 5e-4 : 5e-3;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // 4-bit activations on Blackwell, see test_mul_mat
        if (type == GGML_TYPE_NVFP4 && !graph_mul_mat_hi_prec_act(gf, use_id ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }
};

// Fused gate/up/GLU with GGML_PREC_Q8 on src1, e.g. a W4A16 NVFP4 checkpoint (W4A8, see test_mul_mat_w4a8)
struct test_mul_mat_fusion_w4a8 : public test_mul_mat_fusion {
    using test_mul_mat_fusion::test_mul_mat_fusion;
    using test_mul_mat_fusion::build_graph;

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_fusion::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION_W4A8";
    }
};

// FP4 W4A4 path requested by the graph (GGML_PREC_Q4 on src1), also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_fusion_w4a4_req : public test_mul_mat_fusion {
    using test_mul_mat_fusion::test_mul_mat_fusion;
    using test_mul_mat_fusion::build_graph;

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_fusion::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION_W4A4_REQ";
    }
};

// GGML_OP_GROUP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_group_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    int num_groups;
    float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GROUP_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 1, 1, 1},
            int num_groups = 4,
            float eps = 1e-5f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = ggml_add(ctx, m, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_L2_NORM x N: independent same-shape norms in one graph (strided qkv views or
// contiguous), consuming adds nested so the norms stay adjacent in the graph.
struct test_l2_norm_batch : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const int                    n_norms;
    const float                  eps;
    const bool                   strided;

    std::string vars() override { return VARS_TO_STR5(type, ne, n_norms, eps, strided); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "L2_NORM_BATCH"; }
    bool run_whole_graph() override { return true; }

    test_l2_norm_batch(ggml_type type = GGML_TYPE_F32, std::array<int64_t, 4> ne = { 128, 16, 16, 1 },
                       int n_norms = 4, float eps = 1e-12f, bool strided = true)
        : type(type), ne(ne), n_norms(n_norms), eps(eps), strided(strided) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(n_norms >= 2 && n_norms <= 8);
        ggml_tensor * parent = nullptr;
        if (strided) {
            parent = ggml_new_tensor_4d(ctx, type, ne[0], ne[1] * n_norms, ne[2], ne[3]);  // qkv buffer
        }
        ggml_tensor * norms[8] = {};
        for (int t = 0; t < n_norms; ++t) {
            ggml_tensor * src;
            if (strided) {
                src = ggml_view_4d(ctx, parent, ne[0], ne[1], ne[2], ne[3], parent->nb[1], parent->nb[2],
                                   parent->nb[3], t * ne[1] * parent->nb[1]);
            } else {
                src = ggml_new_tensor(ctx, type, 4, ne.data());
            }
            norms[t] = ggml_l2_norm(ctx, src, eps);
        }
        ggml_tensor * out = norms[n_norms - 1];
        for (int t = n_norms - 2; t >= 0; --t) {
            out = ggml_add(ctx, norms[t], out);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// GET_ROWS -> MUL_MAT -> ADD -> POOL_2D (max): the block maxima of masked scores of gathered rows, as the MiniMax-M3 MSA
//   indexer computes them at decode (one CUDA launch)
struct test_get_rows_dot_max : public test_case {
    const int64_t n_kv;
    const int64_t n_rows;
    const int64_t n_h;
    const int     blk;
    const int64_t ns;

    ggml_tensor * out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GET_ROWS_DOT_MAX";
    }

    std::string vars() override {
        return VARS_TO_STR5(n_kv, n_rows, n_h, blk, ns);
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { out }; }

    test_get_rows_dot_max(int64_t n_kv = 2048, int64_t n_rows = 1024, int64_t n_h = 4, int blk = 128, int64_t ns = 1)
        : n_kv(n_kv), n_rows(n_rows), n_h(n_h), blk(blk), ns(ns) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, n_kv, ns);
        ggml_set_name(k, "k");
        ggml_tensor * idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_rows, ns);
        ggml_set_name(idx, "idx");
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, n_h, 1, ns);
        ggml_set_name(q, "q");
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_rows, 1, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * g  = ggml_get_rows(ctx, k, idx);
        ggml_tensor * sc = ggml_mul_mat(ctx, ggml_reshape_4d(ctx, g, 128, n_rows, 1, ns), q);
        sc  = ggml_add_inplace(ctx, sc, m);
        out = ggml_pool_2d(ctx, sc, GGML_OP_POOL_MAX, blk, 1, blk, 1, 0, 0);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x6D78);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "idx") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                std::uniform_int_distribution<int32_t> cell(0, n_kv - 1);
                for (auto & c : data) {
                    c = cell(gen);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                // -inf on some rows, never on a whole block (an infinite result makes the error vacuous)
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = i % blk != 0 && gen() % 4 == 0 ? -INFINITY : dis(gen);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t);
            }
        }
    }
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif


// GET_ROWS_MEAN -> RMS_NORM * weight -> multi-section ROPE: the qwen4exp QSA key pooling, which CUDA fuses
struct test_get_rows_mean_norm_rope : public test_case {
    const ggml_type type;
    const int m;        // rows in the source
    const int n_out;    // rows out per stream
    const int n_stream;
    const int n_dims;
    const int mode;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GET_ROWS_MEAN_NORM_ROPE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR6(type, m, n_out, n_stream, n_dims, mode);
    }

    test_get_rows_mean_norm_rope(ggml_type type = GGML_TYPE_Q8_0, int m = 64, int n_out = 16, int n_stream = 1,
            int n_dims = 64, int mode = GGML_ROPE_TYPE_IMROPE)
        : type(type), m(m), n_out(n_out), n_stream(n_stream), n_dims(n_dims), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int n = 128;

        ggml_tensor * in = ggml_new_tensor_3d(ctx, type, n, m, n_stream);
        ggml_set_name(in, "in");
        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4*n_out, n_stream);
        ggml_set_name(rows, "rows");
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(w, "w");
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*n_out*n_stream);
        ggml_set_name(pos, "pos");

        // the reshapes of src/models/qwen4exp.cpp: rms_norm counts rows along ne1, rope one token per row
        ggml_tensor * out = ggml_get_rows_mean(ctx, in, rows, 4);
        out = ggml_reshape_3d(ctx, out, n, n_out*n_stream, 1);
        out = ggml_mul(ctx, ggml_rms_norm(ctx, out, 1e-6f), w);
        out = ggml_reshape_3d(ctx, out, n, 1, n_out*n_stream);
        int sections[4] = { 11, 11, 10, 0 };
        out = ggml_rope_multi(ctx, out, pos, nullptr, n_dims, sections, mode, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        out = ggml_reshape_3d(ctx, out, n, n_out, n_stream);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // small positions: at large angles the fast-math sin/cos of the CUDA rope drift from the CPU ones
                const int range = strcmp(t->name, "rows") == 0 ? m : 512;
                std::vector<int> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = rand() % range;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};
// GET_ROWS of key | gate rows -> softmax over the members of each pool -> weighted sum, then RMS_NORM * weight, then the
//   multi-section ROPE of the last columns: the pooled indexer keys of hy_v4_flash, which CUDA fuses up to each of the three, and
//   for one token with the LIGHTNING_INDEXER that reads them
struct test_kpool_keys : public test_case {
    const ggml_type type;
    const int n_embd;
    const int m;      // rows in the cache
    const int n_pool;
    const int stage;  // 0: pooled, 1: normed, 2: rotated, 3: scored, 4: one key put with those of 200 pools, all scored
    const int mode;
    const int n_tokens; // of the scores

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "KPOOL_KEYS";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR7(type, n_embd, m, n_pool, stage, mode, n_tokens);
    }

    test_kpool_keys(ggml_type type = GGML_TYPE_F16, int n_embd = 128, int m = 64, int n_pool = 13, int stage = 2,
            int mode = GGML_ROPE_TYPE_IMROPE, int n_tokens = 1)
        : type(type), n_embd(n_embd), m(m), n_pool(n_pool), stage(stage), mode(mode), n_tokens(n_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int kpool = 4;
        const int n_rot = 64;

        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, 2*n_embd, m);
        ggml_set_name(cache, "cache");
        ggml_tensor * members = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kpool*n_pool);
        ggml_set_name(members, "members");
        ggml_tensor * ape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, kpool);
        ggml_set_name(ape, "ape");
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_set_name(w, "w");
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (mode == GGML_ROPE_TYPE_NEOX ? 1 : 4)*n_pool);
        ggml_set_name(pos, "pos");

        // the ops of src/models/hy-v4-flash.cpp, build_pool_select
        ggml_tensor * rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cache, members), 2*n_embd, kpool, n_pool);
        ggml_tensor * key  = ggml_view_3d(ctx, rows, n_embd, kpool, n_pool, rows->nb[1], rows->nb[2], 0);
        ggml_tensor * gate = ggml_view_3d(ctx, rows, n_embd, kpool, n_pool, rows->nb[1], rows->nb[2], n_embd*sizeof(float));
        ggml_tensor * prob = ggml_cont(ctx, ggml_permute(ctx, ggml_add(ctx, gate, ape), 1, 0, 2, 3));
        prob = ggml_soft_max(ctx, ggml_reshape_2d(ctx, prob, kpool, n_embd*n_pool));
        prob = ggml_reshape_3d(ctx, prob, kpool, n_embd, n_pool);
        key  = ggml_cont(ctx, ggml_permute(ctx, key, 1, 0, 2, 3));
        ggml_tensor * out = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, prob, key)), n_embd, n_pool);
        if (stage >= 1) {
            out = ggml_mul(ctx, ggml_rms_norm(ctx, out, 1e-6f), w);
        }
        if (stage >= 2) {
            out = ggml_reshape_3d(ctx, out, n_embd, 1, n_pool);
            const int n_nope = n_embd - n_rot;
            ggml_tensor * front = ggml_view_3d(ctx, out, n_nope, 1, n_pool, out->nb[1], out->nb[2], 0);
            ggml_tensor * back  = ggml_view_3d(ctx, out, n_rot,  1, n_pool, out->nb[1], out->nb[2], n_nope*sizeof(float));
            back = ggml_reshape_4d(ctx, ggml_cont(ctx, back), 2, n_rot/2, 1, n_pool);
            back = ggml_cont(ctx, ggml_permute(ctx, back, 1, 0, 2, 3));
            back = ggml_reshape_3d(ctx, back, n_rot, 1, n_pool);
            int sections[4] = { 12, 10, 10, 0 };
            back = mode == GGML_ROPE_TYPE_NEOX ? ggml_rope_ext(ctx, back, pos, nullptr, n_rot, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) :
                ggml_rope_multi(ctx, back, pos, nullptr, n_rot, sections, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            out  = ggml_concat(ctx, ggml_cont(ctx, front), back, 0);
        }
        int n_scores = n_pool;
        if (stage == 4) {
            n_scores = 200;
            ggml_tensor * keys = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_scores + 3);
            ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_name(keys, "keys");
            ggml_set_name(idx,  "idx");
            keys = ggml_set_rows(ctx, keys, ggml_reshape_2d(ctx, out, n_embd, 1), idx);
            out  = ggml_view_3d(ctx, keys, n_embd, 1, n_scores, keys->nb[1], keys->nb[1], 0);
        }
        if (stage >= 3) {
            const int n_head = 16;
            ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_head, n_tokens);
            ggml_tensor * wh   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_tokens);
            ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_scores, n_tokens);
            ggml_set_name(q,    "q");
            ggml_set_name(wh,   "w_heads");
            ggml_set_name(mask, "mask");
            out = ggml_lightning_indexer(ctx, q, out, wh, mask);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // small positions, see test_get_rows_mean_norm_rope
                const int range = strcmp(t->name, "members") == 0 ? m : strcmp(t->name, "idx") == 0 ? 200 : 512;
                std::vector<int> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = rand() % range;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// The gate and the delta of an engram, added to the hyper-connection streams (hy_v4_flash, build_engram)
struct test_engram : public test_case {
    const int64_t n;
    const int64_t hc;
    const int64_t nt;
    const bool shared; // another node reads the gate

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ENGRAM";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }
    std::vector<ggml_tensor *> outs;

    std::string vars() override {
        return VARS_TO_STR4(n, hc, nt, shared);
    }

    test_engram(int64_t n = 3072, int64_t hc = 4, int64_t nt = 1, bool shared = false) : n(n), hc(hc), nt(nt), shared(shared) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const auto input = [&](const char * name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
            ggml_set_name(x, name);
            return x;
        };
        ggml_tensor * x     = input("x",     n, hc, nt);
        ggml_tensor * valid = input("valid", 16*nt);
        ggml_tensor * kv    = ggml_reshape_3d(ctx, input("kv", n*(hc + 1), nt), n, hc + 1, nt);
        ggml_tensor * gate = nullptr;
        ggml_tensor * out  = build_test_engram(ctx, x, valid, kv, input, &gate);
        ggml_set_name(out, "out");
        outs = { out };
        if (shared) {
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
            out = ggml_scale(ctx, gate, 3.0f);
            ggml_set_name(out, "gate_out");
            outs.push_back(out);
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (strcmp(t->name, "valid") == 0) {
                // token 1 has no valid n-gram
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = i/16 != 1 && i % 3 == 0 ? 1.0f : 0.0f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// The attention of one token over the cells of the pools with the best scores: TOP_K, GET_ROWS of the cells of the picks, CONCAT with the
//   cells of the token's own pool, GET_ROWS of the MLA cache and FLASH_ATTN_EXT (hy_v4_flash)
struct test_picked_rows : public test_case {
    const ggml_type type; // of the cache
    const int n_head;
    const int n_pool;
    const int n_top;
    const bool other; // another node reads the cells

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "PICKED_ROWS";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }
    std::vector<ggml_tensor *> outs;

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR5(type, n_head, n_pool, n_top, other);
    }

    test_picked_rows(ggml_type type = GGML_TYPE_F16, int n_head = 16, int n_pool = 2049, int n_top = 511, bool other = false)
        : type(type), n_head(n_head), n_pool(n_pool), n_top(n_top), other(other) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t kpool = 4;
        const int64_t n_dim = 576;
        const int64_t n_lat = 512;
        const int64_t n_sel = kpool*(n_top + 1);
        const auto input = [&](const char * name, ggml_type type_in, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
            ggml_tensor * x = ggml_new_tensor_3d(ctx, type_in, ne0, ne1, ne2);
            ggml_set_name(x, name);
            return x;
        };
        ggml_tensor * score = input("score", GGML_TYPE_F32, n_pool);
        ggml_tensor * list  = input("list",  GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * tail  = input("tail",  GGML_TYPE_I32, kpool);
        ggml_tensor * cache = input("cache", type, n_dim, kpool*n_pool);
        ggml_tensor * q     = input("q",     GGML_TYPE_F32, n_dim, 1, n_head);
        ggml_tensor * mask  = input("mask",  GGML_TYPE_F16, n_sel);
        ggml_tensor * sinks = input("sinks", GGML_TYPE_F32, n_head);

        ggml_tensor * cells = ggml_get_rows(ctx, list, ggml_top_k(ctx, score, n_top));
        cells = ggml_concat(ctx, ggml_reshape_1d(ctx, cells, kpool*n_top), tail, 0);
        ggml_tensor * k = ggml_get_rows_same_type(ctx, ggml_view_2d(ctx, cache, n_dim, kpool*n_pool, cache->nb[1], 0), cells);
        k = ggml_reshape_4d(ctx, k, n_dim, 1, n_sel, 1);
        ggml_tensor * v = ggml_view_4d(ctx, k, n_lat, 1, n_sel, 1, k->nb[1], k->nb[2], k->nb[3], 0);
        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), mask, 0.1f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sinks(out, sinks);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        outs = { out };
        if (other) {
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
            // a sum does not depend on the order of the picks
            out = ggml_sum(ctx, ggml_cast(ctx, cells, GGML_TYPE_F32));
            ggml_set_name(out, "sum");
            outs.push_back(out);
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(42);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            const size_t n = ggml_nelements(t);
            if (strcmp(t->name, "score") == 0) {
                // no two alike
                std::vector<float> data(n);
                for (size_t i = 0; i < n; i++) {
                    data[i] = 0.25f*i - 100.0f;
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), 0, n*sizeof(float));
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(n);
                for (size_t i = 0; i < n; i++) {
                    data[i] = i;
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), 0, n*sizeof(int32_t));
            } else if (strcmp(t->name, "mask") == 0) {
                std::vector<ggml_fp16_t> data(n, ggml_fp32_to_fp16(0.0f));
                data[n - 1] = data[n - 2] = ggml_fp32_to_fp16(-INFINITY);
                ggml_backend_tensor_set(t, data.data(), 0, n*sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MLA: the query from its absorbed nope part and its rope part, then the cache row of the token from its latent and rope part
//   (hy_v4_flash; with multi-section rope the interleaved pairs of the rope parts are first put in two halves)
struct test_mla_rows : public test_case {
    const ggml_type type; // of the cache
    const int n_head;
    const int n_tokens;
    const int rope_mode;
    std::vector<ggml_tensor *> outs;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MLA_ROWS";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }

    std::string vars() override {
        return VARS_TO_STR4(type, n_head, n_tokens, rope_mode);
    }

    test_mla_rows(ggml_type type = GGML_TYPE_F16, int n_head = 16, int n_tokens = 1, int rope_mode = GGML_ROPE_TYPE_IMROPE)
        : type(type), n_head(n_head), n_tokens(n_tokens), rope_mode(rope_mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int  n_rot  = 64;
        const int  n_lat  = 512;
        const int  n_nope = 128;
        const bool multi  = rope_mode & GGML_ROPE_TYPE_MROPE;

        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, multi ? 4*n_tokens : n_tokens);
        ggml_set_name(pos, "pos");
        const auto rope = [&](ggml_tensor * x) {
            int sections[4] = { 12, 10, 10, 0 };
            if (!multi) {
                return ggml_rope_ext(ctx, x, pos, nullptr, n_rot, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }
            const int64_t n = x->ne[1];
            x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot/2, n, n_tokens);
            x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
            x = ggml_reshape_3d(ctx, x, n_rot, n, n_tokens);
            return ggml_rope_multi(ctx, x, pos, nullptr, n_rot, sections, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };

        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_nope + n_rot, n_head, n_tokens);
        ggml_set_name(q, "q");
        ggml_tensor * absorbed = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_lat, n_tokens, n_head);
        ggml_set_name(absorbed, "absorbed");
        ggml_tensor * kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_lat + n_rot, n_tokens);
        ggml_set_name(kv, "kv");
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_lat);
        ggml_set_name(w, "w");
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, n_lat + n_rot, 64);
        ggml_set_name(cache, "cache");
        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(idx, "idx");

        ggml_tensor * q_pe = rope(ggml_view_3d(ctx, q, n_rot, n_head, n_tokens, q->nb[1], q->nb[2], n_nope*sizeof(float)));
        ggml_tensor * qcur = ggml_concat(ctx, ggml_permute(ctx, absorbed, 0, 2, 1, 3), q_pe, 0);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, qcur);
        }

        ggml_tensor * lat = ggml_view_2d(ctx, kv, n_lat, n_tokens, kv->nb[1], 0);
        lat = ggml_reshape_3d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, lat, 1e-6f), w), n_lat, 1, n_tokens);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, lat);
        }
        ggml_tensor * k_pe = rope(ggml_view_3d(ctx, kv, n_rot, 1, n_tokens, kv->nb[1], kv->nb[1], n_lat*sizeof(float)));
        ggml_tensor * kcur = ggml_concat(ctx, lat, k_pe, 0);
        ggml_tensor * out  = ggml_set_rows(ctx, cache, ggml_reshape_2d(ctx, kcur, n_lat + n_rot, n_tokens), idx);
        ggml_set_name(qcur, "qcur");
        ggml_set_name(out, "out");
        outs = { qcur, out };
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // small positions, see test_get_rows_mean_norm_rope
                std::vector<int32_t> data(ggml_nelements(t));
                for (auto & v : data) {
                    v = rand() % 512;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_I64) {
                std::vector<int64_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = 5 + 3*i;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};
// The start of an attention of MLA at one token: the rows of the query, the latent cache row and maybe a gate with the same input, the
//   norm and the heads of the query, then the two rows of test_mla_rows
struct test_mla_front : public test_mla_rows {
    const std::array<ggml_type, 5> types; // of the down projections of the query, the cache row and the gate, of the heads and the keys
    const int  n_q;       // columns of the query's norm
    const bool gated;
    const bool keep_norm; // another node reads the normed query
    const bool scaled;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MLA_FRONT";
    }

    std::string vars() override {
        return VARS_TO_STR8(type, n_head, rope_mode, types, n_q, gated, keep_norm, scaled);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mla_front(std::array<ggml_type, 5> types, ggml_type type = GGML_TYPE_F16, int n_head = 16, int rope_mode = GGML_ROPE_TYPE_IMROPE,
            int n_q = 1024, bool gated = true, bool keep_norm = false, bool scaled = false)
        : test_mla_rows(type, n_head, 1, rope_mode), types(types), n_q(n_q), gated(gated), keep_norm(keep_norm), scaled(scaled) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_embd = 3072;
        const int64_t n_rot  = 64;
        const int64_t n_lat  = 512;
        const int64_t n_nope = 192;
        const int64_t n_dim  = n_nope + n_rot;
        const bool    multi  = rope_mode & GGML_ROPE_TYPE_MROPE;

        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, multi ? 4 : 1);
        ggml_set_name(pos, "pos");
        const auto rope = [&](ggml_tensor * x) {
            int sections[4] = { 12, 10, 10, 0 };
            if (!multi) {
                return ggml_rope_ext(ctx, x, pos, nullptr, n_rot, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }
            const int64_t n = x->ne[1];
            x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot/2, n, 1);
            x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
            x = ggml_reshape_3d(ctx, x, n_rot, n, 1);
            return ggml_rope_multi(ctx, x, pos, nullptr, n_rot, sections, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };
        const auto expand = [&](ggml_tensor * x) {
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, x);
            }
            return x;
        };
        const auto weight = [&](const char * name, ggml_type t, int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
            ggml_tensor * x = ggml_new_tensor_3d(ctx, t, ne0, ne1, ne2);
            ggml_set_name(x, name);
            return x;
        };

        ggml_tensor * cur  = weight("cur", GGML_TYPE_F32, n_embd, 1);
        ggml_tensor * qr   = expand(ggml_mul_mat(ctx, weight("q_a", types[0], n_embd, n_q), cur));
        ggml_tensor * kv   = expand(ggml_mul_mat(ctx, weight("kv_a", types[1], n_embd, n_lat + n_rot), cur));
        ggml_tensor * gate = gated ? expand(ggml_mul_mat(ctx, weight("gate", types[2], n_embd, n_head*n_dim), cur)) : nullptr;

        qr = ggml_mul(ctx, ggml_rms_norm(ctx, qr, 1e-6f), weight("q_norm", GGML_TYPE_F32, n_q, 1));
        ggml_tensor * q    = ggml_mul_mat(ctx, weight("q_b", types[3], n_q, n_head*n_dim), qr);
        ggml_tensor * nope = ggml_permute(ctx, ggml_view_3d(ctx, q, n_nope, n_head, 1, n_dim*sizeof(float), n_head*n_dim*sizeof(float), 0), 0, 2, 1, 3);
        nope = ggml_permute(ctx, ggml_mul_mat(ctx, weight("k_b", types[4], n_nope, n_lat, n_head), nope), 0, 2, 1, 3);
        ggml_tensor * q_pe = rope(ggml_view_3d(ctx, q, n_rot, n_head, 1, n_dim*sizeof(float), n_head*n_dim*sizeof(float), n_nope*sizeof(float)));
        ggml_tensor * qcur = ggml_concat(ctx, nope, q_pe, 0);
        if (scaled) {
            qcur = ggml_scale(ctx, qcur, 0.37f);
        }
        expand(qcur);

        ggml_tensor * lat = ggml_view_2d(ctx, kv, n_lat, 1, kv->nb[1], 0);
        lat = expand(ggml_reshape_3d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, lat, 1e-6f), weight("w", GGML_TYPE_F32, n_lat, 1)), n_lat, 1, 1));
        ggml_tensor * k_pe  = rope(ggml_view_3d(ctx, kv, n_rot, 1, 1, kv->nb[1], kv->nb[1], n_lat*sizeof(float)));
        ggml_tensor * cache = weight("cache", type, n_lat + n_rot, 64);
        ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        ggml_tensor * out   = ggml_set_rows(ctx, cache, ggml_reshape_2d(ctx, ggml_concat(ctx, lat, k_pe, 0), n_lat + n_rot, 1), idx);
        ggml_set_name(qcur, "qcur");
        ggml_set_name(out, "out");
        outs = { qcur, out };
        if (gated) {
            ggml_set_name(gate, "gate_out");
            outs.push_back(gate);
        }
        ggml_tensor * last = out;
        if (keep_norm) {
            expand(out);
            // it reads the q8_1 copy that the launch makes, as the query of an indexer does
            last = ggml_mul_mat(ctx, weight("q_i", types[0], n_q, 128), qr);
            ggml_set_name(last, "q_i_out");
            outs.push_back(qr);
            outs.push_back(last);
        }
        return last;
    }
};
// The rows of a pooled indexer at one token: the query from the normed query of the attention, its rope part rotated, the scaled weights
//   of its heads and the row that goes to the cache, two matrices of the normed key (hy_v4_flash)
struct test_index_rows : public test_mla_rows {
    const std::array<ggml_type, 4> types; // of the query, the key and the two matrices of the cache row
    const int  n_q;
    const int  n_k;
    const bool shared; // another node reads the key
    // n_head 0: only the cache row

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "INDEX_ROWS";
    }

    std::string vars() override {
        return VARS_TO_STR7(type, n_head, rope_mode, types, n_q, n_k, shared);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_index_rows(std::array<ggml_type, 4> types, ggml_type type = GGML_TYPE_F16, int n_head = 16, int rope_mode = GGML_ROPE_TYPE_IMROPE,
            int n_q = 1024, int n_k = 128, bool shared = false)
        : test_mla_rows(type, n_head, 1, rope_mode), types(types), n_q(n_q), n_k(n_k), shared(shared) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_embd = 3072;
        const int64_t n_rot  = 64;
        const int64_t n_dim  = n_k;
        const int64_t n_nope = n_dim - n_rot;
        const bool    multi  = rope_mode & GGML_ROPE_TYPE_MROPE;

        const auto expand = [&](ggml_tensor * x) {
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, x);
            }
            return x;
        };
        const auto weight = [&](const char * name, ggml_type t, int64_t ne0, int64_t ne1) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, t, ne0, ne1);
            ggml_set_name(x, name);
            return x;
        };
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, multi ? 4 : 1);
        ggml_set_name(pos, "pos");
        ggml_tensor * cur = weight("cur", GGML_TYPE_F32, n_embd, 1);
        outs.clear();
        ggml_tensor * iq = nullptr;
        ggml_tensor * w  = nullptr;
        if (n_head > 0) {
            ggml_tensor * qr  = weight("qr",  GGML_TYPE_F32, n_q, 1);

            iq = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weight("q_b", types[0], n_q, n_head*n_dim), qr), n_dim, n_head, 1);
            ggml_tensor * front = ggml_view_3d(ctx, iq, n_nope, n_head, 1, iq->nb[1], iq->nb[2], 0);
            ggml_tensor * back  = ggml_cont(ctx, ggml_view_3d(ctx, iq, n_rot, n_head, 1, iq->nb[1], iq->nb[2], n_nope*sizeof(float)));
            if (multi) {
                int sections[4] = { 12, 10, 10, 0 };
                back = ggml_reshape_4d(ctx, back, 2, n_rot/2, n_head, 1);
                back = ggml_cont(ctx, ggml_permute(ctx, back, 1, 0, 2, 3));
                back = ggml_reshape_3d(ctx, back, n_rot, n_head, 1);
                back = ggml_rope_multi(ctx, back, pos, nullptr, n_rot, sections, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            } else {
                back = ggml_rope_ext(ctx, back, pos, nullptr, n_rot, rope_mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }
            iq = expand(ggml_concat(ctx, ggml_cont(ctx, front), back, 0));

            w = expand(ggml_scale(ctx, ggml_mul_mat(ctx, weight("proj", GGML_TYPE_F32, n_embd, n_head), cur), 0.37f));
            ggml_set_name(iq, "iq_out");
            ggml_set_name(w,  "w_out");
            outs = { iq, w };
        }

        ggml_tensor * ik = ggml_mul_mat(ctx, weight("k", types[1], n_embd, n_k), cur);
        ik = ggml_mul(ctx, ggml_rms_norm(ctx, ik, 1e-6f), weight("k_norm", GGML_TYPE_F32, n_k, 1));
        ggml_tensor * iv = ggml_mul_mat(ctx, weight("value", types[2], n_k, n_k), ik);
        ggml_tensor * ig = ggml_mul_mat(ctx, weight("gate",  types[3], n_k, n_k), ik);
        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        ggml_tensor * out = ggml_set_rows(ctx, weight("cache", type, 2*n_k, 64), ggml_concat(ctx, iv, ig, 0), idx);
        ggml_set_name(out, "out");
        outs.push_back(out);
        if (shared) {
            expand(out);
            out = ggml_scale(ctx, ik, 2.0f);
            ggml_set_name(out, "ik_out");
            outs.push_back(out);
        }
        return out;
    }
};
void add_eval_cases_fusion(std::vector<std::unique_ptr<test_case>> & test_cases) {

    // fused relu + sqr (squared ReLU)
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_relu_sqr(type, { 128, 2, 2, 2 }));
        test_cases.emplace_back(new test_relu_sqr(type, { 5, 7, 11, 13 }));
    }

    // fused mul + add + sigmoid + scale (DeepSeek V4 hyper-connection pre, post and head coefficients)
    for (int64_t n_tokens : { 1, 7 }) {
        test_cases.emplace_back(new test_mul_add_sigmoid_scale(n_tokens,  0, 1.0f, 1e-6f));
        test_cases.emplace_back(new test_mul_add_sigmoid_scale(n_tokens,  4, 2.0f, 0.0f));
        test_cases.emplace_back(new test_mul_add_sigmoid_scale(n_tokens, -1, 1.0f, 1e-6f));
        test_cases.emplace_back(new test_mul_add_sigmoid_scale(n_tokens,  0, 1.0f, 1e-6f, 4096));
        test_cases.emplace_back(new test_mul_add_sigmoid_scale(n_tokens,  0, 1.0f, 1e-6f, 4096, 1));
        test_cases.emplace_back(new test_mul_add_sigmoid_scale(n_tokens, -1, 1.0f, 1e-6f, 512));
        test_cases.emplace_back(new test_mul_add_sigmoid_scale(n_tokens,  0, 1.0f, 1e-6f, 1000));
    }
    test_cases.emplace_back(new test_mul_add_sigmoid_scale(33, 0, 1.0f, 1e-6f, 4096));

    // fused unary + mul (gated activations that are not expressed as GGML_OP_GLU)
    for (ggml_unary_op op : { GGML_UNARY_OP_GELU, GGML_UNARY_OP_SILU, GGML_UNARY_OP_RELU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS }) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16 }) {
            for (bool swap : { false, true }) {
                test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, swap));
            }
            test_cases.emplace_back(new test_unary_mul(op, type, { 5, 7, 11, 13 }));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "pad_unary"));
            // a view only stays out from between the two ops when the unary result is second
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, true, "pad_other"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, true, "halves"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "packed", "consumer"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "bcast"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "rep_ne0"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "view_mid"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "gate"));
            // must not fuse
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "strided_dim1"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "packed", "reuse"));
        }
    }

    // fused add + unary + mul: the delta-net alpha gate, bias and scale broadcast over dim 0
    for (ggml_unary_op op : { GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS }) {
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 512, 1, 1 }));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 5, 7, 11, 13 }));
        // one token: no broadcast left, and the unary result may be either MUL operand
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 1, 1, 1 }, false, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 1, 1, 1 }, true, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "bcast", "consumer"));
        // must not fuse
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "rep_ne0"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "bcast", "reuse"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F16, { 32, 7, 1, 1 }));
    }
    // a unary op with no fused kernel must fall back to the three-op chain
    test_cases.emplace_back(new test_add_unary_mul(GGML_UNARY_OP_GELU, GGML_TYPE_F32, { 32, 7, 1, 1 }));

    // fused [SCALE ->] UNARY [-> SCALE] chains
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_EXP,        type, { 256, 16, 1, 1 }, -0.5f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 133,  7, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SILU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "pre"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 256, 16, 1, 1 }, 1.0f,  0.0f, 1.0f, 1e-4f, "post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU,       type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU_QUICK, type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU_ERF,   type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SOFTPLUS,   type, { 256, 16, 1, 1 }, 0.69314718f, 0.0f, 1.44269504f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 256, 16, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 32768, 2, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 100032, 8, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SILU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "glu_guard"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "glu_guard"));
    }
    test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID, GGML_TYPE_F32, { 256, 16, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "lower"));

    // SNAKE activation fusion: x + sin(a*x)^2 * inv_b
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_snake_fuse(type, {   5,   7, 1, 1}));   // primes sub-block
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  32, 1, 1}));   // boundary
        test_cases.emplace_back(new test_snake_fuse(type, {1025,  13, 1, 1}));   // large prime, grid-stride
        test_cases.emplace_back(new test_snake_fuse(type, { 128,  16, 1, 1}));   // power-of-two
        test_cases.emplace_back(new test_snake_fuse(type, { 256, 192, 1, 1}));   // BigVGAN-ish
        test_cases.emplace_back(new test_snake_fuse(type, {   3, 65537, 1, 1}));
        // higher-rank shapes, the factors broadcast over the outer dims
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 1}));   // ne[2] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 1, 2}));   // ne[3] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 3}));   // ne[2] > 1 and ne[3] > 1
        // the factors along another dim: first (frequency bins of a spectrogram decoder), third, last
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  17, 5, 2}, 0));
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  17, 5, 2}, 2));
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  17, 5, 2}, 3));
    }
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32, {16776961, 1, 1, 1}));

    // the fused op chains of the Inkling 2 graph
    for (int64_t n_tokens : { 1, 3, 32 }) {
        test_cases.emplace_back(new test_situ({1152, 8, n_tokens}, 4.0f, 25.0f));
    }
    test_cases.emplace_back(new test_situ({64, 2, 5}, 2.0f, 10.0f));
    test_cases.emplace_back(new test_situ({1152, 8, 32}, 4.0f, 25.0f, GGML_TYPE_BF16));
    for (bool with_w : { false, true }) {
        for (bool with_f : { false, true }) {
            for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{ {128, 24, 1, 1}, {128, 4, 7, 1}, {16, 24, 3, 1}, {1500, 2, 3, 2} }) {
                test_cases.emplace_back(new test_l2_clip(ne, with_w, with_f, ne[0] == 16 ? 8.0f : 22.6f));
            }
        }
    }
    for (int64_t n_tokens : { 1, 3, 32 }) {
        test_cases.emplace_back(new test_rel_bias(16, 1024, 1, 24, n_tokens));
    }
    test_cases.emplace_back(new test_rel_bias(16, 33, 0, 3, 2));
    test_cases.emplace_back(new test_rel_bias(4, 7, 4, 63, 8201));     // several column tiles per block and a partial last tile
    test_cases.emplace_back(new test_rel_bias(5, 37, 1, 6, 11));       // K < 16 and a partial last column tile
    test_cases.emplace_back(new test_rel_bias(17, 50, 1, 6, 3));       // K > 16 takes the unfused path, the case checks only the result
    test_cases.emplace_back(new test_rel_bias(16, 50, 1, 6, 3, 1));    // a zero row before w takes the unfused path, the case checks only the result
    test_cases.emplace_back(new test_rel_bias(16, 50, 1, 6, 3, 0, 1)); // a zero column after the K values of w takes the unfused path, the case checks only the result
    for (int64_t H : { 0, 8 }) {
        for (int64_t n_slots : { 0, 4 }) {
            for (bool res : { false, true }) {
                for (int64_t Ts : { 1, 3, 5, 33 }) {
                    for (int64_t S : { 1, 2 }) {
                        test_cases.emplace_back(new test_short_conv(1024, Ts, S, H, n_slots, res));
                    }
                }
            }
        }
    }
    for (int64_t K : { 2, 3, 8 }) {
        test_cases.emplace_back(new test_short_conv(256, 5, 2, 4, 0, true, K));
        test_cases.emplace_back(new test_short_conv(256, 3, 1, 0, 6, false, K));
    }
    // past read in place from the state cell
    for (int64_t H : { 0, 8 }) {
        for (int64_t Ts : { 1, 3, 33 }) {
            for (int64_t S : { 1, 2 }) {
                test_cases.emplace_back(new test_short_conv(1024, Ts, S, H, 0, true, 4, true));
            }
        }
    }
    for (int64_t T : { 1, 3 }) {
        for (int64_t Q : { 1, 3, 4 }) {
            for (int64_t B : { 1, 3, 12, 16 }) {
                test_cases.emplace_back(new test_depth_mix(2304, B, Q, T));
            }
        }
        test_cases.emplace_back(new test_depth_mix(2304, 5, 3, T, true));
        test_cases.emplace_back(new test_depth_mix(100, 2, 2, T));
        // around one block of elements, with and without n % 4 == 0
        for (int64_t n : { 256, 257, 1001 }) {
            test_cases.emplace_back(new test_depth_mix(n, 4, 1, T));
            test_cases.emplace_back(new test_depth_mix(n, 4, 3, T));
        }
    }
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 1, true));
    // rows of cur that are not 16 byte aligned
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 1));
    // rows of cur that are 16 byte apart but start 4 bytes off a 16 byte boundary: the scalar fallback on the base address
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 4, 1));
    test_cases.emplace_back(new test_depth_mix(2304, 4, 3, 3, false, 4, 1));
    // the weighted sum as a mul_mat: F32 states and one token, without the REPEAT
    test_cases.emplace_back(new test_depth_mix(2304, 5, 1, 1, false, 0, 0, GGML_TYPE_F32, GGML_TYPE_F32, true));
    // BF16 stack and cur: a BF16 and an F32 result, Q = 1 and 3, n % 4 != 0
    test_cases.emplace_back(new test_depth_mix(2304, 5, 1, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(2304, 5, 3, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(2304, 5, 1, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_F32, true));
    test_cases.emplace_back(new test_depth_mix(1001, 4, 3, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(1001, 4, 3, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_F32, true));
    // BF16 rows of cur that start 4 bytes (scalar path) and 8 bytes (vector path) off a 16 byte boundary
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 4, 2, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 4, 4, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    for (int64_t T : { 1, 4, 8 }) {
        test_cases.emplace_back(new test_loop_ctrl(2304, 64, T));
    }
    test_cases.emplace_back(new test_loop_ctrl(256, 40, 3));
    // n = 257: the last pass of the down kernel and the last block of the up kernel are partial
    test_cases.emplace_back(new test_loop_ctrl(257, 40, 3));
    for (int views : { 1, 2 }) {
        for (int64_t T : { 1, 4 }) {
            test_cases.emplace_back(new test_loop_ctrl(2304, 64, T, views));
        }
        test_cases.emplace_back(new test_loop_ctrl(257, 40, 3, views));
    }
    // dst is cur itself, with msg contiguous or a strided view
    for (int views : { 0, 1 }) {
        test_cases.emplace_back(new test_loop_ctrl(2304, 64, 4, views, true));
    }

    for (int64_t n_tokens : { 1, 7, 257 }) {
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens));
        test_cases.emplace_back(new test_dsv4_hc_weights(4096, n_tokens));
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens, true));
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens, false, true));
    }
    for (int64_t n_embd : {96, 256}) {
        for (int64_t n_tokens : {1, 64}) {
            test_cases.emplace_back(new test_dsv4_hc_chain(GGML_TYPE_Q4_0, n_embd, n_tokens, true,  true));
            test_cases.emplace_back(new test_dsv4_hc_chain(GGML_TYPE_Q4_0, n_embd, n_tokens, false, false));
        }
    }

    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode));
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 3 }, mode));
            }
        }
    }
    test_cases.emplace_back(new test_rope_set_rows(GGML_TYPE_F32, GGML_TYPE_I32, { 128, 32, 8, 1 }, GGML_ROPE_TYPE_IMROPE));
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode, 128, false, true, GGML_TYPE_BF16));
            }
        }
    }
    // partial rotation
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 256, 4, 8, 1 }, mode, 64));
        }
        test_cases.emplace_back(new test_rope_set_rows(GGML_TYPE_F16, GGML_TYPE_I64, { 256, 4, 8, 1 }, mode, 64, false, true, GGML_TYPE_BF16));
    }

    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (bool truncate : {false, true}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, {128, 2, 3, 2}, mode, 128, true, truncate));
            }
        }
    } // view test
    test_cases.emplace_back(new test_softcap(GGML_TYPE_F32, {10, 10, 10, 10}, 50.0f));

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 10.f }) {
        for (uint32_t n : { 64, 1025 }) {
            test_cases.emplace_back(new test_norm_scale(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, 1.5f));
            test_cases.emplace_back(new test_norm_scale(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true, 1.5f));
            // sibling batching: strided (production shape) and contiguous, 2 and 4 wide
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 2, eps, true));
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 4, eps, true));
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 4, eps, false));
        }
    }
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {4, 1, 65536, 1}, 1e-6f, false, false));

    for (uint32_t n : {1, 127, 129, 511, 513, 2816, 4096, 16385}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({n, 3, 2, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false));
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1));
    }

    // BF16 x with F32 weights, n > 1 because the NMSE of a single BF16 output is too noisy
    // the widths cover every CUDA block size, with and without 4-value loads
    for (uint32_t n : {127, 128, 512, 1024, 2048, 2816, 4096, 8192, 16385}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({n, 3, 2, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false, GGML_TYPE_F16, false, true, GGML_TYPE_BF16));
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1, GGML_TYPE_F32));
        // BF16 residual added after the norm (post-norm models, e.g. Gemma)
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1, GGML_TYPE_F32, GGML_TYPE_BF16));
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 1, 1, 1}, 1e-6f, false, multi_add, false, false, 0, GGML_TYPE_F32));
        }
    }

    for (ggml_type set_rows_type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({ 256, 1, 1, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        test_cases.emplace_back(new test_rms_norm_mul_rope({ 128, 4, 3, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
            for (int64_t n : {64, 256, 512, 1024}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({n, 4, 3, 1}, 1e-6f, false, true, true, mode, true, true, set_rows_type));
            }
        }
        // mrope/imrope that rotates only part of each head (Qwen3.5: 64 of 256), with and without the cache store
        for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
            for (bool set_rows : {false, true}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({256, 4, 3, 1}, 1e-6f, false, set_rows, true, mode, true, true,
                                                                   set_rows_type, true, true, GGML_TYPE_F32, 64));
            }
        }
    }
    // the V of gemma 4, a norm without weight straight into the cache: decode and prefill rows of either block size
    for (ggml_type set_rows_type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({  256, 4, 1, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        test_cases.emplace_back(new test_rms_norm_mul_rope({  512, 1, 7, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        test_cases.emplace_back(new test_rms_norm_mul_rope({ 1024, 2, 3, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
    }
    // BF16 x with the rope: 3 and 5 ops for one token, an F16 cache for more tokens (also with freq factors), M-RoPE with partial rotation, and an F32 cache (not fused)
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_BF16, false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 5, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 64));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F32,  false, true, GGML_TYPE_BF16));
    // the same cast to F32 (CUDA fuses the cast too), and a cast to F16, which does not fuse
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 5, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 64, "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F16));

    // Qwen3.5/3.6 attention: 256-wide heads, partial rotation (64 dims), q without and k with the KV cache write
    for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (int64_t n_head : {2, 16}) {
            for (int64_t n_tokens : {1, 5}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({256, n_head, n_tokens, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64));
                for (ggml_type set_rows_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({256, n_head, n_tokens, 1}, 1e-6f, false, true, true, mode, true, true, set_rows_type, false, true, GGML_TYPE_F32, 64));
                }
            }
        }
    }
    for (bool set_rows : {false, true}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "unaligned"));
    }
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "transposed_weight"));

    for (ggml_op reused_op : {GGML_OP_RMS_NORM, GGML_OP_MUL}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({64, 1, 1, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 0, "contiguous", reused_op));
    }
    for (bool mul : {false, true}) {
        for (bool set_rows : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_IMROPE, mul, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "unaligned_rope"));
        }
    }

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 1.0f }) {
        for (uint32_t n : { 64, 1025 }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_add_rms_norm_mul({ n, 5, 4, 3 }, eps));
            test_cases.emplace_back(new test_add_rms_norm_mul({ n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, false, false, false, 0, GGML_TYPE_COUNT, GGML_TYPE_COUNT, true));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, false, false, false, false, 0, GGML_TYPE_F32));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, true, false, false, false, 0, GGML_TYPE_F32));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, true, false, false, false, 0, GGML_TYPE_F32, GGML_TYPE_BF16));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, true));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
        }
    }
    // up/gate FFN with bias rows: the fused GLU from 64 tokens (cuBLAS), unfused at 8
    for (ggml_glu_op op : { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK }) {
        for (bool with_down : { true, false }) {
            test_cases.emplace_back(new test_glu_bias_ffn(op, 256, 512, 64, with_down));
        }
        test_cases.emplace_back(new test_glu_bias_ffn(op, 256, 512, 8, true));
    }
    // layer norm with a weight and a bias row from 1024 columns: norm_f32<1024> with the MUL and ADD in its write loop
    for (uint32_t n : { 1024, 2048, 2304, 5376 }) {
        test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 7, 3, 1 }, 1e-5f, false, true));
    }
    // every columns-per-thread count of both block sizes, gemma-4-31B (5376), its MoE sibling (2816) and Muse-Glimmer
    //   (6656), and a row past the register path, which stays apart; one row runs over several blocks
    for (int scale : {0, 1, 2}) {
        for (int64_t n : {64, 700, 1000, 1025, 2816, 5376, 6656, 8192, 9000}) {
            test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 1, 1, 1}, scale));
            test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 6, 1, 1}, scale, 1e-6f, 1e-5f));
        }
        test_cases.emplace_back(new test_rms_norm_add_rms_norm({1025, 5, 4, 3}, scale, 1e-1f, 0.0f));
        // gemma4 MoE: the two post-norms summed first (Goetia: 2816 columns, a scalar layer scale)
        test_cases.emplace_back(new test_rms_norm_add_rms_norm({2816, 1, 1, 1}, scale, 1e-6f, 1e-6f, 0, true));
        test_cases.emplace_back(new test_rms_norm_add_rms_norm({2816, 3, 1, 1}, scale, 1e-6f, 1e-6f, 0, true));
        test_cases.emplace_back(new test_rms_norm_add_rms_norm({1000, 2, 2, 1}, scale, 1e-6f, 1e-5f, 0, true));
        test_cases.emplace_back(new test_rms_norm_add_rms_norm({2816, 1, 1, 1}, scale, 1e-6f, 1e-6f, 256, true));
        test_cases.emplace_back(new test_rms_norm_add_rms_norm({6656, 1, 1, 1}, scale, 1e-6f, 1e-6f, 0, true));
        // the router input of a gemma4 MoE block, rms_norm(y) / sqrt(n_embd) * w, after the attention post-norm (no layer
        //   scale there)
        if (scale == 0) {
            for (int64_t n : {700, 2816, 5376, 6656}) {
                test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 1, 1, 1}, 0, 1e-6f, 1e-6f, 0, false, 1.0f/sqrtf((float) n)));
                test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 3, 1, 1}, 0, 1e-6f, 1e-6f, 0, false, 1.0f/sqrtf((float) n)));
            }
        }
        // one row writes the q8_1 copy for the matmul that reads the second norm, two rows do not
        for (int64_t n : {768, 2816, 5376, 6656}) {
            test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 1, 1, 1}, scale, 1e-6f, 1e-6f, 256));
            test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 2, 1, 1}, scale, 1e-6f, 1e-6f, 256));
        }
        // every columns-per-thread count of the kernel that polls the lines of an all-reduce fold (CUDA:
        //   GGML_CUDA_AR_FOLD_TEST=1 runs it on one device), with and without the q8_1 copy
        for (int64_t n : {1024, 1536, 2560, 3584, 4608, 5632, 6656, 8192}) {
            test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 1, 1, 1}, scale, 1e-6f, 1e-5f));
            test_cases.emplace_back(new test_rms_norm_add_rms_norm({n, 1, 1, 1}, scale, 1e-6f, 1e-5f, 256));
        }
    }
    for (uint32_t n : {1, 511, 700, 1000, 1025, 3000, 5120, 7000, 8192, 33*512}) {
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false, multi_add));
            test_cases.emplace_back(new test_add_rms_norm_mul({n, 6, 1, 1}, 1e-6f));
        }
        test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false));
        test_cases.emplace_back(new test_add_rms_norm_mul({n, 1, 1, 1}, 1e-6f, true));
        test_cases.emplace_back(new test_add_rms_norm_mul({n, 6, 1, 1}, 1e-6f, true));
    }
    // one row writes the q8_1 copy for the matmul that reads the norm (5376: with padding blocks); two rows do not
    for (int64_t n : {768, 2048, 5120, 5376, 16896}) {
        test_cases.emplace_back(new test_add_rms_norm_mul({n, 1, 1, 1}, 1e-6f, false, 256));
        test_cases.emplace_back(new test_add_rms_norm_mul({n, 1, 1, 1}, 1e-6f, true, 256));
        test_cases.emplace_back(new test_add_rms_norm_mul({n, 2, 1, 1}, 1e-6f, false, 256));
    }
    // every columns-per-thread count of the kernels that poll the lines of an all-reduce fold before the norm (CUDA:
    //   GGML_CUDA_AR_FOLD_TEST=1 runs them on one device), with and without the q8_1 copy
    for (int64_t n : {768, 1024, 1028, 1536, 2560, 3584, 4100, 4608, 5632, 6656, 8192}) {
        test_cases.emplace_back(new test_add_rms_norm_mul({n, 1, 1, 1}, 1e-6f));
        if (n % ggml_blck_size(GGML_TYPE_Q8_0) == 0) {
            test_cases.emplace_back(new test_add_rms_norm_mul({n, 1, 1, 1}, 1e-6f, false, 256));
        }
    }
    // the same fold over the 2-8 rows of a draft's verify batch (rms_norm_pre_add_ar_rows_f32), with and without the q8_1
    //   copy at the padded row stride
    for (int64_t n : {1024, 1028, 2560, 4100, 5120, 5376, 8192}) {
        for (int64_t rows : {2, 5, 8}) {
            test_cases.emplace_back(new test_add_rms_norm_mul({n, rows, 1, 1}, 1e-6f));
            if (n % ggml_blck_size(GGML_TYPE_Q8_0) == 0) {
                test_cases.emplace_back(new test_add_rms_norm_mul({n, rows, 1, 1}, 1e-6f, false, 256));
            }
        }
    }
    test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { 1025, 2, 3, 2 }, 1e-5f, false, true));
    test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { 8192, 1, 1, 1 }, 1e-5f, false, true));
    for (uint32_t n : { 768, 1024, 1280 }) {
        for (bool bias : { false, true }) {
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 257, 1, 1 }, 1e-5f, false, true, bias));
        }
    }

    // decode-shaped residual rows: below, at and above the fused path's limits, odd row counts, batches
    for (int64_t n : { 1020, 1024, 4096, 5120, 8192, 8196, 16384 }) {
        for (int64_t rows : { 1, 3, 4 }) {
            test_cases.emplace_back(new test_add_rms_norm_mul({ n, rows, 1, 1 }, 1e-6f));
        }
        test_cases.emplace_back(new test_add_rms_norm_mul({ n, 2, 3, 1 }, 1e-6f));
    }
    for (uint32_t n : {64, 1025}) {
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, true, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, false, true));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F16, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F32, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F32, { n, 5, 4, 3 }, true, false));
    }

    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 1536, 1, 1, 1 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 1, 1 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, true, false, 1));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 1536, 1, 1, 1 }, 1e-6f, false, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 1, 1 }, 1e-6f, false, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, true, false, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, true, false, 0, GGML_TYPE_F32, GGML_TYPE_BF16));
    // the ADD operand is the BF16 input itself, added in place
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, false, true, 0, GGML_TYPE_F32));
    // dim-1 broadcast weights [ne0, ne1, 1, 1] across [ne0, ne1, ne2, ne3]
    for (bool has_add : { false, true }) {
        for (bool post_mul : { false, true }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 2560, 4, 33, 1 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 5120, 4, 33, 1 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_F32, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_F32, GGML_TYPE_COUNT, false, has_add));
            if (has_add) {
                test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_F32, GGML_TYPE_BF16, false, true));
                test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_F32, GGML_TYPE_BF16, false, true));
            }
        }
    }


    test_cases.emplace_back(new test_rms_norm_scale(GGML_TYPE_F32, { 128, 4, 3, 2 }, 1e-6f, 0.0883883476f));
    test_cases.emplace_back(new test_rms_norm_scale(GGML_TYPE_F32, { 1536, 1, 1, 1 }, 1e-6f, 0.125f));
    test_cases.emplace_back(new test_rms_norm_scale(GGML_TYPE_F32, { 256, 4, 1, 1 }, 1e-6f, 2.0f, 0.5f));
    // the gemma4 router row, both block sizes, a row past the register columns, and a full weight first
    test_cases.emplace_back(new test_rms_norm_scale_mul(GGML_TYPE_F32, { 2816, 64, 1, 1 }, 1e-6f, 0.0188445951f));
    test_cases.emplace_back(new test_rms_norm_scale_mul(GGML_TYPE_F32, { 128, 4, 3, 2 }, 1e-6f, 0.125f));
    test_cases.emplace_back(new test_rms_norm_scale_mul(GGML_TYPE_F32, { 9000, 2, 1, 1 }, 1e-6f, 0.5f));
    test_cases.emplace_back(new test_rms_norm_scale_mul(GGML_TYPE_F32, { 1536, 3, 1, 1 }, 1e-6f, 2.0f, true));

    // 1-4 tokens fuse (rows of 1024 would take 4 rows per block on Volta without the sibling); 5 do not (mmvf takes f32
    //   rows of up to 4 tokens on Volta, 3 on Ampere)
    for (const std::array<int64_t, 3> & s : std::vector<std::array<int64_t, 3>>{
            { 2048, 256, 1 }, { 1024, 64, 1 }, { 4096, 512, 1 }, { 2048, 2, 1 }, { 2048, 256, 3 },
            { 2560, 512, 2 }, { 2560, 512, 4 }, { 2048, 2, 4 }, { 2048, 256, 5 } }) {
        test_cases.emplace_back(new test_mul_mat_sibling_row(s[0], s[1], s[2]));
    }
    // one token fuses (k 128: a split shared expert, 512: a whole one), two tokens do not
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        for (int64_t k : { 256, 512 }) {
            for (int64_t n_tokens : { 1, 2 }) {
                test_cases.emplace_back(new test_mul_mat_sigmoid_add(type, k, 2048, n_tokens));
            }
        }
    }
    test_cases.emplace_back(new test_mul_mat_sigmoid_add(GGML_TYPE_Q8_0, 128, 2048, 1));
    // the FA of a token writes the q8_1 copy of its output for the matmul after it: with and without a KV split, vec and
    //   tile kernels, a row of 384 that would need padding
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (int64_t kv : { 64, 512, 4096 }) {
            for (int64_t nb : { 1, 2 }) {
                test_cases.emplace_back(new test_flash_attn_ext_mul_mat(256, 2, 1, kv, type_KV, GGML_TYPE_Q8_0, nb));
                test_cases.emplace_back(new test_flash_attn_ext_mul_mat(256, 2, 4, kv, type_KV, GGML_TYPE_Q4_K, nb));
                test_cases.emplace_back(new test_flash_attn_ext_mul_mat(512, 1, 8, kv, type_KV, GGML_TYPE_Q8_0, nb));
                test_cases.emplace_back(new test_flash_attn_ext_mul_mat(128, 3, 1, kv, type_KV, GGML_TYPE_Q8_0, nb));
                // the qwen35 output gate after it, which the combine of a KV split applies
                test_cases.emplace_back(new test_flash_attn_ext_mul_mat(256, 1, 4, kv, type_KV, GGML_TYPE_Q8_0, nb, true));
                test_cases.emplace_back(new test_flash_attn_ext_mul_mat(256, 2, 2, kv, type_KV, GGML_TYPE_Q8_0, nb, true));
                test_cases.emplace_back(new test_flash_attn_ext_mul_mat(128, 3, 1, kv, type_KV, GGML_TYPE_Q8_0, nb, true));
            }
        }
    }
    // the norms and ropes of the Q, K and V of one or more tokens in one launch: gemma4 (neox, freq factors, a plain V
    //   norm), qwen35 (imrope over 64 of 256, no V norm), an f32 cache, and a quantized cache that keeps them apart; 5 and
    //   8 tokens as the qwen35 MTP verify batch
    for (int64_t nb : { 1, 2, 5, 8 }) {
        test_cases.emplace_back(new test_qkv_norm_rope(256, 8, 4, nb, GGML_ROPE_TYPE_NEOX,   256, false, true,  GGML_TYPE_F16));
        test_cases.emplace_back(new test_qkv_norm_rope(512, 8, 1, nb, GGML_ROPE_TYPE_NEOX,   128, true,  true,  GGML_TYPE_F16));
        test_cases.emplace_back(new test_qkv_norm_rope(256, 6, 1, nb, GGML_ROPE_TYPE_IMROPE,  64, false, false, GGML_TYPE_F16));
        test_cases.emplace_back(new test_qkv_norm_rope(128, 8, 2, nb, GGML_ROPE_TYPE_NORMAL, 128, false, true,  GGML_TYPE_F32));
        test_cases.emplace_back(new test_qkv_norm_rope(128, 8, 2, nb, GGML_ROPE_TYPE_NORMAL, 128, false, true,  GGML_TYPE_Q8_0));
        test_cases.emplace_back(new test_qkv_norm_rope(256, 6, 2, nb, GGML_ROPE_TYPE_IMROPE,  64, false, true,  GGML_TYPE_F16, true));
        test_cases.emplace_back(new test_qkv_norm_rope(256, 6, 4, nb, GGML_ROPE_TYPE_IMROPE,  64, false, true,  GGML_TYPE_F16, true));
    }
    // the qwen35 attention gate writes the q8_1 copy of its output for the output projection: rows of 1024 and of 1536,
    //   which needs padding
    for (int64_t nb : { 1, 2 }) {
        for (int64_t nh : { 4, 6 }) {
            test_cases.emplace_back(new test_attn_gate_mul_mat(256, nh, nb, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_attn_gate_mul_mat(256, nh, nb, GGML_TYPE_Q4_K));
        }
    }
    // one token runs both in one launch (mmvq, and mmvf for f16/bf16/f32 rows, also without 16-byte loads at K 1026);
    //   mmvf takes a third sibling (Muse-Glimmer's Q, K, V and gate: 1024, 256, 256, 1024 rows per device)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
            test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 1026, 100, 37, 21, 1));
            test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 1026, 100, 37, 21, 1, 13));
        }
        test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 6656, 1024, 256, 256, 1, 1024));
        // and of a draft's verify batch (2-6 tokens, f16/bf16 rows in blocks of 4)
        for (int64_t n_tokens : { 2, 4, 6 }) {
            test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 6656, 1024, 256, 256, n_tokens, 1024));
        }
        test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 1024, 100, 36, 20, 3, 12));
        test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 1024, 100, 37, 21, 2, 13));
        for (int64_t n_tokens : { 1, 2 }) {
            test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 2048, 2048, 1024, 0, n_tokens));
            test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 1024, 100, 37, 0, n_tokens));
            test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 2048, 2048, 512, 512, n_tokens));
            test_cases.emplace_back(new test_mul_mat_sibling_rows(type, 1024, 100, 37, 21, n_tokens));
        }
    }
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        for (int64_t n_tokens : { 1, 2, 4 }) {
            test_cases.emplace_back(new test_mul_mat_sibling_glu(type, 2560, 160, n_tokens));
            test_cases.emplace_back(new test_mul_mat_sibling_glu(type, 2560, type == GGML_TYPE_Q8_0 ? 160 : 256, n_tokens, true));
        }
        test_cases.emplace_back(new test_mul_mat_sibling_glu(type, 2560, 512, 3, true));
    }
    // 5-8 tokens of q8_0 (a draft's verify batch): gate and up as sibling rows of one launch, the GLU after it
    for (int64_t n_tokens : { 5, 6, 8 }) {
        test_cases.emplace_back(new test_mul_mat_sibling_glu(GGML_TYPE_Q8_0, 2560, 160, n_tokens));
        test_cases.emplace_back(new test_mul_mat_sibling_glu(GGML_TYPE_Q8_0, 5376, 1344, n_tokens, true));
    }
    // 2-8 tokens of q8_0 rows in pairs: qwen4exp's hyper-connection down projection and its inject, a gated delta net's
    //   qkv, gate and alpha rows per device, gemma's Q, K and V per device in a 6-token verify batch
    for (int64_t n_tokens : { 2, 4, 6, 8 }) {
        test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 10240, 320, 4, 0, n_tokens));
        test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 2560, 2560, 1536, 12, n_tokens));
    }
    // the rows of gemma-4-31B per device in a verify batch: Q, K and V, gate and up; on Volta 5-8 tokens take the ring kernel
    for (int64_t n_tokens : { 4, 5, 6, 7, 8 }) {
        test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 5376, 2048, 1024, 1024, n_tokens));
        test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 5376, 5376, 5376, 0,    n_tokens));
    }
    test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 5376, 216, 1032, 208, 7));
    test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 5376, 2048, 1024, 1024, 7, 0, true));
    test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 2560, 2560, 12, 12, 3));
    for (const ggml_type type_a : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q6_K }) {
        for (const ggml_type type_b : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1 }) {
            test_cases.emplace_back(new test_mul_mat_sum2(type_a, type_b, 1536, 512, 3072, false));
            test_cases.emplace_back(new test_mul_mat_sum2(type_a, type_b, 1024, 4096, 2560, true));
        }
    }
    test_cases.emplace_back(new test_mul_mat_sum2(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1056, 544, 3076, false));
    test_cases.emplace_back(new test_mul_mat_sum2(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1536, 256, 3072, false));
    test_cases.emplace_back(new test_mul_mat_sum2(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1536, 512, 1024, false));
    for (const int reader : { -1, 0, 1, 2 }) {
        test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_Q8_0, 1024 }, { GGML_TYPE_Q5_1, 576 }, { GGML_TYPE_Q5_1, 4096 }}, 3072, reader));
        test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_Q8_0, 1536 }, { GGML_TYPE_Q5_1, 384 }, { GGML_TYPE_Q8_0, 384 }}, 3072, reader));
    }
    // the router, latent down projection and shared expert of a MoE
    for (const int reader : { -1, 1, 2 }) {
        for (const int64_t n_shexp : { 384, 512, 1536 }) {
            for (const ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_1 }) {
                test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_F32, 512 }, { GGML_TYPE_Q8_0, 1536 }, { type, n_shexp },
                    { type, n_shexp }}, 3072, reader, true));
            }
        }
        test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_Q8_0, 1024 }, { GGML_TYPE_Q5_1, 64 }, { GGML_TYPE_Q4_1, 64 }}, 2048, 0, true));
    }
    for (const int64_t k : { 992, 1024, 3072, 5376 }) {
        test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_F32, 128 }, { GGML_TYPE_Q5_1, 1024 }}, k, 1));
        test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_Q8_0, 2048 }, { GGML_TYPE_F32, 1024 }}, k, 0));
    }
    for (const int64_t k : { 1024, 1056, 2048, 5376 }) {
        test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_Q4_1, 256 }, { GGML_TYPE_Q8_0, 36 }, { GGML_TYPE_Q5_1, 1024 }, { GGML_TYPE_Q4_1, 12 }}, k, 2));
        test_cases.emplace_back(new test_mul_mat_vec_group({{ GGML_TYPE_Q5_1, 2048 }, { GGML_TYPE_Q4_1, 2048 }}, k, 0));
    }
    for (int64_t n_tokens : {1, 2, 4, 8, 16}) {
        test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 3072, 768, 2304, 1152, n_tokens, 0, true));
        test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q8_0, 3072, 768, 2304, 0,    n_tokens, 0, true));
        test_cases.emplace_back(new test_mul_mat_sibling_rows(GGML_TYPE_Q4_1, 512,  96,  34,   66,   n_tokens, 0, true));
    }
    // one token runs the shared expert in the experts' launches (the down projection only for q8_0 rows of K 128),
    //   2-8 tokens its gate/up GLU only, q4_K not even that
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        for (int64_t n_ff : { 256, 512 }) {
            for (int64_t n_tokens : { 1, 2 }) {
                test_cases.emplace_back(new test_moe_shexp(type, 16, 8, 2048, n_ff, n_tokens));
            }
        }
    }
    test_cases.emplace_back(new test_moe_shexp(GGML_TYPE_Q8_0, 16, 8, 2048, 128, 1));
    for (int64_t n_tokens : { 2, 3, 5, 8 }) {
        test_cases.emplace_back(new test_moe_shexp(GGML_TYPE_Q8_0, 16, 8, 2048, 128, n_tokens));
    }
    test_cases.emplace_back(new test_moe_shexp(GGML_TYPE_Q8_0, 16, 8, 2048,  64, 1));
    // q4_0 / q4_1 / q5_0 / q5_1 experts with a shared expert of their own type or q8_0 (a mixed file): the same launches at one token,
    //   rows of 128 or of a warp (K 384) for the experts' down projection, whose q8_0 sibling then runs on its own
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1 }) {
        for (ggml_type type_sh : { type, GGML_TYPE_Q8_0 }) {
            for (int64_t n_ff : { 128, 384 }) {
                for (int64_t n_tokens : { 1, 2, 5, 8 }) {
                    test_cases.emplace_back(new test_moe_shexp(type, 16, 8, 2048, n_ff, n_tokens, type_sh));
                }
            }
        }
    }
    // a per-expert down scale applied in the weighted sum (Goetia): decode, a batch, the mmq sizes, skipped experts
    for (int64_t n_tokens : { 1, 5, 64 }) {
        for (bool skip : { false, true }) {
            test_cases.emplace_back(new test_moe_down_scale(GGML_TYPE_Q8_0, 128, 8, 704, 128, n_tokens, skip));
        }
    }
    test_cases.emplace_back(new test_moe_down_scale(GGML_TYPE_F16, 16, 4, 256, 64, 3));
    // q8_0 rows of 17-32 lanes (a warp per row) quantize their own input too: Qwen3.8-Flash's 160 columns a device
    test_cases.emplace_back(new test_moe_shexp(GGML_TYPE_Q8_0, 32, 10, 2560, 160, 1));
    test_cases.emplace_back(new test_moe_shexp(GGML_TYPE_Q8_0, 16, 8, 2048, 192, 1));
    // 2-byte float experts at one token: the shared expert's GLU and down projection are one more channel of the
    //   experts' mul_mat_vec_f launches (the GLU only for rows of K > 512); 2-8 tokens: its GLU in that of the experts
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (int64_t n_ff : { 128, 512 }) {
            for (int64_t n_tokens : { 1, 2, 3, 5, 8 }) {
                test_cases.emplace_back(new test_moe_shexp(type, 16, 8, 2048, n_ff, n_tokens));
            }
        }
    }
    test_cases.emplace_back(new test_moe_shexp(GGML_TYPE_F16, 16, 8,  512, 128, 1));
    test_cases.emplace_back(new test_moe_shexp(GGML_TYPE_F16, 32, 4, 1024, 256, 1));
    for (ggml_unary_op op : { GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SILU }) {
        for (int64_t n_tokens : { 1, 6, 32 }) {
            test_cases.emplace_back(new test_cont_unary_mul(256, 4,  n_tokens, op));
            test_cases.emplace_back(new test_cont_unary_mul(256, 6,  n_tokens, op));
            test_cases.emplace_back(new test_cont_unary_mul(128, 24, n_tokens, op));
        }
        test_cases.emplace_back(new test_cont_unary_mul(256, 4, 3, op, 64));
    }
    test_cases.emplace_back(new test_rms_norm_mul_mm(2560, 4, 320));
    test_cases.emplace_back(new test_rms_norm_mul_mm(512, 1, 64));
    test_cases.emplace_back(new test_rms_norm_mul_mm(4096, 1, 256));
    test_cases.emplace_back(new test_rms_norm_mul_mm(768, 2, 64));
    // one row short of the matmul's padded length: the norm writes the padding blocks too (1280: DeepSeek-V4.1's q_a)
    test_cases.emplace_back(new test_rms_norm_mul_mm(1280, 1, 256));
    test_cases.emplace_back(new test_rms_norm_mul_mm(5376, 1, 64));
    test_cases.emplace_back(new test_rms_norm_mul_mm(800, 1, 64));
    // the rows as the tokens of a verify batch: written when a row is whole q8_1 rows (a multiple of 512), else not
    test_cases.emplace_back(new test_rms_norm_mul_mm(2048, 2, 256, true));
    test_cases.emplace_back(new test_rms_norm_mul_mm(5120, 4, 256, true));
    test_cases.emplace_back(new test_rms_norm_mul_mm(2560, 8, 320, true));
    test_cases.emplace_back(new test_rms_norm_mul_mm(1280, 4, 256, true));
    test_cases.emplace_back(new test_rms_norm_mul_mm(2048, 9, 256, true));
    for (bool with_mm : { false, true }) {
        test_cases.emplace_back(new test_scale_silu(320, 1, 0.25f, 0.0f, with_mm));
        if (!with_mm) {
            // qwen35moe gated shared expert: one token, a batch, a prefill ubatch
            test_cases.emplace_back(new test_sigmoid_mul_add(2048, 1));
            test_cases.emplace_back(new test_sigmoid_mul_add(2048, 3));
            test_cases.emplace_back(new test_sigmoid_mul_add(2048, 512));
            test_cases.emplace_back(new test_sigmoid_mul_add(100, 7));
            // bailingmoe3 forget gate: one token, a batch, and other broadcasts
            test_cases.emplace_back(new test_mul_sigmoid_scale({128, 32, 1, 1}, {1, 32, 1, 1}, -5.0f, 0.0f));
            test_cases.emplace_back(new test_mul_sigmoid_scale({128, 32, 7, 1}, {1, 32, 1, 1}, -5.0f, 0.0f));
            test_cases.emplace_back(new test_mul_sigmoid_scale({64, 6, 3, 2}, {64, 1, 3, 1}, 0.5f, 0.25f));
            test_cases.emplace_back(new test_mul_sigmoid_scale({100, 5, 1, 1}, {100, 5, 1, 1}, 2.0f, -1.0f));
            // GLM-5.3 KDA decay gate: 128 x 64 heads (16 heads a device at 4), one token and a batch
            test_cases.emplace_back(new test_mul_sigmoid_scale({128, 16, 1, 1}, {1, 16, 1, 1}, -5.0f, 0.0f, -1.0f));
            test_cases.emplace_back(new test_mul_sigmoid_scale({128, 64, 5, 1}, {1, 64, 1, 1}, -5.0f, 0.0f, -1.0f));
            test_cases.emplace_back(new test_mul_sigmoid_scale({64, 6, 3, 2}, {64, 1, 3, 1}, 0.5f, 0.25f, 0.75f));
        }
        test_cases.emplace_back(new test_scale_silu(320, 3, 0.25f, 0.0f, with_mm));
        test_cases.emplace_back(new test_scale_silu(1024, 1, 0.5f, 0.125f, with_mm));
        test_cases.emplace_back(new test_scale_silu(96, 1, 2.0f, -0.5f, with_mm));
    }
    for (ggml_unary_op op : { GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID }) {
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 12, 1, 1 }, op));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 12, 6, 1 }, op));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 48, 4, 2 }, op));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 64, 5, 4, 3 }, op));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 1536, 2, 1, 1 }, op));
        // the norm writes the q8_1 copy for the matmul (several tokens too, rows of 512 multiples); not with rows wider
        //   than a block
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 8, 1, 1 }, op, 256));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 12, 1, 1 }, op, 256));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 8, 2, 1 }, op, 256));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 12, 4, 1 }, op, 256));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 1536, 2, 1, 1 }, op, 64));
        // CUDA: an f16 matmul of one token normalizes the rows of 128 itself (silu only; rows of 128 per 16 lanes, every
        //   lane of a block taking as many columns: 384 does not)
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 8, 1, 1 }, op, 2048, GGML_TYPE_F16));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 12, 1, 1 }, op, 5120, GGML_TYPE_F16));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 20, 1, 1 }, op, 256, GGML_TYPE_F16));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 4, 1, 1 }, op, 64, GGML_TYPE_F16));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 3, 1, 1 }, op, 64, GGML_TYPE_F16));
        test_cases.emplace_back(new test_rms_norm_gated(GGML_TYPE_F32, { 128, 8, 2, 1 }, op, 2048, GGML_TYPE_F16));
    }

    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 7, 2}));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 7, 2}, 1e-6f, false, true));
    // DeepSeek V4 rotates the last 64 of 512 channels: the q heads are normed without a weight, the kv norm is
    //   reshaped into one head, the compressed kv goes straight into its cache
    for (auto set_rows : {false, true}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({512, 16, 3, 1}, 1e-6f, false, set_rows, false, GGML_ROPE_TYPE_NORMAL, false, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64, "contiguous", GGML_OP_NONE, GGML_TYPE_COUNT, false, 448));
        test_cases.emplace_back(new test_rms_norm_mul_rope({512, 1, 3, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_NORMAL, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64, "contiguous", GGML_OP_NONE, GGML_TYPE_COUNT, false, 448, true));
        test_cases.emplace_back(new test_rms_norm_mul_rope({512, 1, 2, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_NORMAL, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64, "contiguous", GGML_OP_NONE, GGML_TYPE_COUNT, false, 448));
    }
    // a partial rotation, as the Qwen3.5 q/k norms have: 64 of 256 channels, the rest passed through
    for (auto mode : {GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (auto set_rows : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_rope({256, 4, 3, 1}, 1e-6f, false, set_rows, true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
            test_cases.emplace_back(new test_rms_norm_mul_rope({256, 16, 1, 1}, 1e-6f, false, set_rows, true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
        }
    }

    for (auto multi_add : {false, true}) {
        for (auto set_rows : {false, true}) {
            for (auto broadcast : {false, true}) {
                for (auto rope : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 1, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 5, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                }
            }
        }
    }
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX));

    // ne[2] > 65535 exceeds the CUDA gridDim.y limit (#27901)
    test_cases.emplace_back(new test_rms_norm_mul_rope({4, 1, 65536, 1}, 1e-6f, false, false, false, GGML_ROPE_TYPE_NORMAL));
    test_cases.emplace_back(new test_rms_norm_mul_rope({4, 1, 65536, 1}, 1e-6f, false, true,  false, GGML_ROPE_TYPE_NEOX));

    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (int64_t n : {64, 128, 256, 1024}) {
            for (bool truncate : {false, true}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({n, 2, 3, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F16, true, truncate));
                for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({n, 2, 3, 1}, 1e-6f, false, true, true, mode, true, true, type, true, truncate));
                }
            }
        }
        // partial rotation (e.g. Qwen3.5 rotates 64 of 256 or 128 head dims)
        for (int64_t n : {128, 256}) {
            test_cases.emplace_back(new test_rms_norm_mul_rope({n, 8, 5, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
            test_cases.emplace_back(new test_rms_norm_mul_rope({n, 8, 5, 1}, 1e-6f, false, true,  true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
        }
    }

    // fused ssm_conv + (optional) bias_add + silu. The bias-only graph (no silu) is intentionally
    // not tested since there's no fusion for that pattern in ggml_cuda_can_fuse.
    for (int64_t d_conv : {3, 4, 7, 9}) {
        for (int64_t d_inner : {320, 1024, 1536, 2048}) {
            for (bool fuse_bias : {false, true}) {
                // short token path (n_t <= 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                // long token path (n_t > 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
            }
        }
    }
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}, true));
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_BF16, {4 - 1 + 64, 1024, 2, 1}, {4, 1024, 1, 1}, false));
    // the silu of the output reshaped to [d_inner, n_tokens] (bailingmoe3): one token, a batch, several sequences
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {4,  4096, 1, 1}, {4, 4096, 1, 1}, false, true));
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {67, 1024, 1, 1}, {4, 1024, 1, 1}, false, true));
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {8,  256,  3, 1}, {4, 256,  1, 1}, false, true));

    // build_conv_state, which CUDA runs as one kernel: decode without and with rollback slots, a draft step and an MTP
    //   verify, a channel count the block does not divide, a start state read from a row the slots write (cell 1 is
    //   slot 0's row, row 4 is slot 1's); past 8 tokens the prefill kernel, with a last block of 1 token, whole blocks
    //   of 32, and a prefill batch of Qwen3.8-27B split four ways
    test_cases.emplace_back(new test_ssm_conv_state(256,  1, 1, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(256,  1, 1, 2, 0));
    test_cases.emplace_back(new test_ssm_conv_state(2560, 1, 6, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(2560, 6, 6, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(1000, 3, 2, 0, 2));
    test_cases.emplace_back(new test_ssm_conv_state(512,  8, 4, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(512,  2, 4, 4, 1));
    test_cases.emplace_back(new test_ssm_conv_state(256,  1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_ssm_conv_state(512,  1, 1, 2, 0, 1, true));
    test_cases.emplace_back(new test_ssm_conv_state(2048, 1, 6, 1, 1, 1, true));
    test_cases.emplace_back(new test_ssm_conv_state(1000, 3, 2, 0, 2, 1, true));
    test_cases.emplace_back(new test_ssm_conv_state(512,  8, 4, 1, 1, 1, true));
    test_cases.emplace_back(new test_ssm_conv_state(512, 12, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_ssm_conv_state(512, 12, 4, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(1000,  33, 1, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(512,   64, 4, 4, 1));
    test_cases.emplace_back(new test_ssm_conv_state(256,  100, 6, 0, 2));
    test_cases.emplace_back(new test_ssm_conv_state(2560, 2048, 1, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state(2560, 2048, 4, 1, 1));
    // nr, n_t, n_dst, n_rep, src_row, kv_head
    test_cases.emplace_back(new test_ssm_conv_replay(2560,    1, 3, 0, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(2560,    1, 3, 4, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(2560,    4, 7, 0, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(2560,    6, 9, 2, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(2560,    3, 6, 6, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(1000,    5, 8, 3, 0, 2));
    test_cases.emplace_back(new test_ssm_conv_replay(2560,    8, 3, 1, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(2560,    9, 3, 2, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(2560,   33, 3, 0, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(512,   100, 3, 5, 0, 2));
    test_cases.emplace_back(new test_ssm_conv_replay(2560, 2048, 3, 0, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_replay(2560, 2048, 3, 6, 1, 1));
    // bailingmoe3: the states of q, k and v in one row
    test_cases.emplace_back(new test_ssm_conv_state(4096, 1, 1, 1, 1, 3));
    test_cases.emplace_back(new test_ssm_conv_state(4096, 1, 1, 1, 0, 3));
    test_cases.emplace_back(new test_ssm_conv_state(512,  3, 4, 1, 1, 3));
    test_cases.emplace_back(new test_ssm_conv_state(512,  2, 4, 4, 1, 3));
    test_cases.emplace_back(new test_ssm_conv_state(1000, 100, 2, 0, 2, 3));

    for (bool use_silu : {false, true}) {
        for (bool has_state_cpy : {false, true}) {
            for (int64_t n_t : {1, 2, 64, 200}) {
                for (int64_t n_s : {1, 2}) {
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, 4, 256, n_t, n_s, use_silu, has_state_cpy));
                }
                test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                    GGML_TYPE_F32, 4, 160, n_t, 1, use_silu, has_state_cpy));
                test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                    GGML_TYPE_F32, 4, 144, n_t, 2, use_silu, has_state_cpy));
            }
            for (int64_t d_conv : {3, 5}) {
                for (int64_t n_t : {1, 2, 64}) {
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, d_conv, 256, n_t, 1, use_silu, has_state_cpy));
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, d_conv, 160, n_t, 2, use_silu, has_state_cpy));
                }
            }
        }
    } // d_state=96 SSD multi-chunk (partial 2nd chunk, 2 seqs)
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 96, 64, 16, 8, 8, 2, /*K=*/3)); // Mamba-2 rollback overflow
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, /*K=*/3));        // Nemotron-3-Puzzle

    // ssm_scan + cache cpy fusion
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 4)); // n_seq_tokens < K
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 8, 1, 3)); // n_seq_tokens > K
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  64, 64, 112, 2, 4, 1, 4)); // Zamba2
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  96, 64, 16, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 256, 64,  8, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1)); // K == 1, final state only
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 4, 1, 1));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 300, 1, 1));

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_F16}) {
            for (mul_mat_add_mode mode : {MUL_MAT_ADD_MM_RES, MUL_MAT_ADD_RES_MM, MUL_MAT_ADD_ROW, MUL_MAT_ADD_RES_INPLACE, MUL_MAT_ADD_MM_MM}) {
                test_cases.emplace_back(new test_mul_mat_add(type_a, 1000, n, 1024, mode));
            }
            test_cases.emplace_back(new test_mul_mat_add(type_a, 2048, n, 2048, MUL_MAT_ADD_B_INPLACE));
        }
    }
    // fusable ops after a mat-vec: every kind, with full and broadcast operands
    for (int64_t n : {1, 3, 5}) {
        for (bool broadcast : {false, true}) {
            for (std::vector<std::string> ops : std::vector<std::vector<std::string>>{
                    {"add"}, {"add", "add"}, {"sub"}, {"mul"}, {"div"}, {"rsub"}, {"rdiv"}, {"scale"},
                    {"add", "softplus", "mul"}, {"reshape", "add", "softplus", "mul"},
                    {"sigmoid"}, {"silu", "mul"}, {"gelu"}, {"gelu_erf"}, {"tanh"}, {"relu", "scale"}, {"relu", "sqr"}, {"exp", "add"},
                    {"swiglu"}, {"b:swiglu"}, {"geglu", "add"}, {"reglu"}, {"geglu_erf"}, {"geglu_quick"}, {"swiglu_oai"}, {"b:swiglu_oai"},
                    {"set_rows"}, {"add", "set_rows_f32"}}) {
                test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_F16, 96, n, 256, ops, GGML_TYPE_F32, broadcast));
            }
            test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_Q4_K, 96, n, 256, {"add", "silu", "mul"}, GGML_TYPE_F32, broadcast));
        }
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 1000, n, 1024, {"add", "sigmoid", "mul"}));
        }
        for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3}) {
            for (int weight_scale : {1, 2, 3}) {
                test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 96, n, 256, {"add", "silu", "mul"}, GGML_TYPE_F32, false, weight_scale));
            }
        }
        for (const char * pattern : {"permute", "slices", "heads", "cpy", "multi_use", "inplace", "cpy_transposed", "concat_conv", "concat_rows"}) {
            test_cases.emplace_back(new test_mul_mat_branches(GGML_TYPE_F16, n, pattern));
            test_cases.emplace_back(new test_mul_mat_branches(GGML_TYPE_Q4_K, n, pattern));
        }
    }
    // fusable ops after an outer product
    for (bool query : {false, true}) {
        for (std::vector<std::string> ops : std::vector<std::vector<std::string>>{{}, {"scale"}, {"mul", "add"}, {"scale", "tanh", "scale"}}) {
            test_cases.emplace_back(new test_out_prod_epilogue(query, ops));
        }
    }
    for (const char * mode : {"scatter", "double_store", "empty_concat", "reshape_rms", "concat_rms", "inplace_branch",
                              "inplace_reader", "empty_view_concat", "matvec_cpy_misaligned", "matvec_id_cpy_misaligned",
                              "rope_ff_alias", "branch_store_operand", "empty_concat_operand",
                              "permuted_view"}) {
        test_cases.emplace_back(new test_epilogue_alias(mode));
    }
    // BF16 mat-vec with short rows and the fused bias written in place (x_bias == dst)
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 256, MUL_MAT_ADD_RES_INPLACE));
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3));
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        for (int64_t n : { 1, 2, 3, 4, 8, 9 }) {
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n));
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n, true));
        }
    }

    // MUL_MATs on one src1: all types that groups take, one and two columns
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                            GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL,
                            GGML_TYPE_IQ4_XS }) {
        for (int64_t n : { 1, 2 }) {
            test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, type), 1024, n));
        }
    }
    // 2, 6 and 10 MUL_MATs (10 is more than one group takes), 3 to 8 columns (over 4 run alone)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        for (int nm : { 2, 6, 10 }) {
            test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(nm, type), 1024, 1));
        }
    }
    for (int64_t n = 3; n <= 8; ++n) {
        test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, n));
    }
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q4_K), 1024, 4));
    // larger k, kernels depend on the GPU: e.g. a K loop of several iterations, one row per block for Q4_K, two rows per block for Q2_K, a few-row quantized mat-mul instead of the mat-vec at n > 1
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 4096, 1));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q4_K), 4096, 1));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q2_K), 8192, 1));
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }, 2048, 4));
    // mixed types share the quantized src1, one launch per type; a weight that is a view has a different row stride
    for (int64_t n : { 1, 2 }) {
        test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }, 1024, n));
        test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, n, false, true));
        test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q4_K), 1024, n, false, true));
    }
    // no graph_optimize here: an F16 weight in between leaves no group, a last MUL_MAT on another src1 stays out, n > 8 leaves the mat-vec path
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q8_0 }, 1024, 1));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(2, GGML_TYPE_Q8_0), 1024, 1, true));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, 1, true));
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }, 1024, 9));
    // a gate/up pair (64 rows each) in front of a SWIGLU and a MUL_MAT in front of its bias ADD stay out of the group, only the values are checked
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, 1024, 1,
        false, false, "swiglu"));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, 1, false, false, "bias"));

    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3, false, true));

    for (int bs : {1, 4, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                // test with mul after (ffn_moe_weighted)
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1, true));
            }
        }
    }
    for (int k : {1, 10, 40}) {
        test_cases.emplace_back(new test_top_k_inf({4096, 2, 1, 1}, k));
        test_cases.emplace_back(new test_top_k_inf({248320, 1, 1, 1}, k));
    }

    // qwen4exp QSA indexer top-k fusion (get_rows + f16 mask + top_k)
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  1, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  2, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(256,  2048,  4, 2, 2000));
    test_cases.emplace_back(new test_topk_qsa(64,   256,   2, 1, 200));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 2}));

    for (bool with_bias : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 32, 256,
            false, 1, 1, false, with_bias, false, true, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 32, 256,
        false, 1, 1, false, false, false, true, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 31, 257,
        false, 1, 1, false, false, false, true, {1, 1}));
    // BF16 mat-vec with short rows and a fused bias (CUDA: one warp per row)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16, GGML_GLU_OP_SWIGLU, 1, 1003, 256,
        false, 1, 1, false, true, false, false, {1, 1}));

    for (ggml_type type : base_types) {
        for (bool with_gate : {false, true}) {
            for (bool use_id : {false, true}) {
                for (bool b : {false, true}) {
                    if (!use_id && b) {
                        continue;
                    }
                    for (bool with_bias : {false, true}) {
                        if (!with_gate && !with_bias) {
                            continue;
                        }
                        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_CLAMP}) {
                            if (!with_bias && glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                                continue;
                            }
                            if (!with_gate && glu_op != GGML_GLU_OP_SWIGLU) {
                                continue;
                            }
                            for (bool with_lane_scale : {false, true}) {
                                if (with_lane_scale && !ggml_needs_scale(type)) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale));
                                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                                // multi-token batches (spec decoding)
                                for (int64_t m_batch : { 2, 4, 8 }) {
                                    test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 32, 256,
                                        use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                                }
                                // the lane scale does a GET_ROWS on the ids, which does not accept -1
                                if (use_id && !with_lane_scale) {
                                    for (int64_t m_batch : { 1, 8 }) {
                                        test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 32, 256,
                                            use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}, true));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // single-column gate fusion with K around the CUDA small-K limit, n is not a multiple of the rows per block
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (int64_t k : {1792, 2048, 2304}) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 30, k,
                false, 1, 1, false, false, true, false, {1, 1}));
        }
    }

    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_IQ2_S, GGML_GLU_OP_SWIGLU_CLAMP, 1, 32, 256,
            true, 16, 8, b, false, true, false));
    }

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (bool with_bias : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 4096, 512,
                false, 1, 1, false, with_bias, true, false, {1, 1}));
        }
    }
    // a batch of matmuls sharing an input, which is then scaled in place
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat_shared_src1(type, 256, 512, 256));
        test_cases.emplace_back(new test_mul_mat_shared_src1(type, 512, 64, 1024));
        test_cases.emplace_back(new test_mul_mat_shared_src1(type, 256, 512, 256, /*range =*/ true));
    }
    // the GLU of a batch and its down projection, then the GLU output scaled in place
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_REGLU}) {
            test_cases.emplace_back(new test_glu_mul_mat(type, glu_op, true, 256, 512, 256));
            test_cases.emplace_back(new test_glu_mul_mat(type, glu_op, true, 256, 512, 256, /*range =*/ true));
        }
        test_cases.emplace_back(new test_glu_mul_mat(type, GGML_GLU_OP_GEGLU_QUICK, false, 256, 512, 256));
        test_cases.emplace_back(new test_glu_mul_mat(type, GGML_GLU_OP_GEGLU_ERF, true, 512, 64, 1024));
    }
    // a matvec into a matvec: LongCat-Next's dense GLU and MLA V up-projection split four ways, a GLU of the paired layout
    //   (5120 rows), outputs that are not whole 512-blocks, and two tokens
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        for (int64_t nb : {1, 2}) {
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, false, 3072, 1536, 1, nb));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, false, 1024, 5120, 1, nb));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, false, 1024, 1280, 1, nb));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 128, 8, nb));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 128, 4, nb));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 64, 4, nb));
            // the gated output of Hy4.1's attention; rows the q8_1 copy cannot take, and short rows
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 256, 16, nb, true));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 128, 4, nb, true));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 16, 16, nb, true));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 256, 128, 8, nb, true));
        }
    }
    // the V up-projection, its gate and the output projection in one launch: Hy4.1 split four ways, 8 heads in its full
    //   attention layers, and without the gate
    for (ggml_type type : {GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        for (bool gated : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 256, 16, 1, gated));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 256, 8, 1, gated));
            test_cases.emplace_back(new test_mul_mat_q8_1_chain(type, true, 512, 128, 16, 1, gated));
        }
    }
    // one token of a quantized gate and up over enough rows that Volta puts four of them in a block, which fuses them in
    //   the paired layout: gemma-4-31B split four ways, and an odd tail row
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (ggml_glu_op op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, op, 1, 5376, 5376,
                false, 1, 1, false, false, true, false, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_fusion(type, op, 1, 2561, 2048,
                false, 1, 1, false, false, true, false, {1, 1}));
        }
    }
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 4096, 4096,
            false, 1, 1, false, true, true, false, {1, 1}));
    }
    // gate and up of a few tokens in one mmf launch on Volta
    for (ggml_glu_op op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI}) {
        for (int n_tokens : {3, 6, 8}) {
            test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F16, op, n_tokens, 4096, 4096,
                false, 1, 1, false, false, true, false, {1, 1}));
        }
    }
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F16, GGML_GLU_OP_SWIGLU, 5, 2048, 4096,
        false, 1, 1, false, false, true, false, {1, 1}));
    // Gate and up on the SYCL XMX kernels: rows long enough for 2D block loads, a last tile of 8 rows, and
    // columns on both sides of the 8 and 16 column tiles
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                           GGML_TYPE_Q8_0}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            for (int64_t m_batch : {1, 2, 3, 5, 8, 9, 16, 17}) {
                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 1000, 1024,
                    false, 16, 8, false, false, true, false, { 1, 1 }));
            }
        }
    }

    for (int64_t k : {96, 896, 1024, 2880}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0, glu_op, 1, 32, k,
                false, 16, 8, false, false, true, false, {1, 1}));
        }
    }

    // Fused row-pair coverage: minimum rows, an even pair, and an odd tail.
    // TODO: the max_nmse_err() for these cases is not estimated correctly causing sporadic false failures.
    //for (ggml_glu_op glu_op : { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU }) {
    //    for (int64_t m_batch : { 2, 3, 4 }) {
    //        for (int64_t rows : { 1, 2, 3 }) {
    //            test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, glu_op, m_batch, rows, 256,
    //                false, 16, 8, false, false, true, false, { 1, 1 }));
    //        }
    //    }
    //}

    // Both sides of the same row-count boundary as above, on the fused path.
    for (int64_t rows : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU, 2, rows, 256,
            false, 16, 8, false, false, true, false, { 1, 1 }));
    }

    // Fused gate/up + GLU on the MMQ path, only used if its tiling is efficient: ~1280 tiles per case, one case per type and GLU op.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17, 81920, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q5_K,   GGML_GLU_OP_GEGLU,        150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q6_K,   GGML_GLU_OP_SWIGLU_OAI,   150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0,   GGML_GLU_OP_SWIGLU_CLAMP, 150,  6912, 256, false, 1, 1, false, false, true, false, { 2, 3 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_IQ4_XS, GGML_GLU_OP_SWIGLU,       150, 40960, 512, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  6912, 256, false, 1, 1, false, false, true, true,  { 2, 3 }));
    // NVFP4 weight scale without gate/up: MMQ applies it in the write-back, the trailing bias add stays a separate node
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false, false, false, true));
    // Same pattern with broadcast input, 4 of 16 experts used, 8-bit activations (W4A8), and Q4_K, which keeps the scale as a separate node
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, true,  false, false, true));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 4, false, false, false, true));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    150,  2560, 256, true, 16, 8, false, false, false, true));
    // Few columns (more than few-row MMQ takes) and tiles with a long K: split-K through the stream-k fixup, the scale is applied to the partial sums
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,        32,    64, 2048, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    32,    64, 2048, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,       150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false, false, false, true));
    // The same with experts (~1280 tiles each): 17 tokens with broadcast input (one MMA tile per warp), 2048 tokens without (two, several column tiles per expert).
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0,   GGML_GLU_OP_SWIGLU,      2048,   128, 256, true, 40, 8, false));
    // with skipped slots
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true, false, true, false, { 4, 2 }, true));
    // NVFP4 with experts, without and with per-expert weight scales.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true,  false, true, true));
    // Q4_K, Q5_K and IQ4_XS experts with 8-47 tokens per expert: the pipelined MoE kernel on sm_12x, else mul_mat_q.
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 48, 384, 768, true, 16, 8, false));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 48, 384, 768, true, 16, 8, false, false, true, false, { 4, 2 }, false, GGML_TYPE_F32, GGML_TYPE_BF16));
    }
    // NVFP4 with 8-bit activations requested (W4A16 checkpoints), without and with weight scales.
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150,  2560, 256, true, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150, 40960, 256, false, 1, 1, false, false, true, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150,  2560, 256, true, 16, 8, false, false, true, true));
    // K = 2048: few-row MMQ, where enabled, takes the gate and up matmuls instead of the fused MMQ path
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         9,   128, 2048, false, 1, 1, false, false, true, false, { 1, 1 }));
    // on DGX Spark also the expert gate and up matmuls at 8 tokens, instead of the fused MMVQ path
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         8,   128, 2048, true, 16, 4, true));
    // NVFP4 gate and up with weight scales at 8-24 tokens: few-row MMQ, where enabled, takes each matmul with its weight scale
    for (int64_t m : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_fusion         (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat_fusion_w4a8    (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat_fusion_w4a4_req(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
    }
    test_cases.emplace_back(new test_mul_mat_fusion         (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 64, 4096, false, 1, 1, false, false, true, true, { 3, 2 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a4_req(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 64, 4096, false, 1, 1, false, false, true, true, { 3, 2 }));
    // 8-bit src1 with 32-row tiles and the weight scale
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 6170, 4096, false, 1, 1, false, false, false, true, { 1, 1 }));
    // BF16 input to MUL_MAT_ID: fused gate/up + GLU on MMVF (BF16 experts with more than 512 rows) and on MMQ (broadcast input)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,   GGML_GLU_OP_SWIGLU,         1,  1024,  256, true, 16, 8, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120,  256, true, 16, 8, true,  false, true, false, { 4, 2 }, false, GGML_TYPE_BF16));
    // BF16 input: fused gate/up + GLU on MMVQ, MMVF and MMQ (NVFP4 with weight scales), and the NVFP4 weight scale on MMQ
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         1,    32,  256, false, 1, 1, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,   GGML_GLU_OP_SWIGLU,         1,    32,  256, false, 1, 1, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  6912,  256, false, 1, 1, false, false, true, true,  { 2, 3 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560,  256, false, 1, 1, false, false, false, true, { 1, 1 }, false, GGML_TYPE_BF16));
    // BF16 result: fused gate/up + GLU on MMVQ (with bias), MMVF and MMQ (NVFP4 with weight scales); NVFP4 weight scale applied by MMVQ and MMQ, FP8 one by cuBLASLt
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,   1,   32, 256, false, 1, 1, false, true,  true,  false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,     GGML_GLU_OP_SWIGLU,   1,   32, 256, false, 1, 1, false, false, true,  false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU, 150, 6912, 256, false, 1, 1, false, false, true,  true,  { 2, 3 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU,   1, 2560, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU, 150, 2560, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3,  GGML_GLU_OP_SWIGLU,  16,  256, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    // BF16 result of MUL_MAT_ID: fused gate/up + GLU on MMVQ, MMVF (BF16 experts) and MMQ (broadcast input)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,   1,  256, 256, true, 16, 8, true,  false, true, false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,     GGML_GLU_OP_SWIGLU,   1, 1024, 256, true, 16, 8, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,  17, 5120, 256, true, 16, 8, true,  false, true, false, { 4, 2 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    // BF16 result plus an F32 residual and plus another BF16 result (both fused into MMVQ/MMVF)
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_MM,  GGML_TYPE_BF16));
    // BF16 result plus a BF16 residual, fused into MMVQ/MMVF. An F32 result plus a BF16 residual is not fused.
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_RES_MM, GGML_TYPE_F32,  GGML_TYPE_BF16));
    // BF16 results of the routed and the shared expert, fused into one MMVQ launch
    test_cases.emplace_back(new test_mul_mat_id_shared(GGML_TYPE_Q4_K, 1, false, GGML_TYPE_BF16));

    for (int64_t n_tok : {1, 4, 16}) {
        test_cases.emplace_back(new test_moe_router_prec_f32(128, 64, n_tok, 8));
        test_cases.emplace_back(new test_ffn_residual_fusion(GGML_TYPE_Q4_0, 128, 256, n_tok));
        test_cases.emplace_back(new test_ffn_residual_fusion(GGML_TYPE_Q8_0, 128, 256, n_tok));
    }

    for (auto gate : {GATING_FUNC_SOFTMAX, GATING_FUNC_SIGMOID, GATING_FUNC_SOFTMAX_WEIGHT, GATING_FUNC_SQRT_SOFTPLUS}) {
        for (bool with_norm : {false, true}) {
            for (bool bias_probs : {false, true}) {
                for (float scale_w : {0.0f, 2.0f}) {
                    test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({31, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({40, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({71, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({129, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({160, 4, 1, 1}, 160, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4
                    test_cases.emplace_back(new test_topk_moe({288, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w)); // Used by StepFun 3.7
                    test_cases.emplace_back(new test_topk_moe({384, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4.1
                    test_cases.emplace_back(new test_topk_moe({384, 1, 1, 1}, 6, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({384, 8, 1, 1}, 6, with_norm, bias_probs, gate, scale_w));
                    // Nemotron 3.5 Bolt: 240..496 experts depending on the layer, none a multiple of the warp size
                    for (int64_t n_expert : {240, 304, 368, 432, 496}) {
                        test_cases.emplace_back(new test_topk_moe({n_expert, 22, 1, 1}, 9, with_norm, bias_probs, gate, scale_w));
                    }
                    test_cases.emplace_back(new test_topk_moe({240, 1, 1, 1}, 9, with_norm, bias_probs, gate, scale_w));
                    // the selection by ranks: Hy4.1 and the ends of its range
                    test_cases.emplace_back(new test_topk_moe({512, 1, 1, 1}, 16, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({512, 1, 1, 1}, 7, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({384, 1, 1, 1}, 13, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({256, 1, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    if (bias_probs) {
                        // grouped routing
                        test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 8, 4)); // DeepSeek-V3
                        test_cases.emplace_back(new test_topk_moe({512, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 8, 4)); // Ling-3.0
                        test_cases.emplace_back(new test_topk_moe({512, 1, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 8, 4));
                        test_cases.emplace_back(new test_topk_moe({128, 9, 1, 1}, 4, with_norm, bias_probs, gate, scale_w, 4, 1));
                        test_cases.emplace_back(new test_topk_moe({384, 3, 1, 1}, 6, with_norm, bias_probs, gate, scale_w, 3, 2));
                        test_cases.emplace_back(new test_topk_moe({64, 5, 1, 1}, 2, with_norm, bias_probs, gate, scale_w, 2, 1));
                    }
                    // rows at and just past the limit where one block still covers all rows
                    test_cases.emplace_back(new test_topk_moe({32, 8, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 8, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 9, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));

                    // grouped experts, every gating and with or without the bias: n_group_used = n_groups / 2
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 16, 8));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w, 32, 16));
                    test_cases.emplace_back(new test_topk_moe({256, 7, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 8, 4)); // DeepSeek V3
                    test_cases.emplace_back(new test_topk_moe({128, 5, 1, 1}, 6, with_norm, bias_probs, gate, scale_w, 8, 4));
                    test_cases.emplace_back(new test_topk_moe({512, 3, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 4, 2));
                }
            }
        }
    }

    // the expert selection in the router's launch (128, 256 and 512 experts), and 64 experts, which keep it apart; three
    //   routers in a row reuse the slots of mul_mat_vec_f_router, rows of 1280 keep the ticket
    for (auto gate : {GATING_FUNC_SOFTMAX, GATING_FUNC_SIGMOID}) {
        for (bool with_norm : {false, true}) {
            for (int64_t n_expert : {64, 128, 256, 512}) {
                test_cases.emplace_back(new test_router_topk_moe(2048, n_expert, 8, with_norm, gate));
            }
            test_cases.emplace_back(new test_router_topk_moe(1024, 256, 10, with_norm, gate, 2.5f));
            test_cases.emplace_back(new test_router_topk_moe(2048, 256, 8, with_norm, gate, 0.0f, 3));
            test_cases.emplace_back(new test_router_topk_moe(1280, 256, 8, with_norm, gate));
            // the selection by ranks takes up to 8 experts of 128 or 256
            for (int n_expert_used : {1, 4, 6}) {
                test_cases.emplace_back(new test_router_topk_moe(1024, 128, n_expert_used, with_norm, gate, 1.5f));
                test_cases.emplace_back(new test_router_topk_moe(2048, 256, n_expert_used, with_norm, gate, 0.0f, 2));
            }
        }
    }
    // rounds of 4 experts: whole and partial ones
    for (int n_expert_used : {2, 4, 7, 12, 16}) {
        test_cases.emplace_back(new test_moe_latent_chain(2048, 256, n_expert_used, true, GATING_FUNC_SIGMOID, 0.0f, n_expert_used < 16 ? 2 : 1, 1152, 384, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q4_1));
        test_cases.emplace_back(new test_moe_latent_chain(1536, 384, n_expert_used, true, GATING_FUNC_SIGMOID, 2.5f, n_expert_used < 16 ? 2 : 1, 1056, 416, GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1));
    }
    test_cases.emplace_back(new test_moe_latent_chain(2048, 256, 8, true, GATING_FUNC_SIGMOID, 0.0f, 2, 1152, 512, GGML_TYPE_Q5_1, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, true));
    // as hy_v4_flash has it
    for (ggml_type type : {GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_moe_latent_chain(3072, 512, 16, true, GATING_FUNC_SIGMOID, 1.0f, 1, 1536, 384, GGML_TYPE_Q5_1, type, GGML_TYPE_Q8_0));
    }
    test_cases.emplace_back(new test_moe_latent_chain(3072, 512, 16, true, GATING_FUNC_SIGMOID, 1.0f, 1, 1536, 384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    for (auto gate : {GATING_FUNC_SIGMOID, GATING_FUNC_SQRT_SOFTPLUS}) {
        for (bool with_norm : {false, true}) {
            for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_1}) {
                test_cases.emplace_back(new test_router_topk_moe_latent(3072, 512, 16, with_norm, gate, 1.5f, 3, type, type, true));
            }
            test_cases.emplace_back(new test_router_topk_moe_latent(3072, 512,  7, with_norm, gate, 0.0f, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, false));
            test_cases.emplace_back(new test_router_topk_moe_latent(2048, 384, 12, with_norm, gate, 0.0f, 2, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, true));
            test_cases.emplace_back(new test_router_topk_moe_latent(4096, 256,  8, with_norm, gate, 2.5f, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true));
            test_cases.emplace_back(new test_moe_latent_chain(2048, 256, 12, with_norm, gate, 1.5f, 2, 1152, 288, GGML_TYPE_Q5_1, GGML_TYPE_Q5_1, GGML_TYPE_Q5_1));
            // rounds instead of ranks
            test_cases.emplace_back(new test_router_topk_moe_latent(3072, 512,  4, with_norm, gate, 0.0f, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true));
        }
    }

    // the sum is adjusted with an additive bias instead of a lower clamp (DeepSeek-V4.1)
    for (bool bias_probs : {false, true}) {
        for (float scale_w : {0.0f, 2.0f}) {
            test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, bias_probs, GATING_FUNC_SOFTMAX, scale_w, 1, 1, true));
            test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, bias_probs, GATING_FUNC_SOFTMAX, scale_w, 1, 1, true));
            test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, bias_probs, GATING_FUNC_SQRT_SOFTPLUS, scale_w, 1, 1, true));
            test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, bias_probs, GATING_FUNC_SQRT_SOFTPLUS, scale_w, 1, 1, true));
        }
    }

    // sigmoid scoring always ranks a selection bias (GLM, DeepSeek-V2/V3.2)
    for (float scale_w : {0.0f, 2.0f}) {
        test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, true, GATING_FUNC_SIGMOID, scale_w, 1, 1, true));
        test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, true, GATING_FUNC_SIGMOID, scale_w, 1, 1, true));
    }
    // Inkling 2: 128 experts, k = 8, the sum with expert_weights_norm_eps, then the weights scaled by 8
    test_cases.emplace_back(new test_topk_moe({128,  1, 1, 1}, 8, true, true, GATING_FUNC_SIGMOID, 8.0f, 1, 1, true));
    test_cases.emplace_back(new test_topk_moe({128, 22, 1, 1}, 8, true, true, GATING_FUNC_SIGMOID, 8.0f, 1, 1, true));

    test_cases.emplace_back(new test_topk_moe({384, 1, 1, 1}, 6, true, true, GATING_FUNC_SQRT_SOFTPLUS, 1.5f, 1, 1, true)); // DeepSeek-V4.1

    // Cover the supported boundaries, common k = 8 shapes, interleaved views and adds, and k = 16 fallback.
    test_cases.emplace_back(new test_moe_reduce(63,  2, 17));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F32,  GGML_TYPE_F32,  1024, 1,   1,  8));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F32,  GGML_TYPE_F32,  512,  7,   5,  128, false, false));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F16,  GGML_TYPE_F16,  300,  20,  9,  12));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_BF16, GGML_TYPE_F32,  256,  4,   4,  4));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F32,  GGML_TYPE_F32,  512,  7,   5,  128, false, true,  512));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F32,  GGML_TYPE_F32,  512,  7,   5,  128, false, false, 1024));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F16,  GGML_TYPE_F32,  300,  20,  9,  12,  false, true,  100));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F32,  GGML_TYPE_F32,  1024, 128, 1,  1, true));
    test_cases.emplace_back(new test_get_rows_fused(GGML_TYPE_F16,  GGML_TYPE_F32,  700,  50,  33, 1, true));
    test_cases.emplace_back(new test_dsv4_compress(true,  512, 4,   1,  8,   1));
    test_cases.emplace_back(new test_dsv4_compress(true,  128, 4,   1,  8,   1));
    test_cases.emplace_back(new test_dsv4_compress(true,  512, 4,   64, 8,   256));
    test_cases.emplace_back(new test_dsv4_compress(true,  96,  2,   5,  3,   7));
    test_cases.emplace_back(new test_dsv4_compress(false, 512, 128, 1,  128, 1));
    test_cases.emplace_back(new test_dsv4_compress(false, 512, 128, 4,  128, 512));
    test_cases.emplace_back(new test_dsv4_compress(false, 64,  16,  3,  16,  33));
    test_cases.emplace_back(new test_dsv4_compress(false, 64,  128, 1,  128, 1));
    test_cases.emplace_back(new test_qsa_cell_scores(64,   4, 1));
    test_cases.emplace_back(new test_qsa_cell_scores(64,   4, 1, 1, 4, true));
    test_cases.emplace_back(new test_qsa_cell_scores(64,   4, 1, 1, 4, false, true));
    test_cases.emplace_back(new test_qsa_cell_scores(1000, 4, 1, 1, 4, true));
    test_cases.emplace_back(new test_qsa_cell_scores(257,  4, 7, 1, 4));
    test_cases.emplace_back(new test_qsa_cell_scores(129,  8, 33, 2, 8, true));
    test_cases.emplace_back(new test_qsa_cell_scores(64,   2, 512, 1, 16, true));
    test_cases.emplace_back(new test_qsa_topk_mask(GGML_TYPE_F16, 256,   256, 1));
    test_cases.emplace_back(new test_qsa_topk_mask(GGML_TYPE_F16, 9000,  515, 1, 1, true, true));
    test_cases.emplace_back(new test_qsa_topk_mask(GGML_TYPE_F16, 9000,  515, 1));
    test_cases.emplace_back(new test_qsa_topk_mask(GGML_TYPE_F16, 4096,  1027, 5, 1, false));
    test_cases.emplace_back(new test_qsa_topk_mask(GGML_TYPE_F16, 3000,  700, 3, 2));
    test_cases.emplace_back(new test_qsa_topk_mask(GGML_TYPE_F32, 5000,  300, 2, 1, false));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, true));
    test_cases.emplace_back(new test_moe_reduce(63,   12, 33, true,  true, true));
    test_cases.emplace_back(new test_moe_reduce(2048, 15, 40, false, true));
    test_cases.emplace_back(new test_moe_reduce(2048, 16, 32, false, true));
    // more experts than one fusion subgraph takes (22: Nemotron 3.5 Super), up to the kernel's 32
    test_cases.emplace_back(new test_moe_reduce(4096, 22, 1));
    test_cases.emplace_back(new test_moe_reduce(4096, 22, 7, false, true));
    test_cases.emplace_back(new test_moe_reduce(63,   32, 5, true,  true, true));
    test_cases.emplace_back(new test_moe_reduce(1024, 33, 3));
    // one token, which the CUDA kernel runs as a single block (Ornith, Goetia with expert scales, an odd width)
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 1));
    test_cases.emplace_back(new test_moe_reduce(2816, 8, 1, false, true));
    // the scales gathered from a table by the expert ids (gemma4): one token, a batch
    test_cases.emplace_back(new test_moe_reduce(2816, 8, 1,  false, true, false, GGML_TYPE_F32, 128));
    test_cases.emplace_back(new test_moe_reduce(2816, 8, 5,  false, true, false, GGML_TYPE_F32, 128));
    test_cases.emplace_back(new test_moe_reduce(64,   4, 33, false, true, false, GGML_TYPE_F32, 16));
    test_cases.emplace_back(new test_moe_reduce(63,   2, 1));
    // BF16 experts (a BF16 MUL_MAT_ID result), with and without the expert scale
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, false, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, true,  false, GGML_TYPE_BF16));

    using variant = test_mul_mat_fusion::gate_up_variant;
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::GATE_OUTPUT}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::MERGED_GATE_READER}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::GATE_ONLY}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::MERGED_GATE_ONLY}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU_OAI, 1, 64, 512, {16, 4, true,  0, variant::GATE_ONLY}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F32,  GGML_GLU_OP_SWIGLU,     1, 64, 512, { 4, 4, false, 3, variant::GATE_AS_SCALE}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F32,  GGML_GLU_OP_SWIGLU,     2, 32, 128, { 1, 1, false, 0, variant::ZERO_EXPERT_STRIDE}));
    // so many rows and experts that CUDA takes 4 rows per block for a gate, below and above its limit
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 384, 1536, {24, 16}));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 384, 1536, {24, 12}));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 386, 1280, {24, 16}));
    }
    // This shape exceeds the workgroup count limit on some devices.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F32, GGML_GLU_OP_SWIGLU, 1, 32768, 8, {8, 8}));

    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 4, 64, 512, 0, 1, 0, 1));
    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 4, 64, 512, 0, 1, 0, 2));
    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_F32, 4, 4, 64, 512, 2));
    for (ggml_type type : all_types) {
        // Three K-quant blocks exercise the odd block tail in both the routed and dense kernels.
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU,     1, 64, 768, {16, 4}));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU,     1, 64, 768, { 0, 1}));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU_OAI, 2, 64, 512, {16, 4, true}));
        test_cases.emplace_back(new test_moe_down_sum(type, 16, 8, 64, 512));
        test_cases.emplace_back(new test_moe_down_sum(type, 16, 6, 64, 768, 1, 2));
        for (const int64_t m : { 1536, 512, 672 }) {
            test_cases.emplace_back(new test_moe_down_sum(type, 32, 16, m, 512, 0, 1, 0, 0, 3072));
        }
        if (ggml_blck_size(type) <= 64) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 64, 448, {16, 4}));
            test_cases.emplace_back(new test_moe_down_sum(type, 16, 6, 64, 1856));
        }
    }
    for (ggml_glu_op glu : {GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK, GGML_GLU_OP_SWIGLU_CLAMP}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, glu, 1, 64, 512, {16, 4}));
    }
    for (int scale : {1, 2, 3}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU_OAI, 1, 64, 512, {16, 4, true, scale}));
        test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 4, 64, 512, 1, 3, scale));
    }
    for (int scale : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU, 1, 64, 1024, {0, 1, false, scale}));
    }
    for (int n : {5, 8}) {
        test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 6, 64, 512, 0, n));
    }

    // conv state + store + ssm_conv + silu fusion (including multi-tile prompt lengths > 64)
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_ssm_conv_state_chain(1024,  1, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state_chain(1024,  4, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state_chain(256,   3, 5, true, keep));
    }
    test_cases.emplace_back(new test_ssm_conv_state_chain(10240, 4, 1, true, true));
    test_cases.emplace_back(new test_ssm_conv_state_chain(1024, 32, 2, true, false));
    test_cases.emplace_back(new test_ssm_conv_state_chain(1024, 40, 1, true, false));
    test_cases.emplace_back(new test_ssm_conv_state_chain(1024, 130, 2, true, false));
    for (int64_t Ts : { 1, 2, 8, 32, 40, 130, 512 }) {
        test_cases.emplace_back(new test_ssm_conv_state_chain(1024, Ts, 1, false, false));
    }
    test_cases.emplace_back(new test_ssm_conv_state_chain(10240, 1, 1, false, false));
    test_cases.emplace_back(new test_ssm_conv_state_chain(256,   3, 5, false, false));
    // BF16 x: the state is cast to BF16 before the concat; the stored window is exact, so it is also checked alone
    test_cases.emplace_back(new test_ssm_conv_state_chain(1024,  2, 2, false, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_ssm_conv_state_chain(1024,  2, 2, false, false, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_ssm_conv_state_chain(1024, 130, 2, false, false, GGML_TYPE_BF16));

    // gdn + its inputs + the stores fusion; with replay and 5 tokens, or without it and 65 tokens, it is not fused
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  2, 3, true,  true,  true));
    test_cases.emplace_back(new test_gdn_prologue(4,  1,  3, 2, true,  false, true));
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  5, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  8, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  3, 2, false, false, true));
    test_cases.emplace_back(new test_gdn_prologue(16, 3, 65, 1, false, false, false));
    // BF16 q, k, v: the prologue is not fused, the stores are
    test_cases.emplace_back(new test_gdn_prologue(16, 2,  4, 1, true,  true,  false, GGML_TYPE_BF16));
    // the pending rows read in place: from the cell the new inputs are stored into, from another one; 1 token, more
    //   tokens than pending rows (the stores then run apart), 12 heads on 4 k heads (a quarter of Quokka)
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  4, 1, true,  true,  false, GGML_TYPE_F32, 1));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  5, 1, true,  true,  true,  GGML_TYPE_F32, 1));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  2, 1, true,  true,  true,  GGML_TYPE_F32, 1));
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  4, 1, true,  true,  false, GGML_TYPE_F32, 0));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, true,  false, false, GGML_TYPE_F32, 1));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  6, 1, true,  false, true,  GGML_TYPE_F32, 1));
    test_cases.emplace_back(new test_gdn_prologue(8,  2,  3, 1, true,  true,  false, GGML_TYPE_F32, 1));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, false, false, false, GGML_TYPE_BF16));

    // gdn + cache cpy fusion
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 32,   4, 2));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 128, 64,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   8, 1));
    // the l2 norm as build_gdn_l2_norm makes it, folded into the kernel: decode, a batch, more tokens than the fusion takes
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 128,  1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 128,  4, 1, true,  true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,  70, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 16,   3, 1, false, true));
    // the start state gathered from a cache (build_rs): read by the kernel with one sequence
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   1, 1, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128,  2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   4, 1, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 32,   2, 2, true));
    // prefill; at 128+ tokens CUDA runs the chunked kernels
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128, 130, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128, 300, 1, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128, 300, 2));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 128, 200, 1));
    // the replay of the pending tokens (rs_replay) as the models build it: decode (no keep), a verify batch (keep), a
    //     batch longer than the pending rows (no keep), with the gathered start state and the l2 norm, two sequences
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 128,  1, 1, false, true,  true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 128,  4, 1, true,  true,  true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 128,  6, 1, true,  true,  true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1, true,  false, true));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   3, 2, false, false, true));
    // the start state as a view of GET_ROWS with a slot index other than 0
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   1, 1, false, false, false, false, 4));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,  64, 1, false, false, false, false, 4));

    test_cases.emplace_back(new test_get_rows_dot_max());
    test_cases.emplace_back(new test_get_rows_dot_max(4096, 3072, 4, 128, 2));
    test_cases.emplace_back(new test_get_rows_dot_max(1000, 512, 1, 64, 1));
    test_cases.emplace_back(new test_get_rows_dot_max(1000, 512, 8, 256, 3));
    // the fused QSA key pooling: a row count that leaves a partial block, two streams, both rope layouts
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int n_dims : {64, 128}) {
            for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
                test_cases.emplace_back(new test_get_rows_mean_norm_rope(type, 64, 13, 2, n_dims, mode));
            }
        }
    }
    test_cases.emplace_back(new test_get_rows_mean_norm_rope(GGML_TYPE_Q8_0, 16384, 4096, 1));
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int n_embd : {96, 128, 160}) { // the last one does not fuse
            for (int stage : {0, 1, 2}) {
                test_cases.emplace_back(new test_kpool_keys(type, n_embd, 64, 13, stage, GGML_ROPE_TYPE_IMROPE));
            }
            test_cases.emplace_back(new test_kpool_keys(type, n_embd, 64, 13, 2, GGML_ROPE_TYPE_MROPE));
            test_cases.emplace_back(new test_kpool_keys(type, n_embd, 64, 13, 2, GGML_ROPE_TYPE_NEOX));
        }
    }
    test_cases.emplace_back(new test_kpool_keys(GGML_TYPE_F16, 128, 8192, 2049));
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        for (int n_pool : { 5, 2049, 7168 }) {
            test_cases.emplace_back(new test_kpool_keys(type, 128, 4*n_pool, n_pool, 3));
        }
        test_cases.emplace_back(new test_kpool_keys(type, 128, 64, 13, 3, GGML_ROPE_TYPE_MROPE));
        test_cases.emplace_back(new test_kpool_keys(type, 128, 64, 13, 3, GGML_ROPE_TYPE_NEOX));
        test_cases.emplace_back(new test_kpool_keys(type, 128, 64, 1, 4, GGML_ROPE_TYPE_NEOX));
        test_cases.emplace_back(new test_kpool_keys(type, 128, 64, 13, 3, GGML_ROPE_TYPE_IMROPE, 3)); // scored apart
    }

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (int n_head : { 8, 16 }) {
            for (int n_pool : { 600, 2049, 7169, 20001 }) { // one block of few threads selects from the first
                test_cases.emplace_back(new test_picked_rows(type, n_head, n_pool, n_pool < 2048 ? 255 : 511));
            }
        }
    }
    test_cases.emplace_back(new test_picked_rows(GGML_TYPE_F16, 16, 7169, 511, true));
    for (int64_t n : { 1024, 2048, 3072, 4096 }) {
        for (int64_t nt : { 1, 3 }) {
            test_cases.emplace_back(new test_engram(n, 4, nt));
        }
    }
    test_cases.emplace_back(new test_engram(3072, 4, 512));
    test_cases.emplace_back(new test_engram(3072, 2, 1));
    test_cases.emplace_back(new test_engram(3072, 4, 1, true)); // these must not fuse
    test_cases.emplace_back(new test_engram(1536, 4, 1));
    test_cases.emplace_back(new test_picked_rows(GGML_TYPE_F16, 4,  7169, 511)); // too few heads for the kernel that reads the rows
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        for (int n_head : {8, 16}) {
            for (int mode : {GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_MROPE, 0}) {
                test_cases.emplace_back(new test_mla_rows(type, n_head, 1, mode));
                test_cases.emplace_back(new test_mla_rows(type, n_head, 3, mode));
            }
        }
    }
    // Hy4.1 per device under -sm tensor (16 heads in a sliding-window layer, 8 in a full one), then other types and shapes; the
    //   last three do not run as one launch
    {
        const ggml_type q4 = GGML_TYPE_Q4_1;
        const ggml_type q5 = GGML_TYPE_Q5_1;
        const ggml_type q8 = GGML_TYPE_Q8_0;
        for (int n_head : {8, 16}) {
            for (bool keep_norm : {false, true}) {
                test_cases.emplace_back(new test_mla_front({q8, q5, q5, q5, q5}, GGML_TYPE_F16, n_head, GGML_ROPE_TYPE_IMROPE, 1024, true, keep_norm));
                test_cases.emplace_back(new test_mla_front({q5, q8, q4, q4, q4}, GGML_TYPE_F32, n_head, GGML_ROPE_TYPE_MROPE,  1024, true, keep_norm, true));
                test_cases.emplace_back(new test_mla_front({q4, q4, q8, q8, q8}, GGML_TYPE_F16, n_head, 0,                     1024, true, keep_norm));
            }
        }
        test_cases.emplace_back(new test_mla_front({q8, q5, q5, q5, q5}, GGML_TYPE_F16, 4, GGML_ROPE_TYPE_IMROPE, 768, false, true, true));
        test_cases.emplace_back(new test_mla_front({q8, q8, q8, q8, q5}, GGML_TYPE_F16, 3, GGML_ROPE_TYPE_NEOX,   512, true));
        test_cases.emplace_back(new test_mla_front({q8, q5, q5, q5, q5}, GGML_TYPE_Q8_0));
        test_cases.emplace_back(new test_mla_front({q8, q5, q5, q5, q5}, GGML_TYPE_F16, 16, GGML_ROPE_TYPE_IMROPE, 1536));
        test_cases.emplace_back(new test_mla_front({q8, q5, GGML_TYPE_F16, q5, q5}));

        for (int n_head : { 4, 16 }) {
            test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_F16, n_head));
            test_cases.emplace_back(new test_index_rows({q5, q4, q8, q5}, GGML_TYPE_F32, n_head, GGML_ROPE_TYPE_MROPE));
            test_cases.emplace_back(new test_index_rows({q4, q5, q4, q4}, GGML_TYPE_F16, n_head, 0));
        }
        test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_F16, 16, 0, 768));
        test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_F16, 0));
        test_cases.emplace_back(new test_index_rows({q5, q4, q8, q5}, GGML_TYPE_F32, 0));
        test_cases.emplace_back(new test_index_rows({q4, q5, q4, q4}, GGML_TYPE_F16, 0));
        test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_F16, 0, GGML_ROPE_TYPE_IMROPE, 1024, 128, true));
        // must not fuse: the pairs of the source are not next to each other, the key is read by another node, a cache of blocks,
        //   a normed query of too many columns
        test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_F16, 16, GGML_ROPE_TYPE_NEOX));
        test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_F16, 16, GGML_ROPE_TYPE_IMROPE, 1024, 128, true));
        test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_Q8_0));
        test_cases.emplace_back(new test_index_rows({q8, q8, q8, q8}, GGML_TYPE_F16, 16, GGML_ROPE_TYPE_IMROPE, 1536));
    }
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int64_t n_tokens : {1, 2, 6, 8}) {
            test_cases.emplace_back(new test_gdn_gate(type, 5120, 12, n_tokens));
        }
    }
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_F16,  5120, 48, 1));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_F16,   256, 16, 1));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_F16,   256, 16, 6));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_Q8_0, 2048,  8, 1));
    // the qkv and z projections after them: one launch at one token, two at a few (q8_0)
    for (int64_t n_tokens : { 1, 2, 3, 4, 5, 8 }) {
        test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_Q8_0, 2048,  8, n_tokens, 1, 2048, 1024));
        test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_Q4_K, 2048, 12, n_tokens, 1, 2560, 1536));
    }
    // and the convolution of qkv in that launch: the start state in another cell or in the slot, two slots
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_Q8_0, 2048,  8, 2048, 1024, 1, 1, 1));
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_Q8_0, 2048,  8, 2048, 1024, 1, 0, 2));
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_Q8_0, 2048,  8, 2048, 1024, 2, 1, 1));
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_Q4_K, 2048, 12, 2560, 1536, 1, 2, 0));
    // 2-byte float rows run them on mul_mat_vec_f (Sage-A1.5 F16 on 4 devices: 2048 qkv, 1024 z, 8 alpha rows a device)
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_F16,  2048,  8, 2048, 1024, 1, 1, 1));
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_F16,  2048,  8, 2048, 1024, 1, 0, 2));
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_F16,  2048,  8, 2048, 1024, 2, 1, 1));
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_BF16, 2048, 12, 2560, 1536, 1, 2, 0));
    test_cases.emplace_back(new test_gdn_qkv_conv(GGML_TYPE_F16,  1024, 32, 8192, 4096, 1, 1, 1));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_Q8_0, 2048, 32, 6));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_Q8_0, 2048,  8, 4));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_F16,  5120, 12, 4));
    // one GEMV over the tokens of several sequences, the gate shaped per sequence
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_F16,  5120, 12, 1, 2));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_F16,  5120, 12, 3, 2));
    test_cases.emplace_back(new test_gdn_gate(GGML_TYPE_Q8_0, 2048, 32, 1, 4));
    for (int64_t n_tokens : {1, 6, 37}) {
        test_cases.emplace_back(new test_add_softplus_mul({48, n_tokens, 1, 1}));
        test_cases.emplace_back(new test_add_softplus_mul({12, n_tokens, 2, 1}));
    }
    // the gate and beta of one projection in one launch, at one token and the MTP verify batches; and of two
    for (int64_t n_tokens : {1, 2, 4, 33}) {
        for (bool split : {false, true}) {
            test_cases.emplace_back(new test_gdn_steps(128, 64, 6, 3, n_tokens, split, false));
            test_cases.emplace_back(new test_gdn_steps(128, 64, 24, 3, n_tokens, split, true));
            test_cases.emplace_back(new test_gdn_steps(64, 32, 8, 2, n_tokens, split, false));
        }
        for (int64_t n_reads : {1, 2}) {
            for (bool next : {false, true}) {
                test_cases.emplace_back(new test_stream_mix(3072, 3, n_tokens, true,  next, n_reads, false));
                test_cases.emplace_back(new test_stream_mix(3072, 3, n_tokens, false, next, n_reads, true));
                test_cases.emplace_back(new test_stream_mix(1056, 4, n_tokens, true,  next, n_reads, true));
            }
        }
        test_cases.emplace_back(new test_softcap(GGML_TYPE_F32, {1024, n_tokens, 1, 1}, 16.0f, true));
        test_cases.emplace_back(new test_softcap(GGML_TYPE_F32, {160,  n_tokens, 1, 1}, 16.0f, true));
    }
    for (int64_t n_tokens : {1, 2, 5, 8, 37}) {
        test_cases.emplace_back(new test_gdn_gate_beta(12, n_tokens, true));
        test_cases.emplace_back(new test_gdn_gate_beta(48, n_tokens, true));
        test_cases.emplace_back(new test_gdn_gate_beta(12, n_tokens, false));
    }
    // the rollback conv windows: 6 slots at 6 tokens, 2 at 1, more than one launch holds, and overlapping slots
    test_cases.emplace_back(new test_cpy_run(3, 2560, 6, 6));
    test_cases.emplace_back(new test_cpy_run(3, 2560, 1, 2));
    test_cases.emplace_back(new test_cpy_run(3, 640, 12, 11));
    test_cases.emplace_back(new test_cpy_run(3, 2560, 6, 6, 0.5f));

    // the rotation of a quantized K/V cache, fused into its producer and store on CUDA
    for (ggml_type t : { GGML_TYPE_COUNT, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
                         GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL }) {
        for (int64_t n_tok : { 1, 3 }) {
            // gemma3/gemma4: q/k norm with weight and neox rope, v norm without weight
            test_cases.emplace_back(new test_attn_rot({256, 8, n_tok}, true, true,  true,  GGML_ROPE_TYPE_NEOX,   256, t));
            test_cases.emplace_back(new test_attn_rot({512, 1, n_tok}, true, true,  true,  GGML_ROPE_TYPE_NEOX,   512, t));
            test_cases.emplace_back(new test_attn_rot({256, 8, n_tok}, true, false, false, GGML_ROPE_TYPE_NORMAL,  64, t));
            // qwen3: norm with weight, neox rope, head 128
            test_cases.emplace_back(new test_attn_rot({128, 4, n_tok}, true, true,  true,  GGML_ROPE_TYPE_NEOX,   128, t));
            // llama: rope alone, v straight from its projection (only fused with a store)
            test_cases.emplace_back(new test_attn_rot({128, 8, n_tok}, false, false, true,  GGML_ROPE_TYPE_NORMAL, 128, t));
            test_cases.emplace_back(new test_attn_rot({128, 8, n_tok}, false, false, true,  GGML_ROPE_TYPE_NEOX,   128, t, GGML_TYPE_COUNT, true));
            test_cases.emplace_back(new test_attn_rot({128, 8, n_tok}, false, false, false, GGML_ROPE_TYPE_NORMAL,  64, t));
            // a rotation smaller than the head (the largest power of 2 dividing it), multi-section rope
            test_cases.emplace_back(new test_attn_rot({192, 2, n_tok}, true, true,  true,  GGML_ROPE_TYPE_NEOX,    64, t));
            test_cases.emplace_back(new test_attn_rot({128, 4, n_tok}, true, true,  true,  GGML_ROPE_TYPE_IMROPE, 128, t));
        }
    }
    // the rotation of the attention output, fused into the quantization of the output projection's input
    for (ggml_type w : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (int64_t n_tok : { 1, 2, 5, 8, 16 }) {
            test_cases.emplace_back(new test_attn_rot({256, 16, n_tok}, false, false, false, GGML_ROPE_TYPE_NORMAL,  64, GGML_TYPE_COUNT, w));
            test_cases.emplace_back(new test_attn_rot({128, 8, n_tok},  false, false, false, GGML_ROPE_TYPE_NORMAL, 128, GGML_TYPE_COUNT, w));
        }
    }

    for (int64_t head_size : { 64, 128 }) {
        for (int64_t n_tokens : { 1, 4 }) {
            for (bool gate : { false, true }) {
                test_cases.emplace_back(new test_rwkv7_output(8, head_size, n_tokens, gate));
            }
        }
    }
    // These graphs have the same op sequence and element counts as RWKV7 output
    // preparation, but their inputs do not satisfy the fused kernel contract.
    // CUDA must reject the fusion and execute the original graph.
    test_cases.emplace_back(new test_rwkv7_output(8, 64, 4, false, true, false));
    test_cases.emplace_back(new test_rwkv7_output(1, 64, 1, false, false, true));
    // the hyper-connection mixes of DeepSeek-V4 (24 rows of 4 x 4096 / 4 x 5120), a ragged last slice, the 31-row and 128-slice limits
    for (auto [ncols, nrows] : std::vector<std::pair<int64_t, int64_t>>{{16384, 24}, {20480, 24}, {20480, 4}, {5000, 31}, {32768, 31}, {1030, 1}}) {
        test_cases.emplace_back(new test_rms_norm_mul_mat(ncols, nrows));
    }
    // GLM-5.3's q8_0 mixes (24 rows of 4 x 4096), and with the hyper-connection combine before the norm
    for (auto [ncols, nrows] : std::vector<std::pair<int64_t, int64_t>>{{16384, 24}, {20480, 24}, {32768, 31}, {1056, 1}}) {
        test_cases.emplace_back(new test_rms_norm_mul_mat(ncols, nrows, GGML_TYPE_Q8_0));
    }
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        for (auto [ncols, nrows] : std::vector<std::pair<int64_t, int64_t>>{{16384, 24}, {20480, 24}, {1024, 3}, {1152, 24}}) {
            test_cases.emplace_back(new test_rms_norm_mul_mat(ncols, nrows, type, 4));
        }
    }
    // and the next block's stream weights, mix and norm after them (GLM-5.3 4096, DeepSeek-V4-Flash 5120, the padded q8_1
    //   row of 2304, one column per thread of the 1024-thread norm at 1024)
    for (auto [n_embd, type, pre_out, mm] : std::vector<std::tuple<int64_t, ggml_type, bool, bool>>{
            {4096, GGML_TYPE_Q8_0, false, true}, {4096, GGML_TYPE_Q8_0, true, true}, {4096, GGML_TYPE_F32, false, false},
            {5120, GGML_TYPE_F32, false, true}, {5120, GGML_TYPE_Q8_0, true, false}, {1024, GGML_TYPE_Q8_0, false, true},
            {2304, GGML_TYPE_Q8_0, false, true}, {2304, GGML_TYPE_F32, true, false}}) {
        test_cases.emplace_back(new test_dsv4_hc_post_pre(n_embd, type, pre_out, mm));
    }
    // and with the post weights and comb of the combine made from the mixes before it, as the models build them
    for (auto [n_embd, type, mm] : std::vector<std::tuple<int64_t, ggml_type, bool>>{
            {4096, GGML_TYPE_Q8_0, true}, {4096, GGML_TYPE_F32, false}, {5120, GGML_TYPE_F32, true}, {1024, GGML_TYPE_Q8_0, true}}) {
        test_cases.emplace_back(new test_dsv4_hc_post_pre(n_embd, type, false, mm, true));
    }
    // and without comb (hy_v4_flash 3072), down to the norm of the combine's input
    for (int identity : {1, 2}) {
        for (bool fold : {false, true}) {
            test_cases.emplace_back(new test_dsv4_hc_post_pre(3072, GGML_TYPE_F32,  false, true,  fold, identity));
            test_cases.emplace_back(new test_dsv4_hc_post_pre(3072, GGML_TYPE_F32,  true,  false, fold, identity));
            test_cases.emplace_back(new test_dsv4_hc_post_pre(1024, GGML_TYPE_Q8_0, false, true,  fold, identity));
            for (bool pre_out : {false, true}) {
                test_cases.emplace_back(new test_dsv4_hc_post_pre(3072, GGML_TYPE_F32, pre_out, true, fold, identity, true));
            }
        }
    }
    // gate and up of a batch on MMQ, then the activations scaled in place: a small batch, and a large one over more
    //   than 64 experts, the two cases where MMQ is chosen with fp16 tensor cores
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat_id_shared_src1(type_a, 16, 4, 64, 64, 256));
        test_cases.emplace_back(new test_mul_mat_id_shared_src1(type_a, 128, 8, 32, 512, 512));
        for (int64_t n : { 1, 2, 4 }) {
            test_cases.emplace_back(new test_mul_mat_id_shared_rows(type_a, n));
        }
    }
    test_cases.emplace_back(new test_top_k_inf({ 9216, 3, 1, 1 }, 40));
    // runs of 4 equal cells (the CUDA one-block select merges them), the budget on a block boundary so the set is unique
    test_cases.emplace_back(new test_topk_qsa(2304, 9216,  1, 1, 2048, true));
    test_cases.emplace_back(new test_topk_qsa(2304, 9216,  3, 1, 2048, true));
    test_cases.emplace_back(new test_topk_qsa(4100, 16400, 2, 1, 1024, true));
    test_cases.emplace_back(new test_topk_qsa(8192, 32768, 1, 1, 2048, true));

    // the fused gate of the CUDA mat-vec paths of the grid IQ types (signs as a second dp4a), of experts and dense (the
    //   paired layout); their MUL_MAT_ID cases are in gemm.cpp
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        for (int64_t m_batch : {1, 2, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat_fusion(type_a, GGML_GLU_OP_SWIGLU, m_batch, 64, 1024,
                true, 16, 6, false, false, true, false, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat_fusion(type_a, GGML_GLU_OP_SWIGLU, 1, 4096, 1024,
            false, 1, 1, false, false, true, false, {1, 1}));
    }
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_fusion(std::vector<std::unique_ptr<test_case>> & test_cases) {

    // RMS_NORM and fused variants at decode and prefill shapes
    for (int64_t n_tokens : {1, 512}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({4096, n_tokens, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false));
        test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, n_tokens, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
        test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, n_tokens, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_NEOX));
    }

    // SNAKE activation fusion at BigVGAN scale (T=7680 = 24 kHz x 320 ms, C=192)
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F16,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_BF16, {7680, 192, 1, 1}));

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 1792, bs, 2048, 1));
            }
        }
    }

    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 2880, bs, 2880, 1));
            }
        }
    }
    for (int n_tps : {1, 16, 64}) {
        test_cases.emplace_back(new test_topk_qsa(516, 33024, n_tps, 1, 2051, true));
        test_cases.emplace_back(new test_topk_qsa(2064, 132096, n_tps, 1, 2051, true));
    } // generate
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1}, true));  // prefill
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1}, true));

    // launch-overhead isolation: single L2_NORM launch vs batched siblings at the GDN
    // production shape (strided qkv views) -- perf-mode only, the eval list has its own
    // 2/4-wide coverage
    for (int n : { 128, 256 }) {
        test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 16, 16, 1 }, 2, 1e-12f, true));
        test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 16, 16, 1 }, 4, 1e-12f, true));
    }

    test_cases.emplace_back(new test_get_rows_mean_norm_rope(GGML_TYPE_Q8_0, 90368, 22592, 1));
    // decode rows of the QSA pick at 8k / 16k / 32k depth: runs of 4 equal cells
    for (int64_t n_kv : {9216, 16384, 32768}) {
        test_cases.emplace_back(new test_topk_qsa(n_kv/4, n_kv, 1, 1, 2051, true));
    }
}
