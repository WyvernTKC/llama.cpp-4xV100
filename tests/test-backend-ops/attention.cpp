#include "common.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <string>
#include <string_view>
#include <utility>


// GGML_OP_SOFT_MAX
struct test_soft_max : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool mask;
    const bool sinks;
    const ggml_type m_prec;
    const std::array<int64_t, 2> nr23; // broadcast only dims 2 and 3
    const float scale;
    const float max_bias;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR9(type, ne, mask, sinks, m_prec, nr23, scale, max_bias, inplace);
    }

    // the 1024 test with bias occasionally fails:
    // SOFT_MAX(type=f32,ne=[1024,16,1,1],mask=1,scale=1.000000,max_bias=8.000000): [SOFT_MAX] NMSE = 0.000000103 > 0.000000100 FAIL
    virtual double max_nmse_err() override {
        return 1e-6;
    }

    test_soft_max(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool mask = false,
            bool sinks = false,
            ggml_type m_prec = GGML_TYPE_F32,
            std::array<int64_t, 2> nr23 = {1, 1},
            float scale = 1.0f,
            float max_bias = 0.0f,
            bool inplace = false)
        : type(type), ne(ne), mask(mask), sinks(sinks), m_prec(m_prec), nr23(nr23), scale(scale), max_bias(max_bias), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * mask = nullptr;
        if (this->mask) {
            mask = ggml_new_tensor_4d(ctx, m_prec, ne[0], ne[1], ne[2], ne[3]);
            ggml_set_name(mask, "mask");
        }

        ggml_tensor * sinks = nullptr;
        if (this->sinks) {
            sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[2]*nr23[0]);
            ggml_set_name(sinks, "sinks");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_soft_max_ext_inplace(ctx, a, mask, scale, max_bias);
        } else {
            out = ggml_soft_max_ext(ctx, a, mask, scale, max_bias);
        }
        ggml_soft_max_add_sinks(out, sinks);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SOFT_MAX_BACK
struct test_soft_max_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float scale;
    const float max_bias;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, scale, max_bias);
    }

    test_soft_max_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float scale = 1.0f,
            float max_bias = 0.0f)
        : type(type), ne(ne), scale(scale), max_bias(max_bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_soft_max_ext_back(ctx, a, b, scale, max_bias);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROPE + GGML_OP_ROPE_BACK
struct test_rope : public test_case {
    // lives in attention.cpp, its fused cases too
    test_group group(ggml_tensor *) override { return TEST_GROUP_ATTENTION; }

    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int n_dims;
    int mode;
    int n_ctx; // used to generate positions
    float fs; // freq_scale
    float ef; // ext_factor
    float af; // attn_factor
    bool ff;
    int v; // view (1 : non-contiguous a)
    bool forward;
    bool inplace;
    int n_offs; // offset of the rotated dims window, set via ggml_rope_set_offset()
    int n_ctx_orig;
    float freq_base;
    float beta_fast;
    bool truncate;
    ggml_type type_cast; // the rope result is cast to this type, GGML_TYPE_COUNT = no cast

    std::string vars() override {
        // forward can be inferred from the op, does not need to be printed
        std::string s = VARS_TO_STR16(type, ne_a, n_dims, mode, n_ctx, fs, ef, af, ff, v, inplace, n_offs, n_ctx_orig, freq_base, beta_fast, truncate);
        if (type_cast != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_cast);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        return type_cast != GGML_TYPE_COUNT ? "ROPE_CPY" : test_case::op_desc(t);
    }

    bool run_whole_graph() override { return type_cast != GGML_TYPE_COUNT; }

    test_rope(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 3, 1},
            int n_dims = 10, int mode = GGML_ROPE_TYPE_NORMAL, int n_ctx = 512, float fs = 1.0f,
            float ef = 0.0f, float af = 0.0f, bool ff = false, int v = 0, bool forward = true, bool inplace = false,
            int n_offs = 0, int n_ctx_orig = 0, float freq_base = 10000.0f, float beta_fast = 1.0f, bool truncate = true,
            ggml_type type_cast = GGML_TYPE_COUNT)
        : type(type), ne_a(ne_a), n_dims(n_dims), mode(mode), n_ctx(n_ctx), fs(fs), ef(ef), af(af), ff(ff), v(v), forward(forward), inplace(inplace), n_offs(n_offs),
          n_ctx_orig(n_ctx_orig), freq_base(freq_base), beta_fast(beta_fast), truncate(truncate), type_cast(type_cast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v == 2) {
            // second-half slice along dim 0 (mimics build_rope_2d in tools/mtmd/mtmd-graph.cpp).
            // The non-zero view offset (ne_a[0] * elem_size) often produces a
            // non-aligned buffer offset, which exercises backends' alignment paths.
            auto ne = ne_a; ne[0] *= 2;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3],
                             a->nb[1], a->nb[2], a->nb[3],
                             ne_a[0] * ggml_element_size(a));
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        ggml_tensor * freq = nullptr;
        if (ff) {
            freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
            ggml_set_name(freq, "freq");
        }

        ggml_tensor * out;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            }
        } else {
            if (forward) {
                if (inplace) {
                    out = ggml_rope_ext_inplace(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                } else {
                    out = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            } else {
                out = ggml_rope_ext_back(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            }
        }
        ggml_rope_set_truncate(out, truncate);
        if (n_offs != 0) {
            out = ggml_rope_set_offset(out, n_offs);
        }
        if (type_cast != GGML_TYPE_COUNT) {
            out = ggml_cast(ctx, out, type_cast);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = rand() % n_ctx;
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

    double max_nmse_err() override {
        // the f32 rotation angle of a position below n_ctx carries a rounding error of up to n_ctx*FLT_EPSILON radians
        // backends compute the angle with different rounding sequences, so their agreement is bounded by that error
        const double eps_theta = n_ctx * FLT_EPSILON;
        if (type == GGML_TYPE_BF16 && type_cast == GGML_TYPE_F32) {
            // the reference rounds the rope result to BF16 before the cast, the fused rope + cast does not
            return 1e-5;
        }
        if (type == GGML_TYPE_BF16) {
            // with BF16 output that error can also change the rounding: a step of 2^-7 with a chance of about eps_theta/2^-7
            return std::max(test_case::max_nmse_err(), eps_theta / 128.0);
        }
        return std::max(test_case::max_nmse_err(), eps_theta * eps_theta);
    }

    double max_maa_err() override {
        return 1e-3;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_FLASH_ATTN_EXT, one decode token with one mask per q head made of 64-cell pages (page-sparse decode)
// every row keeps page 0, n_pages random pages and a last page cut off part-way, like the recent window
struct test_flash_attn_ext_pages : public test_case {
    const int64_t   hs;
    const int64_t   nh;      // KV heads
    const int64_t   gqa;     // q heads per KV head
    const int64_t   kv;
    const int64_t   n_pages;
    const ggml_type type_KV;
    const bool      shared;  // the q heads of a KV head share their pages
    const bool      list;    // one causal mask row for all heads and the pages as a chunk list (ggml_flash_attn_ext_set_chunk_list)
    const int64_t   nq;      // tokens, more than one share the list of their head

    std::string vars() override {
        return VARS_TO_STR9(hs, nh, gqa, kv, n_pages, type_KV, shared, list, nq);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * 2 * nh*gqa * (n_pages + 2)*64 * hs * nq;
    }

    test_flash_attn_ext_pages(int64_t hs = 128, int64_t nh = 8, int64_t gqa = 4, int64_t kv = 8192, int64_t n_pages = 16,
                              ggml_type type_KV = GGML_TYPE_F16, bool shared = true, bool list = false, int64_t nq = 1)
        : hs(hs), nh(nh), gqa(gqa), kv(kv), n_pages(n_pages), type_KV(type_KV), shared(shared), list(list), nq(nq) {
        GGML_ASSERT(nq == 1 || list);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nq, nh*gqa, 1);
        ggml_set_name(q, "q");
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_KV, hs, kv, nh, 1);
        ggml_set_name(k, "k");
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_KV, hs, kv, nh, 1);
        ggml_set_name(v, "v");
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nq, list ? 1 : nh*gqa, 1);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(out, int32_t(64*(n_pages + 2)));
        ggml_flash_attn_ext_set_mask_chunked(out, true);
        if (list) {
            ggml_tensor * cl = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, kv/32 + 1, nh*gqa, 1);
            ggml_set_name(cl, "cl");
            ggml_flash_attn_ext_set_chunk_list(out, cl);
        }
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (list && strcmp(t->name, "m") == 0) {
                // causal: the last page is cut off part-way, finite values vary
                std::vector<float> f(kv*nq, -INFINITY);
                for (int64_t j = 0; j < nq; ++j) {
                    for (int64_t c = 0; c < kv - 64 + 21 + j; ++c) {
                        f[j*kv + c] = -0.03125f * float(1 + (c + j) % 7);
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), h.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
                continue;
            }
            if (strcmp(t->name, "cl") == 0) {
                // page 0, n_pages random pages and both chunks of the last page (its second chunk is all -inf), ascending
                const int64_t n_page = kv/64;
                std::mt19937 gen(0x9A6E);
                std::vector<int32_t> rows(t->ne[0]*t->ne[1], -1);
                std::vector<int64_t> order(n_page - 2);
                std::iota(order.begin(), order.end(), 1);
                for (int64_t r = 0; r < nh*gqa; ++r) {
                    int32_t * row = rows.data() + r*t->ne[0];
                    if (shared && r % gqa != 0) {
                        std::copy(row - t->ne[0], row, row);
                        continue;
                    }
                    std::shuffle(order.begin(), order.end(), gen);
                    std::vector<int64_t> pages(order.begin(), order.begin() + n_pages);
                    pages.push_back(0);
                    pages.push_back(n_page - 1);
                    std::sort(pages.begin(), pages.end());
                    row[0] = 0;
                    for (int64_t p : pages) {
                        row[1 + row[0]++] = int32_t(2*p);
                        row[1 + row[0]++] = int32_t(2*p + 1);
                    }
                }
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
                continue;
            }
            if (strcmp(t->name, "m") != 0) {
                init_tensor_uniform(t);
                continue;
            }
            const int64_t n_page = kv/64;
            std::mt19937 gen(0x9A6E);
            std::vector<float> f(kv*nh*gqa, -INFINITY);
            std::vector<int64_t> order(n_page - 2);
            std::iota(order.begin(), order.end(), 1);
            for (int64_t r = 0; r < nh*gqa; ++r) {
                float * row = f.data() + r*kv;
                if (shared && r % gqa != 0) {
                    std::copy(row - kv, row, row);
                    continue;
                }
                std::shuffle(order.begin(), order.end(), gen);
                auto keep = [&](int64_t page, int64_t n) {
                    for (int64_t j = 0; j < n; ++j) {
                        row[page*64 + j] = -0.03125f * float(1 + (page + j + r) % 7);
                    }
                };
                keep(0, 64);
                for (int64_t i = 0; i < n_pages; ++i) {
                    keep(order[i], 64);
                }
                keep(n_page - 1, 1 + (r*13) % 64);
            }
            std::vector<ggml_fp16_t> h(f.size());
            ggml_fp32_to_fp16_row(f.data(), h.data(), h.size());
            ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
        }
    }
};

// GGML_OP_FLASH_ATTN_EXT
struct test_flash_attn_ext : public test_case {
    const int64_t hsk; // K head size
    const int64_t hsv; // V head size
    const int64_t nh; // num heads
    const std::array<int64_t, 2> nr23; // repeat in dim 2 and 3, tests for grouped-query attention
    const int64_t kv; // kv size
    const int64_t nb; // batch size

    const bool mask; // use mask
    const bool sinks; // use sinks

    const float max_bias; // ALiBi
    const float logit_softcap; // Gemma 2

    const ggml_prec prec;
    const ggml_type type_K;
    const ggml_type type_V;
    std::array<int32_t, 4> permute;
    const bool kv_view; // create K/V as views of a larger buffer (like a KV cache)
    const bool v_is_view_of_k;
    const int64_t n_kv_max;
    const int64_t q_head_padding;
    const int64_t mask_heads;
    const bool mask_padded;

    std::string vars() override {
        return VARS_TO_STR20(hsk, hsv, nh, nr23, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_K, type_V, permute, kv_view, v_is_view_of_k, n_kv_max, q_head_padding, mask_heads, mask_padded);
    }

    double max_nmse_err() override {
        // an F16 V accumulated over a deep cache of near-uniform random scores: the Volta tile kernel at head 512, 8 q
        //   heads, 1 token is 6.4e-4 at 40960 keys and 1.0e-3 (deep config row) / 1.1e-3 (base row) at 49408
        return kv >= 32768 && type_V == GGML_TYPE_F16 ? 2e-3 : 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Q and P may be converted to FP8 (Vulkan fp8 flash attention)
        if (type_K == GGML_TYPE_F8_E4M3 && type_V == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // Q*K^T is nb x hsk x kv, P*V is nb x kv x hsv, per head
        return (2 * nh*nr23[0] * nb * (hsk + hsv) * kv)*nr23[1];
    }

    test_flash_attn_ext(int64_t hsk = 128, int64_t hsv = 128, int64_t nh = 32, std::array<int64_t, 2> nr23 = {1, 1}, int64_t kv = 96, int64_t nb = 8,
                        bool mask = true, bool sinks = false, float max_bias = 0.0f, float logit_softcap = 0.0f, ggml_prec prec = GGML_PREC_F32,
                        ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, std::array<int32_t, 4> permute = {0, 1, 2, 3},
                        bool kv_view = true, bool v_is_view_of_k = false, int64_t n_kv_max = 0, int64_t q_head_padding = 0, int64_t mask_heads = 1, bool mask_padded = false)
        : hsk(hsk), hsv(hsv), nh(nh), nr23(nr23), kv(kv), nb(nb), mask(mask), sinks(sinks), max_bias(max_bias), logit_softcap(logit_softcap), prec(prec),
          type_K(type_K), type_V(type_V), permute(permute), kv_view(kv_view), v_is_view_of_k(v_is_view_of_k), n_kv_max(n_kv_max), q_head_padding(q_head_padding), mask_heads(mask_heads), mask_padded(mask_padded) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hsk_padded = GGML_PAD(hsk, ggml_blck_size(type_K));
        const int64_t hsv_padded = GGML_PAD(hsv, ggml_blck_size(type_V));

        auto const &create_permuted = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, bool is_view) -> ggml_tensor * {
            int64_t ne[4] = {ne0, ne1, ne2, ne3};
            int64_t ne_perm[4];
            for (int i = 0; i < 4; ++i) {
                ne_perm[permute[i]] = ne[i];
            }
            ggml_tensor * t;
            if (is_view) {
                ggml_tensor * t0 = ggml_new_tensor_4d(ctx, type, ne_perm[0], 2*ne_perm[1], ne_perm[2], ne_perm[3]);
                t = ggml_view_4d(ctx, t0, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3], t0->nb[1], t0->nb[2], t0->nb[3], 0);
            } else {
                t = ggml_new_tensor_4d(ctx, type, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3]);
            }
            if (permute != std::array<int32_t, 4>{0, 1, 2, 3}) {
                t = ggml_permute(ctx, t, permute[0], permute[1], permute[2], permute[3]);
            }
            return t;
        };

        ggml_tensor * q = create_permuted(GGML_TYPE_F32, hsk_padded + q_head_padding, nb, nh*nr23[0], nr23[1], false);
        if (q_head_padding > 0) {
            ggml_set_name(q, "q_padded");
            q = ggml_view_4d(ctx, q, hsk_padded, q->ne[1], q->ne[2], q->ne[3], q->nb[1], q->nb[2], q->nb[3], 0);
        }
        ggml_set_name(q, "q");

        ggml_tensor * k = create_permuted(type_K,        hsk_padded, kv, nh,         nr23[1], kv_view); // the K tensor is usually a view of the K cache
        ggml_set_name(k, "k");

        ggml_tensor * v = nullptr;
        if (v_is_view_of_k) {
            // the V cache is a sub-view of the K cache. this is used by some MLA-based models
            // for more info:
            //   - https://github.com/ggml-org/llama.cpp/pull/13435
            //   - https://github.com/ggml-org/llama.cpp/pull/18953#issuecomment-3774948392
            //   - https://github.com/ggml-org/llama.cpp/pull/18986
            GGML_ASSERT(type_K == type_V && hsv_padded <= hsk_padded);

            v = ggml_view_4d(ctx, k, hsv_padded, kv, nh, nr23[1], k->nb[1], k->nb[2], k->nb[3], 0);
        } else {
            v = create_permuted(type_V,        hsv_padded, kv, nh,         nr23[1], kv_view); // the V tensor is usually a view of the V cache
        }
        ggml_set_name(v, "v");

        ggml_tensor * m = nullptr;
        if (mask) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, mask_padded ? GGML_PAD(nb, 32) : nb, mask_heads, nr23[1]);
            ggml_set_name(m, "m");
        }

        ggml_tensor * s = nullptr;
        if (sinks) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q->ne[2]);
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_set_sinks(out, s);
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s") == 0) {
                // make the sink values more noticeable in order to trigger a test failure when the implementation is wrong
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else if (strcmp(t->name, "m") == 0) {
                if (mask_heads > 1) {
                    std::vector<ggml_fp16_t> data(ggml_nelements(t));
                    for (int64_t b = 0; b < t->ne[3]; ++b) {
                        for (int64_t h = 0; h < t->ne[2]; ++h) {
                            for (int64_t q = 0; q < t->ne[1]; ++q) {
                                for (int64_t k = 0; k < t->ne[0]; ++k) {
                                    const int64_t i = ((b*t->ne[2] + h)*t->ne[1] + q)*t->ne[0] + k;
                                    const float bias = 0.125f*((k + 3*q + 5*h + 7*b) % 17 - 8);
                                    data[i] = ggml_fp32_to_fp16(k < (h + 1)*kv/mask_heads ? bias : -INFINITY);
                                }
                            }
                        }
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
                } else if (n_kv_max > 0) {
                    init_tensor_kq_mask_sparse(t, n_kv_max);
                } else {
                    init_tensor_kq_mask(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    bool grad_precise() override {
        return true;
    }
};

struct test_flash_attn_ext_swa : public test_flash_attn_ext {
    const int64_t n_swa;
    const int64_t pos_shift;
    const bool hole_blocks;

    test_flash_attn_ext_swa(int64_t nh, int64_t gqa, int64_t kv, int64_t nb, int64_t n_swa, int64_t pos_shift = 0, bool hole_blocks = false)
        : test_flash_attn_ext(128, 128, nh, {gqa, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}),
          n_swa(n_swa), pos_shift(pos_shift), hole_blocks(hole_blocks) {
        GGML_ASSERT(kv > 0 && nb > 0 && nb <= kv);
        GGML_ASSERT(n_swa >= 0 && n_swa <= kv && pos_shift >= 0 && pos_shift < kv);
    }

    std::string vars() override {
        return test_flash_attn_ext::vars() + "," + VARS_TO_STR3(n_swa, pos_shift, hole_blocks);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        std::vector<ggml_fp16_t> data(ggml_nelements(m), ggml_fp32_to_fp16(-INFINITY));

        // Rotate logical key positions into physical cache slots without a sparse attention hint.
        for (int64_t iq = 0; iq < nb; ++iq) {
            const int64_t pos_q = kv - nb + iq;
            for (int64_t ik = std::max<int64_t>(0, pos_q - n_swa + 1); ik <= pos_q; ++ik) {
                if (hole_blocks && (ik/64)%3 == 1) {
                    continue;
                }
                data[iq*kv + (ik + pos_shift)%kv] = ggml_fp32_to_fp16(0.0f);
            }
        }

        ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// With one KV row, attention must return V for every query. Three queries exercise
// tiled attention on RDNA3, which converts contiguous Q8_0 values to FP16.
struct test_flash_attn_ext_q8_signed_values : public test_flash_attn_ext {
    test_flash_attn_ext_q8_signed_values()
        : test_flash_attn_ext(64, 64, 1, {1, 1}, 1, 3, false, false, 0, 0, GGML_PREC_F32,
                              GGML_TYPE_F16, GGML_TYPE_Q8_0, {0, 1, 2, 3}, false) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",signed_values=1"; }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * v = ggml_get_tensor(ctx, "v");
        // Set the raw codes: quantizing floats with the reference encoder never emits -128.
        constexpr int8_t codes[] = {-128, -1, 0, 127};
        const ggml_fp16_t scale = ggml_fp32_to_fp16(1.0f);
        std::vector<int8_t> block(ggml_type_size(GGML_TYPE_Q8_0));
        memcpy(block.data(), &scale, sizeof(scale));
        for (size_t i = 0; i < block.size() - sizeof(scale); ++i) {
            block[sizeof(scale) + i] = codes[i % 4];
        }
        for (size_t offset = 0; offset < ggml_nbytes(v); offset += block.size()) {
            ggml_backend_tensor_set(v, block.data(), offset, block.size());
        }
    }
};

// large Q values, so the online softmax has to rescale the partial results
struct test_flash_attn_ext_large_logits : public test_flash_attn_ext {
    static constexpr int q_range = 20;

    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",q_range=" + std::to_string(q_range);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), -(float) q_range, (float) q_range);
    }
};

// a sparse mask of picked blocks (MiniMax-M3 MSA): each row keeps n_pick blocks of blk cells and rows of the same group
//     of 8 share most picks, so the union of a query tile is far below the bound n_kv_max = n_pick*blk
struct test_flash_attn_ext_sparse_blocks : public test_flash_attn_ext {
    const int64_t blk;
    const int64_t n_pick;
    const float   q_range; // large Q values make the online softmax rescale between blocks

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",blk=" + std::to_string(blk) + ",n_pick=" + std::to_string(n_pick) +
            ",q_range=" + std::to_string(q_range);
    }

    test_flash_attn_ext_sparse_blocks(int64_t hsk, int64_t hsv, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
                                      int64_t blk, int64_t n_pick, ggml_type type_KV = GGML_TYPE_F16, float q_range = 1.0f,
                                      bool v_is_view_of_k = false)
        : test_flash_attn_ext(hsk, hsv, nh, nr23, kv, nb, true, false, 0.0f, 0.0f, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3},
                              true, v_is_view_of_k, blk*n_pick),
          blk(blk), n_pick(n_pick), q_range(q_range) {}

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), -q_range, q_range);

        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        const int64_t n_blk = m->ne[0] / blk;
        GGML_ASSERT(n_blk >= n_pick);
        std::vector<float> data_f32(ggml_nelements(m), -INFINITY);
        std::vector<ggml_fp16_t> data_f16(ggml_nelements(m));
        std::mt19937 gen(0xB10C);
        std::uniform_int_distribution<int64_t> pick(0, n_blk - 1);
        std::uniform_real_distribution<float> dis(-1.0f, 0.0f);
        std::vector<int64_t> shared(n_pick);
        for (int64_t s = 0; s < m->ne[3]; ++s) {
            for (int64_t j = 0; j < m->ne[1]; ++j) {
                if (j % 8 == 0) {
                    for (int64_t & b : shared) {
                        b = pick(gen);
                    }
                }
                // the last two picks of a row are its own
                std::set<int64_t> picks(shared.begin(), shared.end() - 2);
                picks.insert(pick(gen));
                picks.insert(pick(gen));
                float * row = data_f32.data() + (s*m->ne[1] + j)*m->ne[0];
                for (int64_t b : picks) {
                    for (int64_t t = 0; t < blk; ++t) {
                        row[b*blk + t] = dis(gen);
                    }
                }
            }
        }
        ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), data_f16.size());
        ggml_backend_tensor_set(m, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));
    }
};

// a sparse mask of drifting top-k picks (DSA): each row keeps n_kv_max cells and swaps a fraction drift of them for new
//     cells from one row to the next, so consecutive queries share most picks as the lightning indexer's top-k do
//     (Mistral-Large-4 on wikitext: the union of 2 consecutive queries ~1.27x one query's picks, of 4 ~1.7x, drift ~0.25)
struct test_flash_attn_ext_sparse_drift : public test_flash_attn_ext {
    const float drift;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",drift=" + std::to_string(drift);
    }

    test_flash_attn_ext_sparse_drift(int64_t hsk, int64_t hsv, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
                                     int64_t n_kv_max, float drift, ggml_type type_KV = GGML_TYPE_F16, bool v_is_view_of_k = false)
        : test_flash_attn_ext(hsk, hsv, nh, nr23, kv, nb, true, false, 0.0f, 0.0f, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3},
                              true, v_is_view_of_k, n_kv_max),
          drift(drift) {}

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        const int64_t n_cells = m->ne[0];
        GGML_ASSERT(n_kv_max > 0 && 2*n_kv_max <= n_cells);
        std::vector<float> data_f32(ggml_nelements(m), -INFINITY);
        std::vector<ggml_fp16_t> data_f16(ggml_nelements(m));
        std::mt19937 gen(0xD21F);
        std::uniform_int_distribution<int64_t> cell(0, n_cells - 1);
        std::uniform_real_distribution<float> dis(-1.0f, 0.0f);
        const int64_t n_swap = std::lround(drift*n_kv_max);
        for (int64_t s = 0; s < m->ne[3]; ++s) {
            std::vector<int64_t> picks;
            std::vector<char> taken(n_cells, 0);
            while ((int64_t) picks.size() < n_kv_max) {
                const int64_t c = cell(gen);
                if (!taken[c]) {
                    taken[c] = 1;
                    picks.push_back(c);
                }
            }
            for (int64_t j = 0; j < m->ne[1]; ++j) {
                for (int64_t k = 0; j > 0 && k < n_swap; ++k) {
                    const size_t idx = gen() % picks.size();
                    int64_t c;
                    do {
                        c = cell(gen);
                    } while (taken[c]);
                    taken[picks[idx]] = 0;
                    taken[c] = 1;
                    picks[idx] = c;
                }
                float * row = data_f32.data() + (s*m->ne[1] + j)*n_cells;
                for (const int64_t c : picks) {
                    row[c] = dis(gen);
                }
            }
        }
        ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), data_f16.size());
        ggml_backend_tensor_set(m, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));
    }
};

// a sliding window in a ring cache: query j of sequence s sees the window cells (offset + 997*s + j + t) % kv,
//     t < window, which can wrap around the end of the ring; everything else is -INF
struct test_flash_attn_ext_window : public test_flash_attn_ext {
    const int64_t window;
    const int64_t offset;
    const bool    ranges;        // give the KV ranges of the mask rows (ggml_flash_attn_ext_set_kv_ranges)
    const int32_t n_visible_max; // with this bound on the cells a row sees

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",window=" + std::to_string(window) + ",offset=" + std::to_string(offset) +
            (ranges ? ",ranges=1,n_visible_max=" + std::to_string(n_visible_max) : "");
    }

    test_flash_attn_ext_window(int64_t hsk, int64_t hsv, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
                               int64_t window, int64_t offset, ggml_type type_KV = GGML_TYPE_F16,
                               bool ranges = false, int32_t n_visible_max = 0, bool v_is_view_of_k = false, bool sinks = false)
        : test_flash_attn_ext(hsk, hsv, nh, nr23, kv, nb, true, sinks, 0.0f, 0.0f, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3},
                              true, v_is_view_of_k),
          window(window), offset(offset), ranges(ranges), n_visible_max(n_visible_max) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_flash_attn_ext::build_graph(ctx);
        if (ranges) {
            ggml_tensor * r = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 3, nb, 1, nr23[1]);
            ggml_set_name(r, "r");
            ggml_flash_attn_ext_set_kv_ranges(out, r, n_visible_max);
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        std::vector<float> data_f32(ggml_nelements(m), -INFINITY);
        std::vector<ggml_fp16_t> data_f16(ggml_nelements(m));
        std::mt19937 gen(0x5EED);
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        for (int64_t s = 0; s < m->ne[3]; ++s) {
            for (int64_t j = 0; j < m->ne[1]; ++j) {
                float * row = data_f32.data() + (s*m->ne[1] + j)*m->ne[0];
                for (int64_t t = 0; t < window; ++t) {
                    row[(offset + 997*s + j + t) % m->ne[0]] = dis(gen);
                }
            }
        }
        ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), data_f16.size());
        ggml_backend_tensor_set(m, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));

        if (!ranges) {
            return;
        }

        // the exact ranges of each row, at the chunk granularity of the hint: the end after the last chunk with a
        //     finite value, the longest run of chunks below it without one
        const int64_t chunk    = GGML_KQ_RANGE_CHUNK;
        const int64_t n_chunks = (m->ne[0] + chunk - 1)/chunk;
        std::vector<int32_t> r_data(3*m->ne[1]*m->ne[3]);
        for (int64_t row = 0; row < m->ne[1]*m->ne[3]; ++row) {
            const float * mr = data_f32.data() + row*m->ne[0];
            int64_t last = -1, run_0 = 0, best_0 = 0, best_len = 0;
            for (int64_t c = 0; c < n_chunks; ++c) {
                bool seen = false;
                for (int64_t i = c*chunk; i < std::min<int64_t>((c + 1)*chunk, m->ne[0]); ++i) {
                    seen = seen || std::isfinite(mr[i]);
                }
                if (!seen) {
                    continue;
                }
                if (c - run_0 > best_len) {
                    best_0   = run_0;
                    best_len = c - run_0;
                }
                run_0 = c + 1;
                last  = c;
            }
            r_data[3*row + 0] = (int32_t) std::min<int64_t>(m->ne[0], (last + 1)*chunk);
            r_data[3*row + 1] = (int32_t) (best_0*chunk);
            r_data[3*row + 2] = (int32_t) ((best_0 + best_len)*chunk);
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "r"), r_data.data(), 0, r_data.size()*sizeof(int32_t));
    }
};

// a prefill chunk at the end of a causal cache, as a model's graph gives it: Q/K/V in the cache layout, query j sees the
//     cells up to kv - nb + j (0 in the mask, -inf after) and with a window only the last window of them, optionally with
//     the graph's KV ranges of the mask rows
struct test_flash_attn_ext_causal : public test_flash_attn_ext {
    const bool    ranges;
    const int64_t window;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",causal=1" + (window ? ",window=" + std::to_string(window) : "") +
            (ranges ? ",ranges=1" : "");
    }

    test_flash_attn_ext_causal(int64_t hs, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb, bool ranges, int64_t window = 0)
        : test_flash_attn_ext(hs, hs, nh, nr23, kv, nb, true, false, 0.0f, 0.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}),
          ranges(ranges), window(window) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_flash_attn_ext::build_graph(ctx);
        if (ranges) {
            ggml_tensor * r = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 3, nb, 1, nr23[1]);
            ggml_set_name(r, "r");
            ggml_flash_attn_ext_set_kv_ranges(out, r, (int32_t) window);
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        std::vector<ggml_fp16_t> data(ggml_nelements(m));
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<int32_t> r_data(3*m->ne[1]*m->ne[3]);
        for (int64_t row = 0; row < m->ne[1]*m->ne[3]; ++row) {
            const int64_t last = kv - nb + row % m->ne[1];
            for (int64_t k = 0; k < m->ne[0]; ++k) {
                data[row*m->ne[0] + k] = k <= last && (window == 0 || k > last - window) ? zero : ninf;
            }
            r_data[3*row + 0] = (int32_t) std::min<int64_t>(kv, GGML_PAD(last + 1, GGML_KQ_RANGE_CHUNK));
            r_data[3*row + 1] = 0;
            r_data[3*row + 2] = window ? (int32_t) (std::max<int64_t>(0, last - window + 1)/GGML_KQ_RANGE_CHUNK*GGML_KQ_RANGE_CHUNK) : 0;
        }
        ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
        if (ranges) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "r"), r_data.data(), 0, r_data.size()*sizeof(int32_t));
        }
    }
};

// mask with 2 heads and 2 batches, broadcast over the Q heads and batches
struct test_flash_attn_ext_mask_bcast : public test_flash_attn_ext {
    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",mask_ne23=[2,2]";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ref = test_flash_attn_ext::build_graph(ctx);
        ggml_set_name(ref, "ref");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 2, 2);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, ref->src[0], ref->src[1], ref->src[2], m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_set_sinks(out, ref->src[4]);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }
};

// one mask (ne[3] == 1) shared by every Q sequence, viewed as slice 0 of a tensor whose other slices are +inf,
// so a sequence that reads its mask past slice 0 skips every key and the result differs
struct test_flash_attn_ext_mask_shared : public test_flash_attn_ext {
    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",mask_shared";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ref = test_flash_attn_ext::build_graph(ctx);
        ggml_set_name(ref, "ref");

        ggml_tensor * mb = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nr23[1]);
        ggml_set_name(mb, "mb");

        ggml_tensor * m = ggml_view_4d(ctx, mb, kv, nb, 1, 1, mb->nb[1], mb->nb[2], mb->nb[3], 0);

        ggml_tensor * out = ggml_flash_attn_ext(ctx, ref->src[0], ref->src[1], ref->src[2], m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * mb = ggml_get_tensor(ctx, "mb");
        std::vector<ggml_fp16_t> data(ggml_nelements(mb), ggml_fp32_to_fp16(INFINITY));
        for (int64_t i = 0; i < mb->ne[0]*mb->ne[1]; ++i) {
            data[i] = ggml_fp32_to_fp16(0.0f);
        }
        ggml_backend_tensor_set(mb, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// GGML_OP_FLASH_ATTN_EXT with kv_rows: each q slice attends to its own list of K/V cache rows
struct test_flash_attn_ext_kv_rows : public test_case {
    const int64_t hs;
    const int64_t nh;       // K/V heads
    const int64_t gqa;
    const int64_t n_cells;  // rows of the K/V cache
    const int64_t kv;       // list length per slice
    const int64_t nb;       // queries per slice
    const int64_t n_slices;
    const ggml_type type_KV;
    const bool empty_slice;
    const bool v_is_view_of_k;
    const bool widening;    // query j of a slice sees only the first (j+1)/nb of its list

    std::vector<int32_t> rows;

    std::string vars() override {
        return VARS_TO_STR11(hs, nh, gqa, n_cells, kv, nb, n_slices, type_KV, empty_slice, v_is_view_of_k, widening);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Q and P may be converted to FP8 (Vulkan fp8 flash attention)
        if (type_KV == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    test_flash_attn_ext_kv_rows(int64_t hs = 256, int64_t nh = 2, int64_t gqa = 8, int64_t n_cells = 2048, int64_t kv = 512,
                                int64_t nb = 8, int64_t n_slices = 4, ggml_type type_KV = GGML_TYPE_F16, bool empty_slice = false, bool v_is_view_of_k = false,
                                bool widening = false)
        : hs(hs), nh(nh), gqa(gqa), n_cells(n_cells), kv(kv), nb(nb), n_slices(n_slices), type_KV(type_KV), empty_slice(empty_slice), v_is_view_of_k(v_is_view_of_k),
          widening(widening) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, n_slices);
        ggml_set_name(q, "q");

        // cache layout [hs, nh, n_cells], shared by all slices
        ggml_tensor * k0 = ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        ggml_set_name(k0, "k0");

        ggml_tensor * v0 = v_is_view_of_k ? k0 : ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        if (!v_is_view_of_k) {
            ggml_set_name(v0, "v0");
        }

        ggml_tensor * k = ggml_permute(ctx, k0, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, v0, 0, 2, 1, 3);

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, n_slices);
        ggml_set_name(m, "m");

        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, n_slices);
        ggml_set_name(r, "r");

        ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x6B76);

        // per slice: distinct random cells, the tail of the list is padding
        rows.assign(kv*n_slices, -1);
        std::vector<int32_t> order(n_cells);
        for (int64_t s = 0; s < n_slices - empty_slice; ++s) {
            for (int64_t i = 0; i < n_cells; ++i) {
                order[i] = i;
            }
            std::shuffle(order.begin(), order.end(), gen);
            const int64_t n_used = std::min<int64_t>(n_cells, kv - (s*37) % std::max<int64_t>(1, kv/2));
            for (int64_t i = 0; i < n_used; ++i) {
                rows[s*kv + i] = order[i];
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue;
            }
            if (strcmp(t->name, "r") == 0) {
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (int64_t s = 0; s < n_slices; ++s) {
                    for (int64_t j = 0; j < nb; ++j) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const bool pad = rows[s*kv + i] < 0;
                            const bool drop = (i + 3*j + 5*s) % 11 == 0 || (widening && i >= kv*(j + 1)/nb);
                            f[(s*nb + j)*kv + i] = pad || drop ? -INFINITY : dis(gen);
                        }
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_FLASH_ATTN_EXT with an indexed bias: mask[key, query] += bias[bias_idxs[key, query], head, query]
struct test_flash_attn_ext_bias_indexed : public test_case {
    const int64_t hs;
    const int64_t nh;       // K/V heads
    const int64_t gqa;
    const int64_t kv;       // mask columns
    const int64_t nb;       // queries per stream
    const int64_t n_stream;
    const int64_t n_bins;
    const bool kv_rows;     // all streams read one K/V cache of 2*kv rows through kv_rows
    const bool sinks;
    const ggml_type type_KV;
    const float logit_softcap;
    const bool mask_row;    // query 0 of each stream sees no key
    const bool causal;      // prefix of 0 per query, -inf after, distance bins
    const int64_t n_kv_max; // sparse hint

    std::vector<int32_t> rows;
    std::vector<int64_t> visible;

    std::string vars() override {
        return VARS_TO_STR14(hs, nh, gqa, kv, nb, n_stream, n_bins, kv_rows, sinks, type_KV, logit_softcap, mask_row, causal, n_kv_max);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_bias_indexed(int64_t hs = 128, int64_t nh = 2, int64_t gqa = 3, int64_t kv = 768, int64_t nb = 7, int64_t n_stream = 2,
                                     int64_t n_bins = 17, bool kv_rows = false, bool sinks = true, ggml_type type_KV = GGML_TYPE_F16,
                                     float logit_softcap = 0.0f, bool mask_row = false, bool causal = false, int64_t n_kv_max = 0)
        : hs(hs), nh(nh), gqa(gqa), kv(kv), nb(nb), n_stream(n_stream), n_bins(n_bins), kv_rows(kv_rows), sinks(sinks), type_KV(type_KV),
          logit_softcap(logit_softcap), mask_row(mask_row), causal(causal), n_kv_max(n_kv_max) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, n_stream);
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_KV, hs, kv_rows ? 2*kv : kv, nh, kv_rows ? 1 : n_stream);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_KV, hs, kv_rows ? 2*kv : kv, nh, kv_rows ? 1 : n_stream);
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, n_stream);
        ggml_set_name(m, "m");

        ggml_tensor * r = nullptr;
        if (kv_rows) {
            r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, n_stream);
            ggml_set_name(r, "r");
        }

        ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_bins, nh*gqa, nb*n_stream);
        ggml_set_name(bias, "bias");

        ggml_tensor * bias_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, nb*n_stream);
        ggml_set_name(bias_idxs, "bias_idxs");

        ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(hs), 0.0f, logit_softcap);
        if (sinks) {
            ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh*gqa);
            ggml_set_name(s, "s");
            ggml_flash_attn_ext_set_sinks(out, s);
        }
        ggml_flash_attn_ext_set_bias(out, bias, bias_idxs);
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x1B1A);

        // distinct random cells per stream, some of them padding
        rows.assign(kv*n_stream, -1);
        if (kv_rows) {
            std::vector<int32_t> order(2*kv);
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t i = 0; i < 2*kv; ++i) {
                    order[i] = i;
                }
                std::shuffle(order.begin(), order.end(), gen);
                for (int64_t i = 0; i < kv; ++i) {
                    rows[s*kv + i] = i % 19 == 7 ? -1 : order[i];
                }
            }
        }

        visible.assign(nb*n_stream, kv);
        if (causal) {
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t j = 0; j < nb; ++j) {
                    visible[s*nb + j] = kv/2 + (j + 1)*(kv/2)/nb - 37*s;
                }
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "r") == 0) {
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0 && n_kv_max > 0) {
                init_tensor_kq_mask_sparse(t, n_kv_max);
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t j = 0; j < nb; ++j) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const bool masked = (kv_rows && rows[s*kv + i] < 0) || (mask_row && j == 0);
                            if (causal) {
                                f[(s*nb + j)*kv + i] = masked || i >= visible[s*nb + j] ? -INFINITY : 0.0f;
                                continue;
                            }
                            const bool drop = (i + 3*j + 5*s) % 11 == 0;
                            f[(s*nb + j)*kv + i] = masked || drop ? -INFINITY : dis(gen);
                        }
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else if (strcmp(t->name, "bias_idxs") == 0) {
                std::vector<int32_t> idx(ggml_nelements(t));
                std::uniform_int_distribution<int32_t> dis(0, n_bins - 1);
                for (auto & i : idx) {
                    i = dis(gen);
                }
                if (causal) {
                    for (int64_t q = 0; q < nb*n_stream; ++q) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const int64_t dist = visible[q] - 1 - i;
                            idx[q*kv + i] = dist < 0 ? n_bins - 1 : (int32_t) std::min<int64_t>(dist, n_bins - 1);
                        }
                    }
                }
                ggml_backend_tensor_set(t, idx.data(), 0, idx.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "bias") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else if (strcmp(t->name, "s") == 0) {
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_LIGHTNING_INDEXER
struct test_lightning_indexer : public test_case {
    const int64_t hsk; // indexer K head size
    const int64_t nh; // num indexer heads
    const int64_t kv; // kv size
    const int64_t nb; // batch size
    const int64_t ns; // num streams
    const int64_t nm; // ne[3] of mask

    const ggml_type type_K;
    const int pad;

    std::string vars() override {
        return VARS_TO_STR7(hsk, nh, kv, nb, ns, nm, type_K) + (pad ? ",pad=" + std::to_string(pad) : "");
    }

    double max_nmse_err() override {
        return 1e-6;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (nb >= 8 && pad % 8 == 0 && strcmp(ggml_backend_reg_name(reg), "SYCL") == 0) {
            // BF16 XMX rounds both operands before the F32 accumulation.
            const int type_bit = type_K == GGML_TYPE_F32 ? 1 : type_K == GGML_TYPE_F16 ? 2 : type_K == GGML_TYPE_BF16 ? 4 : 0;
            const char * enabled   = std::getenv("GGML_SYCL_LIGHTNING_INDEXER");
            const char * precision = std::getenv("GGML_SYCL_DYNAMIC_PRECISION");
            const char * types     = std::getenv("GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES");
            const char * shapes    = std::getenv("GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES");
            static const std::regex bf16("BF16", std::regex::icase);
            if (enabled && std::atoi(enabled) && precision && std::regex_match(precision, bf16) &&
                    ((types ? std::atoi(types) : 7) & type_bit) && (!shapes || (std::atoi(shapes) & (64 | 128)))) {
                return 1e-5;
            }
        }
        return test_case::max_nmse_err(backend);
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ((2 * hsk + 2) * nh + 1) * kv * nb * ns;
    }

    test_lightning_indexer(int64_t hsk = 128, int64_t nh = 64, int64_t kv = 256, int64_t nb = 128, int64_t ns = 1, int64_t nm = 1, ggml_type type_K = GGML_TYPE_F16, int pad = 0)
        : hsk(hsk), nh(nh), kv(kv), nb(nb), ns(ns), nm(nm), type_K(type_K), pad(pad) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk + pad, nh, nb, ns);
        ggml_set_param(q);
        if (pad) {
            ggml_set_name(q, "q_base");
            q = ggml_view_4d(ctx, q, hsk, nh, nb, ns, q->nb[1], q->nb[2], q->nb[3], pad * sizeof(float));
        }
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_K, hsk + pad, 1, kv, ns);
        ggml_set_param(k);
        if (pad) {
            ggml_set_name(k, "k_base");
            k = ggml_view_4d(ctx, k, hsk, 1, kv, ns, k->nb[1], k->nb[2], k->nb[3], pad * ggml_type_size(type_K));
        }
        ggml_set_name(k, "k");

        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, ns);
        ggml_set_param(w);
        ggml_set_name(w, "w");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nm);
        ggml_set_param(m);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");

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

// GGML_OP_PAGE_TOP_K
struct test_page_top_k : public test_case {
    // lives in attention.cpp: run_whole_graph() only makes err() see the output
    test_group group(ggml_tensor *) override { return TEST_GROUP_ATTENTION; }

    const ggml_type type;
    const int64_t d;
    const int64_t n_kv_h;
    const int64_t n_gqa;
    const int64_t n_page;
    const int64_t n_top;
    const int64_t n_masked; // masked pages: page 0 and the last n_masked - 1
    const float   mval;     // their mask value: -inf, or -1e30 as llama-graph sets it
    const bool    chunks;   // ggml_page_top_k_chunks with the extra chunks of extra_chunks()
    const bool    mv;       // GGML_PAGE_SCORE_MV on the [mean, var] half of the statistics, else quest on [max, min]
    const bool    kept;     // the output takes the lists that a pick before it kept, its own q must not matter

    ggml_tensor * qkv_t = nullptr;
    ggml_tensor * ps_t  = nullptr;
    ggml_tensor * pm_t  = nullptr;

    std::string vars() override {
        return VARS_TO_STR11(type, d, n_kv_h, n_gqa, n_page, n_top, n_masked, mval, chunks, mv, kept);
    }

    // page 0, single chunks of three pages that may or may not be picked, the masked last pages as a window, -1 padding
    std::vector<int32_t> extra_chunks() const {
        std::set<int32_t> e = {0, 1, 10, 35, (int32_t) (2*(n_page/2) + 1), (int32_t) (2*(n_page - 2)), (int32_t) (2*(n_page - 2) + 1),
            (int32_t) (2*(n_page - 1))};
        std::vector<int32_t> v;
        for (int32_t c : e) {
            if (c < 2*n_page) {
                v.push_back(c);
            }
        }
        v.push_back(-1);
        v.push_back(-1);
        return v;
    }

    // the pages of a result row: the picks, or the pages of a chunk list with both chunks listed and not both extra
    // (n_masked >= 3 and n_top <= the unmasked pages: page 0 and the window pages are never picked).
    // A chunk list must equal the list rebuilt from its pages. Returns false on a malformed row.
    bool row_pages(const float * row, std::set<int32_t> & pages) const {
        pages.clear();
        if (!chunks) {
            for (int64_t i = 0; i < n_top; ++i) {
                pages.insert((int32_t) row[i]);
            }
            return (int64_t) pages.size() == n_top && *pages.begin() >= 0 && *pages.rbegin() < n_page;
        }
        const int32_t n = (int32_t) row[0];
        if (n < 0 || n > 2*n_page) {
            return false;
        }
        std::vector<int32_t> list(n);
        for (int32_t i = 0; i < n; ++i) {
            list[i] = (int32_t) row[1 + i];
            if (list[i] < 0 || list[i] >= 2*n_page || (i > 0 && list[i] <= list[i - 1])) {
                return false;
            }
        }
        std::set<int32_t> ex;
        for (int32_t c : extra_chunks()) {
            if (c >= 0) {
                ex.insert(c);
            }
        }
        const std::set<int32_t> ls(list.begin(), list.end());
        for (int32_t c : list) {
            if (c % 2 == 0 && ls.count(c + 1) && !(ex.count(c) && ex.count(c + 1))) {
                pages.insert(c/2);
            }
        }
        std::set<int32_t> rebuilt;
        for (int32_t p : pages) {
            rebuilt.insert(2*p);
            rebuilt.insert(2*p + 1);
        }
        for (int32_t c : ex) {
            if (!pages.count(c/2)) {
                rebuilt.insert(c);
            }
        }
        return (int64_t) pages.size() == n_top && rebuilt == ls;
    }

    double max_err() override {
        return 0.0;
    }

    // no atomics on the result: every run on a backend gives the same bytes
    bool deterministic(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return true;
    }

    // err below compares the output only, not the q and stats views
    bool run_whole_graph() override {
        return true;
    }

    // The backends round the scores differently (summation order, exp/log), so two pages whose group scores
    // are within rounding of the cut may swap. Each row must hold n_top distinct pages, the rows of a group
    // must be equal, and a page in one result but not the other must lie within 1e-4 of the cut of the
    // group scores computed here in double precision.
    double err(const float * a, const float * b, size_t n) override {
        const int64_t n_head = n_kv_h*n_gqa;
        const int64_t n_row  = chunks ? 2*n_page + 1 : n_top;
        GGML_ASSERT(n == (size_t) (n_row*n_head));

        std::vector<float> qkv(ggml_nelements(qkv_t));
        ggml_backend_tensor_get(qkv_t, qkv.data(), 0, ggml_nbytes(qkv_t));
        std::vector<float> pm(n_page);
        ggml_backend_tensor_get(pm_t, pm.data(), 0, ggml_nbytes(pm_t));
        std::vector<float> ps(ggml_nelements(ps_t));
        if (type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(ps.size());
            ggml_backend_tensor_get(ps_t, h.data(), 0, ggml_nbytes(ps_t));
            for (size_t i = 0; i < h.size(); ++i) {
                ps[i] = ggml_fp16_to_fp32(h[i]);
            }
        } else {
            ggml_backend_tensor_get(ps_t, ps.data(), 0, ggml_nbytes(ps_t));
        }

        const double scale = 1.0/sqrt((double) d);
        double diff = 0.0;
        std::vector<double> g(n_page), s(n_page);
        for (int64_t k = 0; k < n_kv_h; ++k) {
            std::fill(g.begin(), g.end(), -INFINITY);
            for (int64_t h = k*n_gqa; h < (k + 1)*n_gqa; ++h) {
                double m = -INFINITY;
                for (int64_t p = 0; p < n_page; ++p) {
                    const float * st = ps.data() + (p*n_kv_h + k)*4*d + (mv ? 0 : 2*d);
                    double acc = 0.0;
                    for (int64_t j = 0; j < d; ++j) {
                        const double x = scale*qkv[h*(d + 2) + j];
                        acc += mv ? x*st[j] + 0.5*x*x*st[d + j] : (x > 0.0 ? x*st[j] : x*st[d + j]);
                    }
                    s[p] = acc + pm[p];
                    m = std::max(m, s[p]);
                }
                double lse = 0.0;
                if (m > -INFINITY) {
                    double sum = 0.0;
                    for (int64_t p = 0; p < n_page; ++p) {
                        sum += exp(s[p] - m);
                    }
                    lse = m + log(sum);
                }
                for (int64_t p = 0; p < n_page; ++p) {
                    g[p] = std::max(g[p], s[p] - lse);
                }
            }
            std::vector<double> sorted(g);
            std::nth_element(sorted.begin(), sorted.begin() + (n_top - 1), sorted.end(), std::greater<double>());
            const double cut = sorted[n_top - 1];

            std::set<int32_t> ref_a, ref_b;
            for (int64_t h = k*n_gqa; h < (k + 1)*n_gqa; ++h) {
                std::set<int32_t> sa, sb;
                if (!row_pages(a + h*n_row, sa) || !row_pages(b + h*n_row, sb)) {
                    diff += 1;
                    continue;
                }
                if (h == k*n_gqa) {
                    ref_a = sa;
                    ref_b = sb;
                } else if (sa != ref_a || sb != ref_b) {
                    diff += 1;
                }
            }
            for (int32_t p : ref_a) {
                if (!ref_b.count(p) && !(fabs(g[p] - cut) <= 1e-4*(1.0 + fabs(cut)))) {
                    diff += 1;
                }
            }
            for (int32_t p : ref_b) {
                if (!ref_a.count(p) && !(fabs(g[p] - cut) <= 1e-4*(1.0 + fabs(cut)))) {
                    diff += 1;
                }
            }
        }
        return diff;
    }

    test_page_top_k(ggml_type type = GGML_TYPE_F16, int64_t d = 128, int64_t n_kv_h = 4, int64_t n_gqa = 8, int64_t n_page = 2048,
            int64_t n_top = 430, int64_t n_masked = 3, float mval = -INFINITY, bool chunks = false, bool mv = false, bool kept = false)
        : type(type), d(d), n_kv_h(n_kv_h), n_gqa(n_gqa), n_page(n_page), n_top(n_top), n_masked(n_masked), mval(mval), chunks(chunks), mv(mv), kept(kept) {
        GGML_ASSERT(!kept || chunks);
        GGML_ASSERT(!chunks || (n_masked >= 3 && n_top <= n_page - n_masked && n_page >= 40));
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // q rows with a stride of d + 2 floats; stats is the max/min (quest) or mean/var (mv) half of the cached
        // statistics [mean, var, max, min]
        qkv_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (d + 2)*n_kv_h*n_gqa);
        ggml_set_name(qkv_t, "qkv");
        ggml_tensor * q = ggml_view_2d(ctx, qkv_t, d, n_kv_h*n_gqa, (d + 2)*sizeof(float), 0);

        ps_t = ggml_new_tensor_3d(ctx, type, 4*d, n_kv_h, n_page);
        ggml_set_name(ps_t, "ps");
        const size_t ts = ggml_type_size(type);
        ggml_tensor * stats = ggml_view_3d(ctx, ps_t, 2*d, n_page, n_kv_h, 4*d*n_kv_h*ts, 4*d*ts, (mv ? 0 : 2*d)*ts);

        pm_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_page);
        ggml_set_name(pm_t, "pmask");

        ggml_tensor * out;
        if (chunks) {
            ggml_tensor * ex = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, extra_chunks().size());
            ggml_set_name(ex, "extra");
            out = ggml_page_top_k_chunks(ctx, q, stats, pm_t, ex, n_top, 1.0f/sqrtf((float) d));
        } else {
            out = ggml_page_top_k(ctx, q, stats, pm_t, n_top, 1.0f/sqrtf((float) d));
        }
        if (mv) {
            ggml_page_top_k_set_score(out, GGML_PAGE_SCORE_MV);
        }
        if (kept) {
            ggml_tensor * lists = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2*n_page + 1 + extra_chunks().size(), n_kv_h*n_gqa);
            ggml_set_name(lists, "lists");
            ggml_tensor * first = out;
            first->src[4] = lists;
            ggml_tensor * ex = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, extra_chunks().size());
            ggml_set_name(ex, "extra_kept");
            ggml_tensor * q2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_kv_h*n_gqa);
            ggml_set_name(q2, "q2");
            out = ggml_page_top_k_chunks(ctx, q2, stats, pm_t, ex, n_top, 1.0f/sqrtf((float) d));
            out->src[4] = lists;
            out->src[5] = first; // not read by the op, runs the first pick before it
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "pmask") == 0) {
                std::vector<float> m(n_page, 0.0f);
                for (int64_t p = 0; p < n_masked; ++p) {
                    m[p == 0 ? 0 : n_page - p] = mval;
                }
                ggml_backend_tensor_set(t, m.data(), 0, n_page*sizeof(float));
            } else if (strcmp(t->name, "extra") == 0 || strcmp(t->name, "extra_kept") == 0) {
                std::vector<int32_t> e = extra_chunks();
                if (strcmp(t->name, "extra_kept") == 0) {
                    e.back() = -2;
                }
                ggml_backend_tensor_set(t, e.data(), 0, e.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "lists") == 0) {
                const std::vector<int32_t> none(ggml_nelements(t), 0);
                ggml_backend_tensor_set(t, none.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "qkv") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else {
                init_tensor_uniform(t, -2.0f, 2.0f);
            }
        }
    }
};

// GGML_OP_PAGE_STATS
struct test_page_stats : public test_case {
    const ggml_type type_k;
    const ggml_type type_ps;
    const int64_t   d;
    const int64_t   n_kv_h;
    const int64_t   n_page;
    const std::vector<int32_t> upd;

    std::string vars() override {
        return VARS_TO_STR6(type_k, type_ps, d, n_kv_h, n_page, upd.size());
    }

    test_page_stats(ggml_type type_k = GGML_TYPE_Q8_0, ggml_type type_ps = GGML_TYPE_F16, int64_t d = 128, int64_t n_kv_h = 4,
            int64_t n_page = 64, std::vector<int32_t> upd = {62, 63})
        : type_k(type_k), type_ps(type_ps), d(d), n_kv_h(n_kv_h), n_page(n_page), upd(upd) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * k = ggml_new_tensor_3d(ctx, type_k, d, n_kv_h, 64*n_page);
        ggml_set_name(k, "k");
        ggml_tensor * ps = ggml_new_tensor_3d(ctx, type_ps, 4*d, n_kv_h, n_page);
        ggml_set_name(ps, "ps");
        ggml_tensor * u = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, upd.size());
        ggml_set_name(u, "upd");
        ggml_tensor * out = ggml_page_stats(ctx, k, ps, u);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "upd") == 0) {
                ggml_backend_tensor_set(t, upd.data(), 0, upd.size()*sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_MLA_UP: the latents and the rope part as row views of one cache-like tensor
struct test_mla_up : public test_case {
    const int64_t n_lat;
    const int64_t m;
    const int64_t n_head;
    const int64_t n_cell;
    const int64_t n_pe; // 0: no shared part
    const ggml_type type_kv;

    std::string vars() override {
        return VARS_TO_STR6(n_lat, m, n_head, n_cell, n_pe, type_kv);
    }

    double max_nmse_err() override {
        return 5e-6; // f16 output, f32 sums in another order
    }

    test_mla_up(int64_t n_lat = 512, int64_t m = 128, int64_t n_head = 8, int64_t n_cell = 256, int64_t n_pe = 64,
            ggml_type type_kv = GGML_TYPE_F16)
        : n_lat(n_lat), m(m), n_head(n_head), n_cell(n_cell), n_pe(n_pe), type_kv(type_kv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_lat, m, n_head);
        ggml_set_name(w, "w");
        ggml_tensor * kv = ggml_new_tensor_2d(ctx, type_kv, n_lat + n_pe, n_cell);
        ggml_set_name(kv, "kv");
        ggml_tensor * c  = ggml_view_2d(ctx, kv, n_lat, n_cell, kv->nb[1], 0);
        ggml_tensor * pe = n_pe > 0 ? ggml_view_2d(ctx, kv, n_pe, n_cell, kv->nb[1], ggml_row_size(kv->type, n_lat)) : nullptr;
        ggml_tensor * out = ggml_mla_up(ctx, w, c, pe);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_TOP_K_MASK
struct test_top_k_mask : public test_case {
    const ggml_type type;
    const int64_t n_kv;
    const int64_t n_blk;   // 0: no blocks, a pick is a cell
    const int64_t n_pick;  // number of blocks, ignored without blocks
    const int64_t n_top;
    const int64_t n_extra; // 0: no extra cells
    const bool    score;   // false: every pick is live
    const int64_t nb;      // rows per stream
    const int64_t nh;      // rows of top_k per mask row, broadcast over ne2
    const int64_t ns;      // streams
    const bool    real;    // blocks of consecutive cells, live picks, as in a real cache
    const bool    bcast;   // one mask row for all rows and streams

    std::string vars() override {
        return VARS_TO_STR12(type, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, nh, ns, real, bcast);
    }

    // the result is a copy of the mask or -inf, the harness checks the -inf pattern, the finite values must match exactly
    double max_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isfinite(a[i]) && std::isfinite(b[i])) {
                result = std::max(result, (double) fabsf(a[i] - b[i]));
            }
        }
        return result;
    }

    size_t op_size(ggml_tensor * t) override {
        const size_t ts = ggml_type_size(type);
        const size_t nc = std::max<int64_t>(n_blk, 1);
        return ggml_nbytes(t) + nb*nh*ns*(n_top*(sizeof(int32_t) + (score ? sizeof(float) : 0) + nc*(sizeof(int32_t) + 2*ts)) + n_extra*(sizeof(int32_t) + 2*ts));
    }

    test_top_k_mask(ggml_type type = GGML_TYPE_F16, int64_t n_kv = 256, int64_t n_blk = 4, int64_t n_pick = 64,
            int64_t n_top = 16, int64_t n_extra = 3, bool score = true, int64_t nb = 32, int64_t nh = 1, int64_t ns = 1, bool real = false,
            bool bcast = false)
        : type(type), n_kv(n_kv), n_blk(n_blk), n_pick(n_blk ? n_pick : n_kv), n_top(n_top), n_extra(n_extra), score(score),
          nb(nb), nh(nh), ns(ns), real(real), bcast(bcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * m = bcast ? ggml_new_tensor_1d(ctx, type, n_kv) : ggml_new_tensor_4d(ctx, type, n_kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top, nb, nh, ns);
        ggml_set_name(top_k, "top_k");

        ggml_tensor * s = nullptr;
        if (score) {
            s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pick, nb, nh, ns);
            ggml_set_name(s, "score");
        }

        ggml_tensor * blocks = nullptr;
        if (n_blk > 0) {
            blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_blk, n_pick);
            ggml_set_name(blocks, "blocks");
        }

        ggml_tensor * extra = nullptr;
        if (n_extra > 0) {
            extra = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_extra, nb, nh, ns);
            ggml_set_name(extra, "extra");
        }

        ggml_tensor * out = ggml_top_k_mask(ctx, m, top_k, s, blocks, extra);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x4B50);

        // cells and picks sometimes fall out of range, the op skips them
        auto init_cells = [&](ggml_tensor * t) {
            std::vector<int32_t> data(ggml_nelements(t));
            if (real) {
                // block p holds cells p*n_blk..p*n_blk + n_blk - 1, the extra cells are the last cells
                const bool is_blocks = strcmp(t->name, "blocks") == 0;
                for (int64_t i = 0; i < (int64_t) data.size(); ++i) {
                    const int64_t c = is_blocks ? i : n_kv - 1 - i % t->ne[0];
                    data[i] = c < n_kv ? (int32_t) c : (int32_t) n_kv;
                }
            } else {
                std::uniform_int_distribution<int32_t> cell(0, n_kv - 1);
                for (auto & c : data) {
                    const uint32_t r = gen() % 16;
                    c = r == 0 ? (int32_t) n_kv : r == 1 ? -1 : cell(gen);
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
        };

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                if (type == GGML_TYPE_F16) {
                    init_tensor_kq_mask(t);
                } else {
                    std::vector<float> data(ggml_nelements(t));
                    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                    for (auto & v : data) {
                        v = gen() % 4 == 0 ? -INFINITY : dis(gen);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
                }
            } else if (strcmp(t->name, "score") == 0) {
                // -inf marks the picks a row cannot see
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (auto & v : data) {
                    v = !real && gen() % 4 == 0 ? -INFINITY : dis(gen);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "top_k") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                std::vector<int32_t> order(n_pick);
                for (int64_t r = 0; r < ggml_nrows(t); ++r) {
                    for (int64_t i = 0; i < n_pick; ++i) {
                        order[i] = i;
                    }
                    std::shuffle(order.begin(), order.end(), gen);
                    for (int64_t j = 0; j < n_top; ++j) {
                        const bool out = !real && j == 0 && r % 5 == 0;
                        data[r*n_top + j] = out ? (r % 2 ? -1 : (int32_t) n_pick) : order[j % n_pick];
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "blocks") == 0 || strcmp(t->name, "extra") == 0) {
                init_cells(t);
            } else {
                // the harness sentinels and the output, the callback checks the sentinels for NaN
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_CUSTOM: the internal op "ggml_internal_top_k_rows" (qwen4exp QSA), the inputs of test_top_k_mask,
// the result is a list of cells per group of n_group rows or the mask of each row over its group's list
struct test_top_k_rows : public test_top_k_mask {
    // lives in attention.cpp, also when its output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_ATTENTION; }

    const ggml_type type_res;
    const int64_t   n_pad;
    const int64_t   n_group;

    std::string vars() override {
        return VARS_TO_STR11(type_res, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, ns, n_pad, n_group);
    }

    test_top_k_rows(ggml_type type_res = GGML_TYPE_I32, int64_t n_kv = 256, int64_t n_blk = 4, int64_t n_pick = 64,
            int64_t n_top = 16, int64_t n_extra = 3, bool score = true, int64_t nb = 32, int64_t ns = 1, int64_t n_pad = 5,
            bool real = false, int64_t n_group = 1)
        : test_top_k_mask(GGML_TYPE_F16, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, 1, ns, real), type_res(type_res), n_pad(n_pad),
          n_group(n_group) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top, nb, 1, ns);
        ggml_set_name(top_k, "top_k");

        ggml_tensor * s = nullptr;
        if (score) {
            s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pick, nb, 1, ns);
            ggml_set_name(s, "score");
        }

        ggml_tensor * blocks = nullptr;
        if (n_blk > 0) {
            blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_blk, n_pick);
            ggml_set_name(blocks, "blocks");
        }

        ggml_tensor * extra = nullptr;
        if (n_extra > 0) {
            extra = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_extra, nb, 1, ns);
            ggml_set_name(extra, "extra");
        }

        const int64_t n_list = n_group == 1 ? n_top : std::min(n_pick, n_group*n_top);
        const int64_t n_res  = n_list*std::max<int64_t>(n_blk, 1) + n_group*n_extra + n_pad;

        const int64_t n_grp1 = (nb + n_group - 1)/n_group;
        const int64_t ne1    = type_res == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

        ggml_tensor * args[] = { top_k, s, blocks, extra };
        ggml_tensor * out = ggml_custom_4d(ctx, type_res, n_res, ne1, 1, ns, args, 4, nullptr, GGML_N_TASKS_MAX,
                const_cast<char *>("ggml_internal_top_k_rows"));
        const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
        memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
        ggml_set_name(out, "out");

        return out;
    }
};

// ---- FA vec (Q,NE): forced-config numerical slice (Metal only) ----
using set_fa_vec_override_t   = void (*)(int, int);
using clear_fa_vec_override_t = void (*)(void);

// NL = 32/NE must divide both dk/4 and dv/4.
static std::vector<int> fa_vec_legal_ne(int dk, int dv) {
    std::vector<int> r;
    for (int ne : {1, 2, 4}) {
        const int nl = 32 / ne;
        if ((dk/4) % nl == 0 && (dv/4) % nl == 0) {
            r.push_back(ne);
        }
    }
    return r;
}

static bool op_names_filter_selects(const char * op_names_filter, const char * op_name) {
    if (op_names_filter == nullptr) {
        return true;
    }
    for (const auto & entry : op_filter_entries(op_names_filter)) {
        // a full test case string is matched by its op name prefix
        const auto lparen_pos = entry.find_first_of('(');
        const auto op_entry = lparen_pos != std::string_view::npos ? entry.substr(0, lparen_pos) : entry;
        if (op_filter_entry_matches(op_entry, op_name)) {
            return true;
        }
    }
    return false;
}

// Covers padded rows, sinks, kvpad, multi-SIMDgroup reduction, quantized K/V, and MLA views.
// The override is backend-global, so this runs after all parallel workers have joined.
bool run_fa_vec_slice(ggml_backend_t backend, ggml_backend_t backend_cpu, const char * op_names_filter, const char * params_filter, const char * test_file_path) {
    const char * LLAMA_TEST_FA_VEC_DISABLE = getenv("LLAMA_TEST_FA_VEC_DISABLE");
    if (LLAMA_TEST_FA_VEC_DISABLE) {
        return true;
    }

    if (test_file_path != nullptr || !op_names_filter_selects(op_names_filter, "FLASH_ATTN_EXT")) {
        return true;
    }

    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_ov   = (set_fa_vec_override_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_fa_vec_override");
    auto clear_ov = (clear_fa_vec_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_fa_vec_override");
    if (!set_ov || !clear_ov) {
        return true;  // not the Metal backend: nothing to force
    }

    std::regex params_filter_regex;
    if (params_filter != nullptr) { params_filter_regex = std::regex(params_filter); }

    struct shape_t { int dk, dv; };
    const shape_t   shapes[] = { { 128, 128 }, { 576, 512 } };  // mainstream head size + MLA shared K/V view
    const int       ne01_pts[] = { 1, 3 };                      // decode, and padded rows for Q=2 and Q=4
    const int       ne11_pts[] = { 512, 4097 };                 // nsg=1, and nsg>=2 together with kvpad
    const ggml_type types[]    = { GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_BF16 };

    int n_run = 0;
    int n_fail = 0;
    for (auto s : shapes) {
        for (int ne : fa_vec_legal_ne(s.dk, s.dv)) {
            for (int Q : { 1, 2, 4 }) {
                for (ggml_type type_kv : types) {
                    for (bool sinks : { false, true }) {
                        for (int ne01 : ne01_pts) {
                            for (int ne11 : ne11_pts) {
                                test_flash_attn_ext tc(s.dk, s.dv, /*nh=*/4, { 1, 1 }, /*kv=*/ne11, /*nb=*/ne01,
                                                       /*mask=*/true, sinks, 0.0f, 0.0f, GGML_PREC_F32,
                                                       type_kv, type_kv);
                                if (params_filter != nullptr && !std::regex_search(tc.vars(), params_filter_regex)) { continue; }
                                if (n_run == 0) { printf("Running FA vec slice tests (env LLAMA_TEST_FA_VEC_DISABLE=1 to skip)\n"); }

                                set_ov(Q, ne);
                                auto st = tc.eval(backend, backend_cpu, "FLASH_ATTN_EXT", nullptr);
                                clear_ov();

                                if (st == test_status_t::FAIL) {
                                    printf("  FAIL fa_vec slice: dk=%d dv=%d Q=%d ne=%d type=%s ne01=%d ne11=%d sinks=%d\n",
                                           s.dk, s.dv, Q, ne, ggml_type_name(type_kv), ne01, ne11, (int) sinks);
                                    n_fail++;
                                }
                                n_run++;
                            }
                        }
                    }
                }
            }
        }
    }

    if (n_run > 0) { printf("  fa_vec (Q,NE) slice: %d cases run, %d failed\n", n_run, n_fail); }

    return n_fail == 0;
}

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif


// GGML_OP_KQ_MASK
// the output is 0 or -inf only, so a wrong decision moves an infinity, which the comparison checks position by position
struct test_kq_mask : public test_case {
    const ggml_type type;
    const int64_t n_kv;
    const int64_t n_q;
    const int64_t n_stream;
    const int swa_type;
    const int n_swa;

    std::string vars() override {
        return VARS_TO_STR6(type, n_kv, n_q, n_stream, swa_type, n_swa);
    }

    test_kq_mask(ggml_type type = GGML_TYPE_F16, int64_t n_kv = 512, int64_t n_q = 64, int64_t n_stream = 1,
            int swa_type = GGML_KQ_MASK_SWA_NONE, int n_swa = 0)
        : type(type), n_kv(n_kv), n_q(n_q), n_stream(n_stream), swa_type(swa_type), n_swa(n_swa) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * kv_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_kv, 1, 1, n_stream);
        ggml_set_name(kv_pos, "kv_pos");

        ggml_tensor * q_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_q, 1, 1, n_stream);
        ggml_set_name(q_pos, "q_pos");

        ggml_tensor * out = ggml_kq_mask(ctx, kv_pos, q_pos, swa_type, n_swa, type);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(42);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "kv_pos") == 0) {
                // the positions 0..n_kv-1 in a shuffled cell order, every 8th cell one the stream does not see
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    int32_t * row = data.data() + s*n_kv;
                    for (int64_t j = 0; j < n_kv; ++j) {
                        row[j] = (int32_t) j;
                    }
                    std::shuffle(row, row + n_kv, rng);
                    for (int64_t j = 0; j < n_kv; j += 8) {
                        row[(j + s) % n_kv] = -1;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "q_pos") == 0) {
                // the last positions of the sequence and some anywhere in it
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t i = 0; i < n_q; ++i) {
                        data[s*n_q + i] = i % 3 == 0 ? (int32_t) (rng() % n_kv) : (int32_t) (n_kv - n_q + i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else {
                init_tensor_uniform(t); // the sentinels
            }
        }
    }
};

// GGML_OP_REL_POS_MASK: the per-head mask of a relative-position bias (Inkling 2), the table as one batch builds it (a
//   permuted view of a product, heads outermost) or contiguous, the sinks subtracted or not
struct test_rel_pos_mask : public test_case {
    const ggml_type type;
    const ggml_type type_mask;
    const int64_t n_head;
    const int64_t n_ext;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const bool permuted;
    const bool with_sinks;

    std::string vars() override {
        return VARS_TO_STR9(type, type_mask, n_head, n_ext, n_kv, n_tps, n_stream, permuted, with_sinks);
    }

    test_rel_pos_mask(ggml_type type = GGML_TYPE_F16, ggml_type type_mask = GGML_TYPE_F16, int64_t n_head = 6,
            int64_t n_ext = 64, int64_t n_kv = 256, int64_t n_tps = 16, int64_t n_stream = 1, bool permuted = true,
            bool with_sinks = true)
        : type(type), type_mask(type_mask), n_head(n_head), n_ext(n_ext), n_kv(n_kv), n_tps(n_tps), n_stream(n_stream),
          permuted(permuted), with_sinks(with_sinks) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_tps*n_stream;
        ggml_tensor * table;
        if (permuted) {
            ggml_tensor * prod = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ext, n_tokens, n_head);
            ggml_set_name(prod, "prod");
            table = ggml_permute(ctx, prod, 1, 2, 0, 3);
        } else {
            table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_ext, n_tokens);
            ggml_set_name(table, "table");
        }

        ggml_tensor * kv_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_kv, 1, 1, n_stream);
        ggml_set_name(kv_pos, "kv_pos");

        ggml_tensor * q_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_tps, 1, 1, n_stream);
        ggml_set_name(q_pos, "q_pos");

        ggml_tensor * mask = ggml_new_tensor_4d(ctx, type_mask, n_kv, n_tps, 1, n_stream);
        ggml_set_name(mask, "mask");

        ggml_tensor * sinks = nullptr;
        if (with_sinks) {
            sinks = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_tokens);
            ggml_set_name(sinks, "sinks");
        }

        ggml_tensor * out = ggml_rel_pos_mask(ctx, table, kv_pos, q_pos, mask, sinks, type);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(42);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "kv_pos") == 0) {
                // positions 0..n_kv-1 in a shuffled cell order, some cells the stream does not see: distances inside and
                //   beyond the table, and negative ones (future cells)
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    int32_t * row = data.data() + s*n_kv;
                    for (int64_t j = 0; j < n_kv; ++j) {
                        row[j] = (int32_t) j;
                    }
                    std::shuffle(row, row + n_kv, rng);
                    for (int64_t j = 0; j < n_kv; j += 7) {
                        row[(j + s) % n_kv] = -1;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "q_pos") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t i = 0; i < n_tps; ++i) {
                        data[s*n_tps + i] = i % 3 == 0 ? (int32_t) (rng() % n_kv) : (int32_t) (n_kv - n_tps + i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else {
                init_tensor_uniform(t); // finite values, the mask too
            }
        }
    }
};

// GGML_OP_REL_POS_MASK with the table as a product (ggml_rel_pos_mask_factored): r [n_rel, n_head, n_tokens] contiguous or
//   a permuted view (tokens before heads in memory), the bias [n_rel, n_ext]
struct test_rel_pos_mask_factored : public test_case {
    const ggml_type type;
    const ggml_type type_mask;
    const int64_t n_rel;
    const int64_t n_head;
    const int64_t n_ext;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const bool permuted;
    const bool with_sinks;

    std::string vars() override {
        return VARS_TO_STR10(type, type_mask, n_rel, n_head, n_ext, n_kv, n_tps, n_stream, permuted, with_sinks);
    }

    test_rel_pos_mask_factored(ggml_type type = GGML_TYPE_F16, ggml_type type_mask = GGML_TYPE_F16, int64_t n_rel = 16,
            int64_t n_head = 6, int64_t n_ext = 64, int64_t n_kv = 256, int64_t n_tps = 16, int64_t n_stream = 1,
            bool permuted = false, bool with_sinks = true)
        : type(type), type_mask(type_mask), n_rel(n_rel), n_head(n_head), n_ext(n_ext), n_kv(n_kv), n_tps(n_tps),
          n_stream(n_stream), permuted(permuted), with_sinks(with_sinks) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_tps*n_stream;
        ggml_tensor * r;
        if (permuted) {
            ggml_tensor * rt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_rel, n_tokens, n_head);
            ggml_set_name(rt, "rt");
            r = ggml_permute(ctx, rt, 0, 2, 1, 3);
        } else {
            r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_rel, n_head, n_tokens);
            ggml_set_name(r, "r");
        }

        ggml_tensor * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_rel, n_ext);
        ggml_set_name(bias, "bias");

        ggml_tensor * kv_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_kv, 1, 1, n_stream);
        ggml_set_name(kv_pos, "kv_pos");

        ggml_tensor * q_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_tps, 1, 1, n_stream);
        ggml_set_name(q_pos, "q_pos");

        ggml_tensor * mask = ggml_new_tensor_4d(ctx, type_mask, n_kv, n_tps, 1, n_stream);
        ggml_set_name(mask, "mask");

        ggml_tensor * sinks = nullptr;
        if (with_sinks) {
            sinks = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_tokens);
            ggml_set_name(sinks, "sinks");
        }

        ggml_tensor * out = ggml_rel_pos_mask_factored(ctx, r, bias, kv_pos, q_pos, mask, sinks, type);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(42);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "kv_pos") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    int32_t * row = data.data() + s*n_kv;
                    for (int64_t j = 0; j < n_kv; ++j) {
                        row[j] = (int32_t) j;
                    }
                    std::shuffle(row, row + n_kv, rng);
                    for (int64_t j = 0; j < n_kv; j += 7) {
                        row[(j + s) % n_kv] = -1;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "q_pos") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t i = 0; i < n_tps; ++i) {
                        data[s*n_tps + i] = i % 3 == 0 ? (int32_t) (rng() % n_kv) : (int32_t) (n_kv - n_tps + i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_FLASH_ATTN_EXT with the relative-position bias of ggml_flash_attn_ext_set_rel_pos (Inkling 2): the shared mask
//   (causal + random bias, fully masked cells), cells out of position order and unseen, tokens at and away from the end
struct test_flash_attn_ext_rel_pos : public test_case {
    const int64_t hs;
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_ext;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const ggml_type type_KV;
    const bool with_sinks;
    const bool q_spread; // some tokens anywhere in the cells, else all at the end: the cells far from them skip the bias
    const bool ordered;  // the cells in position order, as one sequence fills them (else the newer half shuffled)

    std::string vars() override {
        return VARS_TO_STR11(hs, n_head, n_head_kv, n_ext, n_kv, n_tps, n_stream, type_KV, with_sinks, q_spread, ordered);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2*n_head*n_tps*n_stream*2*hs*n_kv;
    }

    test_flash_attn_ext_rel_pos(int64_t hs = 128, int64_t n_head = 6, int64_t n_head_kv = 2, int64_t n_ext = 64,
            int64_t n_kv = 512, int64_t n_tps = 64, int64_t n_stream = 1, ggml_type type_KV = GGML_TYPE_F16, bool with_sinks = true,
            bool q_spread = true, bool ordered = false)
        : hs(hs), n_head(n_head), n_head_kv(n_head_kv), n_ext(n_ext), n_kv(n_kv), n_tps(n_tps), n_stream(n_stream),
          type_KV(type_KV), with_sinks(with_sinks), q_spread(q_spread), ordered(ordered) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, n_tps, n_head, n_stream);
        ggml_set_name(q, "q");
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_KV, hs, n_kv, n_head_kv, n_stream);
        ggml_set_name(k, "k");
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_KV, hs, n_kv, n_head_kv, n_stream);
        ggml_set_name(v, "v");
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tps, 1, n_stream);
        ggml_set_name(m, "m");
        ggml_tensor * table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ext + 1, n_tps*n_stream, n_head);
        ggml_set_name(table, "table");
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (n_kv + n_tps)*n_stream);
        ggml_set_name(pos, "pos");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf((float) hs), 0.0f, 0.0f);
        if (with_sinks) {
            ggml_tensor * sk = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
            ggml_set_name(sk, "sk");
            ggml_flash_attn_ext_add_sinks(out, sk);
        }
        ggml_flash_attn_ext_set_rel_pos(out, table, pos);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(7);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "pos") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    int32_t * row = data.data() + s*n_kv;
                    for (int64_t j = 0; j < n_kv; ++j) {
                        row[j] = (int32_t) j;
                    }
                    if (!ordered) {
                        std::shuffle(row + n_kv/2, row + n_kv, rng); // the old cells in order, the newer ones not
                    }
                    for (int64_t j = 0; j < n_kv; j += 11) {
                        row[(j + s) % n_kv] = -1;
                    }
                    for (int64_t i = 0; i < n_tps; ++i) {
                        data[n_kv*n_stream + s*n_tps + i] = q_spread && i % 5 == 0 ? (int32_t) (rng() % n_kv) : (int32_t) (n_kv - n_tps + i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t i = 0; i < n_tps; ++i) {
                        for (int64_t c = 0; c < n_kv; ++c) {
                            const bool masked = c > n_kv - n_tps + i || (c + 3*i + 5*s) % 13 == 0;
                            const float b = 0.125f*((c + 3*i + 7*s) % 17 - 8);
                            data[(s*n_tps + i)*n_kv + c] = ggml_fp32_to_fp16(masked ? -INFINITY : b);
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
            } else if (strcmp(t->name, "table") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else if (strcmp(t->name, "sk") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_FLASH_ATTN_EXT with the mask applied from the cell and query positions (ggml_flash_attn_ext_set_mask_pos) next to
//   the same op with the mask of ggml_kq_mask from those positions: the output holds both along dim 3, which must be the
//   same bits on each backend. Cells in position order (a tail not seen) or shuffled with unseen ones, the tokens at the
//   end or some anywhere, the KV ranges of the rows or none.
struct test_flash_attn_ext_mask_pos : public test_case {
    // lives in attention.cpp: run_whole_graph() only makes err() see the output
    test_group group(ggml_tensor *) override { return TEST_GROUP_ATTENTION; }

    const int64_t hs;
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const ggml_type type_KV;
    const int swa_type;
    const int n_swa;
    const bool ordered;
    const bool with_ranges;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FLASH_ATTN_EXT";
    }

    std::string vars() override {
        return VARS_TO_STR11(hs, n_head, n_head_kv, n_kv, n_tps, n_stream, type_KV, swa_type, n_swa, ordered, with_ranges);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double err(const float * a, const float * b, size_t n) override {
        // per backend the two halves must be the same bits: print the count of values that differ and the first of them
        const size_t h = n/2;
        bool same = true;
        for (int side = 0; side < 2; ++side) {
            const float * x = side == 0 ? a : b;
            size_t n_diff = 0;
            size_t first  = 0;
            for (size_t i = 0; i < h; ++i) {
                if (memcmp(x + i, x + h + i, sizeof(float)) != 0) {
                    first = n_diff == 0 ? i : first;
                    ++n_diff;
                }
            }
            if (n_diff > 0) {
                const size_t nd = (size_t) hs;
                const size_t nh = (size_t) n_head;
                const size_t nt = (size_t) n_tps;
                printf("[backend %d: %zu values differ, the first at d=%zu head=%zu token=%zu stream=%zu] ", side + 1, n_diff,
                    first % nd, (first/nd) % nh, (first/(nd*nh)) % nt, first/(nd*nh*nt));
                same = false;
            }
        }
        if (!same) {
            printf("[mask from positions differs from the mask] ");
            return INFINITY;
        }
        return test_case::err(a, b, n);
    }

    bool run_whole_graph() override { return true; }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2*2*n_head*n_tps*n_stream*2*hs*n_kv;
    }

    test_flash_attn_ext_mask_pos(int64_t hs = 128, int64_t n_head = 32, int64_t n_head_kv = 8, int64_t n_kv = 1024,
            int64_t n_tps = 256, int64_t n_stream = 1, ggml_type type_KV = GGML_TYPE_F16, int swa_type = GGML_KQ_MASK_SWA_NONE,
            int n_swa = 0, bool ordered = true, bool with_ranges = true)
        : hs(hs), n_head(n_head), n_head_kv(n_head_kv), n_kv(n_kv), n_tps(n_tps), n_stream(n_stream), type_KV(type_KV),
          swa_type(swa_type), n_swa(n_swa), ordered(ordered), with_ranges(with_ranges) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, n_tps, n_head, n_stream);
        ggml_set_name(q, "q");
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_KV, hs, n_kv, n_head_kv, n_stream);
        ggml_set_name(k, "k");
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_KV, hs, n_kv, n_head_kv, n_stream);
        ggml_set_name(v, "v");
        ggml_tensor * kv_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_kv, 1, 1, n_stream);
        ggml_set_name(kv_pos, "kv_pos");
        ggml_tensor * q_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_tps, 1, 1, n_stream);
        ggml_set_name(q_pos, "q_pos");
        ggml_tensor * ranges = nullptr;
        if (with_ranges) {
            ranges = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 3, n_tps, 1, n_stream);
            ggml_set_name(ranges, "ranges");
        }

        const float scale = 1.0f/sqrtf((float) hs);

        ggml_tensor * out_pos = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_mask_pos(out_pos, kv_pos, q_pos, swa_type, n_swa);
        ggml_prec_set_acc(out_pos, GGML_PREC_F32);
        if (ranges) {
            ggml_flash_attn_ext_set_kv_ranges(out_pos, ranges, 0);
        }
        ggml_set_name(out_pos, "out_pos");

        ggml_tensor * m = ggml_kq_mask(ctx, kv_pos, q_pos, swa_type, n_swa, GGML_TYPE_F16);
        ggml_set_name(m, "m");
        ggml_tensor * out_mask = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(out_mask, GGML_PREC_F32);
        if (ranges) {
            ggml_flash_attn_ext_set_kv_ranges(out_mask, ranges, 0);
        }
        ggml_set_name(out_mask, "out_mask");

        ggml_tensor * out = ggml_concat(ctx, out_pos, out_mask, 3);
        ggml_set_name(out, "out");
        return out;
    }

    // the window [lo, hi] of the positions a query at p sees, see ggml_kq_mask
    void window(int32_t p, int32_t & lo, int32_t & hi) const {
        int64_t l = 0;
        switch (swa_type) {
            case GGML_KQ_MASK_SWA_STANDARD:  l = (int64_t) p - n_swa + 1;   break;
            case GGML_KQ_MASK_SWA_CHUNKED:   l = (int64_t) (p/n_swa)*n_swa; break;
            case GGML_KQ_MASK_SWA_SYMMETRIC: l = (int64_t) p - n_swa/2;     break;
            default: break;
        }
        lo = l > 0 ? (int32_t) l : 0;
        hi = p;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(11);
        std::vector<int32_t> kvp(n_kv*n_stream);
        std::vector<int32_t> qp(n_tps*n_stream);
        // the cells in position order with the last quarter not seen, or shuffled with every 8th not seen
        const int64_t n_used = ordered ? n_kv - n_kv/4 : n_kv;
        for (int64_t s = 0; s < n_stream; ++s) {
            int32_t * row = kvp.data() + s*n_kv;
            for (int64_t j = 0; j < n_kv; ++j) {
                row[j] = j < n_used ? (int32_t) j : -1;
            }
            if (!ordered) {
                std::shuffle(row, row + n_kv, rng);
                for (int64_t j = 0; j < n_kv; j += 8) {
                    row[(j + s) % n_kv] = -1;
                }
            }
            for (int64_t i = 0; i < n_tps; ++i) {
                qp[s*n_tps + i] = !ordered && i % 3 == 0 ? (int32_t) (rng() % n_kv) : (int32_t) (n_used - n_tps + i);
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "kv_pos") == 0) {
                ggml_backend_tensor_set(t, kvp.data(), 0, kvp.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "q_pos") == 0) {
                ggml_backend_tensor_set(t, qp.data(), 0, qp.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "ranges") == 0) {
                // per row the end of the last chunk with a seen cell, no hole
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t i = 0; i < n_tps; ++i) {
                        int32_t lo, hi;
                        window(qp[s*n_tps + i], lo, hi);
                        int64_t end = 0;
                        for (int64_t j = 0; j < n_kv; ++j) {
                            const int32_t c = kvp[s*n_kv + j];
                            if (c >= lo && c <= hi) {
                                end = j + 1;
                            }
                        }
                        end = std::min<int64_t>(n_kv, GGML_PAD(end, GGML_KQ_RANGE_CHUNK));
                        int32_t * r = data.data() + 3*(s*n_tps + i);
                        r[0] = (int32_t) end;
                        r[1] = 0;
                        r[2] = 0;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_KQ_MASK of ggml_kq_mask_prefix
struct test_kq_mask_prefix : public test_case {
    const ggml_type type;
    const int64_t n_kv;
    const int64_t n_q;
    const int64_t n_stream;
    const int64_t n_drop_max;

    std::string vars() override {
        return VARS_TO_STR5(type, n_kv, n_q, n_stream, n_drop_max);
    }

    test_kq_mask_prefix(ggml_type type = GGML_TYPE_F16, int64_t n_kv = 512, int64_t n_q = 1, int64_t n_stream = 1, int64_t n_drop_max = 64)
        : type(type), n_kv(n_kv), n_q(n_q), n_stream(n_stream), n_drop_max(n_drop_max) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * rows = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2 + n_drop_max, n_q, 1, n_stream);
        ggml_set_name(rows, "rows");

        ggml_tensor * out = ggml_kq_mask_prefix(ctx, rows, n_kv, type);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(11);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "rows") != 0) {
                init_tensor_uniform(t);
                continue;
            }
            // prefixes shorter and longer than n_kv, up to n_drop_max dropped cells in and past the prefix, the rest unused
            std::vector<int32_t> data(ggml_nelements(t), -7);
            for (int64_t r = 0; r < n_q*n_stream; ++r) {
                int32_t * d = data.data() + r*(2 + n_drop_max);
                d[0] = r % 4 == 3 ? (int32_t) (n_kv + 5) : (int32_t) (rng() % (n_kv + 1));
                d[1] = (int32_t) (r % 3 == 0 ? n_drop_max : rng() % (n_drop_max + 1));
                for (int32_t k = 0; k < d[1]; ++k) {
                    d[2 + k] = (int32_t) (rng() % (n_kv + 8));
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
        }
    }
};

// GGML_OP_KQ_MASK as the block bias of ggml_kq_block_bias: 0, 1e9 or -inf. -inf turns the value comparison into NaN,
// which passes, so the cases without unseen blocks are the ones that check the 0 / 1e9 decisions
struct test_kq_block_bias : public test_case {
    const int64_t n_blk;
    const int64_t n_q;
    const int64_t n_stream;
    const int ratio;
    const bool unseen; // blocks the stream does not see (-INF)

    std::string vars() override {
        return VARS_TO_STR5(n_blk, n_q, n_stream, ratio, unseen);
    }

    test_kq_block_bias(int64_t n_blk = 300, int64_t n_q = 64, int64_t n_stream = 1, int ratio = 4, bool unseen = false)
        : n_blk(n_blk), n_q(n_q), n_stream(n_stream), ratio(ratio), unseen(unseen) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * blk_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_blk, 1, 1, n_stream);
        ggml_set_name(blk_pos, "blk_pos");

        ggml_tensor * q_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_q, 1, 1, n_stream);
        ggml_set_name(q_pos, "q_pos");

        ggml_tensor * out = ggml_kq_block_bias(ctx, blk_pos, q_pos, ratio);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(7);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            std::vector<int32_t> data(ggml_nelements(t));
            if (strcmp(t->name, "blk_pos") == 0) {
                // block b starts at b*ratio; the last one is the always-picked one, every 7th unseen if asked
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t b = 0; b < n_blk; ++b) {
                        data[s*n_blk + b] = b == n_blk - 1 ? -2 : unseen && (b + s) % 7 == 0 ? -1 : (int32_t) (b*ratio);
                    }
                }
            } else if (strcmp(t->name, "q_pos") == 0) {
                // query indices anywhere in the sequence, so the tail start falls inside the rows
                for (auto & v : data) {
                    v = (int32_t) (rng() % (n_blk*ratio));
                }
            } else {
                init_tensor_uniform(t); // the sentinels
                continue;
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
        }
    }
};
void add_eval_cases_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {
    std::default_random_engine rng(0);

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        // blocks with extra cells and scores (k-pool)
        test_cases.emplace_back(new test_top_k_mask(type));
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 4, 70, 16, 3, true, 7));
        test_cases.emplace_back(new test_top_k_mask(type, 256, 4, 64, 64, 0, true, 33));
        test_cases.emplace_back(new test_top_k_mask(type, 512, 8, 16, 32, 7, true, 5, 1, 4));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 4, 1024, 512, 3, true, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 4, 1024, 512, 3, true, 64, 1, 2));
        test_cases.emplace_back(new test_top_k_mask(type, 8192, 128, 64, 16, 0, false, 64, 4, 1, true)); // MiniMax-M3 MSA prefill
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 4, 70, 16, 3, true, 512));
        // cells without scores (DSA)
        test_cases.emplace_back(new test_top_k_mask(type, 256, 0, 0, 16, 0, false, 32));
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 0, 0, 64, 0, false, 7, 1, 3));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 0, 0, 2048, 0, false, 5));
        // one row, no blocks, fewer than 128 picks: no read past the pick list
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 0, 0, 16, 3, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 256, 0, 0, 40, 0, true, 1));
        // one row (single-row kernel) with each optional input combination: no score and no extra, blocks only, blocks and extra without score
        test_cases.emplace_back(new test_top_k_mask(type, 512, 0, 0, 16, 0, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 4, 200, 32, 0, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 4, 200, 32, 5, false, 1));
        // cells with scores and extra cells
        test_cases.emplace_back(new test_top_k_mask(type, 512, 0, 0, 32, 5, true, 9));
        // blocks picked per head, the mask broadcast over the heads
        test_cases.emplace_back(new test_top_k_mask(type, 512, 16, 32, 4, 0, true, 6, 4, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 8, 128, 16, 8, false, 3, 2, 2));
        // one mask row for all rows and streams (QSA)
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 4, 70, 16, 3, true, 7, 1, 1, false, true));
        test_cases.emplace_back(new test_top_k_mask(type, 512, 8, 16, 32, 7, true, 5, 1, 4, false, true));
    }

    for (ggml_type type : {GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_top_k_rows(type));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 7, 1, 0));
        test_cases.emplace_back(new test_top_k_rows(type, 512, 8, 16, 32, 7, true, 5, 4, 37));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 0, false, 32, 1, 0));
        test_cases.emplace_back(new test_top_k_rows(type, 1024, 4, 200, 32, 5, false, 3, 2, 11));
        // QSA decode: 512 pools of 4 cells and 3 tail cells, padded to 2304
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 512, 3, true, 1, 1, 253, true));
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 512, 3, true, 4, 1, 253));
        // one list per group of rows
        test_cases.emplace_back(new test_top_k_rows(type, 256, 4, 64, 16, 3, true, 32, 1, 5, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 8, 1, 0, false, 4));
        test_cases.emplace_back(new test_top_k_rows(type, 512, 8, 16, 32, 7, true, 10, 4, 37, false, 2));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 0, false, 32, 1, 0, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 1024, 4, 200, 32, 5, false, 6, 2, 11, false, 3));
        test_cases.emplace_back(new test_top_k_rows(type, 4096, 4, 1024, 16, 3, true, 64, 1, 7, false, 32));
        // a partial last group
        test_cases.emplace_back(new test_top_k_rows(type, 256, 4, 64, 16, 3, true, 10, 1, 5, false, 4));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 13, 2, 0, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 2, false, 3, 1, 1, false, 8));
        // QSA prefill: 8 tokens per list
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 64, 1, 232, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 16, 1, 232, true, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 21, 1, 232, true, 8));
    }

#if 0
    std::uniform_int_distribution<> dist_ne1(1, 50);
    int exponent = 1;
    while (exponent < (1 << 17)) {
        std::uniform_int_distribution<> dist_ne0(exponent, 2*exponent);

        for (int n = 0; n < 10; ++n) {
            int64_t ne0 = dist_ne0(rng);
            int64_t ne1 = dist_ne1(rng);
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, GGML_TYPE_F32, {ne0, ne1, 1, 1}, n/2 == 0, 0.1f, ne0 < 1000 ? 4.0f : 0.0f));
        }

        exponent <<= 1;
    }
#endif
    for (int64_t ne0 : {1, 3, 4, 8}) {
        for (bool mask : {false, true}) {
            for (bool sinks : {false, true}) {
                for (float max_bias : {0.0f, 8.0f}) {
                    if (!mask && max_bias > 0.0f) continue;
                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0, 37, 2, 3}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, max_bias));
                }
            }
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 37, 2, 3}, true, true, GGML_TYPE_F16, {2, 3}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 300000, 1, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    for (bool mask : {false, true}) {
        for (bool sinks : {false, true}) {
            for (float max_bias : {0.0f, 8.0f}) {
                if (!mask && max_bias > 0.0f) continue;
                for (float scale : {1.0f, 0.1f}) {
                    for (int64_t ne0 : {16, 1024}) {
                        for (int64_t ne1 : {16, 1024}) {
                            if (mask) {
                                for (ggml_type m_prec : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));

                                    if (ne0 <= 32 && ne1 <= 32) {
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 3}, mask, sinks, m_prec, {3, 1}, scale, max_bias));
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {2, 3}, scale, max_bias));
                                    }
                                }
                            } else {
                                /* The precision of mask here doesn't matter as boolean mask is false */
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                            }
                        }
                    }
                }
            }
            // inplace tests
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f, true));
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f, true));
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, false, true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 4, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4,      1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4,   1023, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {643251, 3, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 65537, 1, 1}));


    for (float max_bias : {0.0f, 8.0f}) {
        for (float scale : {1.0f, 0.1f}) {
            for (int64_t ne0 : {16, 1024}) {
                for (int64_t ne1 : {16, 1024}) {
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   2, 3}, scale, max_bias));
                }
            }
        }
    }

    for (bool fw : {true, false}) { // fw == forward
        bool all = true;

        for (float fs : { 1.0f, 1.4245f }) {
            for (float ef : { 0.0f, 0.7465f }) {
                for (float af : { 1.0f, 1.4245f }) {
                    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                        for (bool ff : {false, true}) { // freq_factors
                            for (float v : { 0, 1 }) {
                                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 7B

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  40, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 13B
                                    test_cases.emplace_back(new test_rope(type, {128,  52, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 30B
                                    test_cases.emplace_back(new test_rope(type, {128,  64, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 65B
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, { 64,   1, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,  71, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,   8, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (stablelm)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 16, 16, 8192, 1},  16, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                                    test_cases.emplace_back(new test_rope(type, {128,  16, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen3vl)
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw));
                                }

                                test_cases.emplace_back(new test_rope(type, { 64, 128, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)
                            }

                            // build_rope_2d-style: ROPE on a non-contiguous view
                            // that starts at a non-zero offset along dim 0
                            // (e.g. gemma4v vision second-half view).
                            for (int rmode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION }) {
                                test_cases.emplace_back(new test_rope(type, { 36, 16, 2457, 1}, 36, rmode, 512, fs, ef, af, ff, 2, fw));
                            }
                        }
                    }

                    all = false;
                }
            }
        }
    }

    // single inplace test per type/mode/ff
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 3}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
            }
        }
    }

    // BF16: each mode forward on a strided view and backward on an offset view, with and without freq factors, and one in place
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
        for (bool ff : {false, true}) {
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true));
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 2, false));
        }
        test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, true));
    }

    // BF16 rope cast to F32 (CUDA fuses the two): norm/neox/multi with and without freq factors, partial rotation (also at an offset), and a cast to F16, which does not fuse
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_IMROPE}) {
        for (bool ff : {false, true}) {
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, false, 0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
        }
    }
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1},  64, GGML_ROPE_TYPE_NEOX,   512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false,  0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 32, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 12, 2, 1},  24, GGML_ROPE_TYPE_IMROPE, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 32, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, GGML_ROPE_TYPE_NEOX, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F16));

    // rotated dims window at an offset (ggml_rope_set_offset), not supported for vision mode
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (bool fw : {true, false}) { // fw == forward
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NORMAL, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX,   512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_MROPE,  512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_IMROPE, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
            }
        }
        // inplace with an offset
        test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, true, 32));
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool truncate : {false, true}) {
                for (bool fw : {false, true}) {
                    test_cases.emplace_back(new test_rope(type, {128, 2, 3, 1}, 128, mode, 8192, 1.0f/256, 1.0f, 1.0f, false, 0, fw, false, 0, 4096, 1000000.0f, 32.0f, truncate));
                }
                test_cases.emplace_back(new test_rope(type, {128, 2, 3, 1}, 128, mode, 8192, 1.0f/256, 1.0f, 1.0f, true, 1, true, true, 0, 4096, 1000000.0f, 32.0f, truncate));
            }
        }
    }

    // Partial n_dims < ne0 (e.g. Qwen3.5 partial RoPE: n_dims = 64, 96 with ne0 = 128) across modes, freq_factors, and strided views.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int n_dims : {64, 96}) {
            for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
                for (bool ff : {false, true}) {
                    for (int v : {0, 1, 2}) {
                        test_cases.emplace_back(new test_rope(type, {128, 16, 2, 1}, n_dims, mode, 512, 1.0f, 0.0f, 1.0f, ff, v, true));
                    }
                }
            }
        }
    }

    // Real-model RoPE: F32/F16 forward, packed Q, 512-token prefill.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 0.8B
        test_cases.emplace_back(new test_rope(type, {256, 16, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 4B
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1}, 256, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, false, 0, true)); // gemma4 E2B sliding
        test_cases.emplace_back(new test_rope(type, {512,  8, 512, 1}, 128, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, true,  0, true)); // gemma4 E4B global
    }

    // q8_0 K/V decode at head size 128: a partial 256-key tile, one key past a tile, key splits, 1, 15 and 16 rows per KV head
    for (int kv : { 1, 257, 4097, 20001, }) {
        for (int nr2 : { 1, 3, 16, }) {
            for (bool sinks : { false, true, }) {
                const int nb = nr2 == 3 ? 5 : 1;
                test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {nr2, 1}, kv, nb, true, sinks, 0, 0, GGML_PREC_F32,
                                                                GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
            }
        }
    }

    // prefill-shaped cases with long KV (nb >= 32, kv >= 1024): covers the
    // XMX/GEMM-accelerated SYCL FA path which only activates for these shapes.
    for (int kv : { 1024, 2048, }) {
        for (int hs : { 64, 128, 256, }) {
            for (int nb : { 32, 64, }) {
                for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F8_E4M3, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 8, {4, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV));
                }
            }
        }
    }

    // decode and small-batch shapes with q8_0/q4_0 K/V, which the tile kernel reads without converting them
    {
        struct fa_shape { int64_t hsk, hsv, nh, gqa; };
        const fa_shape shapes[] = {
            { 64,  64, 4,  4}, { 96,  96, 4,  1}, { 96,  96, 2,  4}, {128, 128, 4,  4}, {128, 128, 2,  8},
            {192, 128, 2,  8}, {192, 128, 1, 16}, {256, 256, 2,  2}, {256, 256, 1, 16}, {512, 512, 1, 16},
            {576, 512, 1, 16},
        };
        for (const fa_shape & sh : shapes) {
            for (int kv : { 113, 1024 }) {
                for (int nb : { 1, 3, 8 }) {
                    for (ggml_type type_KV : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
                        test_cases.emplace_back(new test_flash_attn_ext(sh.hsk, sh.hsv, sh.nh, {sh.gqa, 1}, kv, nb, true, false, 0, 0,
                            GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, sh.hsk == 576));
                    }
                }
            }
        }
    }

    // a few tokens on 2 Q heads per K/V head at head size 256 (gemma-4's sliding-window layers in a drafted verify), which
    //     have their own tile config on Volta
    for (int kv : { 1024, 3072 }) {
        for (int nb : { 5, 6, 8 }) {
            for (float logit_softcap : { 0.0f, 10.0f }) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, kv, nb, true, false, 0, logit_softcap,
                    GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
    }

    // a GQA ratio that is not a power of 2 (6 Q heads per K/V head), which the kernels may pad to 8 heads
    for (int nh : { 1, 4 }) {
        for (int kv : { 256, 1024 }) {
            for (int nb : { 1, 2, 3, 6, 8, 17 }) {
                for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                    test_cases.emplace_back(new test_flash_attn_ext(256, 256, nh, {6, 1}, kv, nb, true, nb == 2, 0, 0,
                        GGML_PREC_F32, type_KV, type_KV));
                }
            }
        }
    }

    // decode shapes of the vec kernel with a q8_0 K and/or V: one Q head per K/V head or an odd GQA ratio
    for (int hs : { 64, 128, 256 }) {
        for (std::array<int64_t, 2> nh_gqa : { std::array<int64_t, 2>{8, 1}, std::array<int64_t, 2>{4, 3} }) {
            for (int nb : { 1, 2 }) {
                for (std::array<ggml_type, 2> kv_types : { std::array<ggml_type, 2>{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
                        std::array<ggml_type, 2>{GGML_TYPE_Q8_0, GGML_TYPE_F16}, std::array<ggml_type, 2>{GGML_TYPE_F16, GGML_TYPE_Q8_0},
                        std::array<ggml_type, 2>{GGML_TYPE_Q8_0, GGML_TYPE_Q4_0} }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, nh_gqa[0], {nh_gqa[1], 1}, 1024, nb, true, nb == 2, 0, 0,
                        GGML_PREC_F32, kv_types[0], kv_types[1]));
                }
            }
        }
    }

    // A partial prefill batch with long KV fails the scalar attention check on Adreno 830.
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, 9216, 55, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));

    // KV-head counts that do not divide the device count
    for (int hs : { 128, 256, 512, }) {
        for (int nh : { 1, 2, 6, }) {
            for (int nr2 : { 4, 8, }) {
                for (int nb : { 75, 1024, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, nh, {nr2, 1}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
                }
            }
        }
    }

    for (int hsk : { 40, 64, 72, 80, 96, 128, 192, 256, 320, 512, 576 }) {
        for (int hsv : { 40, 64, 72, 80, 96, 128, 192, 256, 512 }) {
            if (hsk != 96 && hsk != 192 && hsk != 320 && hsk != 576 && hsk != hsv) continue;
            if (hsk ==  96 && (hsv !=  64 && hsv !=  96)) continue; // MiniCPM3
            if (hsk == 192 && (hsv != 128 && hsv != 192)) continue;
            if (hsk == 576 && hsv != 512) continue; // DeepSeek MLA
            if (hsk == 320 && hsv != 256) continue; // Mistral4 MLA

            for (bool mask : { true, false } ) {
                for (bool sinks : { true, false } ) {
                    for (float max_bias : { 0.0f, 8.0f }) {
                        if (!mask && max_bias > 0.0f) continue;
                        for (float logit_softcap : {0.0f, 10.0f}) {
                            if (hsk != 128 && logit_softcap != 0.0f) continue;
                            for (int nh : { 1, 4 }) {
                                if (nh == 1 && hsk != 320 && hsk != 576) continue;
                                for (int nr3 : { 1, 3, }) {
                                    if (hsk > 64 && nr3 > 1) continue; // skip broadcast for large head sizes
                                    for (int nr2 : { 1, 2, 3, 4, 8, 12, 16, 20, 32 }) {
                                        if ((nr2 == 2 || nr2 == 3) && hsk != 576) continue; // MLA with a GQA ratio below 4
                                        if (nr2 ==  8 && hsk != 192 && (nh != 1 || hsk != 576)) continue; // LongCat MLA under -sm tensor
                                        if (nr2 == 12 && hsk != 128) continue;
                                        if (nr2 == 16 && hsk != 192) continue;
                                        if (nr2 == 20 && (nh != 1 || hsk != 576)) continue;
                                        if (nr2 == 32 && (nh != 1 || (hsk != 320 && hsk != 576))) continue; // Mistral4, LongCat MLA
                                        //for (int kv : { 1, 17, 31, 33, 61, 113, 65, 127, 129, 130, 255, 260, 371, 380, 407, 512, 1024, }) {
                                        for (int kv : { 113, 512, 1024, }) {
                                            if (nr2 != 1 && kv != 512) continue;
                                            for (int nb : { 1, 3, 32, 75, }) {
                                                for (ggml_prec prec : {GGML_PREC_F32, GGML_PREC_BF16, GGML_PREC_UNDEFINED}) {
                                                    if (hsk != 128 && prec != GGML_PREC_F32) continue;
                                                    for (ggml_type type_KV : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                                                        if (type_KV != GGML_TYPE_F16 && hsk != 64 && hsk != 72) continue;
                                                        // DeepSeek MLA: the V cache is a sub-view of the K cache
                                                        const bool v_is_view_of_k = hsk == 576;
                                                        test_cases.emplace_back(new test_flash_attn_ext(
                                                                    hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 1, 2, 3}, true, v_is_view_of_k));
                                                        // run fewer test cases permuted
                                                        if (mask == true && max_bias == 0.0f && logit_softcap == 0 && kv == 512) {
                                                            test_cases.emplace_back(new test_flash_attn_ext(
                                                                        hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 2, 1, 3}, true, v_is_view_of_k));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Small head sizes can need fewer threads than the default scalar Vulkan workgroup.
    for (int h : {8, 16}) {
        for (int nb : {1, 5}) {
            test_cases.emplace_back(new test_flash_attn_ext(h, h, 4, {2, 1}, 128, nb));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext_q8_signed_values());

    // asymmetric head_dim (hsk != hsv) with one or both sides not 64-aligned
    test_cases.emplace_back(new test_flash_attn_ext(72, 64, 4, {1, 1}, 256, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 72, 4, {1, 1}, 256, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 113, 75, true, true, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 17, 75, false, false, 0, 1.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 113, 75, false, false, 0, 1.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));

    // unmasked attention with many queries (vision towers), enough blocks for the CUDA Volta no-mask kernel
    for (int hs : { 64, 72, 128 }) {
        for (int kv : { 113, 1024 }) {
            for (std::array<int64_t, 2> nr23 : { std::array<int64_t, 2>{1, 1}, {4, 1}, {1, 2} }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 32, nr23, kv, 300, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 32, {1, 1}, 512, 512, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
    }

    // mixed quant and Q1_0 test cases
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 256, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {1, 1}, 128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 256, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, {1, 1}, 256, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0));
    // prefill over a quantized cache in the cache layout, long enough that coopmat2 converts it to f16 first
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, {0, 2, 1, 3}, false));
    // FP8 cache, dense cache layout, long prefill over the dequant-KV path
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 2, 1, 3}, false));

    // F16 decode in the cache layout: 4 to 32 query heads per KV head, sinks, no mask, 2 sequences
    for (int nr2 : { 4, 12, 16, 32, }) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 32 / nr2, {nr2, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {5, 1}, 2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, 8192, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, 8192, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 2}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    for (int hs : {32, 64, 96, 128, 192, 256, 512}) {
        for (ggml_type type_K : {GGML_TYPE_F16, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, type_K, GGML_TYPE_F8_E4M3));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext( 96,  64, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128,  96, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    // cache layout with an odd head count, K/V rows aligned to 16 but not 32 bytes
    test_cases.emplace_back(new test_flash_attn_ext( 48,  48, 3, {1, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(144, 144, 3, {1, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 2, 1, 3}, false));

    // bidirectional (unmasked) square self-attention (n_q == n_kv > 1, mask == nullptr)
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 4, {1, 1}, 64, 64, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 64, 64, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // q8_0 KV cases: decode and prompt batches, KV pad, permuted KV, feature flags, and long context
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 2},  1025,   1, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1025,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 16384,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    // F16 KV cases: staged single-token decode at G >= 6, dense mask at 2 KV heads, unstaged single token above 16 heads per KV head
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {17, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // Dense Q8 KV pre-dequantization: both query thresholds and a partial final tile.
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 4096, 1024, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 8192,  512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 8193,  513, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    // Grouped decode uses Q's head stride, which is not eight-element aligned here.
    for (int nb : {1, 3}) {
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {2, 1}, 512, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false, false, 0, 4));
        }
    }

    // q4_0 and q8_0 KV in the tile kernel: 256 at 32 Q columns per block (nbatch_K 64), and large heads under the 64 column cap
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 8, 1}, 512, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 2, { 8, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 4, 1}, 512, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, { 4, 1}, 512, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, true));

    // MLA shape: the V cache is a sub-view of the K cache, with quantized KV
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1},  113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1},  129,  75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // Quantized and asymmetric KV tiled prefill (nb >= 64)
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F16,  GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F16,  GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(256, 128, 2, {4, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 1024,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 4096,  24, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {8, 1}, 4096,  24, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false));

    // one token of the MLA shape with 8 Q heads on the latent, V a view of K, F16 cache (LongCat-Next per device under
    //     -sm tensor; the Volta tensor-core kernel): a few tiles to a deep cache, two K/V heads and two sequences, large
    //     scores (the online softmax rescales), and masks with a masked tail, a hole, with and without the graph's ranges
    for (int64_t kv : {256, 1024, 4096, 16384, 32768, 65536, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, {8, 2}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(576, 512, 1, {8, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    for (int64_t offset : { 30000, 7001, 0 }) {
        for (bool ranges : { false, true }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(576, 512, 1, {8, 1}, 32768, 1, 20000, offset, GGML_TYPE_F16, ranges, 0, true));
        }
    }
    // the same kernel on a q8_0 cache
    for (int64_t kv : {256, 4096, 32768, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, {8, 2}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(576, 512, 1, {8, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    for (bool ranges : { false, true }) {
        test_cases.emplace_back(new test_flash_attn_ext_window(576, 512, 1, {8, 1}, 32768, 1, 20000, 7001, GGML_TYPE_Q8_0, ranges, 0, true));
    }
    // and with 16 Q heads and an attention sink per head (Hy4.1 per device under -sm tensor)
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (int gqa : { 8, 16 }) {
            for (bool sinks : { false, true }) {
                for (int64_t kv : { 256, 1024, 8192 }) {
                    if (gqa == 8 && !sinks) continue; // above
                    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {gqa, 1}, kv, 1, true, sinks, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, true));
                }
            }
            test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, {gqa, 2}, 2048, 1, true, true, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, true));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(576, 512, 1, {16, 1}, 1024, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    for (int64_t offset : { 900, 301, 0 }) {
        for (int32_t n_visible_max : { 0, 512 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(576, 512, 1, {16, 1}, 1024, 1, 512, offset, GGML_TYPE_F16, true, n_visible_max, true, true));
        }
    }
    // with the ranges, which let the blocks merge their shares: a tile each, several tiles each, two K/V heads
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (int64_t kv : { 256, 2048, 16384 }) {
            for (int gqa : { 8, 16 }) {
                test_cases.emplace_back(new test_flash_attn_ext_window(576, 512, 1, {gqa, 1}, kv, 1, kv, 0, type_KV, true, 0, true, true));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_window(576, 512, 2, {8, 1}, 2048, 1, 1500, 700, type_KV, true, 0, true, true));
    }

    // sliding window in a ring cache (gemma-4 SWA: D 256, gqa 2; muse-glimmer SWA: D 128, gqa 16): the vec and tile
    //     kernels skip the masked hole - window at the top, in the middle at an unaligned offset, wrapped, at 0
    for (int64_t offset : { 15360, 7001, 16000, 0 }) {
        for (int64_t nb : { 1, 3 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, nb, 1024, offset));
            test_cases.emplace_back(new test_flash_attn_ext_window(128, 128, 1, {16, 1}, 16384, nb, 2048, offset));
        }
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 1024, offset, GGML_TYPE_Q8_0));
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 2}, 16384, 1, 1024, offset));
        // the same with the ranges of the mask rows from the graph, with and without the window bound
        for (int32_t n_visible_max : { 0, 1024 }) {
            for (int64_t nb : { 1, 3 }) {
                test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, nb, 1024, offset, GGML_TYPE_F16, true, n_visible_max));
                test_cases.emplace_back(new test_flash_attn_ext_window(128, 128, 1, {16, 1}, 16384, nb, 2048, offset, GGML_TYPE_F16, true, n_visible_max ? 2048 : 0));
            }
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 1024, offset, GGML_TYPE_Q8_0, true, n_visible_max));
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 2}, 16384, 1, 1024, offset, GGML_TYPE_F16, true, n_visible_max));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 8192, 64, 1024, 6000));
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 8192, 64, 1024, 6000, GGML_TYPE_F16, true, 1024));
    // Volta prefill kernel (fattn-volta-prefill.cuh): head sizes 128 and 256, GQA groups 2-16, at least one block of 128
    //     rows per SM (80 on a V100). Random masks with 0 and -inf blocks (unmasked, skipped and masked tiles), padded
    //     rows, two sequences, Q/K/V in the cache layout, large logits, a ring window with and without the KV ranges
    for (int64_t kv : {1024, 2048}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, { 6, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, { 4, 1}, 1024, 650, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 8, 1}, 1024, 700, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 8, { 2, 1}, 1024, 700, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {16, 1}, 1024, 700, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 6, 2}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, { 6, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256, 4, { 6, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (bool ranges : { false, true }) {
        for (int64_t offset : { 0, 7001 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 6, 1}, 8192, 512, 1024, offset, GGML_TYPE_F16, ranges, ranges ? 1024 : 0));
        }
    }
    for (bool ranges : { false, true }) {
        test_cases.emplace_back(new test_flash_attn_ext_causal(256, 4, { 6, 1}, 2048, 512, ranges));
        test_cases.emplace_back(new test_flash_attn_ext_causal(256, 1, { 6, 1}, 4096, 2048, ranges));
        test_cases.emplace_back(new test_flash_attn_ext_causal(256, 4, { 2, 1}, 4096, 2048, ranges, 1024));
        test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, { 8, 1}, 4096, 2048, ranges));
        test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, { 8, 1}, 4096, 2048, ranges, 2048));
    }
    // Volta verify kernel (fattn-volta-verify.cuh): 2-8 tokens, head size 256, 6 Q heads per K/V head, keys x tokens >= 12288.
    //     Random masks with 0 and -inf blocks, one and two K/V heads, two sequences, Q in the cache layout, large logits,
    //     a ring window (end of the keys before the cache end) and a causal mask, with and without the KV ranges
    for (int64_t nb : {2, 5, 8}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 6, 1}, 4096, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 6, 1}, 12288, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 6, 1}, 4096, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 6, 2}, 4096, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // as many K/V heads as SMs on a V100: one block per K/V head, which writes the output itself
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 80, { 6, 1}, 4096, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 6, 1}, 8192, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256, 1, { 6, 1}, 4096, 6, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (bool ranges : { false, true }) {
        for (int64_t offset : { 0, 7001 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 1, { 6, 1}, 8192, 5, 1500, offset, GGML_TYPE_F16, ranges, ranges ? 1500 : 0));
        }
        test_cases.emplace_back(new test_flash_attn_ext_causal(256, 1, { 6, 1}, 8192, 5, ranges));
        test_cases.emplace_back(new test_flash_attn_ext_causal(256, 1, { 6, 2}, 4096, 7, ranges));
    }
    // Volta verify kernel at head size 512 (fattn-volta-verify512.cuh): 2-6 tokens, 8 Q heads per K/V head.
    //     The same set as above, plus V a view of K and a deep cache (several tiles per block)
    for (int64_t nb : {2, 3, 6}) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 12288, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 4096, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 2}, 4096, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 80, { 8, 1}, 4096, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192, 6, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 32768, 6, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(512, 512, 1, { 8, 1}, 4096, 6, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (bool ranges : { false, true }) {
        for (int64_t offset : { 0, 7001 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(512, 512, 1, { 8, 1}, 8192, 5, 1500, offset, GGML_TYPE_F16, ranges, ranges ? 1500 : 0));
        }
        test_cases.emplace_back(new test_flash_attn_ext_causal(512, 1, { 8, 1}, 8192, 6, ranges));
        test_cases.emplace_back(new test_flash_attn_ext_causal(512, 1, { 8, 2}, 4096, 5, ranges));
    }
    // Volta verify kernel at head size 128 (fattn-volta-verify128.cuh): 2-4 and 5-8 tokens, 8 Q heads per K/V head. The same
    //     set again, plus a window below the end of the keys and one around it, whose tiles the splits skip
    for (int64_t nb : {2, 3, 4, 5, 8}) {
        for (int64_t kv : {1024, 8192, 12288}) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, { 8, 1}, 4096, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 2}, 4096, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 80, { 8, 1}, 4096, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 8192, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 8192, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128, 1, { 8, 1}, 4096, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (int64_t nb : {4, 7}) {
        for (bool ranges : { false, true }) {
            for (int64_t offset : { 0, 3300, 7001 }) {
                test_cases.emplace_back(new test_flash_attn_ext_window(128, 128, 1, { 8, 1}, 8192, nb, 2048, offset, GGML_TYPE_F16, ranges, ranges ? 2048 : 0));
            }
            test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, { 8, 1}, 8192, nb, ranges));
            test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, { 8, 1}, 10240, nb, ranges, 2048));
            test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, { 8, 2}, 4096, nb, ranges));
        }
    }
    // head size 128 at each group size
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, { 8, 1}, 1024, 700, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, { 6, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, { 4, 1}, 1024, 650, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, { 2, 1}, 1024, 700, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {16, 1}, 1024, 700, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, { 8, 2}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128, 2, { 8, 1}, 1024, 700, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // a window narrower than one chunk and a bound that undercounts it: the split shrinks, the kernels still walk all
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 100, 9000, GGML_TYPE_F16, true, 100));
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 4000, 14000, GGML_TYPE_F16, true, 64));
    // prefill shapes (MMA): the tiles of the ranges skip the hole, with stream-k at few tiles and whole tiles at many
    for (int64_t offset : { 7001, 15000 }) {
        for (int64_t nb : { 32, 64, 256 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, nb, 1024, offset, GGML_TYPE_F16, true, 1024));
        }
        test_cases.emplace_back(new test_flash_attn_ext_window(128, 128, 1, {16, 1}, 16384, 64, 2048, offset, GGML_TYPE_F16, true, 2048));
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 64, 1024, offset, GGML_TYPE_Q8_0, true, 1024));
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 2}, 16384, 64, 1024, offset, GGML_TYPE_F16, true, 1024));
    }
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 8192, 512, 1024, 3000, GGML_TYPE_F16, true, 1024));

    // Sparse mask hint: supported decode/prefill layouts and dense fallbacks.
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 2}, 4096, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  768));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 2}, 4096, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   768));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2304));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 4, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // flash attention over a list of K/V rows per slice (unified KV cache)
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 257, 3, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 1, 4096, 256, 1, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 8, 4, 4096, 1024, 64, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 8, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(96, 2, 1, 1000, 512, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 256, 2, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 257, 3, 2, GGML_TYPE_F8_E4M3, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_F8_E4M3, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 2, 1000, 256, 64, 2, GGML_TYPE_F8_E4M3));
    for (int64_t nb : {1, 3, 8, 64, 512}) {
        for (int64_t n_slices : {1, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 4096, 1024, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 8, 4, 4096, 512,  nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256,  nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q4_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q5_1));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q5_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q4_1));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_IQ4_NL));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 8, 4096, 1024, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 8, 2, 4096, 1280, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 8, 4096, 1024, nb, n_slices, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 8, 2, 8192, 1280, nb, n_slices, GGML_TYPE_Q8_0));
        }
    }
    // 8-row lists shorter than the cache but long enough for the mask opt
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8192, 4608, 8, 4));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 8192, 4608, 8, 4, GGML_TYPE_Q8_0));
    // later queries need K/V blocks that the first ones mask out
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(40, 2, 2, 8192, 4608, 8, 4, GGML_TYPE_F16, false, false, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8192, 4608, 8, 4, GGML_TYPE_F16, false, false, true));
    // decode: one token per slice, non-f16 K/V take the vec kernel
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int64_t n_slices : {1, 3, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 12, 8192, 2304, 1, n_slices, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 4, 5000, 512, 2, n_slices, type_KV));
        }
    }
    // QSA prefill: a few tokens per slice over their group's cells
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t nb : {2, 7, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 12, 32768, nb*2304, nb, 4, type_KV));
        }
    }
    // many lists over a short quantized cache (f16 copy of the whole cache)
    for (ggml_type type_KV : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int64_t nb : {1, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 3000, 2304, nb, 16, type_KV));
        }
    }

    // page-sparse decode: one mask per q head, pages shared by the group or not
    for (int64_t gqa : {1, 3, 4}) {
        for (int64_t kv : {4096, 32768}) {
            for (int64_t n_pages : {7, 32}) {
                for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                    for (bool shared : {true, false}) {
                        for (bool list : {false, true}) {
                            test_cases.emplace_back(new test_flash_attn_ext_pages(128, 8, gqa, kv, n_pages, type_KV, shared, list));
                        }
                    }
                }
            }
        }
    }
    // a few tokens that share the pages of the first one (a token with its drafts), also the MiniCPM-o shape (D 256, 2 KV heads)
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t nq : {2, 3, 8}) {
            for (int64_t kv : {4096, 32768}) {
                test_cases.emplace_back(new test_flash_attn_ext_pages(128, 8, 4, kv, 32, type_KV, true, true, nq));
                test_cases.emplace_back(new test_flash_attn_ext_pages(256, 2, 4, kv, 32, type_KV, true, true, nq));
            }
        }
    }

    // flash attention with an indexed bias (Inkling 2 relative-position bias)
    for (bool kv_rows : {false, true}) {
        for (int64_t nb : {1, 7, 65}) {
            for (int64_t n_stream : {1, 2}) {
                test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, n_stream, 17, kv_rows));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2, 3, 768,  7, 2,   17, kv_rows, false));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 8, 3, 512, 65, 1, 1025, kv_rows));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 1, 1, 17, kv_rows, true, GGML_TYPE_F8_E4M3));
        for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 1, 1, 17, kv_rows, true, type));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 7, 2, 17, kv_rows, true, type));
        }
        // q4_0 KV with a partial last KV tile (700 is not a multiple of nbatch_fa 64)
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 700, 7, 2, 17, kv_rows, true, GGML_TYPE_Q4_0));
        for (int64_t nb : {1, 7}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 700, nb, 2, 17, kv_rows));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, kv_rows, true,  GGML_TYPE_F16, 10.0f));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, kv_rows, false, GGML_TYPE_F16, 0.0f, true));
        }
    }
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
        for (int64_t nb : {1, 4, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 2048, nb, 2, 33, false, true, type, 0.0f, false, true));
        }
    }
    for (int64_t nb : {1, 4}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 4096, nb, 2, 33, false, true, GGML_TYPE_F16, 0.0f, false, false, 512));
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(256, 2, 3, 768, 65, 2, 17));
    for (int64_t hs : {128, 256}) {
        for (int64_t nb : {1, 7, 65}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(hs, 2, 3, 1000, nb, 2, 17));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 8, 3, 1100, 256, 2, 33, false, true, GGML_TYPE_F16, 0.0f, false, true));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 1100,   7, 2, 33, false, true, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(72, 2, 3, 545, 65, 1, 17, false, true, GGML_TYPE_F16, 10.0f, true));
    // the CUDA mma kernel is used from 64 columns on NVIDIA and from 9 or 17 columns on AMD, grouped Q heads count as columns
    for (int64_t nb : {12, 20, 64}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 4, 768, nb, 2, 17));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2, 2, 768, nb, 2, 17, false, false));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, false, true, GGML_TYPE_F16, 10.0f));
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 1000, 65, 2, 17, false, true, GGML_TYPE_F16, 10.0f, true));
    // on Turing and newer GQA 12 uses MMA tiles of 8 Q heads and pads the second group, 4 queries stay on the tile kernel
    for (int64_t nb : {4, 65}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 1, 12, 768, nb, 2, 17));
    }
    // at the 64 column MMA cutoff on Turing and newer: GQA 2 in groups of 2 (also with a fully masked query), GQA 3 pads 1 of 4 Q heads, GQA 12 pads the second group of 8
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2,  2, 768, 32, 2, 17));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2,  2, 768, 32, 2, 17, false, true, GGML_TYPE_F16, 10.0f, true));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2,  3, 768, 16, 2, 17));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 1, 12, 768,  8, 2, 17));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 1, 12, 768,  8, 2, 17, false, true, GGML_TYPE_F16, 10.0f));

    // Head and KV tails in non-causal vision attention.
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 64, 65, false, false));
    test_cases.emplace_back(new test_flash_attn_ext(80, 80, 4, {1, 1}, 65, 65, false, false));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 65, 65, false, false));

    // Sliding windows without the sparse hint: circular cache slots, empty splits, and partial blocks.
    for (int64_t gqa : {1, 6}) {
        for (int64_t nb : {1, 4}) {
            for (int64_t shift : {0, 129}) {
                test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, nb, 512, shift));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2573, 4,  512, 29));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2573, 4,    1));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 1,    0));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4,    0));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4, 2560));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4,  512, 129, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext_swa(2, 6, 2048, 8, 512, 129));

    // sparse mask with large batch size
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,  2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // sparse mask on the Volta 4-query union tile, which engages from 3*4*n_kv_max keys: batch sizes that
    //   are not a multiple of 4 make the last tile wrap, batch 1 is the one kernel selection sends to the
    //   tile kernel unless the cache is deep enough, and the kv 16384 case runs the widest union rows
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192,  5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192,  7, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192, 66, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 16384, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 1024));
    // one token of 8 q heads on 1 kv head with head 512 deep in the cache (Gemma 4 global layers, V a view of K): the
    //   second tile config row on Volta, see GGML_CUDA_FATTN_TILE_CFG_DEEP
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 53248, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 49408, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false));
    // the same tile for 6 q heads on 1 kv head (Qwen QSA split across 4 devices), padded to 8 heads
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (int nb : { 5, 64, 66 }) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 6, 1}, nb <= 8 ? 16384 : 8192, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, false, 512));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 6, 1}, 32768, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2051));
    // the same tile at head size 128 for 16 q heads on 1 kv head (MiniMax-M3 MSA prefill): one kv group per device, or
    //   all 4 groups on ne[3]
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (int nb : { 5, 64, 66 }) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {16, 1}, 8192, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, false, 512));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {16, 4}, 8192, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {16, 1}, 32768, 256, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    // the 32-column tile for the 576/512 MLA shape with V a view of K (Mistral-Large-4, DeepSeek-V3.2: 16 q heads on 1 kv
    //   head per device) is 2 queries of 16 heads and engages from max(4096, 2*n_kv_max) keys: odd batch sizes make the
    //   last tile wrap, drifting picks share most of them between consecutive queries as the indexer's top-k do
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (int nb : { 2, 3, 7, 64, 67 }) {
            test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 8192, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, true, 512));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 2}, 8192, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true, 512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 8192, 66, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, true, 512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 32768, 66, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true, 2048));
    test_cases.emplace_back(new test_flash_attn_ext_sparse_drift(576, 512, 1, {16, 1}, 16384, 67, 512, 0.25f, GGML_TYPE_Q8_0, true));
    // picked blocks: the unions are far below the n_kv_max bound, with large Q values the softmax rescales between blocks
    test_cases.emplace_back(new test_flash_attn_ext_sparse_blocks(576, 512, 1, {16, 1}, 32768, 66, 16, 128, GGML_TYPE_Q8_0, 20.0f, true));
    test_cases.emplace_back(new test_flash_attn_ext_sparse_blocks(128, 128, 1, {16, 1}, 32768, 256, 128, 16));
    test_cases.emplace_back(new test_flash_attn_ext_sparse_blocks(128, 128, 1, {16, 4}, 16384,  64, 128, 16));
    test_cases.emplace_back(new test_flash_attn_ext_sparse_blocks(128, 128, 1, {16, 1}, 32768,  66, 128, 16, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext_sparse_blocks(128, 128, 1, {16, 1}, 32768, 256, 128, 16, GGML_TYPE_F16, 20.0f));
    test_cases.emplace_back(new test_flash_attn_ext_sparse_blocks(256, 256, 1, { 6, 1}, 32768, 256, 128, 16, GGML_TYPE_F16, 20.0f));
    test_cases.emplace_back(new test_flash_attn_ext_sparse_blocks(512, 512, 1, { 8, 1}, 32768,  64, 128,  4, GGML_TYPE_F16, 20.0f));

    // sparse attn (qwen4 shape - gqa 12)
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {12, 2}, 8192, 67, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // sparse mask + quantized cache
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    // sparse mask + quantized cache at the shapes of the sparse MMA kernel
    for (ggml_type type_KV : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (int nb : { 5, 64 }) {
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 8192, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, false, 512));
            test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, true,  512));
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 1, 2, 3}, true, false, 512));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, true,  512));

    // Qwen QSA: 256/256, gqa 12, budget 2048.
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    // quantized cache, deep enough to take the sparse path
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 2048));
    // single head with quantized K (MMQ on Vulkan)
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 1, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 1, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, {0, 1, 2, 3}, true, false, 512));
    // KV not a multiple of the compaction workgroup size.
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 5003, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // Long-context sparse attention selection: sparse tiles and dense fallbacks.
    test_cases.emplace_back(new test_flash_attn_ext( 72,  72, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext( 80,  80, 2, {12, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 2, {32, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  256));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 2, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 2, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {64, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {16, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {32, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 2},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  256));

    // GCN sparse attention with independent masks for multiple query tokens.
    for (int64_t nq : {2, 4, 8, 9, 16}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 16384, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    }
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 32768,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 2}, 16384,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // Sparse gather: native block sizes, padded slots, and head/batch strides.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 1, 2, 3}, true, false, 257));
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, {0, 2, 1, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F32, {0, 1, 2, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 257));

    // more V-is-sub-view-of-K cases: other head shapes, and full views with equal head sizes
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {8, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1},  512, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(64,  64,  4, {1, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // large-KV F16 cases (Qwen3.6-27B geometry and a llama-class control): the upstream matrix
    // stops at kv=1024, blind to long-context FA bugs (e.g. the oneDNN SDPA ordering race on BMG).
    for (int64_t kv : { 4096, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // one mask shared by every Q sequence
    for (int64_t nb : { 1, 32 }) {
        test_cases.emplace_back(new test_flash_attn_ext_mask_shared(128, 128, 4, {1, 4}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // mask broadcast over Q heads and batches
    for (bool sinks : { false, true }) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            test_cases.emplace_back(new test_flash_attn_ext_mask_bcast(128, 128, 4, {8, 4}, 1024, 32, true, sinks, 0, 0, GGML_PREC_F32, type, type));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},   512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},  4096,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},  4096,  16, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1},  4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {4, 1},  4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // GQA with 2-8 query tokens (speculative decoding verify); Vulkan puts several tokens in one GQA row tile
    for (int nr2 : { 2, 3, 4, 5, 8 }) {
        for (int nb : { 5, 8 }) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {nr2, 1}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }
    // folded tiles without a mask, with ALiBi, with sinks
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 4, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 4, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {3, 1}, 4096, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // many KV heads: split_k is 0 or 1 on small GPUs, so folded rows take the direct store
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 80, {4, 1}, 512, 8, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // Folded CM2 rows: large GQA groups, padded masks, permuted Q, and padded head dimensions.
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {16, 1}, 4096, 5, true, true, 8.0f, 10.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 64, {16, 1}, 512, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(72, 64, 4, {3, 1}, 113, 7, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 2}, 4096, 5, true, false, 0, 0, GGML_PREC_UNDEFINED, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 4096, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, { 3, 1},  512,  32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // GQA with more query tokens than tile rows still uses split_k; one KV head so devices with few cores split too
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {4, 1}, 1024, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // dense-allocated (non-view) quant K/V at batch >= 64, in cache and native layouts
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    // q8_0 K/V prefill on the dequant scratch: head sizes, gqa, unaligned kv and query tails, sinks
    for (int hs : { 64, 128, 256 }) {
        for (int nr2 : { 1, 4 }) {
            for (int kv : { 512, 1057 }) {
                for (int nb : { 64, 300 }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 1057, 128, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, {8, 1}, 1024, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    // quantized K/V decode: gqa above 16 and 32, batch 8, unaligned kv tail with gqa, mixed K/V types, sinks
    for (int hs : { 128, 256 }) {
        for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
            for (int nr2 : { 4, 24, 48 }) {
                for (int nb : { 1, 8 }) {
                    for (int kv : { 300, 1057 }) {
                        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, t, t, {0, 2, 1, 3}));
                    }
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 1057, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));

    // dense quant K/V at batch >= 64 for the remaining dequant+transpose types: prefill, the model-shaped 256/256 shape, and mixed pairs with different block layouts
    for (ggml_type type_KV : {GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL}) {
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 1024, 320, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(96, 96, 8, {4, 1}, 512, 256, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {8, 1}, 512, 259, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 512, 288, true, false, 0, 30.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 1024, 320, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {8, 1}, 512, 259, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, false));

    // FLASH_ATTN_EXT MMA: non-pow2 head size and MLA K/V view.
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 8, {8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    // FLASH_ATTN_EXT decode with more q heads per kv head than one workgroup's rows (MLA with 128 heads; large GQA)
    for (int kv : { 113, 512, 4096 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {64, 1}, kv, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, kv, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {128, 1}, kv, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {48, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 1, {64, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {40, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    }

    test_cases.emplace_back(new test_flash_attn_ext(576, 64, 1, {32, 1}, 1024, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, false));

    // FLASH_ATTN_EXT MMA, swizzled K/V tiles, power-of-two stride: nbatch_K2 = 32, 64, 128, 256.
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 8, {8, 1}, 4096,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 4096,  8, true,  true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, 1024, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, {2, 1}, 1024,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // BF16 K/V for the other head sizes of the Metal tensor API kernel
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {12, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, { 8, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, { 4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 4, { 4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, true, true));

    // FLASH_ATTN_EXT: per-head mask (mask->ne[2] > 1) with sinks
    for (int hs : {64, 80, 128, 256}) {
        for (int nq : {1, 3, 35}) {
            for (int mh : {2, 8}) {
                for (ggml_type tv : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {4, 2}, 512, nq, true, true, 0, 0, GGML_PREC_F32,
                        GGML_TYPE_F16, tv, {0, 2, 1, 3}, true, false, 0, 0, mh));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {4, 1}, 512, 1024, true, true, 0, 0, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 4));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {4, 1}, 512, 3, true, true, 8, 10, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 4));

    // FLASH_ATTN_EXT: large logits
    test_cases.emplace_back(new test_flash_attn_ext_large_logits( 64,  64, 16, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  8, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 10.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    // lightning_indexer
    for (int kv : { 256 }) {
        for (int bs : { 1, 512 }) {
            for (int nh : { 4, 16, 32, 64 }) {
                for (auto [ns, nm] : { std::pair{1, 1}, std::pair{4, 4}, std::pair{4, 1} }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, nm, type_K));
                    }
                }
            }
        }
    }

    for (int kv : { 1, 7, 8, 63, 64, 65 }) {
        for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0}) {
            test_cases.emplace_back(new test_lightning_indexer(128, 64, kv, 32, 4, 1, type_K));
        }
    }

    // the qwen4exp QSA indexer: 4 heads, no wmma/vec instantiation, so the cuBLAS path at any batch size
    for (int bs : { 1, 8, 256 }) {
        for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            test_cases.emplace_back(new test_lightning_indexer(128, 4, 4096, bs, 1, 1, type_K));
        }
    }

    // Token and key tails of the vector (batch < 8) and XMX indexer kernels; 129 tokens span two work-groups.
    for (int kv : { 255, 4097 }) {
        for (int bs : { 1, 7, 8, 33, 129 }) {
            for (int ns : { 1, 2 }) {
                test_cases.emplace_back(new test_lightning_indexer(128, 4, kv, bs, ns, ns, GGML_TYPE_F32));
            }
        }
    }
    for (ggml_type type_K : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 1000, 33, 2, 1, type_K));
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 4097, 33, 1, 1, type_K));
    }

    // Aligned strided views use the fast kernels; unaligned views use the fallback.
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 1, 2, 1, GGML_TYPE_F32, 16));
    for (ggml_type type_K : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 33, 2, 1, type_K, 16));
    }
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 33, 2, 1, GGML_TYPE_F32, 1));
    // more tokens than one chunk of the GEMM path takes
    test_cases.emplace_back(new test_lightning_indexer(128, 16, 7168, 128, 1, 1, GGML_TYPE_F32));
    test_cases.emplace_back(new test_lightning_indexer(128, 16, 7168, 70, 2, 2, GGML_TYPE_F16));


    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_page_top_k(type));
        test_cases.emplace_back(new test_page_top_k(type, 128, 8, 4, 2048, 430, 3));
        test_cases.emplace_back(new test_page_top_k(type, 64, 2, 16, 1001, 1, 0));
        test_cases.emplace_back(new test_page_top_k(type, 256, 1, 1, 777, 777, 5));
        test_cases.emplace_back(new test_page_top_k(type, 128, 4, 8, 4096, 4000, 200));
        test_cases.emplace_back(new test_page_top_k(type, 128, 2, 6, 8192, 2000, 1));
        test_cases.emplace_back(new test_page_top_k(type, 96, 3, 2, 37, 10, 30));
        // groups larger than one pass of the score kernel, MQA, group scores in global memory, wide heads
        test_cases.emplace_back(new test_page_top_k(type, 128, 2, 24, 2048, 430, 3));
        test_cases.emplace_back(new test_page_top_k(type, 128, 1, 64, 1500, 300, 2));
        test_cases.emplace_back(new test_page_top_k(type, 128, 2, 8, 12000, 3000, 4));
        test_cases.emplace_back(new test_page_top_k(type, 64, 1, 40, 10300, 100, 1));
        test_cases.emplace_back(new test_page_top_k(type, 512, 2, 4, 1024, 200, 3));
        // the -1e30 mask of llama-graph, including more picks than unmasked pages
        test_cases.emplace_back(new test_page_top_k(type, 128, 4, 8, 2048, 430, 3, -1e30f));
        test_cases.emplace_back(new test_page_top_k(type, 128, 2, 4, 256, 250, 20, -1e30f));
        // the page statistics refresh of decode (two pages, one repeated as llama-graph pads) and of a batch
        for (ggml_type type_k : {GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_page_stats(type_k, type, 128, 4, 64, {62, 63}));
            test_cases.emplace_back(new test_page_stats(type_k, type, 128, 8, 64, {63, 63}));
            test_cases.emplace_back(new test_page_stats(type_k, type, 64, 2, 40, {0, 7, 8, 9, 39, 39}));
            test_cases.emplace_back(new test_page_stats(type_k, type, 256, 1, 16, {3}));
        }
        // chunk lists for flash attention: the MoE and 8B shapes, odd page counts, global group scores, MQA
        test_cases.emplace_back(new test_page_top_k(type, 128, 4, 8, 2048, 430, 3, -1e30f, true));
        test_cases.emplace_back(new test_page_top_k(type, 128, 8, 4, 1980, 430, 3, -1e30f, true));
        test_cases.emplace_back(new test_page_top_k(type, 128, 4, 8, 2036, 2000, 3, -1e30f, true));
        test_cases.emplace_back(new test_page_top_k(type, 128, 2, 8, 12000, 3000, 4, -INFINITY, true));
        test_cases.emplace_back(new test_page_top_k(type, 64, 1, 40, 41, 1, 3, -INFINITY, true));
        // mv score: picks and chunk lists, the Ornith shape (D 256, 2 KV heads of 8) at 128k, groups over one pass, MQA
        test_cases.emplace_back(new test_page_top_k(type, 128, 4, 8, 2048, 430, 3, -1e30f, false, true));
        test_cases.emplace_back(new test_page_top_k(type, 256, 2, 8, 2048, 127, 3, -1e30f, false, true));
        test_cases.emplace_back(new test_page_top_k(type, 256, 2, 8, 2048, 127, 3, -1e30f, true, true));
        test_cases.emplace_back(new test_page_top_k(type, 128, 2, 24, 2048, 430, 3, -1e30f, true, true));
        test_cases.emplace_back(new test_page_top_k(type, 128, 2, 8, 12000, 3000, 4, -INFINITY, true, true));
        // lists kept from the pick before
        test_cases.emplace_back(new test_page_top_k(type, 256, 2, 8, 2048, 64, 3, -1e30f, true, true, true));
        test_cases.emplace_back(new test_page_top_k(type, 256, 1, 4, 1500, 64, 3, -1e30f, true, true, true));
        test_cases.emplace_back(new test_page_top_k(type, 128, 4, 8, 2048, 700, 3, -1e30f, true, false, true));
        test_cases.emplace_back(new test_page_top_k(type, 64, 1, 40, 41, 1, 3, -INFINITY, true, true));
    }

    // MLA up-projection: LongCat-Next's keys (with the rope part) and values at 8 heads a device, an odd shape
    test_cases.emplace_back(new test_mla_up(512, 128, 8, 256, 64));
    test_cases.emplace_back(new test_mla_up(512, 128, 8, 1000, 0));
    test_cases.emplace_back(new test_mla_up(64, 32, 3, 77, 16));
    test_cases.emplace_back(new test_mla_up(512, 128, 8, 256, 64, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_mla_up(512, 192, 8, 1000, 0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_mla_up(64, 32, 3, 77, 32, GGML_TYPE_Q8_0));

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        test_cases.emplace_back(new test_kq_mask(type, 512, 64, 1));
        for (ggml_type type_mask : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
            for (bool permuted : { true, false }) {
                for (bool with_sinks : { true, false }) {
                    test_cases.emplace_back(new test_rel_pos_mask(type, type_mask, 6, 64, 256, 16, 1, permuted, with_sinks));
                }
            }
            test_cases.emplace_back(new test_rel_pos_mask(type, type_mask, 6, 1024, 2048, 1, 1, false, true));  // one token
            test_cases.emplace_back(new test_rel_pos_mask(type, type_mask, 4, 100, 300, 70, 2, true, true));    // 2 streams
            test_cases.emplace_back(new test_rel_pos_mask(type, type_mask, 3, 64, 511, 65, 1, true, false));    // odd n_kv
            for (int64_t n_rel : { 8, 16, 32 }) {
                for (bool permuted : { false, true }) {
                    test_cases.emplace_back(new test_rel_pos_mask_factored(type, type_mask, n_rel, 6, 64, 256, 16, 1, permuted, true));
                }
            }
            test_cases.emplace_back(new test_rel_pos_mask_factored(type, type_mask, 16, 6, 1024, 2048, 1, 1, false, true)); // one token
            test_cases.emplace_back(new test_rel_pos_mask_factored(type, type_mask, 16, 4, 100, 300, 70, 2, true, true));   // 2 streams
            test_cases.emplace_back(new test_rel_pos_mask_factored(type, type_mask, 16, 3, 64, 511, 65, 1, true, false));   // odd n_kv
            test_cases.emplace_back(new test_rel_pos_mask_factored(type, type_mask, 12, 3, 64, 256, 8, 1, false, true));    // CPU only
        }
        test_cases.emplace_back(new test_kq_mask(type, 1000, 37, 2));
        test_cases.emplace_back(new test_kq_mask(type, 1000, 37, 2, GGML_KQ_MASK_SWA_STANDARD,  128));
        test_cases.emplace_back(new test_kq_mask(type, 777,  65, 1, GGML_KQ_MASK_SWA_CHUNKED,   64));
        test_cases.emplace_back(new test_kq_mask(type, 600,  16, 3, GGML_KQ_MASK_SWA_SYMMETRIC, 32));
        test_cases.emplace_back(new test_kq_mask_prefix(type, 512,   1, 1));
        test_cases.emplace_back(new test_kq_mask_prefix(type, 1000,  6, 1));
        test_cases.emplace_back(new test_kq_mask_prefix(type, 777,  16, 3, 8));
        test_cases.emplace_back(new test_kq_mask_prefix(type, 70000, 3, 1));
    }
    // the mask from the positions (ggml_flash_attn_ext_set_mask_pos) against the mask of ggml_kq_mask: the MMA and Volta
    //   prefill kernels read the positions, the others get the mask
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 32, 8,  1024, 512, 1, type_KV));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 32, 8,  1024, 512, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, true, false));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 32, 8,  2048, 256, 2, type_KV, GGML_KQ_MASK_SWA_NONE, 0, true, false)); // 2 streams, scan
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 32, 8,  2048, 1024, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, true, false)); // scan
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 32, 8,  1024, 333, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, false, true)); // shuffled
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(256, 32, 16, 1024, 256, 1, type_KV));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(256, 32, 16, 2048, 512, 1, type_KV, GGML_KQ_MASK_SWA_STANDARD, 300));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(256, 32, 16, 1024, 256, 2, type_KV, GGML_KQ_MASK_SWA_CHUNKED, 128, false, false));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(512, 32, 4,  1024, 256, 1, type_KV));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 16, 4,  1024, 128, 1, type_KV, GGML_KQ_MASK_SWA_SYMMETRIC, 64, false, true));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 32, 8,  1024,   4, 1, type_KV)); // small batches: the mask
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128, 32, 8,  1024,   1, 2, type_KV, GGML_KQ_MASK_SWA_STANDARD, 100, false, false));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos( 64,  8, 8,  512,   70, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, false, true));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos( 64,  8, 8,  512,   70, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, true, true));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos( 64,  8, 2,  512,   70, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, false, true));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(128,  8, 8,  512,   70, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, false, true));
        test_cases.emplace_back(new test_flash_attn_ext_mask_pos(512, 32, 4, 1024,  256, 1, type_KV, GGML_KQ_MASK_SWA_NONE, 0, false, true));
    }
    // the in-kernel bias (MMA, head size 128) and the per-head mask fallback (other head sizes, a token)
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 64,   512,  64, 1, type_KV, true));
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 1024, 2048, 256, 1, type_KV, true));
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 4, 4, 100,  768,  96, 2, type_KV, true));  // 2 streams
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 64,   300,  70, 1, type_KV, false)); // unpadded KV
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 64,   512,   1, 1, type_KV, true));  // one token
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos( 64, 6, 2, 64,   512,  64, 1, type_KV, true));  // fallback
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 64,   2048, 128, 1, type_KV, true,  false)); // far cells
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 1024, 4096, 256, 1, type_KV, true,  false));
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 4, 4, 100,  1536,  96, 2, type_KV, true,  false));
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 64,   1000,  70, 1, type_KV, false, false));
    }
    test_cases.emplace_back(new test_kq_block_bias(300, 64, 1, 4, false));
    test_cases.emplace_back(new test_kq_block_bias(513, 37, 2, 4, false));
    test_cases.emplace_back(new test_kq_block_bias(513, 37, 2, 4, true));
    test_cases.emplace_back(new test_kq_block_bias(100, 70, 1, 8, false));
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {

    // Qwen3.8-Flash-Next pooled indexer prefill.
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_F32));
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_F8_E4M3));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4096, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {12888, 256, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {1024, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {256, 256, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {64, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    // T5 self-attention soft_max: f16 mask (flash-attn on), no ALiBi (rel-pos bias via kq_b), d_kv=64 -> scale 1/sqrt(64)=0.125, n_head=16.
    // decode n_q=1; prefill n_q=512.
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, { 512,   1, 16, 1}, true, false, GGML_TYPE_F16, {1, 1}, 0.125f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, { 512, 512, 16, 1}, true, false, GGML_TYPE_F16, {1, 1}, 0.125f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 65537, 1, 1}));

    // Qwen3-VL-8B https://github.com/ggml-org/llama.cpp/issues/17012
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Same non-causal vision-encoder shape for the other head size padded in-kernel by the CUDA MMA kernels
    test_cases.emplace_back(new test_flash_attn_ext(40, 40, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Same for the Qwen2.5-VL head size
    test_cases.emplace_back(new test_flash_attn_ext(80, 80, 16, {1, 1}, 4096, 4096, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Image diffusion self-attention, FLUX.2 klein at 1024x1024 and smaller
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 24, {1, 1}, 4608, 4608, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 24, {1, 1}, 1152, 1152, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 8, {1, 1}, 1152, 1152, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_F32));

    // GCN sparse attention break-even for multiple query tokens.
    for (int64_t kv : {16384, 32768, 65536}) {
        for (int64_t nq : {1, 2, 4, 8, 16, 32, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
        }
    }

    // Sliding-window and dense causal masks at the same decode shapes, without the sparse hint.
    for (int64_t kv : {2560, 16384}) {
        for (int64_t nb : {1, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext_swa(8, 6, kv, nb, 512));
            test_cases.emplace_back(new test_flash_attn_ext_swa(8, 6, kv, nb,  kv));
        }
    }

    // Hy4.1 per device under -sm tensor: the picked cells of a full layer, a cache-wide mask, a sliding-window layer
    for (int64_t kv : { 2048, 28672 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    for (int64_t kv : { 1024, 2560 }) {
        test_cases.emplace_back(new test_flash_attn_ext_window(576, 512, 1, {16, 1}, kv, 1, 512, 300, GGML_TYPE_F16, true, 0, true, true));
    }

    // Sparse flash attention (n_kv_max hint) decode across KV depths.
    // Shapes: 576/512 DeepSeek MLA, 512/512 DeepSeek-V4/GLM-5.2, 256/256 gqa12 Qwen QSA.
    for (int64_t kv : {4096, 16384, 32768}) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 0));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 0));
    }
    // the sliding-window layers of gemma-4-31B in a 6-token drafted verify on one of 4 devices (2 q heads on each of 4 kv heads)
    for (int64_t kv : {1024, 3072}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, kv, 6, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    // dense decode of a full attention layer of head size 512 on one of 4 devices: gemma-4-31B (8 q heads on 1 kv head),
    //     Goetia-26B-A4B (4 on 1)
    for (int64_t kv : {256, 4096, 16384}) {
        for (int64_t gqa : {8, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }
    // decode (1 token) and MTP verify (2, 5, 6 tokens) at depth on one of 4 devices, F16 cache: Quokka and Qwen3.8-27B (head size
    //     256, 6 q heads on 1 kv head), Sage-A1.5 (256, 4 on 1), gemma-4-31B full attention (512, 8 on 1), Muse-Glimmer-30B
    //     (128, 8 on 1)
    for (int64_t kv : {1024, 2048, 4096, 8192, 32768, 131072}) {
        // Muse-Glimmer verifies 2-4 tokens, its sliding-window layers 2048 cells of the ring
        for (int64_t nb : {2, 3, 4, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, {8, 1}, kv, nb, true));
            if (kv > 2048) {
                test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, {8, 1}, kv, nb, true, 2048));
            }
        }
        for (int64_t nb : {1, 2, 5, 6}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {6, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {4, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {8, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {8, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }
    // Qwen QSA prefill on one of 4 devices: 6 q heads on 1 kv head, ubatch 1024, q8_0 cache
    for (int64_t kv : {16384, 24576, 32768, 65536, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 6, 1}, kv, 1024, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2051));
    }
    // MiniMax-M3 MSA prefill on one of 4 devices: 16 q heads on 1 kv head, chunks of 256 tokens, 16 blocks of 128 cells
    for (int64_t kv : {8192, 16384, 24576, 32768, 65536, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {16, 1}, kv, 256, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    }
    // Mistral-Large-4 prefill on one of 4 devices: 16 q heads on 1 kv head, V a view of K, ubatch 1024, q8_0 cache, DSA
    //     top-k 2048: random picks (no overlap between the queries of a tile) and drifting picks (as the indexer's)
    for (int64_t kv : {4096, 8192, 16384, 32768, 65536, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, kv, 1024, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true, 2048));
        test_cases.emplace_back(new test_flash_attn_ext_sparse_drift(576, 512, 1, {16, 1}, kv, 1024, 2048, 0.25f, GGML_TYPE_Q8_0, true));
    }

    for (int kv : { 4096, 32768 }) {
        for (int nb : { 1, 2, 4, 8 }) {
            test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {128, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }

    // qwen4exp QSA flash attention over K/V row lists. A token's list holds 512 pools of 4 cells and a 3-cell tail,
    // padded to 2304 rows. A prompt shares one list per 8 tokens, 8 times as long.
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 2304, 1, 1));   // 32k decode
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 2304, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16)); // dense, same length
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 18432, 8, 64)); // 32k prefill, 512 tokens
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 512, 6144, 8, 64));    // first prompt: 128 pools, mostly padding
    // the same with a quantized cache
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 2304, 1, 1, GGML_TYPE_Q8_0));   // 32k decode
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8704, 18432, 8, 64, GGML_TYPE_Q8_0));  // 8k prefill
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 18432, 8, 64, GGML_TYPE_Q8_0)); // 32k prefill

    // prefill over a quantized K/V cache in the cache layout, which flash attention converts to f16 first
    for (int64_t kv : {8192, 32768}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, {0, 2, 1, 3}, false));
    }

    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // sliding window in a ring cache (gemma-4 SWA: D 256, gqa 2; muse-glimmer SWA: D 128, gqa 16): the vec and tile
    //     kernels skip the masked hole - window at the top, in the middle at an unaligned offset, wrapped, at 0
    for (int64_t offset : { 15360, 7001, 16000, 0 }) {
        for (int64_t nb : { 1, 3 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, nb, 1024, offset));
            test_cases.emplace_back(new test_flash_attn_ext_window(128, 128, 1, {16, 1}, 16384, nb, 2048, offset));
        }
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 1024, offset, GGML_TYPE_Q8_0));
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 2}, 16384, 1, 1024, offset));
        // the same with the ranges of the mask rows from the graph, with and without the window bound
        for (int32_t n_visible_max : { 0, 1024 }) {
            for (int64_t nb : { 1, 3 }) {
                test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, nb, 1024, offset, GGML_TYPE_F16, true, n_visible_max));
                test_cases.emplace_back(new test_flash_attn_ext_window(128, 128, 1, {16, 1}, 16384, nb, 2048, offset, GGML_TYPE_F16, true, n_visible_max ? 2048 : 0));
            }
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 1024, offset, GGML_TYPE_Q8_0, true, n_visible_max));
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 2}, 16384, 1, 1024, offset, GGML_TYPE_F16, true, n_visible_max));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 8192, 64, 1024, 6000));
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 8192, 64, 1024, 6000, GGML_TYPE_F16, true, 1024));
    // a window narrower than one chunk and a bound that undercounts it: the split shrinks, the kernels still walk all
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 100, 9000, GGML_TYPE_F16, true, 100));
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 1, 4000, 14000, GGML_TYPE_F16, true, 64));
    // prefill shapes (MMA): the tiles of the ranges skip the hole, with stream-k at few tiles and whole tiles at many
    for (int64_t offset : { 7001, 15000 }) {
        for (int64_t nb : { 32, 64, 256 }) {
            test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, nb, 1024, offset, GGML_TYPE_F16, true, 1024));
        }
        test_cases.emplace_back(new test_flash_attn_ext_window(128, 128, 1, {16, 1}, 16384, 64, 2048, offset, GGML_TYPE_F16, true, 2048));
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 16384, 64, 1024, offset, GGML_TYPE_Q8_0, true, 1024));
        test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 2}, 16384, 64, 1024, offset, GGML_TYPE_F16, true, 1024));
    }
    test_cases.emplace_back(new test_flash_attn_ext_window(256, 256, 4, { 2, 1}, 8192, 512, 1024, 3000, GGML_TYPE_F16, true, 1024));

    // sparse decode at long context
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,    0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    // gemma-4-26b-a4b global-attn layers: head_count_kv=2, 16 query heads (gqa_ratio=8)
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,    0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,     0));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,  2048));

    // GLM 4.7 Flash gqa20
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 8192, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    test_cases.emplace_back(new test_flash_attn_ext(96, 96, 2, {8, 1}, 8192, 128, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    for (int64_t kv : {8192, 32768}) {
        for (int64_t nq : {128, 256, 512, 1024}) {
            test_cases.emplace_back(new test_flash_attn_ext(192, 192, 2, {8, 1}, kv, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
        }
    }
    // MLA uses V as a view of the compressed K cache.
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 32768, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false, true));
    for (int64_t nq : {256, 512, 1024, 2048}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 32768, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }
    for (int64_t nq : {512, 1024}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, 4096, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }

    // q8_0 KV cases with long context (decode and prompt)
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));


    // deepseek4 has key_length == value_length == 512
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 8, {8, 1},  8192,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 8, {8, 1},  8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 8, {8, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // bailingmoe3 / deepseek MLA has key_length 576, value_length 512, V is a view of K
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1},  8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 65536, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 131072, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 131072, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Inkling-2-Mini prompt attention on one of 4 devices (-sm tensor): 6 q / 2 kv heads, the relative-position bias in the
    //   kernel (GGML_CUDA_NO_FATTN_REL_POS=1: a mask per head first), a 2048-token ubatch at 8k / 32k / 128k cells
    for (int64_t n_kv : {8192, 32768, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext_rel_pos(128, 6, 2, 1024, n_kv, 2048, 1, GGML_TYPE_F16, true, false, true));
    }
    // the same with the mask per head as an input, as the attention got it from ggml_rel_pos_mask_factored
    for (int64_t n_kv : {8192, 32768, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {3, 1}, n_kv, 2048, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16,
            {0, 1, 2, 3}, true, false, 0, 0, 6));
    }


    for (int kv : { 4096, 8192, 16384,32768, 65536, }) {
        for (int hs : { 64, 128, 256, 512, 576, }) {
            const int  hsv    = hs == 576 ? 512 : hs;
            const bool v_view = hs == 576;
            for (int nr : { 1, 4, 8, }) {
                for (int nb : { 1, 4096, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hsv, 8, {nr, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, v_view));
                }
            }
        }
    }

    // speculative decoding verify: a few query tokens against a long KV cache
    for (int hs : { 128, 256 }) {
        for (int nr2 : { 2, 4, 6, 8 }) {
            for (int nb : { 2, 5, 8 }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {nr2, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
    }

    // Padded masks also exercise mask-opt with folded CM2 rows.
    for (int hs : {128, 256}) {
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {3, 1}, 32768, 7, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {16, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_UNDEFINED, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    }

    // MLA decode (GLM-4.7-Flash / DeepSeek: 20 q heads on one latent kv head, head size 576/512)
    for (int kv : { 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    for (int hsv : { 128, 256 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, hsv, 1, {20, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, hsv, 1, {20, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    // regular GQA decode: Qwen3-30B-A3B (4 kv heads x 8), Llama-3-8B (8 x 4), gpt-oss (8 x 8, head 64, sinks), Nemotron (2 x 16)
    for (int kv : { 256, 512, 1024, 4096, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 8, {8, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    for (int col : {8192, 16384, 32768, 65536, 131072, 262144, 524288}) {
        for (int rows : {1, 4, 16}){
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {col, rows, 1, 1}, false,  false,  GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
        }
    }

    for (bool fw : {true, false}) { // fw == forward
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (bool ff : {false, true}) { // freq_factors
                for (float v : { 0, 1 }) {
                    test_cases.emplace_back(new test_rope(type, {128,  32, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 7B
                    test_cases.emplace_back(new test_rope(type, {128,  64, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 65B
                    test_cases.emplace_back(new test_rope(type, { 80,  32, 512, 1},  20, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (stablelm)
                    test_cases.emplace_back(new test_rope(type, { 64,   8, 512, 1},  64, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (falcon 40B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                }
            }
        }
    }

    // Real-model RoPE: F32/F16 forward, packed Q, 512-token prefill.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 0.8B
        test_cases.emplace_back(new test_rope(type, {256, 16, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 4B
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1}, 256, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, false, 0, true)); // gemma4 E2B sliding
        test_cases.emplace_back(new test_rope(type, {512,  8, 512, 1}, 128, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, true,  0, true)); // gemma4 E4B global
    }

    // lightning_indexer
    for (int kv : { 256, 4096, 65536 }) {
        for (int bs : { 1, 512, 2048 }) {
            for (int nh : { 4, 16, 32, 64 }) {
                for (int ns : { 1, 4 }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, ns, type_K));
                    }
                }
            }
        }
    }

    // page-sparse decode at 128k: Llama-3.2-3B (gqa 3) and Llama-3.1-8B (gqa 4) attention, about 21% of the cells
    for (int64_t gqa : {3, 4}) {
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_flash_attn_ext_pages(128, 8, gqa, 131072, 430, type_KV, true));
            test_cases.emplace_back(new test_flash_attn_ext_pages(128, 8, gqa, 131072, 430, type_KV, true, true));
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {gqa, 1}, 131072, 1, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV));
        }
    }

    for (int kv : { 512, 2048, 4096, 8192, 16384, 26112 }) {
        for (int bs : { 1, 512, 1024 }) {
            for (ggml_type type_K : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
                test_cases.emplace_back(new test_lightning_indexer(128, 4, kv, bs, 1, 1, type_K));
            }
        }
    }

    // top_k_mask, Flash-Next QSA shapes: 512 pools of 4 + a 3-cell tail, and DSA shapes: 2048 cells
    for (int64_t n_kv : { 18432, 131072 }) {
        for (int64_t nb : { 1, 2048 }) {
            test_cases.emplace_back(new test_top_k_mask(GGML_TYPE_F16, n_kv, 4, n_kv/4, 512, 3, true, nb, 1, 1, true));
            test_cases.emplace_back(new test_top_k_mask(GGML_TYPE_F16, n_kv, 0, 0, 2048, 0, false, nb, 1, 1, true));
        }
    }

    // top_k_rows, qwen4exp QSA shapes at 4k, 32k and 128k context. The model builds an I32 list and an F16 mask over it.
    // Decode lists one token: 512 pools of 4 cells and a 3-cell tail, padded to 2304 rows. Prefill lists groups of 8
    // tokens in 8*2304 rows.
    for (ggml_type type : { GGML_TYPE_I32, GGML_TYPE_F16 }) {
        for (int64_t n_kv : { 4352, 33024, 131328 }) {
            test_cases.emplace_back(new test_top_k_rows(type, n_kv, 4, n_kv/4, 512, 3, true, 1, 1, 253, true));
        }
        for (int64_t n_kv : { 33024, 131328 }) {
            test_cases.emplace_back(new test_top_k_rows(type, n_kv, 4, n_kv/4, 512, 3, true, 512, 1, 2024, true, 8));
        }
    }


    // LongCat-Next one-token MLA decode attention per device under -sm tensor: 8 Q heads on the latent, V a view of K;
    //   32 heads over a quarter of the cells with a cell split
    for (int64_t nr : {8, 32}) {
        for (int64_t kv : {512, 2048, 4096, 8192, 16384, 32768, 65536, 131072}) {
            if (nr == 32 && kv > 32768) {
                continue;
            }
            test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {nr, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32,
                GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        }
    }

    // Volta prefill FA (fattn-volta-prefill.cuh vs the MMA kernel): a causal chunk at depth with the graph's KV ranges,
    //     per device under -sm tensor of Qwen3.8-27B (6 q heads on 1 kv head), Ornith/Sage-A1.5 (4 on 1), Ornith-122B
    //     (8 on 1), and Qwen3.8-27B on one device (24 on 4)
    for (int64_t nb : { 512, 1024, 2048, 4096 }) {
        for (int64_t kv : { 4096, 16384, 65536 }) {
            if (kv >= nb) {
                test_cases.emplace_back(new test_flash_attn_ext_causal(256, 1, { 6, 1}, kv, nb, true));
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_causal(256, 1, { 6, 1}, 131072, 4096, true));
    for (int64_t kv : { 4096, 65536 }) {
        test_cases.emplace_back(new test_flash_attn_ext_causal(256, 1, { 4, 1}, kv, 4096, true));
        test_cases.emplace_back(new test_flash_attn_ext_causal(256, 1, { 8, 1}, kv, 4096, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext_causal(256, 4, { 6, 1}, 65536, 2048, true));
    // the sliding-window layers per device of gemma-4-31B (8 q heads on 4 kv heads, ubatch 2048) and Goetia-26B-A4B
    //     (4 on 2, ubatch 16384): window 1024 at the end of the window cache
    test_cases.emplace_back(new test_flash_attn_ext_causal(256, 4, { 2, 1}, 4096, 2048, true, 1024));
    test_cases.emplace_back(new test_flash_attn_ext_causal(256, 2, { 2, 1}, 17408, 16384, true, 1024));
    // Muse-Glimmer-30B per device (head size 128, 8 q heads on 1 kv head, ubatch 8192): global layers at depth and the
    //     sliding-window layers (window 2048 at the end of the window cache)
    for (int64_t kv : { 8192, 32768, 65536 }) {
        test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, { 8, 1}, kv, 8192, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext_causal(128, 1, { 8, 1}, 10240, 8192, true, 2048));
    // MiniMax-M3 MSA decode attention: 16 q heads on one kv group, one token, the 2048 picked cells gathered contiguous
    //   (-sm tensor: one group per device; one device: four)
    for (int64_t nh : {1, 4}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, nh, {16, 1}, 2048, 1, true, false, 0, 0, GGML_PREC_F32,
            GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, false));
    }
}
