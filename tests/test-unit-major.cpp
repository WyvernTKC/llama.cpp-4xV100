// MUL_MAT_ID with a weight laid out by input unit against the same weight in rows, and the way back into rows

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#define GGML_COMMON_DECL_C
#include "../ggml/src/ggml-common.h"
#include "../ggml/src/ggml-unit-major.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct test_case {
    int64_t   n_units;
    int64_t   n_rows;
    int64_t   n_as;
    int64_t   n_ids;
    int64_t   n_tokens;
    float     p_zero;
};

static std::vector<float> run(ggml_backend_t cpu, const ggml_tensor * w, const std::vector<float> & x, const std::vector<int32_t> & ids,
        const test_case & t, int n_threads) {
    ggml_context_ptr ctx(ggml_init({ 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * a   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, t.n_units, t.n_ids, t.n_tokens);
    ggml_tensor * i   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, t.n_ids, t.n_tokens);
    ggml_tensor * out = ggml_mul_mat_id(ctx.get(), const_cast<ggml_tensor *>(w), a, i);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
    ggml_backend_tensor_set(a, x.data(),   0, ggml_nbytes(a));
    ggml_backend_tensor_set(i, ids.data(), 0, ggml_nbytes(i));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_cpu_set_n_threads(cpu, n_threads);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

// the products of the quantized values, summed in double precision
static std::vector<double> exact(const char * rows, const std::vector<float> & x, const std::vector<int32_t> & ids, const test_case & t) {
    const int64_t n_blocks = t.n_units/32;
    std::vector<block_q8_1> q(n_blocks);
    std::vector<double> res(ids.size()*t.n_rows);
    for (size_t i = 0; i < ids.size(); i++) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_1)->from_float(x.data() + i*t.n_units, q.data(), t.n_units);
        const block_q5_1 * w = (const block_q5_1 *) rows + ids[i]*t.n_rows*n_blocks;
        for (int64_t r = 0; r < t.n_rows; r++) {
            double sum = 0;
            for (int64_t k = 0; k < n_blocks; k++) {
                const block_q5_1 & b = w[r*n_blocks + k];
                uint32_t qh;
                memcpy(&qh, b.qh, sizeof(qh));
                int isum = 0;
                for (int j = 0; j < 32; j++) {
                    isum += q[k].qs[j]*(((b.qs[j % 16] >> (j < 16 ? 0 : 4)) & 0x0F) | (((qh >> j) & 1) << 4));
                }
                sum += (double) ggml_fp16_to_fp32(b.d)*ggml_fp16_to_fp32(q[k].d)*isum + (double) ggml_fp16_to_fp32(b.m)*ggml_fp16_to_fp32(q[k].s);
            }
            res[i*t.n_rows + r] = sum;
        }
    }
    return res;
}

static double nmse(const std::vector<float> & a, const std::vector<double> & ref) {
    double err  = 0;
    double norm = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        err  += std::pow(a[i] - ref[i], 2.0);
        norm += std::pow(ref[i], 2.0);
    }
    return norm > 0 ? err/norm : err;
}

static bool test(ggml_backend_t cpu, bool (*apply)(const ggml_tensor *), const test_case & t) {
    std::mt19937 rng(1234 + t.n_units + t.n_tokens);
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> uniform;

    ggml_context_ptr ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q5_1, t.n_units, t.n_rows, t.n_as);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
    {
        std::vector<float> f(ggml_nelements(w));
        for (float & v : f) {
            v = normal(rng);
        }
        std::vector<char> q(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q5_1, f.data(), q.data(), 0, t.n_rows*t.n_as, t.n_units, nullptr);
        ggml_backend_tensor_set(w, q.data(), 0, q.size());
    }

    std::vector<float> x(t.n_units*t.n_ids*t.n_tokens);
    for (float & v : x) {
        v = uniform(rng) < t.p_zero ? 0.0f : std::pow(normal(rng), 2.0f);
    }
    std::vector<int32_t> ids(t.n_ids*t.n_tokens);
    for (int32_t & id : ids) {
        id = (int32_t) (rng() % t.n_as);
    }

    const std::vector<float> ref = run(cpu, w, x, ids, t, 8);
    const std::vector<char>  rows((const char *) w->data, (const char *) w->data + ggml_nbytes(w));

    if (!apply(w)) {
        printf("not supported by this CPU, skipped\n");
        return true;
    }

    bool ok = ggml_unit_major_find(w->data, nullptr) && !ggml_unit_major_find((const char *) w->data + ggml_nbytes(w), nullptr);

    std::vector<char> back(rows.size());
    for (int64_t e = 0; e < t.n_as; e++) {
        ggml_unit_major_to_rows((const char *) w->data + e*w->nb[2], back.data() + e*w->nb[2], t.n_rows, t.n_units/32);
    }
    const bool same_rows = back == rows;

    const std::vector<float> res = run(cpu, w, x, ids, t, 8);
    const std::vector<double> ex = exact(rows.data(), x, ids, t);
    const double err_rows = nmse(ref, ex);
    const double err_unit = nmse(res, ex);

    // the same bits with any number of threads
    bool same_bits = true;
    for (int n_threads : { 1, 3, 20, 36 }) {
        const std::vector<float> other = run(cpu, w, x, ids, t, n_threads);
        same_bits = same_bits && memcmp(other.data(), res.data(), res.size()*sizeof(float)) == 0;
    }

    // to every device as the meta backend does it: device j of 2 owns half of the blocks of each expert
    bool same_dev = true;
    int  n_dev    = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        auto * to_rows = (void (*)(ggml_backend_t, const ggml_tensor *, int64_t, int64_t)) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_unit_major_to_rows");
        if (to_rows == nullptr) {
            continue;
        }
        n_dev++;
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        for (int j = 0; j < 2; j++) {
            const int64_t k0 = j == 0 ? 0 : t.n_units/64;
            const int64_t k1 = j == 0 ? t.n_units/64 : t.n_units/32;
            ggml_context_ptr ctx_dev(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
            ggml_tensor * part = ggml_new_tensor_3d(ctx_dev.get(), GGML_TYPE_Q5_1, 32*(k1 - k0), t.n_rows, t.n_as);
            ggml_backend_buffer_ptr buf_dev(ggml_backend_alloc_ctx_tensors(ctx_dev.get(), backend.get()));
            const size_t block = w->nb[2]/(t.n_units/32);
            ggml_backend_tensor_set_2d_async(backend.get(), part, (const char *) w->data + k0*block, 0, part->nb[2], t.n_as,
                part->nb[2], w->nb[2]);
            // in two calls, the second starts at expert 1
            to_rows(backend.get(), part, 0, 1);
            to_rows(backend.get(), part, 1, t.n_as - 1);
            ggml_backend_synchronize(backend.get());
            std::vector<char> got(ggml_nbytes(part));
            ggml_backend_tensor_get(part, got.data(), 0, got.size());
            for (int64_t r = 0; r < t.n_rows*t.n_as; r++) {
                same_dev = same_dev && memcmp(got.data() + r*part->nb[1], rows.data() + r*w->nb[1] + k0*24, part->nb[1]) == 0;
            }
        }
        break; // one device is enough
    }

    ok = ok && same_rows && same_bits && same_dev && err_unit <= std::max(2*err_rows, 1e-13);
    printf("units %5d rows %5d experts %3d ids %2d tokens %3d zeros %.2f: NMSE %.2e (in rows %.2e), back into rows %s, threads %s, device %s: %s\n",
        (int) t.n_units, (int) t.n_rows, (int) t.n_as, (int) t.n_ids, (int) t.n_tokens, t.p_zero, err_unit, err_rows, same_rows ? "same" : "DIFFER",
        same_bits ? "same" : "DIFFER", n_dev == 0 ? "none" : same_dev ? "same" : "DIFFER", ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
    auto * apply = (bool (*)(const ggml_tensor *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_unit_major_apply");
    GGML_ASSERT(apply != nullptr);

    bool ok = true;
    for (const test_case & t : std::vector<test_case> {
            {   64,   64,  2,  1,  1, 0.0f },
            {  256,  128,  5,  2,  1, 0.5f },
            {  256,  192,  5,  4, 33, 0.9f },
            {  256,  128,  5,  4,  3, 1.0f },
            { 4096,  768, 16, 10,  1, 0.9f },
            { 7168, 1536, 12, 10,  1, 0.9f },
            { 7168, 1536, 12, 10, 31, 0.9f },
            { 7168, 1536, 12, 10,  9, 0.0f },
        }) {
        ok = test(cpu.get(), apply, t) && ok;
    }
    printf("%s\n", ok ? "all OK" : "FAILED");
    return ok ? 0 : 1;
}
