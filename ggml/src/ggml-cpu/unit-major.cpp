#include "unit-major.h"

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml-unit-major.h"
#include "quants.h"
#include "simd-mappings.h"

#include <algorithm>
#include <atomic>
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
#define GGML_UNIT_MAJOR_AVX512
#endif

// The outputs of a round are summed from pieces: the active units in n_group blocks of one item (a token and one of its
//   experts). The pieces do not depend on the number of threads or on which of them took one, so the rounding does not
//   either. No piece crosses the middle of the blocks, where the memory of the other NUMA node may start.
static constexpr int     n_items_round = 20;
static constexpr int64_t n_group       = 16;

struct alignas(64) unit_major_counter {
    std::atomic<int> v;
};

// pieces of one item in one half
static int64_t unit_major_n_pieces(int64_t n_blocks) {
    return ((n_blocks + 1)/2 + n_group - 1)/n_group;
}

size_t ggml_unit_major_wsize(const ggml_tensor * dst) {
    const int64_t n_rows   = dst->src[0]->ne[1];
    const int64_t n_blocks = dst->src[0]->ne[0]/32;
    return 64 + 2*sizeof(unit_major_counter) + 2*n_items_round*unit_major_n_pieces(n_blocks)*n_rows*sizeof(float);
}

#ifdef GGML_UNIT_MAJOR_AVX512
// the 5-bit codes of 64 rows for one unit
static inline __m512i unit_major_codes(const uint8_t * unit, int64_t n_rows, int64_t c) {
    const __m512i w = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) (unit + 32*c)));
    uint64_t hi;
    memcpy(&hi, unit + n_rows/2 + 8*c, sizeof(hi));
    const __m512i q = _mm512_and_si512(_mm512_or_si512(w, _mm512_slli_epi16(w, 4)), _mm512_set1_epi8(0x0F));
    return _mm512_mask_add_epi8(q, hi, q, _mm512_set1_epi8(0x10));
}

// y += the active units of one block; the lines of the next block are prefetched
static void unit_major_block_add(const uint8_t * rec, const block_q8_1 & x, uint32_t active, float * y, int64_t n_rows,
        const uint8_t * rec_next, uint32_t active_next) {
    int js[32];
    int jn[32];
    int n  = 0;
    int nn = 0;
    for (uint32_t a = active; a != 0; a &= a - 1) {
        js[n++] = (int) _tzcnt_u32(a);
    }
    for (uint32_t a = active_next; a != 0; a &= a - 1) {
        jn[nn++] = (int) _tzcnt_u32(a);
    }

    const int64_t    unit = n_rows*5/8;
    const uint16_t * d    = (const uint16_t *) rec;
    const uint16_t * m    = d + n_rows;
    const uint8_t  * u    = rec + 4*n_rows;
    const __m512     dx   = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x.d));
    const __m512     sx   = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x.s));

    for (int64_t c = 0; c < n_rows/64; c++) {
        if (nn > 0) {
            for (int i = 0; i < 2; i++) {
                _mm_prefetch((const char *) rec_next + 128*c + 64*i,            _MM_HINT_T0);
                _mm_prefetch((const char *) rec_next + 128*c + 64*i + 2*n_rows, _MM_HINT_T0);
            }
            for (int i = 0; i < nn; i++) {
                _mm_prefetch((const char *) rec_next + 4*n_rows + jn[i]*unit + 40*c, _MM_HINT_T0);
            }
        }

        __m512i sum[4] = { _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512() };
        // 8 units fit 16 bits: 8*31*127 = 31496
        for (int g = 0; g < n; g += 8) {
            __m512i lo = _mm512_setzero_si512();
            __m512i hi = _mm512_setzero_si512();
            for (int i = g; i < n && i < g + 8; i += 2) {
                const bool    two = i + 1 < n;
                const __m512i qa  = unit_major_codes(u + js[i]*unit, n_rows, c);
                const __m512i qb  = two ? unit_major_codes(u + js[i + 1]*unit, n_rows, c) : _mm512_setzero_si512();
                const __m512i xx  = _mm512_set1_epi16((short) ((uint8_t) x.qs[js[i]] | (two ? (uint8_t) x.qs[js[i + 1]] << 8 : 0)));
                lo = _mm512_add_epi16(lo, _mm512_maddubs_epi16(_mm512_unpacklo_epi8(qa, qb), xx));
                hi = _mm512_add_epi16(hi, _mm512_maddubs_epi16(_mm512_unpackhi_epi8(qa, qb), xx));
            }
            sum[0] = _mm512_add_epi32(sum[0], _mm512_cvtepi16_epi32(_mm512_castsi512_si256(lo)));
            sum[1] = _mm512_add_epi32(sum[1], _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(lo, 1)));
            sum[2] = _mm512_add_epi32(sum[2], _mm512_cvtepi16_epi32(_mm512_castsi512_si256(hi)));
            sum[3] = _mm512_add_epi32(sum[3], _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(hi, 1)));
        }
        for (int i = 0; i < 4; i++) {
            const int64_t r  = 64*c + 16*i;
            const __m512  dr = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (d + r)));
            const __m512  mr = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (m + r)));
            __m512 v = _mm512_loadu_ps(y + r);
            v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[i]), _mm512_mul_ps(dr, dx), v);
            v = _mm512_fmadd_ps(mr, sx, v);
            _mm512_storeu_ps(y + r, v);
        }
    }
}

static uint32_t unit_major_active(const block_q8_1 & x) {
    const __m256i q = _mm256_loadu_si256((const __m256i *) x.qs);
    return _mm256_test_epi8_mask(q, q);
}
#endif

bool ggml_backend_cpu_unit_major_apply(const ggml_tensor * w) {
#ifdef GGML_UNIT_MAJOR_AVX512
    return ggml_unit_major_apply(w);
#else
    GGML_UNUSED(w);
    return false;
#endif
}

void ggml_compute_forward_mul_mat_id_unit_major(const ggml_compute_params * params, ggml_tensor * dst) {
#ifdef GGML_UNIT_MAJOR_AVX512
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n_rows   = src0->ne[1];
    const int64_t n_as     = src0->ne[2];
    const int64_t n_blocks = src0->ne[0]/32;
    const int64_t n_ids    = ids->ne[0];
    const int64_t n_items  = n_ids*ids->ne[1];
    const int64_t n_pieces = unit_major_n_pieces(n_blocks);

    const size_t block_bytes = n_rows*sizeof(block_q5_1); // 32 units of all rows

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type) && dst->nb[0] == ggml_type_size(dst->type));
    GGML_ASSERT(params->wsize >= ggml_unit_major_wsize(dst));

    unit_major_counter * next = (unit_major_counter *) GGML_PAD((uintptr_t) params->wdata, 64);
    float *              sums = (float *) (next + 2); // [half][item][piece][n_rows]

    auto sum_of = [&](int h, int64_t i, int64_t p) {
        return sums + ((h*n_items_round + i)*n_pieces + p)*n_rows;
    };
    auto expert_of = [&](int64_t it) {
        const int32_t e = *(const int32_t *) ((const char *) ids->data + (it % n_ids)*ids->nb[0] + (it/n_ids)*ids->nb[1]);
        GGML_ASSERT(e >= -1 && e < n_as);
        return e;
    };

    const int node = ggml_numa_experts_node();

    for (int64_t it0 = 0; it0 < n_items; it0 += n_items_round) {
        const int64_t n = std::min<int64_t>(n_items - it0, n_items_round);

        // the threads left the counters before the barriers of the previous round
        for (int h = ith; h < 2; h += nth) {
            next[h].v.store(0, std::memory_order_relaxed);
        }
        ggml_barrier(params->threadpool);

        // the units on this node first, then help the other one
        for (int pass = 0; pass < 2; pass++) {
            const int     h  = node ^ pass;
            const int64_t h0 = h == 0 ? 0 : n_blocks/2;
            const int64_t h1 = h == 0 ? n_blocks/2 : n_blocks;
            for (int64_t q = next[h].v.fetch_add(1, std::memory_order_relaxed); q < n*n_pieces;
                         q = next[h].v.fetch_add(1, std::memory_order_relaxed)) {
                const int64_t it = it0 + q/n_pieces;
                const int64_t b0 = h0 + (q % n_pieces)*n_group;
                const int     nb = (int) std::max<int64_t>(0, std::min(h1 - b0, n_group));
                const int32_t e  = expert_of(it);

                float * y = sum_of(h, q/n_pieces, q % n_pieces);
                memset(y, 0, n_rows*sizeof(float));
                if (e < 0) {
                    continue;
                }

                const char * x = (const char *) src1->data + ((it % n_ids) % src1->ne[1])*src1->nb[1] + (it/n_ids)*src1->nb[2];
                block_q8_1 xq[n_group];
                uint32_t   active[n_group];
                int        list[n_group];
                int        n_list = 0;
                for (int b = 0; b < nb; b++) {
                    float tmp[32];
                    const float * xb = (const float *) x + 32*(b0 + b);
                    if (src1->type == GGML_TYPE_BF16) {
                        ggml_bf16_to_fp32_row((const ggml_bf16_t *) x + 32*(b0 + b), tmp, 32);
                        xb = tmp;
                    }
                    quantize_row_q8_1(xb, &xq[b], 32);
                    active[b] = unit_major_active(xq[b]);
                    if (active[b] != 0) {
                        list[n_list++] = b;
                    }
                }

                const uint8_t * w = (const uint8_t *) src0->data + e*src0->nb[2] + b0*block_bytes;
                for (int k = 0; k < n_list; k++) {
                    const int b      = list[k];
                    const int b_next = k + 1 < n_list ? list[k + 1] : -1;
                    unit_major_block_add(w + b*block_bytes, xq[b], active[b], y, n_rows,
                        b_next < 0 ? nullptr : w + b_next*block_bytes, b_next < 0 ? 0 : active[b_next]);
                }
            }
        }
        ggml_barrier(params->threadpool);

        // add up the pieces of each item, 16 rows at a time
        const int64_t n_lines = n*n_rows/16;
        for (int64_t l = n_lines*ith/nth; l < n_lines*(ith + 1)/nth; l++) {
            const int64_t i  = l/(n_rows/16);
            const int64_t r  = 16*(l % (n_rows/16));
            const int64_t it = it0 + i;
            char * y = (char *) dst->data + (it % n_ids)*dst->nb[1] + (it/n_ids)*dst->nb[2];
            __m512 v = _mm512_setzero_ps();
            for (int h = 0; h < 2; h++) {
                for (int64_t p = 0; p < n_pieces; p++) {
                    v = _mm512_add_ps(v, _mm512_loadu_ps(sum_of(h, i, p) + r));
                }
            }
            if (dst->type == GGML_TYPE_F32) {
                _mm512_storeu_ps((float *) y + r, v);
            } else {
                float tmp[16];
                _mm512_storeu_ps(tmp, v);
                ggml_fp32_to_bf16_row(tmp, (ggml_bf16_t *) y + r, 16);
            }
        }
        ggml_barrier(params->threadpool);
    }
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    GGML_ABORT("no code for unit-major experts on this CPU");
#endif
}
