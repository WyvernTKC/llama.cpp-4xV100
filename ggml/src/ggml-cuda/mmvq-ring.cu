#include "mmvq-ring.cuh"
#include "spin.cuh"

#include <algorithm>

GGML_CUDA_SPIN_SETTER(mmvq_ring)

// Matvec of long q8_0 rows for the 2-8 tokens of a verify batch: the weights go through the tensor cores once for all columns, so the time
//   does not grow with the columns, and most of it is the read of the weights.
// One block per SM stays for the whole launch. Block (ks, bi) has K range ks and the row groups (8 rows) of block group bi. A phase is one row
//   group: RING_NPC pieces of 256 values. RING_NBUF buffers of a phase in shared memory go round between the warps:
//   - the loader warps, RING_NBUF teams, each fill their buffer with 16-byte loads.
//   - compute warp pc keeps y for its piece in registers as f16, scaled by a power of two. It copies its piece of the buffer to registers,
//     frees the buffer and multiplies. The weights enter as the f16 value 1152 + w, which integer operations make exactly, and the sums
//     start at -1152*sum(y).
//   - the reducer warp adds the partial sums of the compute warps.
// The K ranges of a row group meet in the block whose turn it is. The others write their sums to block_flags as lines of 3 values and the launch
//   number, so no wait is in the loop. The launch number is in block_flags too: a replayed CUDA graph gets a new one.
#define RING_NPC  7
#define RING_NKS  3
#define RING_TEAM 4 // loader warps per buffer
#define RING_NBUF 3
#define RING_NSUM 2 // buffers of partial sums

#define RING_COMPUTE_K    256
#define RING_ROW_BYTES    (RING_NPC*8*34)
#define RING_BUF_BYTES    (8*RING_ROW_BYTES)
#define RING_WARPS        (RING_NPC + 1 + RING_TEAM*RING_NBUF)
#define RING_GROUP_FLOATS 68 // the sums of a row group for 8 columns, padded for the lines of 3
#define RING_SMEM(nown)   ((size_t) RING_NBUF*RING_BUF_BYTES + (RING_NSUM*RING_NPC*256 + ((nown) + 1)*RING_GROUP_FLOATS)*sizeof(float))

static_assert(RING_NPC*RING_NKS*RING_COMPUTE_K == GGML_CUDA_MMVQ_RING_K, "the pieces cover K");
static_assert(2*RING_NBUF + 2*RING_NSUM < 16, "the barriers of a block, the last one for its end");

struct mmvq_ring_args {
    // x and dst are moved back by the row groups before them, end: the first row group of the next matrix
    const char  * x[3];
    float       * dst[3];
    int           stride_col_dst[3];
    int           end[2];
    unsigned int  stride_row_x;
    const float * y;
    int           stride_col_y;
    int           ncols;
    int           groups_min; // row groups per block group, one more for the first groups_rest
    int           groups_rest;
    unsigned int * flags;
};

static __device__ __forceinline__ uint4 ring_ld(const void * p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void ring_line_st(uint4 * p, const uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ uint4 ring_line_ld(const uint4 * p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void ring_bar_sync(const int id, const int n) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}

static __device__ __forceinline__ void ring_bar_arrive(const int id, const int n) {
    asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory");
}

static __device__ __forceinline__ void ring_mma(float (&c)[8], const unsigned int a0, const unsigned int a1, const unsigned int b0, const unsigned int b1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    GGML_UNUSED(c); GGML_UNUSED(a0); GGML_UNUSED(a1); GGML_UNUSED(b0); GGML_UNUSED(b1);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
}

static __global__ void __launch_bounds__(RING_WARPS*WARP_SIZE, 1) mul_mat_vec_q8_0_ring(const mmvq_ring_args a) {
    extern __shared__ __align__(16) char sm[];
    constexpr int nt_buf = (RING_NPC + RING_TEAM)*WARP_SIZE;
    constexpr int nt_sum = (RING_NPC + 1)*WARP_SIZE;
    // barriers: a buffer is full (0..), empty (RING_NBUF..), partial sums are ready (bar_ready..), free (bar_free..)
    constexpr int bar_ready = 2*RING_NBUF;
    constexpr int bar_free  = bar_ready + RING_NSUM;
    constexpr int bar_end   = 15;

    float * parts = (float *) (sm + RING_NBUF*RING_BUF_BYTES);  // [RING_NSUM][RING_NPC][32 lanes][8]
    float * sent  = parts + RING_NSUM*RING_NPC*256;             // the sums of a row group of another block's turn, column by column
    float * own   = sent + RING_GROUP_FLOATS;                   // those of the row groups of this block's turn

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int ks   = blockIdx.x;
    const int bi   = blockIdx.y;
    const int g0   = bi*a.groups_min + min(bi, a.groups_rest);
    const int np   = a.groups_min + (bi < a.groups_rest ? 1 : 0);
    const int nl   = (a.ncols*8 + 2)/3; // lines of a row group

    unsigned int * epoch = a.flags + GGML_CUDA_MMVQ_RING_EPOCH + bi;
    uint4 * lines = (uint4 *) (a.flags + GGML_CUDA_MMVQ_RING_LINES) + bi*GGML_CUDA_MMVQ_RING_GROUPS*(RING_NKS - 1)*GGML_CUDA_MMVQ_RING_LINE_COUNT;
    const unsigned int tag = *(volatile unsigned int *) epoch + 1;
    // the lines of phase p from K range i: those of the block whose turn it is do not exist
    const auto line = [&](const int p, const int i) {
        const int j = i - p % RING_NKS;
        return lines + (p*(RING_NKS - 1) + (j < 0 ? j + RING_NKS : j) - 1)*GGML_CUDA_MMVQ_RING_LINE_COUNT;
    };

    if (warp > RING_NPC) {
        constexpr int nq      = RING_BUF_BYTES/16;
        constexpr int nq_row  = RING_ROW_BYTES/16;
        constexpr int nthread = RING_TEAM*WARP_SIZE;
        constexpr int nload   = (nq + nthread - 1)/nthread;
        const int team = (warp - RING_NPC - 1)/RING_TEAM;
        const int tid  = ((warp - RING_NPC - 1) % RING_TEAM)*WARP_SIZE + lane;
        // the last loads of some threads repeat one: a load with a condition becomes a move that waits for it
        const bool last_ok = (nload - 1)*nthread + tid < nq;
        unsigned int off_x[nload];
        unsigned int off_s[nload];
#pragma unroll
        for (int u = 0; u < nload; ++u) {
            const int i = min(u*nthread + tid, nq - 1);
            off_x[u] = (i/nq_row)*a.stride_row_x + (i % nq_row)*16 + ks*RING_ROW_BYTES;
            off_s[u] = team*RING_BUF_BYTES + i*16;
        }
        for (int p = team; p < np; p += RING_NBUF) {
            const int g = g0 + p;
            const char * x = (g < a.end[0] ? a.x[0] : g < a.end[1] ? a.x[1] : a.x[2]) + (size_t) g*(8*a.stride_row_x);
            if (p >= RING_NBUF) {
                ring_bar_sync(RING_NBUF + team, nt_buf);
            }
            uint4 v[nload];
#pragma unroll
            for (int u = 0; u < nload; ++u) {
                v[u] = ring_ld(x + off_x[u]);
            }
#pragma unroll
            for (int u = 0; u < nload; ++u) {
                if (u < nload - 1 || last_ok) {
                    *(uint4 *) (sm + off_s[u]) = v[u];
                }
            }
            ring_bar_arrive(team, nt_buf);
        }
    } else if (warp < RING_NPC) {
        // the fragments of m8n8k4: a lane has row r of the weights and column n of y, with 2 q8_0 blocks (pair qp of the piece) of each
        const int qp = (lane >> 2) & 3;
        const int r  = ((lane >> 4) << 2) | (lane & 3);
        const int n  = r;

        unsigned int y0[2][8];
        unsigned int y1[2][8];
        float start[2][4]; // of the columns (lane & 2) + {0, 1, 4, 5} of the sums of this lane
        float scale[4];
        {
            const float * py = a.y + (size_t) min(n, a.ncols - 1)*a.stride_col_y + (ks*RING_NPC + warp)*RING_COMPUTE_K + qp*64;
            uint4 v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = ring_ld(py + 4*i);
            }
            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                m = fmaxf(m, fmaxf(fmaxf(fabsf(__uint_as_float(v[i].x)), fabsf(__uint_as_float(v[i].y))),
                                   fmaxf(fabsf(__uint_as_float(v[i].z)), fabsf(__uint_as_float(v[i].w)))));
            }
            // the largest value goes to [1, 2)
            const unsigned int e = min(__float_as_uint(m) & 0x7F800000u, 0x7E800000u);
            const float f = n < a.ncols ? __uint_as_float(0x7F000000u - e) : 0.0f;
            unsigned int h[32];
            float s[2] = { 0.0f, 0.0f };
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const __half2 ab = __float22half2_rn(make_float2(__uint_as_float(v[i].x)*f, __uint_as_float(v[i].y)*f));
                const __half2 cd = __float22half2_rn(make_float2(__uint_as_float(v[i].z)*f, __uint_as_float(v[i].w)*f));
                const float2 fab = __half22float2(ab);
                const float2 fcd = __half22float2(cd);
                s[i/8] += (fab.x + fab.y) + (fcd.x + fcd.y);
                h[2*i]     = *(const unsigned int *) &ab;
                h[2*i + 1] = *(const unsigned int *) &cd;
            }
            // as the weights lie in words of 4: the first q8_0 block starts 2 bytes into a word, so its last 2 values go with the first 2
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned int a0 = h[(2*i + 15) % 16];
                const unsigned int b0 = h[2*i];
                const unsigned int a1 = h[16 + 2*i];
                const unsigned int b1 = h[16 + 2*i + 1];
                y0[0][i] = (a0 & 0xFFFFu) | (b0 << 16);
                y1[0][i] = (a0 >> 16) | (b0 & 0xFFFF0000u);
                y0[1][i] = (a1 & 0xFFFFu) | (b1 << 16);
                y1[1][i] = (a1 >> 16) | (b1 & 0xFFFF0000u);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c   = (lane & 2) + (i & 1) + (i >> 1)*4;
                const int src = ((c >> 2) << 4) | (lane & 12) | (c & 3);
                scale[i]    = __shfl_sync(0xFFFFFFFF, n < a.ncols ? __uint_as_float(e) : 0.0f, src);
                start[0][i] = -1152.0f*__shfl_sync(0xFFFFFFFF, s[0], src);
                start[1][i] = -1152.0f*__shfl_sync(0xFFFFFFFF, s[1], src);
            }
        }

        // the weights are signed bytes w: (w & mask) ^ bias is the f16 value 1024 + (w + 128) for bytes 0 and 2
        const unsigned int mask = 0x00FF00FFu;
        const unsigned int bias = 0x64806480u;
        const unsigned int * px = (const unsigned int *) (sm + r*RING_ROW_BYTES + warp*272 + qp*68);
        for (int p = 0; p < np; ++p) {
            const int ib = p % RING_NBUF;
            const int is = p % RING_NSUM;
            ring_bar_sync(ib, nt_buf);
            unsigned int v[17];
#pragma unroll
            for (int i = 0; i < 17; ++i) {
                v[i] = px[ib*(RING_BUF_BYTES/4) + i];
            }
            if (p + RING_NBUF < np) {
                ring_bar_arrive(RING_NBUF + ib, nt_buf);
            }
            // the scales of the 2 blocks for the 2 rows of the sums: those of this lane and of lane ^ 2
            const unsigned int ds = (v[0] & 0xFFFFu) | (v[8] & 0xFFFF0000u);
            const unsigned int dp = __shfl_xor_sync(0xFFFFFFFF, ds, 2);
            const unsigned int dl = lane & 2 ? dp : ds;
            const unsigned int dh = lane & 2 ? ds : dp;
            const float2 d0 = __half22float2(*(const __half2 *) &dl);
            const float2 d1 = __half22float2(*(const __half2 *) &dh);
            float acc[8];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                float c[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    c[l] = start[b][(l & 1) + ((l >> 2) & 1)*2];
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned int q = b == 1 ? v[9 + i] : i == 0 ? ((v[8] & 0xFFFFu) | (v[0] & 0xFFFF0000u)) : v[i];
                    ring_mma(c, (q & mask) ^ bias, ((q >> 8) & mask) ^ bias, y0[b][i], y1[b][i]);
                }
                const float e0 = b ? d0.y : d0.x;
                const float e1 = b ? d1.y : d1.x;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    acc[l] = b ? fmaf(c[l], l & 2 ? e1 : e0, acc[l]) : c[l]*(l & 2 ? e1 : e0);
                }
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                acc[l] *= scale[(l & 1) + ((l >> 2) & 1)*2];
            }
            if (p >= RING_NSUM) {
                ring_bar_sync(bar_free + is, nt_sum);
            }
            float4 * o = (float4 *) (parts + (is*RING_NPC + warp)*256) + lane*2;
            o[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            o[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
            ring_bar_arrive(bar_ready + is, nt_sum);
        }
    } else {
        // a lane adds the 4 block pairs of all pieces for rows r and r + 4 of column c
        const int c = lane & 7;
        const int r = lane >> 3;
        const float * o = parts + (((r & 1) | (c & 2))*8) + ((r & 2) | (c & 5));
        for (int p = 0; p < np; ++p) {
            const int is = p % RING_NSUM;
            ring_bar_sync(bar_ready + is, nt_sum);
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int i = 0; i < RING_NPC*4; ++i) {
                const int j = is*RING_NPC*256 + (i/4)*256 + (i % 4)*32;
                s0 += o[j];
                s1 += o[j + 128];
            }
            if (p + RING_NSUM < np) {
                ring_bar_arrive(bar_free + is, nt_sum);
            }
            const bool mine = p % RING_NKS == ks;
            float * out = mine ? own + (p/RING_NKS)*RING_GROUP_FLOATS : sent;
            out[c*8 + r]     = s0;
            out[c*8 + r + 4] = s1;
            if (!mine) {
                __syncwarp();
                if (lane < nl) {
                    ring_line_st(line(p, ks) + lane, make_uint4(__float_as_uint(sent[lane*3]), __float_as_uint(sent[lane*3 + 1]), __float_as_uint(sent[lane*3 + 2]), tag));
                }
                __syncwarp();
            }
        }
    }

    // values 3*j .. 3*j + 2 of the o-th row group of this block's turn: the sums of the K ranges, always added in the same order
    const auto finish = [&](const int o, const int j) {
        const int p = o*RING_NKS + ks;
        const int g = g0 + p;
        float v[3] = { 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int i = 0; i < RING_NKS; ++i) {
            if (i == ks) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    v[k] += own[o*RING_GROUP_FLOATS + j*3 + k];
                }
            } else {
                const uint4 * l = line(p, i) + j;
                uint4 q;
                if (!ggml_cuda_spin_until([&]() { q = ring_line_ld(l); return q.w == tag; })) {
                    ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_RING, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
                }
                v[0] += __uint_as_float(q.x);
                v[1] += __uint_as_float(q.y);
                v[2] += __uint_as_float(q.z);
            }
        }
        float * dst      = g < a.end[0] ? a.dst[0] : g < a.end[1] ? a.dst[1] : a.dst[2];
        const int stride = g < a.end[0] ? a.stride_col_dst[0] : g < a.end[1] ? a.stride_col_dst[1] : a.stride_col_dst[2];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int e = j*3 + k;
            if (e < a.ncols*8) {
                dst[(size_t) (e >> 3)*stride + g*8 + (e & 7)] = v[k];
            }
        }
    };

    // The loader warps end first and take the row groups the reducer is past: the last buffer a team got was freed in phase np - 2*RING_NBUF or
    //   later, by compute warps that had waited for the reducer to end phase np - 2*RING_NBUF - 2 - RING_NSUM.
    const int nown  = (np - ks + RING_NKS - 1)/RING_NKS;
    const int early = max(np - 2*RING_NBUF - 2 - RING_NSUM - ks, 0)/RING_NKS;
    if (warp > RING_NPC) {
        for (int e = threadIdx.x - (RING_NPC + 1)*WARP_SIZE; e < early*nl; e += RING_TEAM*RING_NBUF*WARP_SIZE) {
            finish(e/nl, e % nl);
        }
    }
    ring_bar_sync(bar_end, RING_WARPS*WARP_SIZE);
    for (int e = threadIdx.x; e < (nown - early)*nl; e += RING_WARPS*WARP_SIZE) {
        finish(early + e/nl, e % nl);
    }
    // thread 0 of K range 0 finished part of a row group: it has lines of all K ranges, so every block of the group has read the launch number
    if (ks == 0 && threadIdx.x == 0) {
        *(volatile unsigned int *) epoch = tag;
    }
}

bool ggml_cuda_mmvq_ring_rows_ok(const int n_mats, const int64_t nrows) {
    return nrows % 8 == 0 && nrows/8 >= GGML_CUDA_MMVQ_RING_BLOCKS && (n_mats == 1 || nrows <= GGML_CUDA_MMVQ_RING_MAX_ROWS);
}

void ggml_cuda_mmvq_ring(const ggml_cuda_mmvq_ring_mat * mats, const int n_mats, const size_t stride_row_x, const float * y, const int stride_col_y,
        const int ncols, unsigned int * flags, cudaStream_t stream) {
    GGML_ASSERT(n_mats >= 1 && n_mats <= 3 && ncols >= 1 && ncols <= 8);

    if (n_mats == 1 && mats[0].nrows > GGML_CUDA_MMVQ_RING_MAX_ROWS) {
        const int64_t n_groups = mats[0].nrows/8;
        const int64_t n_parts  = (n_groups*8 + GGML_CUDA_MMVQ_RING_MAX_ROWS - 1)/GGML_CUDA_MMVQ_RING_MAX_ROWS;
        for (int64_t i = 0; i < n_parts; ++i) {
            const int64_t row0 = i*n_groups/n_parts*8;
            const int64_t row1 = (i + 1)*n_groups/n_parts*8;
            const ggml_cuda_mmvq_ring_mat part = { (const char *) mats[0].x + row0*stride_row_x, mats[0].dst + row0, (int) (row1 - row0), mats[0].stride_col_dst };
            ggml_cuda_mmvq_ring(&part, 1, stride_row_x, y, stride_col_y, ncols, flags, stream);
        }
        return;
    }

    mmvq_ring_args args = {};
    int ng = 0;
    for (int i = 0; i < 3; ++i) {
        const ggml_cuda_mmvq_ring_mat & m = mats[std::min(i, n_mats - 1)];
        if (i < n_mats) {
            GGML_ASSERT(m.nrows % 8 == 0);
            args.x[i]              = (const char *) m.x - (size_t) ng*8*stride_row_x;
            args.dst[i]            = m.dst - (size_t) ng*8;
            args.stride_col_dst[i] = m.stride_col_dst;
            ng += m.nrows/8;
        }
        if (i < 2) {
            args.end[i] = ng;
        }
    }
    GGML_ASSERT(ggml_cuda_mmvq_ring_rows_ok(n_mats, (int64_t) ng*8));

    args.stride_row_x = (unsigned int) stride_row_x;
    args.y            = y;
    args.stride_col_y = stride_col_y;
    args.ncols        = ncols;
    args.groups_min   = ng / GGML_CUDA_MMVQ_RING_BLOCKS;
    args.groups_rest  = ng % GGML_CUDA_MMVQ_RING_BLOCKS;
    args.flags        = flags;

    const int    np_max = args.groups_min + (args.groups_rest > 0 ? 1 : 0);
    const size_t smem   = RING_SMEM((np_max + RING_NKS - 1)/RING_NKS);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_vec_q8_0_ring, RING_SMEM((GGML_CUDA_MMVQ_RING_GROUPS + RING_NKS - 1)/RING_NKS));
    mul_mat_vec_q8_0_ring<<<dim3(RING_NKS, GGML_CUDA_MMVQ_RING_BLOCKS), RING_WARPS*WARP_SIZE, smem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}
