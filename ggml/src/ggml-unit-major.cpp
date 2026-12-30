#include "ggml-unit-major.h"

#include "ggml-backend-impl.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

static_assert(sizeof(block_q5_1) == 24, "the layouts have the same size");

// found without a lock: every thread of every MUL_MAT_ID asks
struct ggml_unit_major_entry {
    std::atomic<uintptr_t> base{0};
    std::atomic<uintptr_t> end{0};
    ggml_unit_major        info   = {};
    ggml_backend_buffer_t  buffer = nullptr;
};

static constexpr int         GGML_UNIT_MAJOR_MAX = 1024;
static ggml_unit_major_entry g_entries[GGML_UNIT_MAJOR_MAX];
static std::atomic<int>      g_n_entries{0};
static std::mutex            g_mutex;

bool ggml_unit_major_find(const void * p, ggml_unit_major * res) {
    const int       n = g_n_entries.load(std::memory_order_acquire);
    const uintptr_t a = (uintptr_t) p;
    for (int i = 0; i < n; i++) {
        const uintptr_t base = g_entries[i].base.load(std::memory_order_acquire);
        if (base != 0 && a >= base && a < g_entries[i].end.load(std::memory_order_relaxed)) {
            if (res != nullptr) {
                *res = g_entries[i].info;
            }
            return true;
        }
    }
    return false;
}

static void ggml_unit_major_from_rows(const block_q5_1 * src, uint8_t * dst, int64_t n_rows, int64_t n_blocks) {
    const int64_t unit = n_rows*5/8;
    memset(dst, 0, n_rows*n_blocks*sizeof(block_q5_1));
    for (int64_t k = 0; k < n_blocks; k++) {
        uint8_t  * rec = dst + k*n_rows*sizeof(block_q5_1);
        uint16_t * d   = (uint16_t *) rec;
        uint8_t  * u   = rec + 4*n_rows;
        for (int64_t c = 0; c < n_rows/64; c++) {
            uint8_t q[32][64]; // [unit][place]
            for (int r = 0; r < 64; r++) {
                const block_q5_1 & b = src[(64*c + r)*n_blocks + k];
                const int p = ggml_unit_major_pos(r);
                d[64*c + r]          = b.d;
                d[64*c + r + n_rows] = b.m;
                uint32_t qh;
                memcpy(&qh, b.qh, sizeof(qh));
                for (int j = 0; j < 16; j++) {
                    q[j     ][p] = (b.qs[j] & 0x0F) | (((qh >>  j      ) & 1) << 4);
                    q[j + 16][p] = (b.qs[j] >>   4) | (((qh >> (j + 16)) & 1) << 4);
                }
            }
            for (int j = 0; j < 32; j++) {
                uint8_t * lo = u + j*unit + 32*c;
                uint8_t * hi = u + j*unit + n_rows/2 + 8*c;
                for (int i = 0; i < 32; i++) {
                    lo[i] = (q[j][2*i] & 0x0F) | (uint8_t) (q[j][2*i + 1] << 4);
                }
                for (int i = 0; i < 64; i++) {
                    hi[i/8] |= (q[j][i] >> 4) << (i % 8);
                }
            }
        }
    }
}

void ggml_unit_major_to_rows(const void * src, void * dst, int64_t n_rows, int64_t n_blocks) {
    const int64_t unit = n_rows*5/8;
    block_q5_1 *  res  = (block_q5_1 *) dst;
    for (int64_t k = 0; k < n_blocks; k++) {
        const uint8_t  * rec = (const uint8_t *) src + k*n_rows*sizeof(block_q5_1);
        const uint16_t * d   = (const uint16_t *) rec;
        const uint8_t  * u   = rec + 4*n_rows;
        for (int64_t r = 0; r < n_rows; r++) {
            const int64_t c = r/64;
            const int     p = ggml_unit_major_pos(r % 64);
            block_q5_1 b = {};
            b.d = d[r];
            b.m = d[r + n_rows];
            uint32_t qh = 0;
            for (int j = 0; j < 32; j++) {
                const int lo = (u[j*unit + 32*c + p/2] >> (4*(p % 2))) & 0x0F;
                const int hi = (u[j*unit + n_rows/2 + 8*c + p/8] >> (p % 8)) & 1;
                b.qs[j % 16] |= lo << (j < 16 ? 0 : 4);
                qh |= (uint32_t) hi << j;
            }
            memcpy(b.qh, &qh, sizeof(qh));
            res[r*n_blocks + k] = b;
        }
    }
}

bool ggml_unit_major_apply(const ggml_tensor * w) {
    // a buffer that does not own its memory maps the model file
    if (w->type != GGML_TYPE_Q5_1 || w->ne[1] % 64 != 0 || w->ne[2] <= 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
            w->data == nullptr || w->view_src != nullptr || w->extra != nullptr || w->buffer == nullptr ||
            w->buffer->iface.free_buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
        return false;
    }
    if (ggml_unit_major_find(w->data, nullptr)) {
        return true;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    int slot = 0;
    while (slot < GGML_UNIT_MAJOR_MAX && g_entries[slot].base.load() != 0) {
        slot++;
    }
    if (slot == GGML_UNIT_MAJOR_MAX) {
        return false;
    }

    ggml_unit_major_entry & entry = g_entries[slot];
    entry.info   = { (const char *) w->data, w->nb[2], w->ne[2], w->ne[1], w->ne[0]/32 };
    entry.buffer = w->buffer;

    std::atomic<int64_t> next{0};
    auto work = [&]() {
        std::vector<char> tmp(entry.info.expert_bytes);
        for (int64_t e = next++; e < entry.info.n_expert; e = next++) {
            char * x = (char *) w->data + e*entry.info.expert_bytes;
            memcpy(tmp.data(), x, tmp.size());
            ggml_unit_major_from_rows((const block_q5_1 *) tmp.data(), (uint8_t *) x, entry.info.n_rows, entry.info.n_blocks);
        }
    };
    const int n_threads = (int) std::min<int64_t>(std::max(1u, std::thread::hardware_concurrency()), entry.info.n_expert);
    std::vector<std::thread> threads;
    for (int t = 1; t < n_threads; t++) {
        threads.emplace_back(work);
    }
    work();
    for (std::thread & t : threads) {
        t.join();
    }

    entry.end.store((uintptr_t) w->data + ggml_nbytes(w));
    entry.base.store((uintptr_t) w->data, std::memory_order_release);
    g_n_entries.store(std::max(g_n_entries.load(), slot + 1), std::memory_order_release);
    return true;
}

void ggml_unit_major_buffer_freed(ggml_backend_buffer_t buffer) {
    if (g_n_entries.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    for (ggml_unit_major_entry & entry : g_entries) {
        if (entry.base.load() != 0 && entry.buffer == buffer) {
            entry.base.store(0);
        }
    }
}
