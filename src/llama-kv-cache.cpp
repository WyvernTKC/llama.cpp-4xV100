#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer,
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), kpool_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t((2u*(1 + n_stream) + 2)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // keep the K/V of the sparse attention layers in a file in mmap_dir, mapped to host memory
    // a no-alloc load picks the same layers, so --fit sees them in host memory and reserves the same graphs
    const char * file_dir = (other || mmap_dir == nullptr || mmap_dir[0] == '\0') ? nullptr : mmap_dir;
    ggml_context_ptr ctx_file;

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        const bool in_file = file_dir != nullptr && !is_indexer && name_tag[0] == '\0' &&
                             (filter_mmap == nullptr || filter_mmap(il));

        ggml_context * ctx = nullptr;
        if (in_file) {
            if (!ctx_file) {
                ggml_init_params params = {
                    /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ctx_file.reset(ggml_init(params));
            }
            ctx = ctx_file.get();
            kv_file_layers.insert(il);
        } else {
            ctx = ctx_for_buft(buft);
        }
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla && n_embd_v_gqa > 0; // a key-only cache (an indexer) sets a zero V head size

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        // page-sparse decode (LLAMA_SPARSE_DECODE) keeps per-page K statistics, f16 unless LLAMA_SPARSE_DECODE_STATS=f32
        ggml_tensor * ps = nullptr;
        if (getenv("LLAMA_SPARSE_DECODE") && has_k && n_stream == 1 && kv_size % 64 == 0) {
            const char * e = getenv("LLAMA_SPARSE_DECODE_STATS");
            const ggml_type type_ps = e && strcmp(e, "f32") == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16;
            ps = ggml_new_tensor_3d(ctx, type_ps, 4*hparams.n_embd_head_k(il), hparams.n_head_kv(il), kv_size/64);
            ggml_format_name(ps, "cache_%sps_l%d", name_tag, il);
        }
        // the last chunk list per q head, for LLAMA_SPARSE_DECODE_REUSE. Whole on every device of -sm tensor: a device
        //   keeps the lists of its own heads in the first rows
        ggml_tensor * pl = nullptr;
        if (ps && getenv("LLAMA_SPARSE_DECODE_REUSE")) {
            pl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2*(kv_size/64) + 1, hparams.n_head(il));
            ggml_format_name(pl, "cache_%spl_l%d", name_tag, il);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream });
        layers.back().pl = pl;
        layers.back().ps = ps; // by name: a field added before it must not take its place
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            // Owning storage and reading storage are separate questions. A layer with no storage of
            // its own is exactly the one that needs to borrow, so neither has_kv() nor the filter
            // decides this. What decides it is whether this cache holds the source rows: an iswa
            // pair gives both halves the same callback and each half owns only one window type.
            const auto it = map_layer_ids.find(il_reuse);

            if (it == map_layer_ids.end()) {
                GGML_ASSERT(filter && !filter(il) && "reuse source layer is missing from the cache that serves it");

                LLAMA_LOG_DEBUG("%s: - layer %3d: source layer %d is in the other cache\n", __func__, il, il_reuse);
                continue;
            }

            map_layer_ids[il] = it->second;

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    if (ctx_file && no_alloc) {
        // no file: an empty buffer of the file's type, so the breakdown counts host memory and the graphs gather as in a real load
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            t->buffer = buf;
        }
        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
    } else if (ctx_file) {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#else
        const size_t page = 4096;

        size_t size = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), page);
            }
        }

        std::string path = std::string(file_dir) + "/llama-kv-XXXXXX";
        kv_file = std::make_unique<kv_file_map>();
        kv_file->fd = mkstemp(path.data());
        if (kv_file->fd < 0) {
            throw std::runtime_error("kv_offload_dir: cannot create " + path);
        }
        unlink(path.c_str());

        // sparse file: reads as zeros, uses no disk space until written
        if (ftruncate(kv_file->fd, size) != 0) {
            throw std::runtime_error("kv_offload_dir: ftruncate failed");
        }
        kv_file->addr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, kv_file->fd, 0);
        if (kv_file->addr == MAP_FAILED) {
            kv_file->addr = nullptr;
            throw std::runtime_error("kv_offload_dir: mmap failed");
        }
        kv_file->size = size;

        // decode reads few rows per layer: no readahead
        madvise(kv_file->addr, size, MADV_RANDOM);

        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(kv_file->addr, size);

        size_t offs = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                ggml_backend_tensor_alloc(buf, t, (char *) kv_file->addr + offs);
                offs += GGML_PAD(ggml_nbytes(t), page);
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src != nullptr) {
                ggml_backend_view_init(t);
            }
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB (%zu layers, file-backed in %s)\n", __func__,
                "mmap", size/1024.0/1024.0, kv_file_layers.size(), file_dir);

        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
#endif
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        // a cache with no layers leaves n_embd_head_k_all at 0, which every power of two divides
        if (attn_rot_k && n_embd_head_k_all > 0) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    // the layers on one buffer type share one K and one V matrix
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    std::map<std::pair<ggml_backend_buffer_type_t, bool>, ggml_tensor *> rot_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            // the rotation runs with q/k/v on the device, not with a file-backed cache
            const auto buft = layer_in_file(layer.il) ? ggml_backend_dev_buffer_type(model.dev_layer(layer.il))
                                                      : ggml_backend_buffer_get_type(cache->buffer);
            auto & rot = rot_map[{ buft, is_k }];
            if (!rot) {
                auto & ctx = ctx_map[buft];
                if (!ctx) {
                    ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
                    ctx.reset(ggml_init(params));
                    if (!ctx) {
                        throw std::runtime_error("failed to create ggml context for rotation matrices");
                    }
                }

                rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
                ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            }
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & it : rot_map) {
            ggml_tensor * t = it.second;
            ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
        }
    }
}

void llama_kv_cache::init_kpool(uint32_t kpool, uint32_t n_key) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_DSA_KPOOL_CONST");
        return env == nullptr || atoi(env) != 0;
    }();
    static const bool with_keys = [] {
        const char * env = getenv("LLAMA_DSA_KPOOL_KEYS");
        return env == nullptr || atoi(env) != 0;
    }();
    const int64_t n_pool = get_size()/kpool;
    if (!enabled || layers.empty() || other || n_stream != 1 || n_pool == 0) {
        return;
    }

    this->kpool = kpool;

    // the layers on one buffer type share the lists
    std::map<ggml_backend_buffer_type_t, std::pair<ggml_tensor *, ggml_tensor *>> lists;
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_keys;
    for (auto & layer : layers) {
        const auto buft = ggml_backend_buffer_get_type(layer.k->buffer);
        if (with_keys) {
            auto & ctx = ctx_keys[buft];
            if (!ctx) {
                ggml_init_params params = { layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for the pool keys");
                }
            }
            layer.kpool_keys = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_key, n_pool);
            ggml_format_name(layer.kpool_keys, "cache_kpool_keys_l%d", layer.il);
        }
        auto & [idxs, pos] = lists[buft];
        if (!idxs) {
            ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx { ggml_init(params) };
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for the pool lists");
            }
            idxs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, kpool, n_pool);
            pos  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_pool);
            ggml_format_name(idxs, "cache_kpool_idxs_l%d", layer.il);
            ggml_format_name(pos,  "cache_kpool_pos_l%d",  layer.il);

            auto * buf = kpool_bufs.emplace(std::move(ctx), buft, "pool lists");
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %10s pool list buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
        }
        layer.kpool_idxs = idxs;
        layer.kpool_pos  = pos;
    }
    for (auto & [buft, ctx] : ctx_keys) {
        auto * buf = kpool_bufs.emplace(std::move(ctx), buft, "pool keys");
        if (!kpool_bufs.no_alloc) {
            ggml_backend_buffer_clear(buf, 0); // the scores of the pools without a key are masked, they must be finite
        }
        LLAMA_LOG_INFO("%s: %10s pool key buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!kpool_bufs.no_alloc) {
        std::vector<int32_t> data(kpool*n_pool);
        for (const auto & [_, list] : lists) {
            std::iota(data.begin(), data.end(), 0);
            ggml_backend_tensor_set(list.first, data.data(), 0, ggml_nbytes(list.first));
            for (int64_t p = 0; p < n_pool; ++p) {
                data[p] = (int32_t) (kpool*p);
            }
            ggml_backend_tensor_set(list.second, data.data(), 0, ggml_nbytes(list.second));
        }
    }
}

bool llama_kv_cache::can_kpool_const(const llama_ubatch & ubatch) const {
    if (!cells_linear || layers.empty() || layers[0].kpool_idxs == nullptr) {
        return false;
    }
    // the n cells of the sequence hold n positions up to n - 1: they are the cells 0..n - 1, the last one that of the token
    const uint32_t n = get_n_seq_cells(ubatch);
    return n > 0 && ubatch.pos[0] == (llama_pos) (n - 1);
}

bool llama_kv_cache::has_kpool_keys() const {
    return !layers.empty() && layers[0].kpool_keys != nullptr;
}

bool llama_kv_cache::can_kpool_keys(const llama_ubatch & ubatch) const {
    if (!has_kpool_keys() || !can_kpool_const(ubatch)) {
        return false;
    }
    const uint32_t group = ubatch.pos[0]/kpool;
    return group > 0 && kpool_n_keys + 1 >= group;
}

void llama_kv_cache::set_kpool_keys(const llama_ubatch & ubatch, bool next) {
    if (next) {
        kpool_n_next = ubatch.pos[0]/kpool;
        return;
    }
    // the pools of the graph are those of the constant lists if the cells are 0..n - 1, all of the sequence of the ubatch
    const auto & cells = v_cells[0];
    const uint32_t n = cells.get_used();
    const bool regular = cells_linear && cells.used_max_p1() == n && ubatch.n_seqs_unq == 1 && cells.seq_n_cells(ubatch.seq_id_unq[0]) == n;
    kpool_n_next = regular ? n/kpool : 0;
}

ggml_tensor * llama_kv_cache::get_kpool_keys(ggml_context * ctx, int32_t il, uint32_t n_pool) const {
    ggml_tensor * keys = layers[map_layer_ids.at(il)].kpool_keys;
    GGML_ASSERT(n_pool <= keys->ne[1]);
    return ggml_view_3d(ctx, keys, keys->ne[0], 1, n_pool, keys->nb[1], keys->nb[1], 0);
}

ggml_tensor * llama_kv_cache::cpy_kpool_key(ggml_context * ctx, ggml_tensor * key, ggml_tensor * pool, int32_t il, uint32_t n_pool) const {
    ggml_tensor * keys = layers[map_layer_ids.at(il)].kpool_keys;
    GGML_ASSERT(n_pool <= keys->ne[1]);
    keys = ggml_set_rows(ctx, keys, ggml_reshape_2d(ctx, key, keys->ne[0], 1), pool);
    return ggml_view_3d(ctx, keys, keys->ne[0], 1, n_pool, keys->nb[1], keys->nb[1], 0);
}

ggml_tensor * llama_kv_cache::get_kpool_idxs(ggml_context * ctx, int32_t il, uint32_t n_pool) const {
    ggml_tensor * idxs = layers[map_layer_ids.at(il)].kpool_idxs;
    GGML_ASSERT(n_pool <= idxs->ne[1]);
    return ggml_view_2d(ctx, idxs, idxs->ne[0], n_pool, idxs->nb[1], 0);
}

ggml_tensor * llama_kv_cache::get_kpool_pos(ggml_context * ctx, int32_t il, uint32_t n_pool) const {
    ggml_tensor * pos = layers[map_layer_ids.at(il)].kpool_pos;
    GGML_ASSERT(n_pool <= pos->ne[0]);
    return ggml_view_1d(ctx, pos, n_pool, 0);
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    // an empty cache: every page gets its statistics again as it fills
    sp_ordered = n_stream == 1;
    sp_dirty   = false;
    sp_picks   = {};

    cells_linear = n_stream == 1;
    kpool_n_keys = 0;
    kpool_n_next = -1;

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
#if defined(__linux__) || defined(__APPLE__)
            if (kv_file && ggml_backend_buffer_get_base(buf.get()) == kv_file->addr) {
                // drop the pages: the file reads as zeros again and stays sparse, the mapping stays valid
                const bool ok = ftruncate(kv_file->fd, 0) == 0 && ftruncate(kv_file->fd, kv_file->size) == 0;
                GGML_ASSERT(ok && "kv_offload_dir: ftruncate failed");
                continue;
            }
#endif
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

uint32_t llama_kv_cache::n_layers_in_file() const {
    return kv_file_layers.size();
}

// the file is a CPU_Mapped buffer, which a KV cache uses for nothing else
static ggml_backend_buffer_type_t kv_file_buft() {
    static ggml_backend_buffer_type_t buft = [] {
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        ggml_backend_buffer_type_t res = ggml_backend_buffer_get_type(buf);
        ggml_backend_buffer_free(buf);
        return res;
    }();
    return buft;
}

bool llama_kv_cache::tensor_in_file(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer != nullptr && ggml_backend_buffer_get_type(base->buffer) == kv_file_buft();
}

llama_kv_cache::kv_file_map::~kv_file_map() {
#if defined(__linux__) || defined(__APPLE__)
    if (addr) {
        munmap(addr, size);
    }
    if (fd >= 0) {
        close(fd);
    }
#endif
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        if (new_head != cells.size()) {
            kpool_n_next = -1;
            kpool_cut_keys(new_head);
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            const uint32_t i_end = cells.used_max_p1();
            for (uint32_t i = cells.used_min(); i < i_end; ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
        kpool_n_keys = 0;
        kpool_n_next = -1;
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        sparse_rescan();

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    sparse_rescan();

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    sparse_rescan();
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;

    // the keys are rotated by the K-shift: page statistics of every page again
    sp_dirty = true;
    sparse_rescan();
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }

    sp_dirty = true;
    sparse_rescan();
}

bool llama_kv_cache::sparse_reuse_picks(int64_t cell, int32_t n_top, int32_t n_max) {
    auto & l = sp_picks;
    // the window of recent cells is part of the lists: they hold until it takes a new chunk of 32 cells or drops a page
    const bool same = l.cell >= 0 && cell == l.cell + 1 && cell/32 == l.cell/32 && (cell - 63)/64 == (l.cell - 63)/64 && n_top == l.n_top;
    l.age   = same && l.age + 1 < n_max ? l.age + 1 : 0;
    l.cell  = cell;
    l.n_top = n_top;
    return l.age > 0;
}

void llama_kv_cache::sparse_rescan() {
    sp_picks = {};
    kpool_n_keys = 0;
    kpool_n_next = -1;
    cells_linear = n_stream == 1;
    if (cells_linear) {
        const auto & cells = v_cells[0];
        const bool planes = hparams.n_pos_per_embd() > 1;
        const uint32_t i_end = cells.used_max_p1();
        for (uint32_t i = cells.used_min(); i < i_end && cells_linear; ++i) {
            if (cells.is_empty(i)) {
                continue;
            }
            const llama_pos p = cells.pos_get(i);
            cells_linear = p == (llama_pos) i && (!planes || (cells.ext_get(i).x == p && cells.ext_get(i).y == p));
        }
    }

    sp_ordered = n_stream == 1;
    if (!sp_ordered) {
        return;
    }
    const auto & cells = v_cells[0];
    llama_pos last = -1;
    const uint32_t i_end = cells.used_max_p1();
    for (uint32_t i = cells.used_min(); i < i_end && sp_ordered; ++i) {
        if (cells.is_empty(i)) {
            continue;
        }
        const llama_pos p = cells.pos_get(i);
        sp_ordered = cells.seq_count(i) == 1 && cells.seq_has(i, 0) && p >= last;
        last = p;
    }
    // no graph keeps the page statistics of an unordered cache
    sp_dirty = sp_dirty || !sp_ordered;
}

void llama_kv_cache::sparse_track(const slot_info & sinfo, const llama_ubatch & ubatch) {
    if (ubatch.n_tokens != 1) {
        sp_picks = {};
    }
    // cells that were removed leave no trace: an empty cache is linear again
    cells_linear = n_stream == 1 && sinfo.n_stream() == 1 && sinfo.size() == ubatch.n_tokens &&
        (hparams.n_pos_per_embd() == 1 || ubatch.is_pos_2d()) && (cells_linear || v_cells[0].get_used() == 0);
    const uint32_t n_planes = std::min(ubatch.n_pos, 3u);
    for (uint32_t i = 0; i < ubatch.n_tokens && cells_linear; ++i) {
        for (uint32_t j = 0; j < n_planes; ++j) {
            cells_linear = cells_linear && ubatch.pos[j*ubatch.n_tokens + i] == (llama_pos) sinfo.idxs[0][i];
        }
    }
    if (kpool_n_next >= 0) {
        kpool_n_keys = kpool_n_next;
        kpool_n_next = -1;
    }
    for (const auto & idxs : sinfo.idxs) {
        for (const uint32_t idx : idxs) {
            kpool_cut_keys(idx);
        }
    }

    if (!sp_ordered) {
        return;
    }
    if (n_stream != 1 || sinfo.n_stream() != 1 || ubatch.n_tokens != sinfo.size()) {
        sp_ordered = false;
        sp_dirty   = true;
        return;
    }
    // the ubatch extends sequence 0 behind its last cell, in position order (equal positions: an M-RoPE image)
    const auto & cells = v_cells[sinfo.strm[0]];
    uint32_t  next = cells.used_max_p1();
    llama_pos last = next > 0 ? cells.pos_get(next - 1) : -1;
    for (uint32_t i = 0; i < ubatch.n_tokens && sp_ordered; ++i) {
        const uint32_t idx = sinfo.idxs[0][i];
        sp_ordered = idx >= next && ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == 0 && ubatch.pos[i] >= last;
        next = idx + 1;
        last = ubatch.pos[i];
    }
    // no graph keeps the page statistics of an unordered cache
    sp_dirty = sp_dirty || !sp_ordered;
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto * bufs : { &attn_rot_bufs, &kpool_bufs }) {
        for (const auto & [buft, size] : bufs->memory_breakdown()) {
            ret[buft] += size;
        }
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells::backup> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        // a cache that shares the cells of another one never moves its own head (apply_ubatch and seq_rm skip it), so
        //   start where the owner of the cells would: from 0, every draft of a gemma4 assistant scanned all used cells
        uint32_t head_cur = (other ? other->v_heads : v_heads)[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

void llama_kv_cache::set_graph_reshape(bool enable) {
    graph_reshape = enable;
}

bool llama_kv_cache::reshapes_graph(uint32_t n_tokens) const {
    // flash attention only: the transposed V of the other path is read by ops that cannot follow
    return graph_reshape && !v_trans && n_tokens > 0 && n_tokens <= 8;
}

// A graph of a small ubatch is built for LLAMA_KV_RESHAPE_HEADROOM (8192) more than it needs and shrunk to it in
//   place, so it is only built again when the cache has grown past that. Its kq mask is allocated for the larger
//   n_kv: rows of a few tokens.
uint32_t llama_kv_cache::get_n_kv_graph(uint32_t n_tokens, uint32_t n_kv) const {
    if (!reshapes_graph(n_tokens)) {
        return n_kv;
    }
    static const uint32_t headroom = [] {
        const char * env = getenv("LLAMA_KV_RESHAPE_HEADROOM");
        return env != nullptr ? (uint32_t) std::max(0, atoi(env)) : 8192u;
    }();
    return std::max(n_kv, std::min(get_size(), GGML_PAD(n_kv + headroom, 256u)));
}

// A ubatch of a few tokens (a generation step, a draft, the tail of a prompt) pads 4x coarser: each time n_kv moves
//   on, its graph is built and captured again, ~40-60 ms under -sm tensor, which outweighs reading the padding
//   (2048 tokens: Ornith +2.4%, gemma-4-31B even). LLAMA_KV_PAD_SMALL sets it, 256 pads every ubatch alike.
// LLAMA_KV_PAD_LARGE=<n> (a power of two, default 256) pads the larger ubatches: a prompt's ubatches move n_kv on by
//   n_ubatch each, so at 256 every one builds and allocates its graph again; at 4x n_ubatch three in four reuse it.
static uint32_t llama_kv_n_pad(uint32_t n_tokens) {
    static const uint32_t n_pad_small = [] {
        const char * env = getenv("LLAMA_KV_PAD_SMALL");
        return env != nullptr ? std::max(256u, (uint32_t) atoi(env)) : 1024u;
    }();
    static const uint32_t n_pad_large = [] {
        const char * env = getenv("LLAMA_KV_PAD_LARGE");
        uint32_t n = 256u;
        while (env != nullptr && n < (uint32_t) std::max(0, atoi(env)) && n < (1u << 30)) {
            n *= 2;
        }
        return n;
    }();
    return n_tokens > 0 && n_tokens <= 8 ? n_pad_small : n_pad_large;
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo, uint32_t n_tokens) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = llama_kv_n_pad(n_tokens);

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = llama_kv_n_pad(ubatch.n_tokens);

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_ps(int32_t il) const {
    return layers[map_layer_ids.at(il)].ps;
}

ggml_tensor * llama_kv_cache::get_pl(int32_t il) const {
    return layers[map_layer_ids.at(il)].pl;
}

bool llama_kv_cache::sparse_has_stats() const {
    return std::any_of(layers.begin(), layers.end(), [](const kv_layer & l) { return l.ps != nullptr; });
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;

    int fast; // llama_kq_mask_fast
};

// LLAMA_KQ_MASK_FAST=0 scans every cell for every first row of a sequence, =1 not the prefix rows (kq_prefix_n), 2 default
static int llama_kq_mask_fast() {
    static const int mode = getenv("LLAMA_KQ_MASK_FAST") == nullptr ? 2 : atoi(getenv("LLAMA_KQ_MASK_FAST"));
    return mode;
}

// The used cells are [0, n), all of them of seq_id and none before lo: a causal row at p1 then keeps the cells [0, n)
//   but the ones after p1, which seq_pos holds at its end, without a scan of the cells. Returns n, or -1.
static int64_t kq_prefix_n(const llama_kv_cells & cells, llama_seq_id seq_id, llama_pos lo) {
    const uint32_t n = cells.get_used();
    if (n == 0 || cells.used_min() != 0 || cells.used_max_p1() != n || !cells.seq_has_all(seq_id) || cells.seq_pos_min(seq_id) < lo) {
        return -1;
    }
    return n;
}

// at most this many cells after the row, fewer than a chunk of the KV ranges
static constexpr int kq_tail_max = 64;
static_assert(kq_tail_max < GGML_KQ_RANGE_CHUNK, "kq_tail_max");

// the cells of seq_id after p1 into tail, their count, or -1 if there are more than kq_tail_max
static int kq_cells_after(const llama_kv_cells & cells, llama_seq_id seq_id, llama_pos p1, uint32_t * tail) {
    if (cells.seq_pos_max(seq_id) <= p1) {
        return 0;
    }
    const auto & sp = cells.seq_pos_get(seq_id);
    int n = 0;
    for (auto it = sp.upper_bound({ p1, std::numeric_limits<uint32_t>::max() }); it != sp.end(); ++it) {
        if (n == kq_tail_max) {
            return -1;
        }
        tail[n++] = it->second;
    }
    return n;
}

// the mask row of a prefix (kq_prefix_n) of n cells and the cells after the row
template<typename T, bool is_2d>
static void kq_prefix_row(T * row, int64_t n_kv, int64_t n, const uint32_t * tail, int n_tail, T keep, T drop,
        const llama_kv_cells & cells, llama_seq_id seq_id, const llama_ubatch * ubatch, uint32_t i) {
    const int64_t n_keep = std::min(n, n_kv);
    std::fill(row, row + n_keep, keep);
    std::fill(row + n_keep, row + n_kv, drop);
    for (int k = 0; k < n_tail; ++k) {
        if (tail[k] < n_kv) {
            row[tail[k]] = drop;
        }
    }
    if (is_2d) {
        // M-RoPE: a cell at the same position is also masked if it lies after the token in 2D
        const llama_pos p1_x = ubatch->pos[i + ubatch->n_tokens*2];
        const llama_pos p1_y = ubatch->pos[i + ubatch->n_tokens];
        cells.seq_cells_at(seq_id, ubatch->pos[i], [&](uint32_t j) {
            if (j < n_kv && cells.ext_get(j).is_2d_gt(p1_x, p1_y)) {
                row[j] = drop;
            }
        });
    }
}

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    uint32_t tail[kq_tail_max];

    // A decoded token is one row of one sequence that holds every used cell: a causal row keeps the cells with a
    //   position in [lo, p1], where lo is where the sliding window starts. Empty cells have position -1, so one
    //   compare per cell over the position array, or two fills for a prefix of the cells. LLAMA_KQ_MASK_FAST=0 takes
    //   the loop below. With kv_rows the compare reads the cell of each column, M-RoPE takes the loop below.
    if constexpr (causal && !alibi) {
        const llama_seq_id seq_id = ubatch->seq_id[0][0];
        const auto & cells = v_cells.at(seq_to_stream[seq_id]);
        if (args.fast >= 1 && ubatch->n_tokens == 1 && n_stream == 1 && cells.seq_has_all(seq_id) && n_kv <= (int64_t) cells.size() &&
                (rows_all == nullptr || !is_2d)) {
            const llama_pos p1 = ubatch->pos[0];
            llama_pos lo = 0;
            if (swa) {
                switch (swa_type) {
                    case LLAMA_SWA_TYPE_STANDARD:  lo = p1 - (llama_pos) n_swa + 1;                      break;
                    case LLAMA_SWA_TYPE_CHUNKED:   lo = (p1 / (llama_pos) n_swa) * (llama_pos) n_swa;     break;
                    case LLAMA_SWA_TYPE_SYMMETRIC: lo = p1 - (llama_pos) n_swa/2;                       break;
                    case LLAMA_SWA_TYPE_NONE:                                                           break;
                }
                lo = std::max<llama_pos>(lo, 0);
            }
            if (args.fast >= 2 && rows_all == nullptr) {
                const int64_t n = kq_prefix_n(cells, seq_id, lo);
                const int n_tail = n < 0 ? -1 : kq_cells_after(cells, seq_id, p1, tail);
                if (n_tail >= 0) {
                    kq_prefix_row<T, is_2d>(data, n_kv, n, tail, n_tail, mask_keep, mask_drop, cells, seq_id, ubatch, 0);
                    return;
                }
            }
            const llama_pos * pos = cells.pos_data();
            // one unsigned compare per cell: lo <= pos <= p1, and an empty cell (-1) wraps around above the range
            static_assert(sizeof(T) == 2 || sizeof(T) == 4, "mask type");
            using U = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
            U keep_bits, drop_bits;
            memcpy(&keep_bits, &mask_keep, sizeof(U));
            memcpy(&drop_bits, &mask_drop, sizeof(U));
            const uint32_t span = (uint32_t) (p1 - lo);
            U * out = (U *) data;
            if (rows_all) {
                for (int64_t c = 0; c < n_kv; ++c) {
                    const int32_t j = rows_all[c]; // negative for padding
                    const U keep = (U) 0 - (U) (j >= 0 && (uint32_t) (pos[j] - lo) <= span);
                    out[c] = (U) ((keep & keep_bits) | (~keep & drop_bits));
                }
                return;
            }
            for (int64_t j = 0; j < n_kv; ++j) {
                const U keep = (U) 0 - (U) ((uint32_t) (pos[j] - lo) <= span);
                out[j] = (U) ((keep & keep_bits) | (~keep & drop_bits));
            }
            if (is_2d) {
                // M-RoPE: a cell at the same position is also masked if it lies after the token in 2D
                const llama_pos p1_x = ubatch->pos[ubatch->n_tokens*2];
                const llama_pos p1_y = ubatch->pos[ubatch->n_tokens];
                cells.seq_cells_at(seq_id, p1, [&](uint32_t j) {
                    if (j < n_kv && cells.ext_get(j).is_2d_gt(p1_x, p1_y)) {
                        data[j] = mask_drop;
                    }
                });
            }
            return;
        }
    }

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    // a row that starts from the finished row of its sequence: its token, the stream, and the row it copies
    struct deferred_row {
        uint32_t i;
        uint32_t s;
        uint32_t srct;
    };
    std::vector<deferred_row> deferred;
    // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence, per stream
    std::vector<std::unordered_map<llama_seq_id, std::vector<uint32_t>>> stream_idxs(n_stream);

    for (uint32_t s = 0; s < n_stream; ++s) {
        std::unordered_map<llama_seq_id, uint32_t>                 seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> & seq_idxs = stream_idxs[s];

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // the seq check in the cell loop below reads a 32 byte bitset per cell, which dominates
            // the loop at large n_kv - skip it when is_empty() already gives the same answer
            const bool seq_all = cells.seq_has_all(seq_id);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    // the copy and the patch of this row wait until every first row (and its cells) is done
                    deferred.push_back({ i, s, seq_srct[seq_id] });
                    continue;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            // the first row of a short batch (a verify step) over a prefix of the cells: the later rows redo the cells
            //   from seq_pos_min - n_swa - 32 on, as the loop below records them. The columns are the cells
            if constexpr (causal && !swa && !alibi) {
                const int64_t n = args.fast >= 2 && rows == nullptr ? kq_prefix_n(cells, seq_id, 0) : -1;
                const int n_tail = n < 0 ? -1 : kq_cells_after(cells, seq_id, p1, tail);
                if (n_tail >= 0) {
                    kq_prefix_row<T, is_2d>(data + idst, n_kv, n, tail, n_tail, mask_keep, mask_drop, cells, seq_id, ubatch, iq);
                    const auto & sp = cells.seq_pos_get(seq_id);
                    for (auto it = sp.lower_bound({ seq_pos_min[seq_id] - (int32_t) (n_swa + 32), 0 }); it != sp.end(); ++it) {
                        if (it->second < n_kv) {
                            idxs.push_back(it->second);
                        }
                    }
                    continue;
                }
            }

            for (uint32_t c = 0; c < n_kv; ++c) {
                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!seq_all && !cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                    if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                        idxs.push_back(c);
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }

    // The deferred rows copy the row of the first token of their sequence and redo only the cells near the batch:
    //   n_kv values and ~n_tokens decisions each, 60 to 100 ms at 4096 tokens over 15k cells on one thread, and
    //   on a meta backend that time is spent with the GPUs idle after every sync. The rows are independent.
    auto patch_rows = [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const deferred_row & d = deferred[r];
            const uint32_t i = d.i;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const bool seq_all = cells.seq_has_all(seq_id);

            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

            const llama_pos p1   = ubatch->pos[iq];
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;
            std::copy(data + n_kv*d.srct, data + n_kv*d.srct + n_kv, data + idst);

            const int32_t * rows = rows_all ? rows_all + d.s*n_kv : nullptr;

            // idxs holds mask columns
            const std::vector<uint32_t> & idxs = stream_idxs[d.s].at(seq_id);
            for (const uint32_t c : idxs) {
                const int32_t j = rows ? rows[c] : (int32_t) c;
                bool keep = j >= 0 && !cells.is_empty(j) && (seq_all || cells.seq_has(j, seq_id));
                if (keep) {
                    const llama_pos p0 = cells.pos_get(j);
                    if (causal) {
                        if (p0 > p1) {
                            keep = false;
                        } else if (is_2d && p0 == p1 && cells.ext_get(j).is_2d_gt(p1_x, p1_y)) {
                            keep = false;
                        }
                    }
                    if (keep && swa) {
                        const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                        if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                            keep = false;
                        }
                    }
                }
                data[idst + c] = keep ? mask_keep : mask_drop;
            }
        }
    };
    size_t work = 0;
    for (const deferred_row & d : deferred) {
        work += n_kv + stream_idxs[d.s].at(ubatch->seq_id[d.i][0]).size();
    }
    // once: on Windows hardware_concurrency is a GetLogicalProcessorInformationEx system call, ~1/6 of the mask's host
    //     time for each decoded token
    static const size_t n_threads_max = std::max<size_t>(1, std::thread::hardware_concurrency()/2);
    const size_t n_threads = std::min<size_t>({ (size_t) 16, n_threads_max,
        std::max<size_t>(1, work / (1u << 20)), deferred.size() });
    if (n_threads <= 1) {
        patch_rows(0, deferred.size());
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads - 1);
        const size_t per = (deferred.size() + n_threads - 1) / n_threads;
        for (size_t t = 1; t < n_threads; ++t) {
            const size_t r0 = std::min(deferred.size(), t*per);
            const size_t r1 = std::min(deferred.size(), r0 + per);
            if (r0 < r1) {
                workers.emplace_back(patch_rows, r0, r1);
            }
        }
        patch_rows(0, std::min(deferred.size(), per));
        for (std::thread & w : workers) {
            w.join();
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // a mask built on the devices (ggml_kq_mask, ggml_kq_mask_prefix) is not an input, only its rows are filled here
    if (attn_mask.raw && attn_mask.raw->buffer && (attn_mask.raw->flags & GGML_TENSOR_FLAG_INPUT)) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
            /*.fast             =*/ llama_kq_mask_fast(),
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

// A stream holds the tokens of one sequence here (see kq_mask_on_device), so a cell's visibility is its position or -1.
//   With kv_rows (filled first, see set_input_attn_mask) a stream is a slice and a column is the cell rows gives it.
void llama_kv_cache::set_input_kq_pos(ggml_tensor * dst_kv, ggml_tensor * dst_q, const llama_ubatch * ubatch, const ggml_tensor * rows) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst_kv->buffer) && ggml_backend_buffer_is_host(dst_q->buffer));

    const int64_t n_kv     = dst_kv->ne[0];
    const int64_t n_stream = dst_kv->ne[3];
    const int64_t n_tps    = dst_q->ne[0];
    GGML_ASSERT(n_tps*n_stream == (int64_t) ubatch->n_tokens);

    const int32_t * rows_all = nullptr;
    if (rows && rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(rows->buffer));
        GGML_ASSERT(rows->ne[0] == n_kv && rows->ne[1] == n_stream);
        rows_all = (const int32_t *) rows->data;
    }

    // I32, or F32 for positions the graph does arithmetic on (exact up to 2^24)
    GGML_ASSERT(dst_kv->type == dst_q->type && (dst_kv->type == GGML_TYPE_I32 || dst_kv->type == GGML_TYPE_F32));
    const bool f32 = dst_kv->type == GGML_TYPE_F32;
    auto put = [f32](void * data, int64_t i, int32_t v) {
        if (f32) {
            ((float *) data)[i] = (float) v;
        } else {
            ((int32_t *) data)[i] = v;
        }
    };

    for (int64_t s = 0; s < n_stream; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id[s*n_tps][0];

        const auto & cells = v_cells.at(seq_to_stream[seq_id]);
        GGML_ASSERT(n_kv <= (int64_t) cells.size());

        const bool seq_all = cells.seq_has_all(seq_id);

        if (rows_all) {
            const int32_t * r = rows_all + s*n_kv;
            for (int64_t c = 0; c < n_kv; ++c) {
                const int32_t j = r[c];
                const bool seen = j >= 0 && !cells.is_empty(j) && (seq_all || cells.seq_has(j, seq_id));
                put(dst_kv->data, s*n_kv + c, seen ? cells.pos_get(j) : -1);
            }
        } else
        for (int64_t j = 0; j < n_kv; ++j) {
            const bool seen = !cells.is_empty(j) && (seq_all || cells.seq_has(j, seq_id));
            put(dst_kv->data, s*n_kv + j, seen ? cells.pos_get(j) : -1);
        }
        for (int64_t i = 0; i < n_tps; ++i) {
            put(dst_q->data, s*n_tps + i, ubatch->pos[s*n_tps + i]);
        }
    }
}

// A causal row over a prefix of the cells (kq_prefix_n, with the window of the row) sees [0, n) but the cells after its
//   position and, for M-RoPE, the cells at its position that lie after it in 2D: as kq_prefix_row writes it.
bool llama_kv_cache::get_kq_prefix(int32_t * dst, int64_t n_desc, const llama_ubatch * ubatch, bool causal_attn) const {
    // as in set_input_attn_mask
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
        causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
    }
    if (!causal_attn || hparams.use_alibi || llama_kq_mask_fast() < 2 || n_desc < 2) {
        return false;
    }

    const int     n_drop_max = (int) std::min<int64_t>(n_desc - 2, kq_tail_max);
    const bool    is_2d      = ubatch->is_pos_2d();
    uint32_t      tail[kq_tail_max];

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const auto & cells = v_cells.at(seq_to_stream[seq_id]);

        const llama_pos p1 = ubatch->pos[i];
        llama_pos lo = 0;
        switch (swa_type) {
            case LLAMA_SWA_TYPE_STANDARD:  lo = p1 - (llama_pos) n_swa + 1;                  break;
            case LLAMA_SWA_TYPE_CHUNKED:   lo = (p1 / (llama_pos) n_swa) * (llama_pos) n_swa; break;
            case LLAMA_SWA_TYPE_SYMMETRIC: lo = p1 - (llama_pos) n_swa/2;                   break;
            case LLAMA_SWA_TYPE_NONE:                                                       break;
        }

        const int64_t n = kq_prefix_n(cells, seq_id, std::max<llama_pos>(lo, 0));
        int n_drop = n < 0 ? -1 : kq_cells_after(cells, seq_id, p1, tail);
        if (n_drop < 0 || n_drop > n_drop_max) {
            return false;
        }
        int32_t * d = dst ? dst + i*n_desc : nullptr;
        for (int k = 0; d && k < n_drop; ++k) {
            d[2 + k] = (int32_t) tail[k];
        }
        if (is_2d) {
            // M-RoPE: a cell at the same position is also masked if it lies after the token in 2D
            const llama_pos p1_x = ubatch->pos[i + ubatch->n_tokens*2];
            const llama_pos p1_y = ubatch->pos[i + ubatch->n_tokens];
            cells.seq_cells_at(seq_id, p1, [&](uint32_t j) {
                if (cells.ext_get(j).is_2d_gt(p1_x, p1_y)) {
                    if (d && n_drop < n_drop_max) {
                        d[2 + n_drop] = (int32_t) j;
                    }
                    n_drop++;
                }
            });
            if (n_drop > n_drop_max) {
                return false;
            }
        }
        if (d) {
            d[0] = (int32_t) n;
            d[1] = n_drop;
        }
    }

    return true;
}

// The KV ranges of the KQ mask rows, see ggml_flash_attn_ext_set_kv_ranges: per row {end, hole_begin, hole_end} in cells,
//   at a granularity of GGML_KQ_RANGE_CHUNK cells. A chunk can be seen by a row if a cell of the row's sequence in it
//   lies in the row's window of positions, from the smallest and largest position of those cells - an overestimate
//   where a chunk holds cells on both sides of the window, which only skips less. The end follows the last chunk a
//   row can see, the hole is the longest run of chunks below it that the row cannot. A sliding-window layer reads
//   the window of its ring instead of the ring, without scanning the mask; O(n_kv) per sequence, O(n_kv/256) per row.
void llama_kv_cache::set_input_kq_ranges(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_I32 && dst->ne[0] == 3 && ggml_is_contiguous(dst));

    const int64_t n_stream = dst->ne[3];
    const int64_t n_tps    = dst->ne[1];
    GGML_ASSERT(n_tps*n_stream == (int64_t) ubatch->n_tokens);

    // as in set_input_attn_mask
    if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
        causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
    }
    // a non-causal row sees its whole sequence from the start of the batch on (LLAMA_NON_CAUSAL_TYPE_SWA_FULL), so the
    //   window bounds only causal rows
    const bool windowed = swa_type != LLAMA_SWA_TYPE_NONE && causal_attn;

    constexpr int64_t chunk    = GGML_KQ_RANGE_CHUNK;
    const     int64_t n_chunks = (n_kv + chunk - 1)/chunk;

    // the smallest and largest position of the cells of a sequence in each chunk, per (cells stream, sequence)
    struct chunk_pos {
        llama_pos lo = std::numeric_limits<llama_pos>::max();
        llama_pos hi = std::numeric_limits<llama_pos>::min();
    };
    std::map<std::pair<uint32_t, llama_seq_id>, std::vector<chunk_pos>> seq_chunks;

    int32_t * data = (int32_t *) dst->data;

    // the rows of a short batch over a prefix of the cells (kq_prefix_n) see every chunk with a used cell, as the cells
    //   after a row are fewer than a chunk: all but the last chunk if it holds only such cells
    const bool prefix = llama_kq_mask_fast() >= 2 && causal_attn && ubatch->n_tokens <= 16;
    uint32_t tail[kq_tail_max];

    for (int64_t i = 0; i < (int64_t) ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     strm   = seq_to_stream[seq_id];

        // the positions the row can see
        const llama_pos p1 = ubatch->pos[i];
        llama_pos w_lo = std::numeric_limits<llama_pos>::min();
        llama_pos w_hi = causal_attn ? p1 : std::numeric_limits<llama_pos>::max();
        if (windowed) {
            switch (swa_type) {
                case LLAMA_SWA_TYPE_STANDARD:  w_lo = p1 - (llama_pos) n_swa + 1;          break;
                case LLAMA_SWA_TYPE_CHUNKED:   w_lo = (p1 / (llama_pos) n_swa) * (llama_pos) n_swa; break;
                case LLAMA_SWA_TYPE_SYMMETRIC: w_lo = p1 - (llama_pos) n_swa/2;
                                               w_hi = std::min(w_hi, p1 + (llama_pos) n_swa/2); break;
                case LLAMA_SWA_TYPE_NONE:                                                   break;
            }
        }

        int32_t * r = data + 3*i; // row ii of stream s is i = s*n_tps + ii, as in the mask

        if (prefix) {
            const auto & cells = v_cells[strm];
            const int64_t n = kq_prefix_n(cells, seq_id, w_lo);
            const int n_tail = n < 0 ? -1 : kq_cells_after(cells, seq_id, w_hi, tail);
            if (n_tail >= 0) {
                const int64_t n_used = std::min(n, n_kv);
                int64_t n_seen = (n_used + chunk - 1)/chunk;
                if (n_seen > 0) {
                    const int64_t j0 = (n_seen - 1)*chunk;
                    int64_t n_after = 0;
                    for (int k = 0; k < n_tail; ++k) {
                        n_after += tail[k] >= j0 && tail[k] < n_used;
                    }
                    if (n_after == n_used - j0) {
                        n_seen--;
                    }
                }
                r[0] = (int32_t) (n_seen > 0 ? std::min<int64_t>(n_kv, n_seen*chunk) : n_kv);
                r[1] = 0;
                r[2] = 0;
                continue;
            }
        }

        std::vector<chunk_pos> & chunks = seq_chunks[{strm, seq_id}];
        if (chunks.empty()) {
            chunks.resize(n_chunks);
            const auto & cells   = v_cells[strm];
            const bool   seq_all = cells.seq_has_all(seq_id);
            const int64_t n_cells = std::min<int64_t>(n_kv, cells.size());
            // every used cell is of this sequence: min and max over the positions, without branches (an empty cell
            //   is -1, so it leaves the max alone and is lifted out of the min). LLAMA_KQ_MASK_FAST=0 off
            if (seq_all && llama_kq_mask_fast() >= 1) {
                const llama_pos * pos = cells.pos_data();
                for (int64_t c = 0; c < n_chunks; ++c) {
                    const int64_t j0 = c*chunk;
                    const int64_t j1 = std::min<int64_t>(n_cells, (c + 1)*chunk);
                    // as unsigned, an empty cell (-1) is above every position; four of each for the pipelines
                    uint32_t lo[4] = { UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
                    llama_pos hi[4] = { -1, -1, -1, -1 };
                    int64_t j = j0;
                    for (; j + 4 <= j1; j += 4) {
                        for (int k = 0; k < 4; ++k) {
                            lo[k] = std::min(lo[k], (uint32_t) pos[j + k]);
                            hi[k] = std::max(hi[k], pos[j + k]);
                        }
                    }
                    for (; j < j1; ++j) {
                        lo[0] = std::min(lo[0], (uint32_t) pos[j]);
                        hi[0] = std::max(hi[0], pos[j]);
                    }
                    const uint32_t lo_all = std::min(std::min(lo[0], lo[1]), std::min(lo[2], lo[3]));
                    const llama_pos hi_all = std::max(std::max(hi[0], hi[1]), std::max(hi[2], hi[3]));
                    // a chunk of empty cells only: as the loop below leaves it
                    if (hi_all >= 0) {
                        chunks[c].lo = (llama_pos) lo_all;
                        chunks[c].hi = hi_all;
                    }
                }
            } else
            for (int64_t j = 0; j < n_cells; ++j) {
                if (cells.is_empty(j) || (!seq_all && !cells.seq_has(j, seq_id))) {
                    continue;
                }
                const llama_pos p0 = cells.pos_get(j);
                chunk_pos & c = chunks[j/chunk];
                c.lo = std::min(c.lo, p0);
                c.hi = std::max(c.hi, p0);
            }
        }

        int64_t last     = -1;
        int64_t run_0    = 0; // the current run of chunks the row cannot see
        int64_t best_0   = 0;
        int64_t best_len = 0;
        for (int64_t c = 0; c < n_chunks; ++c) {
            const bool seen = chunks[c].lo <= w_hi && chunks[c].hi >= w_lo;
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

        if (last < 0) {
            // nothing visible: leave the row to the mask
            r[0] = (int32_t) n_kv;
            r[1] = 0;
            r[2] = 0;
            continue;
        }
        r[0] = (int32_t) std::min<int64_t>(n_kv, (last + 1)*chunk);
        r[1] = (int32_t) (best_0*chunk);
        r[2] = (int32_t) ((best_0 + best_len)*chunk);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    if (pool_idxs == nullptr) {
        // the graph reads the constant lists
        GGML_ASSERT(can_kpool_const(*ubatch) && sinfo.idxs[0][0] == (uint32_t) ubatch->pos[0]);
        const uint32_t own    = sinfo.idxs[0][0];
        const uint32_t group  = own/kpool; // the token's own pool
        const uint32_t n_pool = pool_mask->ne[0];
        GGML_ASSERT(n_kv <= kpool*n_pool && ggml_nrows(pool_mask) == 1);

        std::vector<int32_t> tail(kpool);
        for (uint32_t m = 0; m < kpool; ++m) {
            tail[m] = (int32_t) std::min(group*kpool + m, own);
        }
        std::vector<ggml_fp16_t> mask(n_pool, ggml_fp32_to_fp16(-INFINITY));
        std::fill(mask.begin(), mask.begin() + group, ggml_fp32_to_fp16(0.0f));

        ggml_backend_tensor_set(tail_idxs, tail.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(pool_mask, mask.data(), 0, ggml_nbytes(pool_mask));
        return;
    }
    GGML_ASSERT(pool_idxs->ne[0] == kpool);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    const auto set_pool_pos = [&](int32_t * data, size_t k, int32_t cell) {
        const llama_pos t = cells.pos_get(cell);
        data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(cell);
            data[1*n_pool + k] = e.y;
            data[2*n_pool + k] = e.x;
            data[3*n_pool + k] = t;
        }
    };

    // the next token of a lone sequence: its pools are the groups of its cells in order, no other sequence to look at.
    // LLAMA_DSA_KPOOL_NEXT=0 takes the general path
    static const bool next_enabled = [] {
        const char * env = getenv("LLAMA_DSA_KPOOL_NEXT");
        return env == nullptr || atoi(env) != 0;
    }();
    const uint32_t n_seq_cells = next_enabled && ubatch->n_seqs_unq == 1 ? get_n_seq_cells(*ubatch) : 0;
    bool host = true; // the lists grow with the context: they are written in place
    for (const ggml_tensor * t : { pool_idxs, pool_pos, pool_mask, tail_idxs }) {
        host = host && ggml_backend_buffer_is_host(t->buffer);
    }
    if (host && n_seq_cells > 0 && (int64_t) n_seq_cells <= kpool*n_pool) {
        int32_t * idxs = (int32_t *) pool_idxs->data;
        cells.get_seq_cells({ { { ubatch->seq_id[0][0] }, 0 } }, idxs, kpool*n_pool);

        const uint32_t own = sinfo.idxs[0][0];
        if (idxs[n_seq_cells - 1] == (int32_t) own) {
            const uint32_t n_full = n_seq_cells/kpool;       // complete pools, the token's own may be one
            const uint32_t group  = (n_seq_cells - 1)/kpool; // the token's own pool

            int32_t * tail = (int32_t *) tail_idxs->data;
            std::fill(tail, tail + kpool, (int32_t) own);
            std::copy(idxs + group*kpool, idxs + n_seq_cells, tail);
            std::fill(idxs + n_full*kpool, idxs + kpool*n_pool, 0);

            int32_t * pos = (int32_t *) pool_pos->data;
            std::fill(pos, pos + n_pool*n_planes, 0);
            for (uint32_t k = 0; k < n_full; ++k) {
                set_pool_pos(pos, k, idxs[k*kpool]);
            }

            ggml_fp16_t * mask = (ggml_fp16_t *) pool_mask->data;
            std::fill(mask, mask + group, ggml_fp32_to_fp16(0.0f));
            std::fill(mask + group, mask + n_pool, ggml_fp32_to_fp16(-INFINITY));
            return;
        }
    }

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        set_pool_pos(pool_pos_data.data(), k, first[k]);
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

uint32_t llama_kv_cache::get_n_seq_cells(const llama_ubatch & ubatch) const {
    if (n_stream != 1 || ubatch.n_tokens != 1 || ubatch.token == nullptr) {
        return 0;
    }
    const auto & cells = v_cells[0];
    const llama_seq_id seq_id = ubatch.seq_id[0][0];

    // the ubatch is in the cells already
    return cells.seq_pos_max(seq_id) == ubatch.pos[0] ? cells.seq_n_cells(seq_id) : 0;
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE, engram and longcat n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0 || hparams.engram_n_head > 0 || hparams.n_ngram_table > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

// With repeated kv heads (llama_hparams::n_head_kv_rep) a cache row holds every kv head rep times, one copy per device.
//   A host or file state keeps one copy of each head, the row of a cache without the repeat, and a restore writes it to
//   every copy. Each head is copied from or to the device that holds it, so only its bytes cross PCIe.
struct llama_kv_rep_rows {
    uint32_t rep       = 1;
    size_t   size_head = 0; // bytes of one head in a row
    size_t   size_row  = 0; // bytes of a state row

    // where each head of the cache row is: its tensor (the device's part of a split tensor) and its place in the rows
    struct head {
        ggml_tensor * t;
        size_t offset;
        size_t stride;
    };
    std::vector<head> heads;

    // false if the rows of t cannot be stored this way
    bool init(ggml_tensor * t, uint32_t n_embd, uint32_t n_head, uint32_t n_rep) {
        if (n_rep <= 1 || n_head % n_rep != 0 || n_embd % n_head != 0 || (n_embd/n_head) % ggml_blck_size(t->type) != 0) {
            return false;
        }

        const size_t row = ggml_row_size(t->type, n_embd);

        rep       = n_rep;
        size_head = ggml_row_size(t->type, n_embd/n_head);
        size_row  = ggml_row_size(t->type, n_embd/n_rep);
        heads.clear();

        const size_t n_simple = ggml_backend_meta_tensor_n_simple(t);
        for (uint32_t h = 0; h < n_head; ++h) {
            const size_t b_head = h*size_head;
            if (n_simple == 0) {
                heads.push_back({ t, b_head, row });
                continue;
            }
            // the devices hold consecutive slices of every row
            size_t b = 0;
            for (size_t j = 0; j < n_simple; ++j) {
                ggml_tensor * st = nullptr;
                size_t offset_j = 0;
                size_t size_j   = 0;
                if (!ggml_backend_meta_tensor_simple_range(t, 0, row, j, &st, &offset_j, &size_j)) {
                    return false;
                }
                if (b_head >= b && b_head + size_head <= b + size_j) {
                    heads.push_back({ st, b_head - b, size_j });
                    break;
                }
                b += size_j;
            }
            if (heads.size() != h + 1) {
                return false;
            }
        }
        return true;
    }

    // the copies between the cache rows [r0, r0 + n) and n state rows; a save takes a share of the rows from each copy
    std::vector<llama_io_tensor_2d> parts(uint32_t r0, uint32_t n, bool save) const {
        std::vector<llama_io_tensor_2d> res;
        for (size_t h = 0; h < heads.size(); ++h) {
            const size_t g = h / rep;
            const size_t c = h % rep;

            const size_t i0 = save ? (size_t) n*c/rep       : 0;
            const size_t i1 = save ? (size_t) n*(c + 1)/rep : n;
            if (i1 == i0) {
                continue;
            }

            const head & hd = heads[h];
            res.push_back({ hd.t, (r0 + i0)*hd.stride + hd.offset, size_head, i1 - i0, hd.stride, i0*size_row + g*size_head, size_row });
        }
        return res;
    }
};

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    if (io.layout_only()) {
        io.write(&n_swa, sizeof(n_swa));
        io.write(&swa_type, sizeof(swa_type));
        state_write_data(io, { 0, {} });
        return;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }

    // the restored cells were not seen by the graphs that keep the page statistics
    sp_dirty = true;
    sparse_rescan();
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    // one list for every cell: a long context has 100k+ of them, each would allocate its own
    std::vector<llama_seq_id> seq_ids;

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            seq_ids.clear();

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    const uint32_t n_rep = io.has_tensor_2d() ? hparams.n_head_kv_rep : 1;

    llama_kv_rep_rows rep_rows;

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        const bool k_rep = rep_rows.init(k, n_embd_k_gqa, hparams.n_head_kv(il), n_rep);

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        const uint64_t k_size_row_w = k_rep ? rep_rows.size_row : k_size_row;
        io.write(&k_size_row_w, sizeof(k_size_row_w));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            if (k_rep) {
                io.write_tensor_2d(range_size * k_size_row_w, rep_rows.parts(range.first, range_size, true));
                continue;
            }
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            const bool v_rep = rep_rows.init(v, n_embd_v_gqa, hparams.n_head_kv(il), n_rep);

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            const uint64_t v_size_row_w = v_rep ? rep_rows.size_row : v_size_row;
            io.write(&v_size_row_w, sizeof(v_size_row_w));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                if (v_rep) {
                    io.write_tensor_2d(range_size * v_size_row_w, rep_rows.parts(range.first, range_size, true));
                    continue;
                }
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // a row with one copy of each repeated kv head is written to every copy, see llama_kv_rep_rows
    const uint32_t n_rep = io.has_tensor_2d() ? hparams.n_head_kv_rep : 1;

    llama_kv_rep_rows rep_rows;

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        const bool k_rep = k_size_row != k_size_row_ref &&
            rep_rows.init(k, n_embd_k_gqa, hparams.n_head_kv(il), n_rep) && rep_rows.size_row == k_size_row_ref;
        if (k_size_row != k_size_row_ref && !k_rep) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            if (k_rep) {
                io.read_tensor_2d((size_t) (r.to - r.from) * k_size_row_ref, rep_rows.parts(r.from, r.to - r.from, false));
                continue;
            }
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            const bool v_rep = v_size_row != v_size_row_ref &&
                rep_rows.init(v, n_embd_v_gqa, hparams.n_head_kv(il), n_rep) && rep_rows.size_row == v_size_row_ref;
            if (v_size_row != v_size_row_ref && !v_rep) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                if (v_rep) {
                    io.read_tensor_2d((size_t) (r.to - r.from) * v_size_row_ref, rep_rows.parts(r.from, r.to - r.from, false));
                    continue;
                }
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                ggml_backend_tensor_memset(k, 0, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(v, 0, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv      = kv->get_size();
    n_kv_used = n_kv;

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    // here and not in apply_ubatch, which prepare() also calls to try the placement
    kv->sparse_track(sinfos[i_cur], ubatches[i_cur]);
    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv_used = kv->get_n_kv(sinfos[i_cur], ubatches[i_cur].n_tokens);
    n_kv      = kv->get_n_kv_graph(ubatches[i_cur].n_tokens, n_kv_used);
    reshape   = kv->reshapes_graph(ubatches[i_cur].n_tokens);
    kv->set_n_kv_cur(n_kv_used);
    graph_roots.clear();

    // on first use: only a graph with kv_rows reads it, and in a sliding window cache it walks the window
    n_kv_rows_valid = false;

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_used() const {
    return n_kv_used;
}

bool llama_kv_cache_context::has_layers() const {
    return !kv->get_layer_ids().empty();
}

bool llama_kv_cache_context::add_graph_root(ggml_tensor * t, int dim, int64_t div) const {
    if (!reshape) {
        return false;
    }
    GGML_ASSERT(div > 0 && n_kv % div == 0 && n_kv_used % div == 0);
    auto it = std::find_if(graph_roots.begin(), graph_roots.end(), [div](const llama_graph_reshape_group & g) { return g.div == div; });
    if (it == graph_roots.end()) {
        it = graph_roots.insert(graph_roots.end(), llama_graph_reshape_group{ kv, div, {} });
    }
    it->tensors.emplace_back(t, dim);
    return true;
}

void llama_kv_cache_context::take_graph_reshape(std::vector<llama_graph_reshape_group> & groups) const {
    for (auto & g : graph_roots) {
        if (!g.tensors.empty()) {
            groups.push_back(std::move(g));
        }
    }
    graph_roots.clear();
}

void llama_kv_cache_context::drop_graph_headroom() {
    n_kv    = n_kv_used;
    reshape = false;
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    if (!n_kv_rows_valid) {
        n_kv_rows       = kv->get_n_kv_rows(ubatches[i_cur]);
        n_kv_rows_valid = true;
    }

    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    ggml_tensor * k = kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
    add_graph_root(k, 2);
    return k;
}

ggml_tensor * llama_kv_cache_context::get_ps(int32_t il) const {
    return kv->get_ps(il);
}

ggml_tensor * llama_kv_cache_context::get_pl(int32_t il) const {
    return kv->get_pl(il);
}

bool llama_kv_cache_context::sparse_reuse_picks(int32_t n_top, int32_t n_max) const {
    return kv->sparse_reuse_picks(sparse_cells().first, n_top, n_max);
}

bool llama_kv_cache_context::sparse_has_stats() const {
    return kv->sparse_has_stats();
}

bool llama_kv_cache_context::sparse_ordered() const {
    return kv->sparse_ordered();
}

bool llama_kv_cache_context::sparse_dirty() const {
    return kv->sparse_dirty();
}

void llama_kv_cache_context::sparse_refreshed() const {
    kv->sparse_set_dirty(false);
}

void llama_kv_cache_context::sparse_stale() const {
    kv->sparse_set_dirty(true);
}

std::pair<uint32_t, uint32_t> llama_kv_cache_context::sparse_cells() const {
    const auto & idxs = sinfos[i_cur].idxs[0];
    GGML_ASSERT(!idxs.empty());
    return { *std::min_element(idxs.begin(), idxs.end()), *std::max_element(idxs.begin(), idxs.end()) + 1 };
}

uint32_t llama_kv_cache_context::sparse_span() const {
    if (i_cur >= sinfos.size() || sinfos[i_cur].idxs.empty() || sinfos[i_cur].idxs[0].empty()) {
        return 0;
    }
    const auto [c0, c1] = sparse_cells();
    return c1 - c0;
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    ggml_tensor * v = kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
    add_graph_root(v, 2); // reshape is off for a transposed V
    return v;
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_kq_pos(ggml_tensor * dst_kv, ggml_tensor * dst_q, const llama_ubatch * ubatch, const ggml_tensor * rows) const {
    kv->set_input_kq_pos(dst_kv, dst_q, ubatch, rows);
}

bool llama_kv_cache_context::can_kq_prefix(const llama_ubatch & ubatch, int64_t n_desc, bool causal_attn) const {
    return kv->get_kq_prefix(nullptr, n_desc, &ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_kq_prefix(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer) && dst->type == GGML_TYPE_I32 && ggml_is_contiguous(dst));
    GGML_ASSERT(dst->ne[1]*dst->ne[3] == (int64_t) ubatch->n_tokens);

    // the graph was built or reused for this ubatch only if it passed can_kq_prefix
    const bool ok = kv->get_kq_prefix((int32_t *) dst->data, dst->ne[0], ubatch, causal_attn);
    GGML_ASSERT(ok);
}

llama_swa_type llama_kv_cache_context::get_swa_type() const {
    return kv->get_swa_type();
}

uint32_t llama_kv_cache_context::get_n_swa() const {
    return kv->get_n_swa();
}

void llama_kv_cache_context::set_input_kq_ranges(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv) const {
    kv->set_input_kq_ranges(dst, ubatch, causal_attn, n_kv);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

uint32_t llama_kv_cache_context::get_n_seq_cells(const llama_ubatch & ubatch) const {
    return kv->get_n_seq_cells(ubatch);
}

bool llama_kv_cache_context::can_kpool_const(const llama_ubatch & ubatch, uint32_t kpool) const {
    return n_kv % kpool == 0 && kv->can_kpool_const(ubatch);
}

bool llama_kv_cache_context::has_kpool_keys() const {
    return kv->has_kpool_keys();
}

bool llama_kv_cache_context::can_kpool_keys(const llama_ubatch & ubatch) const {
    return kv->can_kpool_keys(ubatch);
}

void llama_kv_cache_context::set_kpool_keys(const llama_ubatch & ubatch, bool next) const {
    kv->set_kpool_keys(ubatch, next);
}

ggml_tensor * llama_kv_cache_context::get_kpool_keys(ggml_context * ctx, int32_t il, uint32_t n_pool) const {
    return kv->get_kpool_keys(ctx, il, n_pool);
}

ggml_tensor * llama_kv_cache_context::cpy_kpool_key(ggml_context * ctx, ggml_tensor * key, ggml_tensor * pool, int32_t il, uint32_t n_pool) const {
    return kv->cpy_kpool_key(ctx, key, pool, il, n_pool);
}

ggml_tensor * llama_kv_cache_context::get_kpool_idxs(ggml_context * ctx, int32_t il, uint32_t n_pool) const {
    return kv->get_kpool_idxs(ctx, il, n_pool);
}

ggml_tensor * llama_kv_cache_context::get_kpool_pos(ggml_context * ctx, int32_t il, uint32_t n_pool) const {
    return kv->get_kpool_pos(ctx, il, n_pool);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
