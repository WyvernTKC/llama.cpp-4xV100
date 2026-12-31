#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-unit-major.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;
    std::vector<ggml_backend_t>         live_backends; // buffer operations borrow the first one's launch workers
    bool                                reduce_f32 = false; // see ggml_backend_meta_device_set_reduce_f32

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (simple_devs[i]);
            description += ggml_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_flash_attn_ext_has_bias(op)) {
        return false;
    }

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

// Mirrors ctx->stage_failed so the offload decision can see it: that decision is made from the
// device, which has no way back to the backend that owns the staging slots. One flag for the
// process is enough - staging is a per-device resource and every meta backend shares the devices.
static std::atomic<bool> g_meta_stage_failed{false};

// Set when the expert cache gives up for the rest of the run, for the same reason: the offload
// decision has to stop forcing the offload on behalf of a cache that is no longer running.
static std::atomic<bool> g_meta_expert_cache_gave_up{false};

bool ggml_backend_meta_expert_cache_degraded(void) {
    return g_meta_expert_cache_gave_up.load(std::memory_order_relaxed);
}

// Called when the cap changes, so the new cap is judged on its own merits rather than inheriting the
// previous one's verdict. The pools are not freed here - each is rebuilt where its cap mismatch is
// noticed, which avoids needing a backend handle for what is a process-wide setting.
void ggml_backend_meta_expert_cache_rearm(void) {
    g_meta_expert_cache_gave_up.store(false, std::memory_order_relaxed);
}

// MoE weights are row-split over the devices and copied per used expert, so one token moves only
// the routed experts. What decides the offload is how many bytes that is per token, not how many
// experts the tensor holds: 128 large experts cost more per token than 256 small ones, and past a
// budget the CPU path wins at batch 1. This lives here rather than in the CUDA device because it
// depends on the split: under SPLIT_MODE_LAYER a layer's experts land on one device. A dense matmul
// has no expert selection at all and keeps the plain batch threshold.
struct ggml_backend_meta_dm;
static std::shared_ptr<const ggml_backend_meta_dm> ggml_backend_meta_dm_find(const void * p);

static bool ggml_backend_meta_moe_offload_always(const ggml_tensor * op, size_t n_devices) {
    if (op->op != GGML_OP_MUL_MAT_ID || op->src[0] == nullptr || op->src[2] == nullptr || n_devices == 0) {
        return false;
    }

    // stored device by device for the expert cache: the CPU cannot read it (ggml_backend_meta_dm)
    if (ggml_backend_meta_dm_find(op->src[0]->data)) {
        return true;
    }

    // Without staging slots there is no partial copy - MMQ needs the padded, zeroed destination a
    // slot provides - so every offloaded expert weight moves whole, per ubatch, on the compute
    // stream. That is 272 MiB x 66 tensors per token on DeepSeek-V4-Flash-Vision: 0.12 t/s, against
    // 12 t/s for simply computing those experts on the CPU. So once staging is gone, stop forcing
    // the offload and let the plain batch threshold below decide, which keeps prefill on the GPU
    // (a whole-tensor copy amortizes fine over 4096 tokens) and puts decode back on the CPU.
    // Sticky, like ctx->stage_failed itself: re-enabling it later would change the graph shape
    // mid-run, and a varying graph costs more under -sm tensor than the offload wins.
    if (g_meta_stage_failed.load(std::memory_order_relaxed)) {
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (!warned.test_and_set()) {
            GGML_LOG_WARN("%s: no staging slots, so MoE experts will be computed on the CPU at small "
                "batch instead of copied whole to the GPU every ubatch. Free some VRAM, or raise "
                "GGML_META_STAGE_SLOTS if it is below 2.\n", __func__);
        }
        return false;
    }

    // The expert cache keeps the hot set resident, so a token only moves the misses. Mirror the cap
    // range ggml_backend_sched_expert_cache_plan_make accepts: a cap it rejects leaves the cache
    // inert, and forcing the offload for one would stream every routed expert with nothing to
    // amortize it - worse than the budget's own answer. GGML_META_EXPERT_CACHE_IDENTITY overrides
    // the cap to the expert count, so any positive value is usable there.
    const int         expert_cache_cap      = ggml_backend_expert_cache_cap();
    static const bool expert_cache_identity = getenv("GGML_META_EXPERT_CACHE_IDENTITY") != nullptr;
    if (expert_cache_cap > 0) {
        if (expert_cache_identity || expert_cache_cap < op->src[0]->ne[2]) {
            // Only while the cache is actually running. Once it has given up - no room for its
            // pools - forcing the offload on its behalf is the worst of both worlds: every routed
            // expert streams whole with nothing to amortize it. Fall through to the budget below,
            // which is the answer we would have had if the cache had never been asked for.
            if (!g_meta_expert_cache_gave_up.load(std::memory_order_relaxed)) {
                return true;
            }
        } else {
            static bool warned = false;
            if (!warned) {
                warned = true;
                // the check is per weight: on a model with per-layer expert counts the larger layers still use the cache
                GGML_LOG_WARN("%s: GGML_META_EXPERT_CACHE=%d is not below the %lld experts of %s; weights with no "
                    "more experts than the cap do not use the expert cache. Set a cap in 1..%lld to cache them.\n",
                    __func__, expert_cache_cap, (long long) op->src[0]->ne[2], op->src[0]->name,
                    (long long) op->src[0]->ne[2] - 1);
            }
        }
    }

    // GGML_META_MOE_OFFLOAD_MIN_EXPERTS is the old expert-count gate, kept so existing command
    // lines keep their behaviour. 0 turns the unconditional offload off.
    if (const char * min_experts_env = getenv("GGML_META_MOE_OFFLOAD_MIN_EXPERTS")) {
        const int64_t min_experts = atoll(min_experts_env);
        return min_experts > 0 && op->src[0]->ne[2] >= min_experts;
    }

    // budget in KiB per token, per expert tensor, per device. Measured on 4x V100: the models the
    // offload helps sit at 1.6-3.9 MiB, the ones where the CPU path is faster at 7.6 and 15.3 MiB.
    static const int64_t max_kib = getenv("GGML_META_MOE_OFFLOAD_MAX_KIB")
        ? atoll(getenv("GGML_META_MOE_OFFLOAD_MAX_KIB")) : 5*1024;
    if (max_kib <= 0) {
        return false;
    }

    const int64_t n_expert = op->src[0]->ne[2];
    const int64_t n_used   = op->src[2]->ne[0];
    const int64_t n_tokens = op->ne[2];
    if (n_expert <= 0 || n_used <= 0 || n_tokens <= 0) {
        return false;
    }

    // Only the used-experts-only copy stages a subset; without it the whole tensor moves every
    // ubatch. Conditions mirror the ones in ggml_backend_sched_compute_splits - keep them in step.
    static const bool    partial           = getenv("GGML_META_PARTIAL_COPY") != nullptr;
    static const int64_t partial_max_batch = getenv("GGML_META_PARTIAL_COPY_MAX_BATCH")
        ? atoll(getenv("GGML_META_PARTIAL_COPY_MAX_BATCH")) : 32;

    // a batch cannot route to more experts than the tensor holds
    const int64_t n_staged = partial && n_tokens <= partial_max_batch
        ? std::min(n_tokens*n_used, n_expert) : n_expert;
    const int64_t kib      = (int64_t) (ggml_nbytes(op->src[0])/n_expert)*n_staged/((int64_t) n_devices*n_tokens*1024);

    return kib <= max_kib;
}

static bool ggml_backend_meta_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    if (ggml_backend_meta_moe_offload_always(op, meta_dev_ctx->simple_devs.size())) {
        return true;
    }
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_offload_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

// An event of a meta device is one event per simple device, recorded on and waited for by every device's stream.
static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    std::vector<ggml_backend_event_t> * events = new std::vector<ggml_backend_event_t>();
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_event_t event = ggml_backend_event_new(simple_dev);
        if (event == nullptr) {
            for (ggml_backend_event_t e : *events) {
                ggml_backend_event_free(e);
            }
            delete events;
            return nullptr;
        }
        events->push_back(event);
    }
    return new ggml_backend_event { /* .device = */ dev, /* .context = */ events };
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    std::vector<ggml_backend_event_t> * events = (std::vector<ggml_backend_event_t> *) event->context;
    for (ggml_backend_event_t e : *events) {
        ggml_backend_event_free(e);
    }
    delete events;
    delete event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    for (ggml_backend_event_t e : *(std::vector<ggml_backend_event_t> *) event->context) {
        ggml_backend_event_synchronize(e);
    }
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ ggml_backend_meta_device_offload_op,
    /* .event_new            = */ ggml_backend_meta_device_event_new,
    /* .event_free           = */ ggml_backend_meta_device_event_free,
    /* .event_synchronize    = */ ggml_backend_meta_device_event_synchronize,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

void ggml_backend_meta_device_set_reduce_f32(ggml_backend_dev_t meta_dev, bool reduce_f32) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    static_cast<ggml_backend_meta_device_context *>(meta_dev->context)->reduce_f32 = reduce_f32;
}

//
// meta backend buffer type
//

// Lending (GGML_META_EXPERT_LEND=0: off). Every ubatch of a few tokens runs in a graph slot with a scheduler of its own,
//   so in decode the main compute buffer and the staging slots sit idle. The pools of the device expert cache are one
//   arena per device instead, where block s holds slot s of every pooled weight: the blocks from cap_fixed on are one
//   region that holds the main compute buffer and the staging slots while wide ubatches run (taken) and more cache slots
//   while the graph slots run (given). See ggml_backend_meta_expert_lend_init.
struct ggml_backend_meta_expert_arena {
    bool active = false;
    bool given  = false; // the cache owns the lent region
    ggml_backend_dev_t meta_dev = nullptr;
    int cap_fixed = 0;
    int cap_total = 0;
    std::vector<ggml_backend_buffer_ptr> bufs;      // [device]
    std::vector<char *>                  base;      // [device]
    std::vector<size_t>                  lend_off;  // [device] where the region starts, at block cap_fixed
    std::vector<size_t>                  lend_size; // [device] and its size
    std::vector<int32_t *>               cap_now;   // [device] read by the plans of the caches
    // pooled weight -> [device] offset of its slot 0 and its slot stride
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<size_t, size_t>>> offs;
    size_t lend_bytes  = 0; // the region size every device has
    size_t compute_cap = 0; // the main compute buffer takes [0, compute_cap) of it
    size_t stage_size  = 0; // then n_stage staging slots of this size
    int    n_stage     = 0;
    bool   compute_used = false;
    const void * owner = nullptr; // the meta backend whose takes and staging slots use the region
    ggml_backend_expert_cache_lend_t       lend_fn      = nullptr;
    ggml_backend_dev_buffer_from_dev_ptr_t from_dev_ptr = nullptr;
    struct ggml_backend_buffer_type        buft         = {}; // the main scheduler's, see ggml_backend_meta_expert_lend_init
    uint64_t n_take    = 0;
    uint64_t n_give    = 0;
    int64_t  t_take_us = 0;
    int64_t  t_give_us = 0;
    int      n_spill   = 0; // buffers that did not fit the region
};

// Heap allocated and never destroyed, like the gather registry: its buffer type may outlive a model
static ggml_backend_meta_expert_arena & ggml_backend_meta_arena() {
    static ggml_backend_meta_expert_arena * arena = new ggml_backend_meta_expert_arena();
    return *arena;
}

// A buffer that should be in the lent region but did not fit: it is allocated apart, so the VRAM peak grows by its size.
//   GGML_META_EXPERT_LEND_STRICT=1 aborts instead.
static void ggml_backend_meta_expert_lend_spill(const char * what, size_t size, size_t room) {
    static const bool strict = [] {
        const char * env = getenv("GGML_META_EXPERT_LEND_STRICT");
        return env != nullptr && atoi(env) != 0;
    }();
    ggml_backend_meta_expert_arena & a = ggml_backend_meta_arena();
    a.n_spill++;
    if (strict) {
        GGML_ABORT("%s of %.2f MiB does not fit the %.2f MiB lent for it (GGML_META_EXPERT_LEND_STRICT)",
            what, size/1024.0/1024.0, room/1024.0/1024.0);
    }
    GGML_LOG_WARN("%s: %s of %.2f MiB does not fit the %.2f MiB lent for it: allocated apart, +%.2f MiB of VRAM per device\n",
        __func__, what, size/1024.0/1024.0, room/1024.0/1024.0, size/1024.0/1024.0);
}

// A split state has room for 16 segments, over 1 kiB, and nearly every one has a single segment. The code here hands them
//   around by value, once per src of every node of a new graph, which was most of the time it took to place a graph. This
//   one copies the segments it has: nothing may read past n_segments.
struct ggml_backend_meta_ss : ggml_backend_meta_split_state {
    ggml_backend_meta_ss() : ggml_backend_meta_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1) {}

    ggml_backend_meta_ss(enum ggml_backend_meta_split_axis axis_, std::initializer_list<int64_t> ne_,
            std::initializer_list<uint32_t> nr_, uint32_t n_segments_) {
        axis       = axis_;
        n_segments = n_segments_;
        nr[0]      = 1;
        memset(ne, 0, sizeof(int64_t)*GGML_BACKEND_META_MAX_DEVICES);
        for (uint32_t s = 1; s < n_segments; s++) {
            nr[s] = 1;
            memset(ne + s*GGML_BACKEND_META_MAX_DEVICES, 0, sizeof(int64_t)*GGML_BACKEND_META_MAX_DEVICES);
        }
        size_t i = 0;
        for (const int64_t v : ne_) {
            ne[i++] = v;
        }
        i = 0;
        for (const uint32_t v : nr_) {
            nr[i++] = v;
        }
    }

    ggml_backend_meta_ss(const ggml_backend_meta_split_state & other) { copy(other); }
    ggml_backend_meta_ss(const ggml_backend_meta_ss & other) : ggml_backend_meta_split_state() { copy(other); }

    ggml_backend_meta_ss & operator=(const ggml_backend_meta_ss & other) {
        if (this != &other) {
            copy(other);
        }
        return *this;
    }

private:
    void copy(const ggml_backend_meta_split_state & other) {
        axis       = other.axis;
        n_segments = other.n_segments;
        nr[0]      = other.nr[0];
        memcpy(ne, other.ne, sizeof(int64_t)*GGML_BACKEND_META_MAX_DEVICES);
        if (n_segments > 1) {
            GGML_ASSERT(n_segments <= 16);
            memcpy(nr, other.nr, sizeof(uint32_t)*n_segments);
            memcpy(ne, other.ne, sizeof(int64_t)*n_segments*GGML_BACKEND_META_MAX_DEVICES); // at most: packed by device
        }
    }
};

// A map from tensors to values that stay where they are. The graphs of a compute buffer fill it with thousands of tensors
//   again and again: clear() keeps the memory, and the values are in the order they were added, which is the order the
//   next pass over the graph asks for them.
template <typename V> struct ggml_backend_meta_tensor_map {
    V * find(const ggml_tensor * tensor, bool flag = false) {
        if (n == 0) {
            return nullptr;
        }
        const uint32_t i = table[slot(key(tensor, flag))];
        return i == 0 ? nullptr : &value(i - 1);
    }

    V & operator()(const ggml_tensor * tensor, bool flag = false) { // adds the tensor if it is not there
        if (4*(n + 1) > 3*table.size()) {
            grow();
        }
        uint32_t & i = table[slot(key(tensor, flag))];
        if (i == 0) {
            if (n == chunks.size()*n_chunk) {
                chunks.emplace_back(new V[n_chunk]());
            }
            keys.push_back(key(tensor, flag));
            i = ++n;
        }
        return value(i - 1);
    }

    size_t size() const { return n; }

    void clear() {
        for (uint32_t i = 0; i < n; i++) {
            value(i) = V();
        }
        std::fill(table.begin(), table.end(), 0);
        keys.clear();
        n = 0;
    }

private:
    static constexpr uint32_t n_chunk = 256;

    uint32_t                          n = 0;
    std::vector<uint32_t>             table; // open addressing, a power of two of them: 1 + the place of the value, 0: free
    std::vector<uintptr_t>            keys;
    std::vector<std::unique_ptr<V[]>> chunks;

    static uintptr_t key(const ggml_tensor * tensor, bool flag) { return (uintptr_t) tensor | (flag ? 1 : 0); } // aligned

    V & value(uint32_t i) { return chunks[i/n_chunk][i%n_chunk]; }

    // where the key is, or would go
    size_t slot(uintptr_t k) const {
        const size_t mask = table.size() - 1;
        size_t s = (size_t) (((uint64_t) k*0x9E3779B97F4A7C15ull) >> 32) & mask;
        while (table[s] != 0 && keys[table[s] - 1] != k) {
            s = (s + 1) & mask;
        }
        return s;
    }

    void grow() {
        table.assign(std::max<size_t>(64, 2*table.size()), 0);
        for (uint32_t i = 0; i < n; i++) {
            table[slot(keys[i])] = i + 1;
        }
    }
};

// A split state in a cache, without the room it does not use
struct ggml_backend_meta_ss_cached {
    ggml_backend_meta_ss_cached & operator=(const ggml_backend_meta_ss & ss) {
        axis = ss.axis;
        nr   = ss.nr[0];
        memcpy(ne, ss.ne, sizeof(ne));
        segmented.reset(ss.n_segments == 1 ? nullptr : new ggml_backend_meta_ss(ss));
        return *this;
    }

    ggml_backend_meta_ss get() const {
        if (segmented) {
            return *segmented;
        }
        ggml_backend_meta_ss ss(axis, {}, {nr}, 1);
        memcpy(ss.ne, ne, sizeof(ne));
        return ss;
    }

private:
    enum ggml_backend_meta_split_axis     axis = GGML_BACKEND_SPLIT_AXIS_UNKNOWN;
    uint32_t                              nr   = 1;
    int64_t                               ne[GGML_BACKEND_META_MAX_DEVICES] = {0};
    std::unique_ptr<ggml_backend_meta_ss> segmented; // the split if it has several segments
};

// A leaf of a compute graph (a graph input, or an input copy the scheduler made of a weight in host memory) gets its
//   split from the model by name, type and shape, which is all the model reads of it.
struct ggml_backend_meta_leaf_key {
    std::string name;
    ggml_type   type;
    int64_t     ne[GGML_MAX_DIMS];

    bool operator==(const ggml_backend_meta_leaf_key & other) const {
        return type == other.type && memcmp(ne, other.ne, sizeof(ne)) == 0 && name == other.name;
    }
};

struct ggml_backend_meta_leaf_key_hash {
    size_t operator()(const ggml_backend_meta_leaf_key & k) const {
        size_t h = std::hash<std::string>()(k.name) ^ (size_t) k.type;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            h = h*31 + std::hash<int64_t>()(k.ne[i]);
        }
        return h;
    }
};

// The bytes of a tensor that the split caches compare: all of it but the padding at the end.
static constexpr size_t ggml_backend_meta_tensor_sig_size = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);

// The split caches (the plan cache of a buffer type, the split state cache of a buffer) keep the split of a tensor for
//   as long as what its derivation read is unchanged: the bytes of the tensor but where it was allocated, and the splits
//   of the srcs it asked for. They used to start over whenever a new graph put another tensor at a cached address, and a
//   prompt's ubatch graphs differ only in what depends on n_kv: every rebuild of a Qwen3.8-Flash prefill graph (~8.4k
//   tensors) derived each split twice, planned and at run time, ~25 ms of host time with the GPUs drained.
// A cached split carries a stamp, new whenever it is derived again and comes out different, or for other bytes, and the
//   stamps of the splits it was derived from. While ggml_backend_sched allocates a graph, which can have put new tensors
//   at the addresses of old ones, a cached split is used once those stamps still hold, checked once per allocation
//   (epoch); one that no longer holds is derived again, and if it comes out the same keeps its stamp, so a change goes
//   only as far as it changes splits. Outside an allocation a split cached for the same bytes is used as it is.
enum ggml_backend_meta_ss_dep_kind : uint8_t {
    GGML_META_SS_DEP_RUN,  // a split in the split state cache of the src's (meta) buffer
    GGML_META_SS_DEP_PLAN, // a split in the plan cache: the src had no buffer yet
    GGML_META_SS_DEP_HOST, // a src in host memory (a gathered expert weight, or no split at planning time)
};

struct ggml_backend_meta_ss_dep {
    const ggml_tensor * t;
    uint64_t            stamp;
    bool                sync;
    uint8_t             kind;
};

struct ggml_backend_meta_ss_deps {
    static constexpr int n_max    = 2*GGML_MAX_SRC + 2;
    static constexpr int n_inline = 4; // most nodes have no more
    int  n       = 0;
    bool unknown = false; // more than n_max: derived again in every allocation
    ggml_backend_meta_ss_dep d[n_inline];
    std::vector<ggml_backend_meta_ss_dep> more;

    const ggml_backend_meta_ss_dep & at(int i) const { return i < n_inline ? d[i] : more[i - n_inline]; }

    void add(const ggml_tensor * t, bool sync, uint8_t kind, uint64_t stamp) {
        for (int i = 0; i < n; i++) {
            if (at(i).t == t && at(i).sync == sync && at(i).kind == kind) {
                return; // asked again, the same answer
            }
        }
        if (n == n_max) {
            unknown = true;
            return;
        }
        if (n < n_inline) {
            d[n] = {t, stamp, sync, kind};
        } else {
            more.push_back({t, stamp, sync, kind});
        }
        n++;
    }
};

struct ggml_backend_meta_ss_validity {
    uint64_t stamp = 0;
    uint64_t epoch = 0;     // the allocation it was last found valid in
    bool     stale = false; // its tensor was reshaped in place (ggml_backend_meta_buffer_reshape_tensor)
    ggml_backend_meta_ss_deps deps;
};

static std::atomic<uint64_t> ggml_backend_meta_ss_stamp{0};
static std::atomic<uint64_t> ggml_backend_meta_ss_epoch{1};
static thread_local int      ggml_backend_meta_ss_checking = 0; // > 0 inside an allocation (or a graph decomposition)

// a cache grown past this many splits (tensors at addresses nobody reuses) starts over
static constexpr size_t ggml_backend_meta_ss_cache_max = 1u << 18;

void ggml_backend_meta_split_cache_begin(void) {
    ggml_backend_meta_ss_epoch.fetch_add(1, std::memory_order_relaxed);
    ggml_backend_meta_ss_checking++;
}

void ggml_backend_meta_split_cache_end(void) {
    GGML_ASSERT(ggml_backend_meta_ss_checking > 0);
    ggml_backend_meta_ss_checking--;
}

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    // The splits get_alloc_size sized leaves by. Cleared when a buffer of this type is freed: a model loaded later
    //   can get the same meta device, and so this cache, with other splits under the same names.
    std::mutex leaf_ss_mutex;
    std::unordered_map<ggml_backend_meta_leaf_key, ggml_backend_meta_ss, ggml_backend_meta_leaf_key_hash> leaf_ss_cache;

    // The splits get_alloc_size sized the tensors of compute buffers by, before they had a buffer (see
    //   ggml_backend_meta_plan_split_state), by address and checked against the bytes the split depends on and the
    //   splits it was derived from (ggml_backend_meta_ss_validity). Cleared when a buffer of this type that is not a
    //   compute buffer is freed, for the same reason as leaf_ss_cache.
    struct plan_entry {
        ggml_backend_meta_ss_cached ss;
        char                          sig[ggml_backend_meta_tensor_sig_size];
        ggml_backend_meta_ss_validity v;
    };
    std::mutex plan_mutex;
    ggml_backend_meta_tensor_map<plan_entry> plan_cache;

    std::string name;

    bool lend = false; // the main scheduler's: its buffers go into the lent region of the expert arena when they fit

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

// The shape of device j's slice of a tensor split along an axis: its share of the split dim, and the strides of the dims
//   that enclose the split dim scaled to match.
static void ggml_backend_meta_slice_shape(const ggml_tensor * tensor, const ggml_backend_meta_ss & split_state,
        size_t n_bufs, size_t j, int64_t * ne, size_t * nb) {
    const int split_dim = split_state.axis;
    GGML_ASSERT(split_dim >= 0 && split_dim < GGML_MAX_DIMS);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        ne[i] = tensor->ne[i];
        nb[i] = tensor->nb[i];
    }
    ne[split_dim] = 0;
    for (size_t s = 0; s < split_state.n_segments; s++) {
        ne[split_dim] += split_state.ne[s*n_bufs + j] * split_state.nr[s];
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        // the strides of the dims that enclose the split dim scale with it. A dim directly above the
        //   split dim has the same stride when the split dim has size 1, so comparing strides alone
        //   would miss it and leave the slice claiming the size of the whole tensor.
        const bool encloses_split_dim = tensor->nb[i] > tensor->nb[split_dim] ||
            (i > split_dim && tensor->nb[i] == tensor->nb[split_dim]);
        if (encloses_split_dim) {
            nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
        }
    }
}

// The split of a leaf as ggml_backend_meta_get_split_state finds it once the leaf is in a buffer of this type, where the
//   model gives it by name. False for any other tensor: its split comes from the graph, which a buffer type cannot see.
static bool ggml_backend_meta_leaf_split_state(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor,
        ggml_backend_meta_ss & split_state) {
    if (tensor->op != GGML_OP_NONE || tensor->view_src != nullptr || ggml_nelements(tensor) == 0 ||
            (tensor->flags & GGML_TENSOR_FLAG_MIRRORED)) {
        return false;
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = (ggml_backend_meta_buffer_type_context *) buft->context;
    ggml_backend_meta_leaf_key key;
    key.name = tensor->name;
    key.type = tensor->type;
    memcpy(key.ne, tensor->ne, sizeof(key.ne));

    std::lock_guard<std::mutex> lock(buft_ctx->leaf_ss_mutex);
    auto it = buft_ctx->leaf_ss_cache.find(key);
    if (it == buft_ctx->leaf_ss_cache.end()) {
        const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) buft->device->context;
        it = buft_ctx->leaf_ss_cache.emplace(std::move(key), dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud)).first;
    }
    split_state = it->second;
    return true;
}

// GGML_META_NODE_FULL_SIZE=1 sizes the computed tensors of a compute buffer whole on every device again, as before they
//   were planned by split (ggml_backend_meta_plan_split_state).
static bool ggml_backend_meta_node_full_size() {
    static const bool on = getenv("GGML_META_NODE_FULL_SIZE") != nullptr;
    return on;
}

// A tensor that ggml-alloc places in a compute buffer: not allocated yet, or in a meta compute buffer.
static bool ggml_backend_meta_in_compute_buffer(const ggml_tensor * tensor) {
    return tensor->buffer == nullptr || (ggml_backend_buffer_is_meta(tensor->buffer) &&
        ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE);
}

static ggml_backend_meta_ss ggml_backend_meta_plan_split_state(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor);

// A computed tensor of a compute buffer, split as the graph says, which the buffer type plans like the allocation
//   will find it (see ggml_backend_meta_plan_split_state). Sized whole, every split activation took n_dev times its
//   share on each device: LongCat-Next's decompressed MLA keys and values alone were 2.5 GiB per device at 131072
//   cells. PARTIAL and MIRRORED tensors are whole on every device and stay that size.
//   Only from GGML_META_NODE_SPLIT_MIN_KIB (4096) KiB: a prompt batch's activations are what the buffer is sized for,
//   and the tensors of a one-token step save nothing by share while their layout matters. With its attention outputs
//   (32 KiB) sized by share gemma-4-31B decoded 5% slower (64.4 vs 68.3 t/s), not from a fusion (as slow with
//   GGML_CUDA_DISABLE_FUSION=1) nor from a read past them (32 KiB more after each restores it, 4 KiB does not).
static bool ggml_backend_meta_sized_by_plan(const ggml_tensor * tensor) {
    static const int64_t node_split_min = getenv("GGML_META_NODE_SPLIT_MIN_KIB") ?
        atoll(getenv("GGML_META_NODE_SPLIT_MIN_KIB"))*1024 : 4096*1024;
    return !ggml_backend_meta_node_full_size() && tensor->op != GGML_OP_NONE && tensor->view_src == nullptr &&
        (int64_t) ggml_nbytes(tensor) >= std::max<int64_t>(node_split_min, 1) && ggml_backend_meta_in_compute_buffer(tensor);
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    // Every device puts its slice at the tensor's offset, so a tensor split along an axis needs only its largest slice.
    auto split_size = [&](const ggml_backend_meta_ss & split_state) -> size_t {
        if (split_state.axis < 0 || split_state.axis >= GGML_MAX_DIMS) {
            return 0;
        }
        int64_t ne_sum = 0;
        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t j = 0; j < n_simple_bufts; j++) {
                ne_sum += split_state.ne[s*n_simple_bufts + j] * split_state.nr[s];
            }
        }
        if (ne_sum != tensor->ne[split_state.axis]) {
            return 0;
        }
        size_t max_alloc_size = 0;
        for (size_t j = 0; j < n_simple_bufts; j++) {
            ggml_tensor slice = *tensor;
            ggml_backend_meta_slice_shape(tensor, split_state, n_simple_bufts, j, slice.ne, slice.nb);
            max_alloc_size = std::max(max_alloc_size,
                ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, j), &slice));
        }
        return std::max<size_t>(max_alloc_size, 1);
    };

    // A leaf, whose split is known before it has a buffer: sized whole, an input copy of a host expert weight left 3/4 of
    //   it unused on every device. GGML_META_LEAF_FULL_SIZE=1 sizes leaves whole again.
    static const bool leaf_full_size = getenv("GGML_META_LEAF_FULL_SIZE") != nullptr;
    ggml_backend_meta_ss split_state;
    if (!leaf_full_size && ggml_backend_meta_leaf_split_state(buft, tensor, split_state)) {
        const size_t size = split_size(split_state);
        if (size >= (1u << 20) && tensor->ne[2] > 1 && ggml_is_quantized(tensor->type)) {
            // The copies of a layer's gate, up and down experts follow each other in one place. The backend pads the rows of
            //   only some of them, those split by K, and one that is a few bytes larger than the hole the last one left goes
            //   past it: 306 MiB more compute buffer for some graphs of Hy4.1 Flash. So they all get the same room.
            return GGML_PAD(size + 1, 4096);
        }
        if (size > 0) {
            return size;
        }
    }

    // a computed tensor of a compute buffer, split as the graph says (ggml_backend_meta_sized_by_plan)
    if (ggml_backend_meta_sized_by_plan(tensor)) {
        const size_t size = split_size(ggml_backend_meta_plan_split_state(buft, tensor));
        if (size > 0) {
            return size;
        }
    }

    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
// the per-device tensors of a tensor
struct ggml_backend_meta_simple_tensors {
    size_t        n = 0;
    ggml_tensor * t[GGML_BACKEND_META_MAX_DEVICES];

    bool   empty() const { return n == 0; }
    size_t size()  const { return n; }

    ggml_tensor * operator[](size_t j) const { return t[j]; }

    void push_back(ggml_tensor * tensor) {
        GGML_ASSERT(n < GGML_BACKEND_META_MAX_DEVICES);
        t[n++] = tensor;
    }
};

struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    ggml_backend_meta_tensor_map<ggml_backend_meta_simple_tensors> simple_tensors;

    // A growable container adds a context of grow_size bytes per device once the current one is full, so the
    //   mirrors of a compute buffer can start small. The contexts are allocated in full up front, and a fixed
    //   1M-tensor one per device and container committed ~3 GiB of host memory per compute buffer - 12 GiB
    //   more for the graph slots of an MTP draft context. The static container stays at one context per
    //   device: its tensors are what the device buffers get allocated from.
    size_t grow_size = 0;
    std::vector<std::vector<ggml_context_ptr>> more; // [device]
    std::vector<size_t>                        n_more_used;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple, size_t grow_size = 0)
            : grow_size(grow_size), more(n_simple), n_more_used(n_simple, 0) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}

    // a context of device j with room for n more tensors
    ggml_context * ctx(size_t j, size_t n) {
        ggml_context * c = n_more_used.empty() || n_more_used[j] == 0 ? ctxs[j].get() : more[j][n_more_used[j] - 1].get();
        if (grow_size == 0 || ggml_get_mem_size(c) - ggml_used_mem(c) >= n*ggml_tensor_overhead()) {
            return c;
        }
        if (n_more_used[j] == more[j].size()) {
            const ggml_init_params params = {
                /*.mem_size   =*/ grow_size,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            more[j].emplace_back(ggml_init(params));
        }
        return more[j][n_more_used[j]++].get();
    }

    void reset() {
        for (ggml_context_ptr & c : ctxs) {
            ggml_reset(c.get());
        }
        for (size_t j = 0; j < more.size(); j++) {
            for (ggml_context_ptr & c : more[j]) {
                ggml_reset(c.get());
            }
            n_more_used[j] = 0;
        }
        simple_tensors.clear();
    }
};

struct ggml_backend_meta_buffer_context {
    // Bumped when this buffer (re)creates its per-device tensor mirrors. A cached graph
    // decomposition holds pointers into the mirrors of the buffers it used, so it stays valid
    // only while their generations are unchanged. Per buffer and not global: a draft model is a
    // second llama_context that re-allocs its own graph on every draft pass, and one global
    // counter let that invalidate the target model's decomposition on every step.
    uint64_t mirror_gen = 0;
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.
    // Current solution: rotating set of 2 "compute" containers to hold external views, works correctly for llama.cpp.
    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute[2];
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    std::vector<ggml_backend_buffer_ptr> bufs;

    // Views of a persistent buffer (a weight, the KV cache) do not rotate: each view tensor keeps one set of
    //   per-device tensors, rewritten in place when the view is initialized again. The mirrors of the ops that
    //   read a view point at those, so they stay valid for every graph that is alive at once - llama keeps one
    //   per small batch size - where the rotating containers only held the views of the last two allocations.
    bool persistent = false;
    ggml_backend_meta_simple_tensor_container stc_views;   // the map only, the tensors live in view_pools
    ggml_backend_meta_simple_tensor_container stc_scratch; // a view mirror is built here, then copied
    std::vector<std::vector<ggml_context_ptr>> view_pools; // [device]

    // Each graph has views of the KV cache and the recurrent state of its own, so a change of a view mirror
    //   bumps a generation of that view, not mirror_gen: a new prompt graph used to rebuild the cached
    //   decompositions of every other graph, the graph slots of the one-token steps included.
    uint64_t view_clock = 0;                                     // bumped on every view mirror change
    std::unordered_map<const ggml_tensor *, uint64_t> view_gens; // view -> view_clock at its last change

    ggml_tensor * alloc_view_mirror(size_t j) {
        auto & pool = view_pools[j];
        if (pool.empty() || ggml_get_mem_size(pool.back().get()) - ggml_used_mem(pool.back().get()) < ggml_tensor_overhead()) {
            const ggml_init_params params = {
                /*.mem_size   =*/ 4096*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            pool.emplace_back(ggml_init(params));
        }
        return ggml_new_tensor_1d(pool.back().get(), GGML_TYPE_F32, 0);
    }

    // The split of every tensor of this buffer by address, kept across graphs (see ggml_backend_meta_ss_validity) and
    //   started over past ggml_backend_meta_ss_cache_max splits.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    struct split_state_cache_entry {
        ggml_backend_meta_ss_cached ss;
        bool sync_dependent; // a reduction that assume_sync turned from PARTIAL into MIRRORED decided it
        char tensor_bytes[nbtc]; // but where the tensor was allocated (buffer, data and extra are zeroed)
        ggml_backend_meta_ss_validity v;
    };
    ggml_backend_meta_tensor_map<split_state_cache_entry> split_state_cache; // of a tensor and assume_sync

    // The split the model gives a leaf of this buffer (a graph input, or an input copy the scheduler made of a weight
    //   in host memory), by name, type and shape, which is all the model reads of it. The model runs the name through
    //   its rules (~60 regexes), and split_state_cache above used to start over whenever a new graph put another tensor
    //   at a cached address: a Qwen3.8-Flash prefill asked again for every input copy of every ubatch, ~20 ms of host time
    //   at each ubatch boundary with the GPUs drained. GGML_META_LEAF_SS_CACHE=0 asks every time.
    using leaf_ss_key = ggml_backend_meta_leaf_key;
    std::unordered_map<leaf_ss_key, ggml_backend_meta_ss, ggml_backend_meta_leaf_key_hash> leaf_ss_cache;

    // pinned host memory for large mirrored copies, see ggml_backend_meta_buffer_stage
    ggml_backend_buffer_ptr stage;
    bool                    stage_tried = false;
    std::mutex              stage_mutex;

    bool lend = false; // the per-device buffers are the lent region of the expert arena

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            ggml_backend_meta_simple_tensor_container & stc_compute_0,
            ggml_backend_meta_simple_tensor_container & stc_compute_1,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), stc_compute{std::move(stc_compute_0), std::move(stc_compute_1)} {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_static.simple_tensors.find(tensor) != nullptr) {
            return stc_static;
        }
        if (persistent && tensor->view_src != nullptr) {
            return stc_views;
        }
        return stc_compute[stc_compute_index];
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    if (buf_ctx->lend) {
        ggml_backend_meta_arena().compute_used = false;
    }
    delete buf_ctx;

    ggml_backend_meta_buffer_type_context * buft_ctx = (ggml_backend_meta_buffer_type_context *) buffer->buft->context;
    {
        std::lock_guard<std::mutex> lock(buft_ctx->leaf_ss_mutex);
        buft_ctx->leaf_ss_cache.clear();
    }
    // a compute buffer is freed whenever ggml-alloc grows it, between planning a graph and allocating it: the planned
    //   splits stay valid then, and init_tensor checks them
    if (ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        std::lock_guard<std::mutex> lock(buft_ctx->plan_mutex);
        buft_ctx->plan_cache.clear();
    }
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

// A view_src with no buffer was allocated outside ggml-backend (see ggml_gallocr_init_tensor).
// It has no meta buffer, so it has no split - treat it like a view of host data.
static bool ggml_backend_meta_view_src_is_host(const struct ggml_tensor * tensor) {
    if (tensor->view_src == nullptr) {
        return false;
    }
    return tensor->view_src->buffer == nullptr || ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ABORT("%s (op %s) is not on a meta buffer but on '%s' (host=%d); view_src=%s (op %s, buffer '%s', host=%d)",
            tensor->name, ggml_op_name(tensor->op),
            tensor->buffer ? ggml_backend_buffer_name(tensor->buffer) : "(none)",
            tensor->buffer ? (int) ggml_backend_buffer_is_host(tensor->buffer) : -1,
            tensor->view_src ? tensor->view_src->name : "(none)",
            tensor->view_src ? ggml_op_name(tensor->view_src->op) : "-",
            tensor->view_src && tensor->view_src->buffer ? ggml_backend_buffer_name(tensor->view_src->buffer) : "-",
            tensor->view_src && tensor->view_src->buffer ? (int) ggml_backend_buffer_is_host(tensor->view_src->buffer) : -1);
    }
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    const ggml_backend_meta_simple_tensors * simple = stc.simple_tensors.find(tensor);
    return simple == nullptr ? nullptr : (*simple)[index];
}

// all per-device tensors of a tensor at once, nullptr if it has none yet
static const ggml_backend_meta_simple_tensors * ggml_backend_meta_buffer_simple_tensors(const struct ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    return stc.simple_tensors.find(tensor);
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static ggml_backend_meta_ss ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync,
    uint64_t * stamp = nullptr);

// Device-major layout of an offloaded expert weight split on axis 0, where a device owns one chunk of every row (a K
//   slice). A missed expert's slice crosses PCIe as n_rows short reads spread over the whole expert, which move at ~70%
//   of the rate of one contiguous run (Qwen3.8-Flash down, 2560 chunks of 170 B: 8.0 vs 11.3 GB/s; a DeepSeek Q3_K
//   down, 4096 x 220 B: 8.3 vs 11.8). While the device cache owns such a weight, each expert's bytes are stored device
//   by device instead: device j's slice of expert e is one run at e*expert_bytes + dst[j], its chunks back to back as
//   in the device's own tensor. The copies of the weight into the split (set_tensor_async_impl, buffer_set_tensor) find
//   the layout by address; the CPU never computes with the weight meanwhile (moe_offload_always); the rows go back
//   when the cache lets go of it, or are dropped with the buffer. GGML_META_EXPERT_DM=0 keeps the rows.
struct ggml_backend_meta_dm {
    char *                base         = nullptr; // the weight's data
    ggml_backend_buffer_t buffer       = nullptr;
    size_t                expert_bytes = 0;
    int64_t               n_expert     = 0;
    int64_t               n_rows       = 0;
    size_t                row_bytes    = 0;
    std::vector<size_t>   chunk; // per device: the bytes of a row it owns
    std::vector<size_t>   src;   // per device: where they start in a row
    std::vector<size_t>   dst;   // per device: where its run starts in an expert
    uint64_t              hash = 0; // GGML_META_EXPERT_DM_CHECK: of the rows before the permutation
};

struct ggml_backend_meta_dm_registry {
    std::mutex                                                     mutex;
    std::map<uintptr_t, std::shared_ptr<const ggml_backend_meta_dm>> by_base;
};

static std::atomic<int> g_meta_dm_n{0};

static ggml_backend_meta_dm_registry & ggml_backend_meta_dm_reg() {
    static ggml_backend_meta_dm_registry * reg = new ggml_backend_meta_dm_registry();
    return *reg;
}

static bool ggml_backend_meta_dm_enabled() {
    static const bool on = !getenv("GGML_META_EXPERT_DM") || atoi(getenv("GGML_META_EXPERT_DM")) != 0;
    return on;
}

// the device-major weight that p points into, if any
static std::shared_ptr<const ggml_backend_meta_dm> ggml_backend_meta_dm_find(const void * p) {
    if (g_meta_dm_n.load(std::memory_order_acquire) == 0) {
        return nullptr;
    }
    ggml_backend_meta_dm_registry & reg = ggml_backend_meta_dm_reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.by_base.upper_bound((uintptr_t) p);
    if (it == reg.by_base.begin()) {
        return nullptr;
    }
    --it;
    const ggml_backend_meta_dm & dm = *it->second;
    return (uintptr_t) p < it->first + (size_t) dm.n_expert*dm.expert_bytes ? it->second : nullptr;
}

static bool ggml_backend_meta_dm_check() {
    static const bool on = getenv("GGML_META_EXPERT_DM_CHECK") != nullptr;
    return on;
}

// of one expert in row layout, for GGML_META_EXPERT_DM_CHECK
static uint64_t ggml_backend_meta_dm_hash(const char * x, size_t n, int64_t e) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t) e;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ (uint8_t) x[i])*1099511628211ull;
    }
    return h;
}

// rows -> device-major (to_dm) or back, expert by expert on a few threads; returns the hash of the rows when checking
static uint64_t ggml_backend_meta_dm_permute(const ggml_backend_meta_dm & dm, bool to_dm) {
    const int n_threads = (int) std::max<int64_t>(1, std::min<int64_t>({16, (int64_t) std::thread::hardware_concurrency(), dm.n_expert}));
    std::atomic<int64_t>  next{0};
    std::atomic<uint64_t> hash{0};
    auto work = [&]() {
        std::vector<char> tmp(dm.expert_bytes);
        for (int64_t e = next++; e < dm.n_expert; e = next++) {
            char * x = dm.base + (size_t) e*dm.expert_bytes;
            memcpy(tmp.data(), x, dm.expert_bytes);
            if (to_dm && ggml_backend_meta_dm_check()) {
                hash ^= ggml_backend_meta_dm_hash(tmp.data(), dm.expert_bytes, e);
            }
            for (size_t j = 0; j < dm.chunk.size(); j++) {
                for (int64_t r = 0; dm.chunk[j] > 0 && r < dm.n_rows; r++) {
                    const size_t a = (size_t) r*dm.row_bytes + dm.src[j];
                    const size_t b = dm.dst[j] + (size_t) r*dm.chunk[j];
                    memcpy(x + (to_dm ? b : a), tmp.data() + (to_dm ? a : b), dm.chunk[j]);
                }
            }
            if (!to_dm && ggml_backend_meta_dm_check()) {
                hash ^= ggml_backend_meta_dm_hash(x, dm.expert_bytes, e);
            }
        }
    };
    std::vector<std::thread> threads;
    for (int t = 1; t < n_threads; t++) {
        threads.emplace_back(work);
    }
    work();
    for (std::thread & t : threads) {
        t.join();
    }
    return hash.load();
}

// Lay w out device by device for its axis-0 split ss and register it; nullptr if the weight does not qualify. The
//   caller makes sure nothing still reads w from host memory (every device synchronized).
static std::shared_ptr<const ggml_backend_meta_dm> ggml_backend_meta_dm_apply(const ggml_tensor * w,
        const ggml_backend_meta_ss & ss, size_t n_dev) {
    // a buffer that does not own its memory maps the model file, possibly read-only
    if (!ggml_backend_meta_dm_enabled() || ss.axis != GGML_BACKEND_SPLIT_AXIS_0 || w->extra != nullptr ||
            w->buffer == nullptr || w->buffer->iface.free_buffer == nullptr || w->ne[3] != 1 || !ggml_is_contiguous(w)) {
        return nullptr;
    }
    auto dm = std::make_shared<ggml_backend_meta_dm>();
    dm->base         = (char *) w->data;
    dm->buffer       = w->buffer;
    dm->expert_bytes = w->nb[2];
    dm->n_expert     = w->ne[2];
    dm->n_rows       = w->ne[1];
    dm->row_bytes    = w->nb[1];
    size_t src = 0;
    for (size_t j = 0; j < n_dev; j++) {
        const size_t chunk_j = ggml_row_size(w->type, ss.ne[j]);
        dm->chunk.push_back(chunk_j);
        dm->src.push_back(src);
        dm->dst.push_back(src*w->ne[1]);
        src += chunk_j;
    }
    if (src != dm->row_bytes || (size_t) dm->n_rows*dm->row_bytes != dm->expert_bytes) {
        return nullptr;
    }

    const int64_t t0 = ggml_time_us();
    dm->hash = ggml_backend_meta_dm_permute(*dm, /*to_dm =*/ true);
    {
        ggml_backend_meta_dm_registry & reg = ggml_backend_meta_dm_reg();
        std::lock_guard<std::mutex> lock(reg.mutex);
        reg.by_base[(uintptr_t) dm->base] = dm;
        g_meta_dm_n.store((int) reg.by_base.size(), std::memory_order_release);
    }
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set()) {
        GGML_LOG_INFO("%s: offloaded experts split by K are stored device by device in host memory (first %s, %.0f ms)\n",
            __func__, w->name, (ggml_time_us() - t0)/1000.0);
    }
    if (ggml_backend_meta_dm_check()) {
        GGML_LOG_WARN("%s: %s at %p device by device in %.0f ms\n", __func__, w->name, (void *) dm->base, (ggml_time_us() - t0)/1000.0);
    }
    return dm;
}

// put the rows back (restore) or just forget the layout (the buffer is going away)
static void ggml_backend_meta_dm_drop(const std::shared_ptr<const ggml_backend_meta_dm> & dm, bool restore) {
    if (!dm) {
        return;
    }
    {
        ggml_backend_meta_dm_registry & reg = ggml_backend_meta_dm_reg();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.by_base.find((uintptr_t) dm->base);
        if (it == reg.by_base.end() || it->second != dm) {
            return; // dropped with its buffer already
        }
        reg.by_base.erase(it);
        g_meta_dm_n.store((int) reg.by_base.size(), std::memory_order_release);
    }
    if (restore) {
        const uint64_t hash = ggml_backend_meta_dm_permute(*dm, /*to_dm =*/ false);
        if (ggml_backend_meta_dm_check()) {
            GGML_LOG_WARN("%s: rows of %p restored, hash %016" PRIx64 " %s\n", __func__, (void *) dm->base, hash,
                hash == dm->hash ? "matches" : "DIFFERS");
        }
    }
}

// The host buffer of device-major weights is being freed: forget their layout, the bytes go with it
void ggml_backend_meta_buffer_freed(ggml_backend_buffer_t buffer) {
    if (g_meta_dm_n.load(std::memory_order_acquire) == 0) {
        return;
    }
    ggml_backend_meta_dm_registry & reg = ggml_backend_meta_dm_reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    for (auto it = reg.by_base.begin(); it != reg.by_base.end(); ) {
        it = it->second->buffer == buffer ? reg.by_base.erase(it) : std::next(it);
    }
    g_meta_dm_n.store((int) reg.by_base.size(), std::memory_order_release);
}

// The experts a copy of [offset, offset + size) of a device-major weight covers: it starts at an expert, and its end
//   rounds up to one (a range extended over the rows MMQ reads past takes the next expert whole)
static void ggml_backend_meta_dm_range(const ggml_backend_meta_dm & dm, const void * data, size_t offset, size_t size,
        int64_t & e0, int64_t & n_e) {
    GGML_ASSERT(offset % dm.expert_bytes == 0 && (size_t) ((const char *) data - dm.base) == offset &&
        "a copy of a device-major expert weight must start at an expert of that weight");
    e0  = (int64_t) (offset/dm.expert_bytes);
    n_e = std::min<int64_t>((int64_t) ((size + dm.expert_bytes - 1)/dm.expert_bytes), dm.n_expert - e0);
}

// Expert cache in device memory (GGML_META_EXPERT_CACHE_DEVICE=1 with GGML_META_EXPERT_CACHE=<cap>). A MoE
//   weight left in host memory stays the src of its MUL_MAT_ID instead of being copied into the split. Each
//   device gets a pool of cap experts of its slice, and the device's MUL_MAT_ID gathers the routed experts
//   from host memory itself, so a layer needs no host round trip and no split of its own. One entry per host
//   weight, shared by every graph and every context of the model; the pools live as long as a meta backend
//   does and go when the last one is freed.
struct ggml_backend_meta_gathered_weight {
    ggml_backend_meta_ss                 ss;
    std::vector<ggml_backend_buffer_ptr> pool_bufs;
    std::vector<ggml_tensor *>           pool_tensors; // one per device, nullptr where the slice is empty
    std::vector<size_t>                  slot_bytes;   // per device, the bytes of one slot; less than its nb[2] in the arena
    std::vector<void *>                  caches;
    ggml_backend_expert_cache_free_t     cache_free = nullptr;
    // optional, for a ubatch too wide for the pools: see ggml_backend_meta_stage_weight
    ggml_backend_expert_cache_fill_t       cache_fill       = nullptr;
    ggml_backend_expert_cache_read_slots_t cache_read_slots = nullptr;
    std::vector<int32_t>                   slots;         // pool slot of every expert, the same on every device
    uint64_t                               slots_gen = 0; // g_meta_gather_gen when slots was read
    // optional, warming the pools from a wide ubatch: see ggml_backend_meta_stage_weight
    ggml_backend_expert_cache_warm_tag_t   cache_warm_tag = nullptr;
    std::vector<void *>                    warm_tags;          // per device, the extra of a staged copy that warms the pool
    std::vector<ggml_backend_event_t>      warm_done;          // per device, recorded on the compute stream after the last warm
    uint64_t                               warm_seq       = 0; // warms queued so far
    uint64_t                               slots_warm_seq = 0; // warm_seq when slots was read
    ggml_context_ptr                     pool_ctx;
    bool                                 failed = false;
    std::shared_ptr<const ggml_backend_meta_dm> dm; // the weight's host bytes are device-major while set
    // what the entry was built for: a tuner can change the cap between graphs, and a reloaded model can
    // hand out the same tensor address again
    int                   cap    = 0;
    const void *          data   = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_type             type   = GGML_TYPE_COUNT;
    int64_t               ne[GGML_MAX_DIMS] = {0, 0, 0, 0};

    bool matches(const ggml_tensor * w, int cap_now) const {
        return !failed && cap == cap_now && data == w->data && buffer == w->buffer && type == w->type &&
            ne[0] == w->ne[0] && ne[1] == w->ne[1] && ne[2] == w->ne[2] && ne[3] == w->ne[3];
    }
};

struct ggml_backend_meta_gather_registry {
    std::mutex                                                                  mutex;
    std::unordered_map<const ggml_tensor *, ggml_backend_meta_gathered_weight>  weights;
    int                                                                         n_backends = 0; // live meta backends
};

// Counts the graphs that gathered into the device expert pools, and which meta backend queued the last one. A
//   whole-weight fill reads the pools, so it must follow those gathers on the device; see ggml_backend_meta_stage_weight.
static std::atomic<uint64_t>     g_meta_gather_gen{0};
static std::atomic<const void *> g_meta_gather_ctx{nullptr};
// Counts the changes to the pools that MUL_MAT_IDs are bound to: a registry entry made, rebuilt, given up or released.
//   A decomposition that gathers keeps its subgraph uids while it is unchanged, see ggml_backend_meta_graph_compute.
static std::atomic<uint64_t>     g_meta_gather_bind_gen{0};

// Heap allocated and never destroyed: the pools are freed when the last meta backend goes, while the
//   CUDA runtime is still there. A static destructor would free device memory after it has gone.
static ggml_backend_meta_gather_registry & ggml_backend_meta_gather_reg() {
    static ggml_backend_meta_gather_registry * reg = new ggml_backend_meta_gather_registry();
    return *reg;
}

static const size_t GGML_META_GATHER_POOL_MARGIN = 256ull*1024*1024;

static void ggml_backend_meta_gathered_weight_release(ggml_backend_meta_gathered_weight & gw, const ggml_tensor * w = nullptr) {
    g_meta_gather_bind_gen.fetch_add(1);
    // GGML_META_EXPERT_CACHE_STATS: name the pool before the per-device cache lines that follow
    static const bool stats = getenv("GGML_META_EXPERT_CACHE_STATS") != nullptr;
    if (stats && w != nullptr && !gw.caches.empty()) {
        fprintf(stderr, "expert-cache-dev: pool %s\n", w->name);
    }
    for (void * c : gw.caches) {
        if (c != nullptr && gw.cache_free != nullptr) {
            gw.cache_free(c);
        }
    }
    gw.caches.clear();
    gw.warm_tags.clear();
    // cache_free synchronized the devices, so no stream still waits on these
    for (ggml_backend_event_t ev : gw.warm_done) {
        if (ev != nullptr) {
            ggml_backend_event_free(ev);
        }
    }
    gw.warm_done.clear();
    gw.warm_seq       = 0;
    gw.slots_warm_seq = 0;
    gw.pool_tensors.clear();
    gw.slot_bytes.clear();
    gw.pool_bufs.clear();
    gw.pool_ctx.reset();
    // cache_free synchronized every device that read the weight, so its rows can go back
    ggml_backend_meta_dm_drop(gw.dm, /*restore =*/ true);
    gw.dm.reset();
}

// The split the model gives a host weight it gathers. The model runs the name through its rules (~60 regexes a weight),
//   and the gathers of one Qwen3.8-Flash decode graph build asked for it ~4 times per MUL_MAT_ID: 58% of the host time of
//   the first decode token, ~100 ms per graph rebuild. It depends only on the weight, so it is asked once; the entry
//   records what it was asked for, as the registry does, because a reloaded model can hand out the same address.
//   GGML_META_GATHER_SS_CACHE=0 asks the model every time.
struct ggml_backend_meta_gather_ss_entry {
    const void *                  dev_ctx = nullptr;
    const void *                  data    = nullptr;
    ggml_backend_buffer_t         buffer  = nullptr;
    ggml_type                     type    = GGML_TYPE_COUNT;
    int64_t                       ne[GGML_MAX_DIMS] = {0, 0, 0, 0};
    ggml_backend_meta_ss          ss;
};

struct ggml_backend_meta_gather_ss_cache {
    std::mutex                                                                 mutex;
    std::unordered_map<const ggml_tensor *, ggml_backend_meta_gather_ss_entry> entries;
};

// Heap allocated and never destroyed, like the registry
static ggml_backend_meta_gather_ss_cache & ggml_backend_meta_gather_ss() {
    static ggml_backend_meta_gather_ss_cache * cache = new ggml_backend_meta_gather_ss_cache();
    return *cache;
}

static bool ggml_backend_meta_gather_ss_cache_on() {
    static const bool on = [] {
        const char * env = getenv("GGML_META_GATHER_SS_CACHE");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

static void ggml_backend_meta_gather_release_all() {
    ggml_backend_meta_gather_registry & reg = ggml_backend_meta_gather_reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    for (auto & kv : reg.weights) {
        ggml_backend_meta_gathered_weight_release(kv.second, kv.first);
    }
    reg.weights.clear();
    // the caches that read cap_now in the arena are gone
    ggml_backend_meta_expert_arena & arena = ggml_backend_meta_arena();
    if (arena.active) {
        static const bool stats = getenv("GGML_META_EXPERT_CACHE_STATS") != nullptr;
        if (stats) {
            fprintf(stderr, "expert-lend: cap %d + %d, takes %" PRIu64 " (%.2f ms each), gives %" PRIu64 " (%.2f ms each), "
                "buffers that did not fit %d\n", arena.cap_fixed, arena.cap_total - arena.cap_fixed,
                arena.n_take, arena.n_take > 0 ? arena.t_take_us/1e3/arena.n_take : 0.0,
                arena.n_give, arena.n_give > 0 ? arena.t_give_us/1e3/arena.n_give : 0.0, arena.n_spill);
        }
        arena.active = false;
        arena.given  = false;
        arena.bufs.clear();
        arena.base.clear();
        arena.cap_now.clear();
        arena.offs.clear();
    }
    ggml_backend_meta_gather_ss_cache & ss_cache = ggml_backend_meta_gather_ss();
    std::lock_guard<std::mutex> ss_lock(ss_cache.mutex);
    ss_cache.entries.clear();
}

static bool ggml_backend_meta_gather_device_mode() {
    static const bool on = getenv("GGML_META_EXPERT_CACHE_DEVICE") != nullptr;
    return on;
}

// A host weight the device-side cache can take: a MoE expert weight whose split the model describes by name.
static bool ggml_backend_meta_gathers_weight(ggml_backend_dev_t meta_dev, const ggml_tensor * w, ggml_backend_meta_ss * ss_out) {
    if (!ggml_backend_meta_gather_device_mode() || w == nullptr || w->buffer == nullptr || w->view_src != nullptr) {
        return false;
    }
    if (!ggml_backend_buffer_is_host(w->buffer) || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const int cap = ggml_backend_expert_cache_cap();
    if (w->ne[2] <= 1 || !ggml_is_contiguous(w) || cap <= 0 || cap >= w->ne[2]) {
        return false;
    }
    const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    ggml_backend_meta_ss ss;
    if (ggml_backend_meta_gather_ss_cache_on()) {
        ggml_backend_meta_gather_ss_cache & cache = ggml_backend_meta_gather_ss();
        std::lock_guard<std::mutex> lock(cache.mutex);
        ggml_backend_meta_gather_ss_entry & e = cache.entries[w];
        if (e.dev_ctx != dev_ctx || e.data != w->data || e.buffer != w->buffer || e.type != w->type ||
                e.ne[0] != w->ne[0] || e.ne[1] != w->ne[1] || e.ne[2] != w->ne[2] || e.ne[3] != w->ne[3]) {
            e.ss      = dev_ctx->get_split_state(w, dev_ctx->get_split_state_ud);
            e.dev_ctx = dev_ctx;
            e.data    = w->data;
            e.buffer  = w->buffer;
            e.type    = w->type;
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                e.ne[i] = w->ne[i];
            }
        }
        ss = e.ss;
    } else {
        ss = dev_ctx->get_split_state(w, dev_ctx->get_split_state_ud);
    }
    if ((ss.axis != GGML_BACKEND_SPLIT_AXIS_0 && ss.axis != GGML_BACKEND_SPLIT_AXIS_1) || ss.n_segments != 1 || ss.nr[0] != 1) {
        return false;
    }
    if (ss_out != nullptr) {
        *ss_out = ss;
    }
    return true;
}

// The pools of a gathered weight, created on first use and rebuilt when the cap or the weight behind the
//   address changed. nullptr when the weight is not gathered or the pools could not be set up, in which
//   case the caller treats the weight like any other host input.
static ggml_backend_meta_gathered_weight * ggml_backend_meta_gathered_weight_get(ggml_backend_buffer_type_t meta_buft, const ggml_tensor * w) {
    ggml_backend_dev_t meta_dev = ggml_backend_buft_get_device(meta_buft);
    ggml_backend_meta_ss ss;
    if (!ggml_backend_meta_gathers_weight(meta_dev, w, &ss)) {
        return nullptr;
    }
    const int cap = ggml_backend_expert_cache_cap();

    ggml_backend_meta_gather_registry & reg = ggml_backend_meta_gather_reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.weights.find(w);
    if (it != reg.weights.end()) {
        if (it->second.matches(w, cap)) {
            return &it->second;
        }
        if (it->second.failed && it->second.cap == cap && it->second.data == w->data) {
            return nullptr; // the same weight failed at this cap already, do not retry on every graph
        }
        ggml_backend_meta_gathered_weight_release(it->second, it->first);
        reg.weights.erase(it);
    }
    ggml_backend_meta_gathered_weight & gw = reg.weights[w];
    gw.ss     = ss;
    gw.cap    = cap;
    gw.data   = w->data;
    gw.buffer = w->buffer;
    gw.type   = w->type;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        gw.ne[i] = w->ne[i];
    }
    auto give_up = [&](const char * why) -> ggml_backend_meta_gathered_weight * {
        static std::set<std::string> reported;
        if (reported.insert(why).second) {
            GGML_LOG_WARN("%s: no device expert cache for %s: %s; it is copied into its split instead "
                "(reported once per reason)\n", __func__, w->name, why);
        }
        ggml_backend_meta_gathered_weight_release(gw);
        gw.failed = true;
        return nullptr;
    };

    if (ggml_unit_major_find(w->data, nullptr)) {
        return give_up("its host copy is laid out by input unit");
    }

    ggml_backend_reg_t breg = ggml_backend_dev_backend_reg(ggml_backend_meta_dev_simple_dev(meta_dev, 0));
    auto cache_create = (ggml_backend_expert_cache_create_t) ggml_backend_reg_get_proc_address(breg, "ggml_backend_expert_cache_create");
    gw.cache_free     = (ggml_backend_expert_cache_free_t)   ggml_backend_reg_get_proc_address(breg, "ggml_backend_expert_cache_free");
    gw.cache_fill     = (ggml_backend_expert_cache_fill_t)   ggml_backend_reg_get_proc_address(breg, "ggml_backend_expert_cache_fill");
    gw.cache_read_slots = (ggml_backend_expert_cache_read_slots_t) ggml_backend_reg_get_proc_address(breg, "ggml_backend_expert_cache_read_slots");
    gw.cache_warm_tag   = (ggml_backend_expert_cache_warm_tag_t)   ggml_backend_reg_get_proc_address(breg, "ggml_backend_expert_cache_warm_tag");
    if (cache_create == nullptr || gw.cache_free == nullptr) {
        return give_up("the backend has no device expert cache");
    }

    const size_t n_dev = ggml_backend_meta_buft_n_bufts(meta_buft);
    const ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*n_dev,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    gw.pool_ctx.reset(ggml_init(params));
    gw.pool_bufs.resize(n_dev);
    gw.pool_tensors.assign(n_dev, nullptr);
    gw.slot_bytes.assign(n_dev, 0);
    gw.caches.assign(n_dev, nullptr);

    // lending: the slots of this weight are in the arena, slot s in block s, see ggml_backend_meta_expert_lend_init
    ggml_backend_meta_expert_arena & arena = ggml_backend_meta_arena();
    const auto it_arena = arena.active && arena.meta_dev == meta_dev && arena.cap_fixed == cap ? arena.offs.find(w) : arena.offs.end();
    const bool in_arena = it_arena != arena.offs.end();
    const int  cap_pool = in_arena ? arena.cap_total : cap;

    // one expert is n_chunks pieces of chunk_full bytes, each device owns chunk_dev of every piece; device-major, a
    //   device's slice of an expert is one piece (ggml_backend_meta_dm)
    const int     axis       = ss.axis;
    const size_t  chunk_full = w->nb[axis + 1];
    const int64_t n_chunks   = w->nb[2] / chunk_full;
    const bool    dm         = ggml_backend_meta_dm_enabled() && axis == GGML_BACKEND_SPLIT_AXIS_0 && n_chunks > 1 &&
        w->extra == nullptr && w->buffer->iface.free_buffer != nullptr && w->ne[3] == 1;
    int64_t ne_before = 0;
    for (size_t j = 0; j < n_dev; j++) {
        const int64_t ne_j = ss.ne[j];
        if (ne_j == 0) {
            continue;
        }
        int64_t ne[GGML_MAX_DIMS] = { w->ne[0], w->ne[1], cap_pool, 1 };
        ne[axis] = ne_j;
        ggml_tensor * pool = ggml_new_tensor(gw.pool_ctx.get(), w->type, GGML_MAX_DIMS, ne);
        ggml_format_name(pool, "%s (pool %zu)", w->name, j);
        const size_t chunk_dev  = axis == 0 ? ggml_row_size(w->type, ne_j)      : (size_t) ne_j*w->nb[1];
        const size_t offset_dev = axis == 0 ? ggml_row_size(w->type, ne_before) : (size_t) ne_before*w->nb[1];
        GGML_ASSERT(pool->nb[2] == (size_t) n_chunks*chunk_dev);
        gw.slot_bytes[j] = pool->nb[2];
        ne_before += ne_j;

        ggml_backend_dev_t dev = ggml_backend_meta_dev_simple_dev(meta_dev, j);
        if (in_arena) {
            // the arena is zeroed and has its own headroom
            pool->nb[2]  = it_arena->second[j].second;
            pool->nb[3]  = pool->nb[2]*cap_pool;
            pool->buffer = arena.bufs[j].get();
            pool->data   = arena.base[j] + it_arena->second[j].first;
        } else {
            // MMQ reads a little past the last row it is handed, so keep one chunk of headroom like the host
            // cache. The reserve is for whatever allocates after the pools; cudaGraphInstantiate aborts.
            ggml_backend_buffer_type_t buft = ggml_backend_meta_buft_simple_buft(meta_buft, j);
            const size_t need = std::max(ggml_backend_buft_get_alloc_size(buft, pool), ggml_nbytes(pool)) + chunk_dev;
            size_t free_mem = 0, total_mem = 0;
            ggml_backend_dev_memory(dev, &free_mem, &total_mem);
            if (free_mem < need + GGML_META_GATHER_POOL_MARGIN) {
                return give_up("not enough free device memory for the pool plus the 256 MiB reserve");
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, need);
            if (buf == nullptr) {
                return give_up("the pool did not fit");
            }
            ggml_backend_buffer_clear(buf, 0); // the padding is read by MMQ, it must not hold NaNs
            gw.pool_bufs[j].reset(buf);
            pool->buffer = buf;
            pool->data   = ggml_backend_buffer_get_base(buf);
            ggml_backend_buffer_init_tensor(buf, pool);
        }

        // device-major: after the devices before it, n_chunks pieces each
        const size_t slice_dev   = (size_t) n_chunks*chunk_dev;
        const size_t run_dev     = (size_t) n_chunks*offset_dev;
        const size_t slot_stride = in_arena ? it_arena->second[j].second : 0;
        int32_t *    cap_now     = in_arena ? arena.cap_now[j] : nullptr;
        gw.caches[j] = dm
            ? cache_create(dev, ggml_backend_buffer_get_base(w->buffer), ggml_backend_buffer_get_size(w->buffer),
                w->data, w->ne[2], cap_pool, w->nb[2], slice_dev, slice_dev, run_dev, 1, /*max_ids =*/ cap, slot_stride, cap_now)
            : cache_create(dev, ggml_backend_buffer_get_base(w->buffer), ggml_backend_buffer_get_size(w->buffer),
                w->data, w->ne[2], cap_pool, w->nb[2], chunk_full, chunk_dev, offset_dev, n_chunks, /*max_ids =*/ cap,
                slot_stride, cap_now);
        if (gw.caches[j] == nullptr) {
            return give_up("the host memory could not be registered or the state not allocated");
        }
        pool->extra        = gw.caches[j];
        gw.pool_tensors[j] = pool;
    }
    // cache_create synchronized each device, so no copy still reads the rows
    if (dm) {
        // laid out already when the pools moved into the lending arena (ggml_backend_meta_expert_lend_init)
        gw.dm = ggml_backend_meta_dm_find(w->data);
        if (!gw.dm || gw.dm->base != (const char *) w->data) {
            gw.dm = ggml_backend_meta_dm_apply(w, ss, n_dev);
        }
        if (!gw.dm) {
            return give_up("its experts could not be laid out device by device");
        }
    }
    static bool reported = false;
    if (!reported) {
        reported = true;
        GGML_LOG_INFO("%s: device expert cache: %d experts per weight, gathered inside MUL_MAT_ID (first weight %s)\n",
            __func__, cap, w->name);
    }
    g_meta_gather_bind_gen.fetch_add(1);
    return &gw;
}

bool ggml_backend_meta_gathers_node(ggml_backend_t backend, const ggml_tensor * node, const ggml_tensor * src) {
    if (backend == nullptr || !ggml_backend_is_meta(backend) || node == nullptr || node->op != GGML_OP_MUL_MAT_ID ||
            src == nullptr || src != node->src[0] || node->src[2] == nullptr) {
        return false;
    }
    // the pool has to hold every expert one ubatch can route to
    if (node->ne[2]*node->src[2]->ne[0] > ggml_backend_expert_cache_cap()) {
        return false;
    }
    // a pool is read with ids renamed to its slots, the scales of the node are indexed by expert
    if (ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
        return false;
    }
    return ggml_backend_meta_gathered_weight_get(ggml_backend_dev_buffer_type(ggml_backend_get_device(backend)), src) != nullptr;
}

bool ggml_backend_meta_device_cache_owns(ggml_backend_t backend, const ggml_tensor * w) {
    if (backend == nullptr || !ggml_backend_is_meta(backend) || w == nullptr || !ggml_backend_meta_gather_device_mode()) {
        return false;
    }
    ggml_backend_meta_gather_registry & reg = ggml_backend_meta_gather_reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.weights.find(w);
    return it != reg.weights.end() && it->second.matches(w, ggml_backend_expert_cache_cap());
}

static int ggml_backend_meta_stage_n_slots();

// Lending, see ggml_backend_meta_expert_arena. Block s of a device's arena holds slot s of every pooled weight, the weights
//   whose ids of CPU experts read the zeroed slot cap_total first (gate, up), each at a multiple of 256 bytes, then
//   headroom for what MMQ reads past a slot. The kernels address an expert in blocks of its type (int32), so the slot
//   stride of a weight is a multiple of its type size: the strides of weights of different types differ a little, and the
//   gaps of the layout absorb how far their slots drift apart over the blocks. Past block cap_total-1 only the zeroed
//   slots of the first weights exist. The blocks from cap_fixed on hold the main compute buffer and then as many staging
//   slots as keep the total small; the staging slots that do not fit are allocated as without lending.
ggml_backend_buffer_type_t ggml_backend_meta_expert_lend_init(ggml_backend_buffer_type_t meta_buft, ggml_tensor ** weights,
        int n_weights, size_t compute_size) {
    static const bool on = [] {
        const char * env = getenv("GGML_META_EXPERT_LEND");
        return env == nullptr || atoi(env) != 0;
    }();
    ggml_backend_meta_expert_arena & a = ggml_backend_meta_arena();
    if (!on || meta_buft == nullptr || !ggml_backend_buft_is_meta(meta_buft) || !ggml_backend_meta_gather_device_mode() ||
            n_weights <= 0 || compute_size == 0 || a.active) {
        return nullptr;
    }
    const char * func = __func__;
    auto skip = [func](const char * why) -> ggml_backend_buffer_type_t {
        GGML_LOG_INFO("%s: the expert cache does not borrow the compute memory: %s\n", func, why);
        return nullptr;
    };

    const int          cap      = ggml_backend_expert_cache_cap();
    ggml_backend_dev_t meta_dev = ggml_backend_buft_get_device(meta_buft);
    const size_t       n_dev    = ggml_backend_meta_buft_n_bufts(meta_buft);
    ggml_backend_reg_t breg     = ggml_backend_dev_backend_reg(ggml_backend_meta_dev_simple_dev(meta_dev, 0));
    auto lend_fn      = (ggml_backend_expert_cache_lend_t) ggml_backend_reg_get_proc_address(breg, "ggml_backend_expert_cache_lend");
    auto from_dev_ptr = (ggml_backend_dev_buffer_from_dev_ptr_t) ggml_backend_reg_get_proc_address(breg, "ggml_backend_dev_buffer_from_dev_ptr");
    if (lend_fn == nullptr || from_dev_ptr == nullptr) {
        return skip("the backend cannot lend");
    }

    // per device: the bytes of a slot, what MMQ may read past it, and a whole staged copy (ggml_backend_meta_stage_weight);
    //   unit: a slot stride is a multiple of it
    struct lend_weight {
        const ggml_tensor * w;
        bool                zero;
        size_t              unit;
        std::vector<size_t> len;
        std::vector<size_t> pad;
        std::vector<size_t> stage;
    };
    std::vector<lend_weight> lws;
    const ggml_init_params params = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    for (int i = 0; i < n_weights; i++) {
        const ggml_tensor * w = weights[i];
        ggml_backend_meta_ss ss;
        if (w == nullptr || !ggml_backend_meta_gathers_weight(meta_dev, w, &ss) ||
                std::any_of(lws.begin(), lws.end(), [w](const lend_weight & lw) { return lw.w == w; })) {
            continue;
        }
        // the layout of ggml_backend_meta_gathered_weight_get
        const int     axis       = ss.axis;
        const size_t  chunk_full = w->nb[axis + 1];
        const int64_t n_chunks   = w->nb[2] / chunk_full;
        const bool    dm         = ggml_backend_meta_dm_enabled() && axis == GGML_BACKEND_SPLIT_AXIS_0 && n_chunks > 1 &&
            w->extra == nullptr && w->buffer->iface.free_buffer != nullptr && w->ne[3] == 1;
        size_t x = 256;
        size_t y = ggml_type_size(w->type);
        while (y != 0) {
            const size_t t = x % y;
            x = y;
            y = t;
        }
        lend_weight lw = { w, false, 256/x*ggml_type_size(w->type), std::vector<size_t>(n_dev, 0), std::vector<size_t>(n_dev, 0),
            std::vector<size_t>(n_dev, 0) };
        for (size_t j = 0; j < n_dev; j++) {
            const int64_t ne_j = ss.ne[j];
            if (ne_j == 0) {
                continue;
            }
            const size_t chunk_dev = axis == 0 ? ggml_row_size(w->type, ne_j) : (size_t) ne_j*w->nb[1];
            lw.len[j] = (size_t) n_chunks*chunk_dev;
            lw.zero   = lw.zero || (dm ? lw.len[j] == w->nb[2] : n_chunks == 1 && chunk_full == w->nb[2]);

            ggml_context_ptr ctx(ggml_init(params));
            int64_t ne[GGML_MAX_DIMS] = { w->ne[0], w->ne[1], 1, 1 };
            ne[axis] = ne_j;
            ggml_tensor * slot = ggml_new_tensor(ctx.get(), w->type, GGML_MAX_DIMS, ne);
            ne[2] = w->ne[2];
            ggml_tensor * whole = ggml_new_tensor(ctx.get(), w->type, GGML_MAX_DIMS, ne);
            ggml_backend_buffer_type_t buft = ggml_backend_meta_buft_simple_buft(meta_buft, j);
            lw.pad[j]   = std::max(ggml_backend_buft_get_alloc_size(buft, slot) - ggml_nbytes(slot), axis == 0 ? chunk_dev : 0);
            lw.stage[j] = ggml_backend_buft_get_alloc_size(buft, whole);
        }
        lws.push_back(std::move(lw));
    }
    if (lws.empty()) {
        return skip("no pooled weight");
    }
    size_t stage_size  = 0;
    size_t no_lend_max = 0; // the pools, the compute buffer and the staging slots as without lending
    size_t raw_min     = SIZE_MAX;
    for (size_t j = 0; j < n_dev; j++) {
        size_t no_lend = 0;
        size_t raw     = 0;
        for (const lend_weight & lw : lws) {
            stage_size = std::max(stage_size, lw.stage[j]);
            no_lend   += (size_t) cap*lw.len[j] + (lw.len[j] == 0 ? 0 : lw.zero ? lw.len[j] : lw.pad[j]);
            raw       += GGML_PAD(lw.len[j], 256);
        }
        no_lend_max = std::max(no_lend_max, no_lend);
        raw_min     = std::min(raw_min, raw);
    }
    stage_size = GGML_PAD(stage_size, 256);
    if (raw_min == 0) {
        return skip("a device holds no slice of the pooled weights");
    }

    // device j for caches of up to n_slot slots: the offset and stride of every weight. The order: the zero-slot weights,
    //   then the others, each by stride; a weight after one with a larger stride starts later by the drift over n_slot
    //   slots, and the block is large enough that block s+1 of the first weight starts after block s of the last.
    //   Every slot is followed by its own padding, which nothing writes: MMQ reads past the last row of a slot whose
    //   rows are no multiple of its K step (the K-split weights), and the slot of the next weight there may be of
    //   another type, whose bytes read as a scale can be inf or NaN
    struct lend_layout {
        std::vector<size_t> off;    // [weight]
        std::vector<size_t> stride; // [weight]
        size_t first    = 0;        // the weight at the start of a block
        size_t last     = 0;        // and the one at its end
        size_t pad      = 0;
        size_t last_end = 0;        // off + len of the last weight
    };
    auto layout = [&](size_t j, size_t n_slot) {
        lend_layout L;
        L.off.assign(lws.size(), 0);
        L.stride.assign(lws.size(), 0);
        std::vector<size_t> idx;
        size_t raw = 0;
        for (size_t k = 0; k < lws.size(); k++) {
            if (lws[k].len[j] > 0) {
                idx.push_back(k);
                raw  += GGML_PAD(lws[k].len[j] + lws[k].pad[j], 256);
                L.pad = std::max(L.pad, lws[k].pad[j]);
            }
        }
        size_t block = GGML_PAD(raw + L.pad, 256);
        while (true) {
            for (size_t k : idx) {
                L.stride[k] = (block + lws[k].unit - 1)/lws[k].unit*lws[k].unit;
            }
            std::stable_sort(idx.begin(), idx.end(), [&](size_t p, size_t q) {
                return lws[p].zero != lws[q].zero ? lws[p].zero : L.stride[p] < L.stride[q];
            });
            size_t off = 0;
            for (size_t i = 0; i < idx.size(); i++) {
                if (i > 0 && L.stride[idx[i - 1]] > L.stride[idx[i]]) {
                    off += n_slot*(L.stride[idx[i - 1]] - L.stride[idx[i]]);
                }
                L.off[idx[i]] = off;
                L.last_end    = off + lws[idx[i]].len[j];
                off           = GGML_PAD(L.last_end + lws[idx[i]].pad[j], 256);
            }
            L.first = idx.front();
            L.last  = idx.back();
            const size_t drift = L.stride[L.last] > L.stride[L.first] ? n_slot*(L.stride[L.last] - L.stride[L.first]) : 0;
            const size_t need  = GGML_PAD(std::max(off, L.last_end + L.pad) + drift, 256);
            if (need <= block) {
                return L;
            }
            block = need; // larger strides: lay out again
        }
    };
    // the lent region of device j from slot cap on with n slots lent: start and end. The end is rounded up for the
    //   staging slots after the compute buffer; the next slot past it starts at a multiple of 256 too
    auto region = [&](const lend_layout & L, int n) {
        return std::make_pair((size_t) cap*L.stride[L.first], GGML_PAD(L.last_end + (size_t) (cap + n - 1)*L.stride[L.last] + L.pad, 256));
    };

    // as many staging slots in the region as keep the arena and the staging slots outside it within 64 MiB of the
    //   smallest total; 1% more room for the compute buffer than the reserve asked for. The layout depends on the slots
    //   it is made for, so it is made again until it covers them.
    const int    n_slots      = ggml_backend_meta_stage_n_slots() >= 2 ? ggml_backend_meta_stage_n_slots() : 0;
    const size_t compute_need = GGML_PAD(compute_size + compute_size/100, 256);
    std::vector<lend_layout> lays(n_dev);
    int n_slot_max = cap + (int) ((compute_need + (size_t) n_slots*stage_size)/raw_min) + 2;
    int n_stage    = 0;
    int n_lend     = 0;
    while (true) {
        for (size_t j = 0; j < n_dev; j++) {
            lays[j] = layout(j, (size_t) n_slot_max);
        }
        std::vector<int>    n_lend_k(n_slots + 1, 0);
        std::vector<size_t> total_k(n_slots + 1, 0);
        size_t best_total = SIZE_MAX;
        for (int k = 0; k <= n_slots; k++) {
            const size_t need = compute_need + (size_t) k*stage_size;
            for (size_t j = 0; j < n_dev; j++) {
                int n = 1;
                while (region(lays[j], n).second - region(lays[j], n).first < need) {
                    n++;
                }
                n_lend_k[k] = std::max(n_lend_k[k], n);
            }
            for (size_t j = 0; j < n_dev; j++) {
                const auto r = region(lays[j], n_lend_k[k]);
                total_k[k] = std::max(total_k[k], r.second - r.first);
            }
            total_k[k] += (size_t) (n_slots - k)*stage_size;
            best_total = std::min(best_total, total_k[k]);
        }
        for (int k = 0; k <= n_slots; k++) {
            if (total_k[k] <= best_total + (64u << 20)) {
                n_stage = k;
            }
        }
        n_lend = n_lend_k[n_stage];
        // the zeroed slots cap_total of the zero-slot weights count too
        if (cap + n_lend + 1 <= n_slot_max) {
            break;
        }
        n_slot_max = cap + n_lend + 1;
    }
    const int cap_total = cap + n_lend;
    for (size_t k = 0; k < lws.size(); k++) {
        for (size_t j = 0; j < n_dev; j++) {
            if ((size_t) (cap_total + 1)*lays[j].stride[k]/ggml_type_size(lws[k].w->type) >= (size_t) INT32_MAX) {
                return skip("an expert offset in the arena would overflow int32");
            }
        }
    }
    size_t lend_bytes = SIZE_MAX;
    std::vector<size_t> lend_off(n_dev);
    std::vector<size_t> lend_size(n_dev);
    std::vector<size_t> arena_bytes(n_dev);
    for (size_t j = 0; j < n_dev; j++) {
        const lend_layout & L = lays[j];
        const auto r = region(L, n_lend);
        lend_off[j]  = r.first;
        lend_size[j] = r.second - r.first;
        lend_bytes   = std::min(lend_bytes, lend_size[j]);
        size_t end = r.second;
        for (size_t k = 0; k < lws.size(); k++) {
            if (lws[k].zero && lws[k].len[j] > 0) {
                end = std::max(end, L.off[k] + (size_t) cap_total*L.stride[k] + lws[k].len[j] + L.pad);
            }
        }
        arena_bytes[j] = GGML_PAD(end, 256) + 256; // the last 256 bytes: cap_now
    }

    ggml_backend_meta_gather_registry & reg = ggml_backend_meta_gather_reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    // pools made while the context sized its graphs hold nothing yet: they move into the arena. Their host rows stay
    //   device by device for the new pools (ggml_backend_meta_gathered_weight_get), permuting them is slow
    for (const lend_weight & lw : lws) {
        auto it = reg.weights.find(lw.w);
        if (it != reg.weights.end()) {
            it->second.dm.reset();
            ggml_backend_meta_gathered_weight_release(it->second, it->first);
            reg.weights.erase(it);
        }
    }
    std::vector<ggml_backend_buffer_ptr> bufs(n_dev);
    for (size_t j = 0; j < n_dev; j++) {
        size_t free_mem = 0, total_mem = 0;
        ggml_backend_dev_memory(ggml_backend_meta_dev_simple_dev(meta_dev, j), &free_mem, &total_mem);
        if (free_mem < arena_bytes[j] + GGML_META_GATHER_POOL_MARGIN) {
            GGML_LOG_INFO("%s: %.0f MiB free on device %zu for an arena of %.0f MiB\n", __func__,
                free_mem/1024.0/1024.0, j, arena_bytes[j]/1024.0/1024.0);
            return skip("not enough free device memory for the arena plus the 256 MiB reserve");
        }
        bufs[j].reset(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(meta_buft, j), arena_bytes[j]));
        if (!bufs[j]) {
            return skip("the arena did not fit");
        }
        ggml_backend_buffer_clear(bufs[j].get(), 0);
    }

    a.meta_dev     = meta_dev;
    a.cap_fixed    = cap;
    a.cap_total    = cap_total;
    a.lend_bytes   = lend_bytes;
    a.compute_cap  = lend_bytes - (size_t) n_stage*stage_size;
    a.stage_size   = stage_size;
    a.n_stage      = n_stage;
    a.compute_used = false;
    a.given        = false; // the reserves of the main scheduler come next
    a.owner        = nullptr;
    a.lend_fn      = lend_fn;
    a.from_dev_ptr = from_dev_ptr;
    a.n_take = a.n_give = 0;
    a.t_take_us = a.t_give_us = 0;
    a.n_spill = 0;
    a.base.assign(n_dev, nullptr);
    a.cap_now.assign(n_dev, nullptr);
    a.lend_off  = lend_off;
    a.lend_size = lend_size;
    for (size_t j = 0; j < n_dev; j++) {
        a.base[j]    = (char *) ggml_backend_buffer_get_base(bufs[j].get());
        a.cap_now[j] = (int32_t *) (a.base[j] + arena_bytes[j] - 256);
        ggml_tensor t;
        memset(&t, 0, sizeof(t));
        t.type   = GGML_TYPE_I32;
        t.buffer = bufs[j].get();
        t.data   = a.cap_now[j];
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            t.ne[d] = 1;
            t.nb[d] = sizeof(int32_t);
        }
        const int32_t v = cap;
        ggml_backend_tensor_set(&t, &v, 0, sizeof(v));
    }
    a.bufs = std::move(bufs);
    a.offs.clear();
    for (size_t k = 0; k < lws.size(); k++) {
        auto & o = a.offs[lws[k].w];
        for (size_t j = 0; j < n_dev; j++) {
            o.push_back({ lays[j].off[k], lays[j].stride[k] });
        }
    }

    std::vector<ggml_backend_buffer_type_t> simple_bufts(n_dev);
    for (size_t j = 0; j < n_dev; j++) {
        simple_bufts[j] = ggml_backend_meta_buft_simple_buft(meta_buft, j);
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);
    buft_ctx->lend = true;
    a.buft = { /*iface =*/ ggml_backend_meta_buffer_type_iface, /*device =*/ meta_dev, /*ctx =*/ buft_ctx };
    a.active = true;
    g_meta_gather_bind_gen.fetch_add(1);

    size_t lend_max = 0;
    for (size_t j = 0; j < n_dev; j++) {
        lend_max = std::max(lend_max, arena_bytes[j]);
    }
    lend_max    += (size_t) (n_slots - n_stage)*stage_size;
    no_lend_max += compute_size + (size_t) n_slots*stage_size;
    GGML_LOG_INFO("%s: the expert cache borrows the compute memory: %zu pooled weights, cap %d + %d lent = %d, block %.2f MiB, "
        "region %.0f MiB = main compute %.0f MiB (reserve %.0f) + %d of %d staging slots x %.0f MiB; %.0f MiB per device, "
        "%+.0f MiB vs not lending\n", __func__, lws.size(), cap, n_lend, cap_total, lays[0].stride[lays[0].first]/1024.0/1024.0,
        lend_bytes/1024.0/1024.0, a.compute_cap/1024.0/1024.0, compute_size/1024.0/1024.0, n_stage, n_slots,
        stage_size/1024.0/1024.0, lend_max/1024.0/1024.0, ((double) lend_max - (double) no_lend_max)/1024.0/1024.0);
    return &a.buft;
}

// The arena is the lender's: the meta backend that takes and gives first
static bool ggml_backend_meta_expert_lend_owns(ggml_backend_meta_expert_arena & a, ggml_backend_t backend) {
    if (!a.active || backend == nullptr || !ggml_backend_is_meta(backend) || backend->device != a.meta_dev) {
        return false;
    }
    if (a.owner == nullptr) {
        a.owner = backend->context;
    }
    return a.owner == backend->context;
}

// The caches use cap slots from now on. Cleared first: the whole region (whole), or its staging slots, whose padding MMQ reads
static void ggml_backend_meta_expert_lend_set(ggml_backend_meta_expert_arena & a, ggml_backend_t backend, int cap, bool whole) {
    const size_t n_dev = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(n_dev == a.base.size());
    for (size_t j = 0; j < n_dev; j++) {
        char * region = a.base[j] + a.lend_off[j];
        void * zero   = whole ? region : region + a.compute_cap;
        size_t n_zero = whole ? a.lend_size[j] : (size_t) a.n_stage*a.stage_size;
        if (!a.lend_fn(ggml_backend_meta_simple_backend(backend, j), a.cap_now[j], cap, zero, n_zero)) {
            GGML_ABORT("%s: the expert cache of device %zu could not change its capacity to %d", __func__, j, cap);
        }
    }
    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
    }
    // the residency the fills read changed
    g_meta_gather_gen.fetch_add(1);
}

bool ggml_backend_meta_expert_lend_take(ggml_backend_t backend) {
    ggml_backend_meta_expert_arena & a = ggml_backend_meta_arena();
    if (!ggml_backend_meta_expert_lend_owns(a, backend) || !a.given) {
        return false;
    }
    const int64_t t0 = ggml_time_us();
    ggml_backend_meta_expert_lend_set(a, backend, a.cap_fixed, /*whole =*/ false);
    a.given = false;
    a.n_take++;
    a.t_take_us += ggml_time_us() - t0;
    if (a.n_take == 1) {
        GGML_LOG_INFO("%s: first take of the lent memory, %.2f ms\n", __func__, (ggml_time_us() - t0)/1e3);
    }
    return true;
}

bool ggml_backend_meta_expert_lend_give(ggml_backend_t backend) {
    ggml_backend_meta_expert_arena & a = ggml_backend_meta_arena();
    if (!ggml_backend_meta_expert_lend_owns(a, backend) || a.given) {
        return false;
    }
    const int64_t t0 = ggml_time_us();
    ggml_backend_meta_expert_lend_set(a, backend, a.cap_total, /*whole =*/ true);
    a.given = true;
    a.n_give++;
    a.t_give_us += ggml_time_us() - t0;
    if (a.n_give == 1) {
        GGML_LOG_INFO("%s: first give of the compute memory to the expert cache, %.2f ms\n", __func__, (ggml_time_us() - t0)/1e3);
    }
    return true;
}

// While the cache owns the region, the staging slots in it must not be written
static bool ggml_backend_meta_expert_lend_blocks_staging(const void * backend_ctx) {
    ggml_backend_meta_expert_arena & a = ggml_backend_meta_arena();
    if (!a.active || !a.given || a.owner != backend_ctx || a.n_stage == 0) {
        return false;
    }
    static bool reported = false;
    if (!reported) {
        reported = true;
        GGML_LOG_WARN("%s: a graph staged a weight while its staging slots were lent to the expert cache; it is copied on the "
            "compute stream instead (reported once)\n", __func__);
    }
    return true;
}

// A pooled weight staged whole for a ubatch too wide for its pool copies the experts the pool holds on the device
//   and only the rest from host memory. GGML_META_EXPERT_CACHE_FILL=0 copies the whole weight from host.
static bool ggml_backend_meta_expert_cache_fill_on() {
    static const bool on = [] {
        const char * env = getenv("GGML_META_EXPERT_CACHE_FILL");
        return env == nullptr || atoi(env) != 0;
    }();
    return on && ggml_backend_meta_gather_device_mode();
}

// Where that copy from the pools runs: on the compute streams by default, which wait for the staging anyway and write the
//   pools. A kernel on a staging stream between the host copies of consecutive weights makes those copies read ~1.5x
//   their bytes over PCIe (pcie_rx_active_pulse, legacy CUPTI events; any kernel there does it, even one that only spins):
//   Qwen3.8-Flash prefill 801 -> 967 t/s with the copy moved, wire bytes 1.50x -> 1.14x the payload.
//   GGML_META_EXPERT_CACHE_FILL_STAGING=1 runs it on the staging streams again.
static bool ggml_backend_meta_expert_cache_fill_on_staging() {
    static const bool on = [] {
        const char * env = getenv("GGML_META_EXPERT_CACHE_FILL_STAGING");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

// A full synchronize of the meta backend drains every gather queued before it, so a fill after one needs no event behind
//   the gathers: the host does not wait for the head of the next ubatch queued in front of the event. Qwen3.8-Flash applies
//   out_ids before the last layer's MoE, whose empty MUL_MAT_ID counts as a gather at the end of every non-final ubatch;
//   the next ubatch's first fill blocked 14-25 ms on it. GGML_META_FILL_SYNC_EPOCH=0 records the event every time.
static bool ggml_backend_meta_fill_sync_epoch_on() {
    static const bool on = [] {
        const char * env = getenv("GGML_META_FILL_SYNC_EPOCH");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

// A wide ubatch that stages a pooled weight whole also brings the experts it routes to most into the pools, copied on the
//   device from the staged copy: into every slot that holds no expert yet, and in place of the n least recently used
//   residents. A pool keeps the rest of what the last decode used, which predicts the next decode better than the
//   prompt does: on Qwen3.8-Flash (cap 256) a continuation after a 308-token append decoded 3% slower with n = 256,
//   1% with n = 128 and no slower with n = 64, while a fresh prompt gained 2.4%, 3.4% and 1.9%.
//   GGML_META_EXPERT_CACHE_WARM=<n> (default cap/4), 0: off.
static int ggml_backend_meta_expert_cache_warm_n(int cap) {
    static const int n = [] {
        const char * env = getenv("GGML_META_EXPERT_CACHE_WARM");
        return env != nullptr ? std::max(0, atoi(env)) : -1;
    }();
    if (!ggml_backend_meta_gather_device_mode() || n == 0) {
        return 0;
    }
    return n < 0 ? std::max(1, cap/4) : n;
}

// The live pools of w, when dst, a whole-weight staging of w, is laid out one pool slot per expert. nullptr otherwise.
static ggml_backend_meta_gathered_weight * ggml_backend_meta_pooled_source(ggml_backend_t backend, const ggml_tensor * w,
        const ggml_tensor * dst) {
    if (w == nullptr || w->ne[3] != 1) {
        return nullptr;
    }
    ggml_backend_meta_gathered_weight * gw = nullptr;
    {
        ggml_backend_meta_gather_registry & reg = ggml_backend_meta_gather_reg();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.weights.find(w);
        if (it == reg.weights.end() || !it->second.matches(w, ggml_backend_expert_cache_cap())) {
            return nullptr;
        }
        gw = &it->second;
    }
    const size_t n_dev = ggml_backend_meta_n_backends(backend);
    if (gw->pool_tensors.size() != n_dev || gw->caches.size() != n_dev) {
        return nullptr;
    }
    for (size_t j = 0; j < n_dev; j++) {
        const ggml_tensor * t = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (t == nullptr) {
            return nullptr;
        }
        if (ggml_nbytes(t) == 0) {
            continue; // this device holds none of the weight
        }
        const ggml_tensor * p = gw->pool_tensors[j];
        if (p == nullptr || gw->caches[j] == nullptr || j >= gw->slot_bytes.size() || !ggml_is_contiguous(t) ||
                t->ne[2] != w->ne[2] || t->nb[2] != gw->slot_bytes[j] || ggml_nbytes(t) != (size_t) w->ne[2]*gw->slot_bytes[j]) {
            return nullptr;
        }
    }
    return gw;
}

// The pools a whole-weight staging of w into dst can fill from. nullptr means copy all of w from host: the fill is
//   off, no graph has gathered into the pools yet (so they hold nothing), another meta backend queued the last
//   gather (its streams are not ordered against this one's), w has no live pools, or dst is not laid out one pool
//   slot per expert.
static ggml_backend_meta_gathered_weight * ggml_backend_meta_fill_source(ggml_backend_t backend, const ggml_tensor * w,
        const ggml_tensor * dst) {
    if (!ggml_backend_meta_expert_cache_fill_on() || g_meta_gather_gen.load() == 0 || g_meta_gather_ctx.load() != backend->context) {
        return nullptr;
    }
    ggml_backend_meta_gathered_weight * gw = ggml_backend_meta_pooled_source(backend, w, dst);
    return gw != nullptr && gw->cache_fill != nullptr && gw->cache_read_slots != nullptr ? gw : nullptr;
}

// The pools a whole-weight staging of w into dst warms, see ggml_backend_meta_expert_cache_warm_n. Not while another
//   meta backend gathers into them: its streams are not ordered against this one's.
static ggml_backend_meta_gathered_weight * ggml_backend_meta_warm_source(ggml_backend_t backend, const ggml_tensor * w,
        const ggml_tensor * dst) {
    const int n = ggml_backend_meta_expert_cache_warm_n(ggml_backend_expert_cache_cap());
    const void * gather_ctx = g_meta_gather_ctx.load();
    if (n <= 0 || (gather_ctx != nullptr && gather_ctx != backend->context)) {
        return nullptr;
    }
    ggml_backend_meta_gathered_weight * gw = ggml_backend_meta_pooled_source(backend, w, dst);
    if (gw == nullptr || gw->cache_warm_tag == nullptr) {
        return nullptr;
    }
    if (gw->warm_tags.size() != gw->caches.size()) {
        gw->warm_tags.assign(gw->caches.size(), nullptr);
        for (size_t j = 0; j < gw->caches.size(); j++) {
            if (gw->caches[j] != nullptr && gw->pool_tensors[j] != nullptr) {
                gw->warm_tags[j] = gw->cache_warm_tag(gw->caches[j], gw->pool_tensors[j]->data, n);
            }
        }
    }
    return gw;
}

// q split by head over mirrored kv heads (flash attention, page selection): the kv heads that the q heads of device
//   j belong to. Returns false when they do not spread evenly over those kv heads, the ops take one gqa ratio from
//   the shapes they get and cannot express that.
static bool ggml_backend_meta_q_kv_heads(int64_t n_head, int64_t n_head_kv, const ggml_backend_meta_ss & ss_q,
        size_t n_bufs, size_t j, int64_t & kv_head_0, int64_t & n_kv_heads) {
    const int64_t n_gqa = n_head / n_head_kv;
    int64_t q0 = 0;
    int64_t nq = 0;
    for (size_t jj = 0; jj <= j; jj++) {
        q0 += nq;
        nq  = 0;
        for (size_t s = 0; s < ss_q.n_segments; s++) {
            nq += ss_q.ne[s*n_bufs + jj] * ss_q.nr[s];
        }
    }
    kv_head_0  = q0 / n_gqa;
    n_kv_heads = nq == 0 ? 0 : (q0 + nq + n_gqa - 1) / n_gqa - kv_head_0;
    if (nq == 0) {
        return true;
    }
    if (nq % n_kv_heads != 0) {
        return false;
    }
    const int64_t gqa_dev = nq / n_kv_heads;
    for (int64_t i = 0; i < nq; i++) {
        if ((q0 + i) / n_gqa - kv_head_0 != i / gqa_dev) {
            return false;
        }
    }
    return true;
}

// flash attention: q [d, n_tokens, n_head], k [d, n_kv, n_head_kv]
static bool ggml_backend_meta_fattn_kv_heads(const struct ggml_tensor * fattn, const ggml_backend_meta_ss & ss_q,
        size_t n_bufs, size_t j, int64_t & kv_head_0, int64_t & n_kv_heads) {
    return ggml_backend_meta_q_kv_heads(fattn->src[0]->ne[2], fattn->src[1]->ne[2], ss_q, n_bufs, j, kv_head_0, n_kv_heads);
}

static ggml_backend_meta_ss ggml_backend_meta_get_split_state(
    ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync, uint64_t * stamp = nullptr);

// Whether the split state of a tensor comes from its srcs. Empty, mirrored, weight and graph input tensors
// read it off the tensor itself and stop the walk. calculate_split_state below tests the same thing, so the
// walk and the derivation always agree on which nodes recurse.
static bool ggml_backend_meta_split_state_from_srcs(const struct ggml_tensor * tensor) {
    if (ggml_nelements(tensor) == 0 || (tensor->flags & GGML_TENSOR_FLAG_MIRRORED)) {
        return false;
    }
    if (tensor->view_src != nullptr) {
        return true;
    }
    const bool is_graph_input = tensor->op == GGML_OP_NONE;
    return ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE && !is_graph_input;
}

static void ggml_backend_meta_plan_sig(const ggml_tensor * tensor, char * sig);
static bool ggml_backend_meta_split_states_same(
        const ggml_backend_meta_ss & a, const ggml_backend_meta_ss & b, size_t n_bufs);

// the bytes of a tensor its split at run time depends on: all but where it was allocated (the cache is per buffer)
static void ggml_backend_meta_run_sig(const ggml_tensor * tensor, char * sig) {
    memcpy(sig, tensor, ggml_backend_meta_tensor_sig_size);
    memset(sig + offsetof(ggml_tensor, buffer), 0, sizeof(tensor->buffer));
    memset(sig + offsetof(ggml_tensor, data),   0, sizeof(tensor->data));
    memset(sig + offsetof(ggml_tensor, extra),  0, sizeof(tensor->extra));
}

static bool ggml_backend_meta_run_sig_eq(const char * sig, const ggml_tensor * tensor) {
    constexpr size_t p        = sizeof(void *);
    constexpr size_t o_buffer = offsetof(ggml_tensor, buffer);
    constexpr size_t o_data   = offsetof(ggml_tensor, data);
    constexpr size_t o_extra  = offsetof(ggml_tensor, extra);
    static_assert(o_buffer < o_data && o_data < o_extra && o_extra + p == ggml_backend_meta_tensor_sig_size, "ggml_tensor layout");
    const char * t = (const char *) tensor;
    return memcmp(sig, t, o_buffer) == 0 &&
        memcmp(sig + o_buffer + p, t + o_buffer + p, o_data  - o_buffer - p) == 0 &&
        memcmp(sig + o_data   + p, t + o_data   + p, o_extra - o_data   - p) == 0;
}

// What a cached split is found to be (see ggml_backend_meta_ss_validity): valid; PENDING, one it was derived from is to
//   be derived again first and may come out the same; CHANGED, it has to be derived again itself.
enum ggml_backend_meta_ss_status {
    GGML_META_SS_VALID,
    GGML_META_SS_PENDING,
    GGML_META_SS_CHANGED,
};

// derivations of this thread that are running, one inside the other
static thread_local int ggml_backend_meta_ss_depth = 0;

struct ggml_backend_meta_ss_depth_scope {
    ggml_backend_meta_ss_depth_scope()  { ggml_backend_meta_ss_depth++; }
    ~ggml_backend_meta_ss_depth_scope() { ggml_backend_meta_ss_depth--; }
};

// how far a check follows the srcs that were not checked in this allocation yet, past that they are refreshed by a walk
//   first (ggml_backend_meta_warm_split_state_srcs, ggml_backend_meta_plan_get)
static constexpr int ggml_backend_meta_ss_check_depth = 8;

static ggml_backend_meta_ss_status ggml_backend_meta_ss_peek(ggml_backend_meta_buffer_type_context * plan_ctx,
        const ggml_tensor * t, bool sync, uint8_t kind, int depth, uint64_t & stamp, const ggml_backend_meta_ss_cached ** ss);

// whether a split cached for the current bytes of its tensor still holds
static ggml_backend_meta_ss_status ggml_backend_meta_ss_check(ggml_backend_meta_buffer_type_context * plan_ctx,
        ggml_backend_meta_ss_validity & v, int depth) {
    if (v.stale) {
        return GGML_META_SS_CHANGED;
    }
    if (ggml_backend_meta_ss_checking == 0) {
        return GGML_META_SS_VALID;
    }
    const uint64_t epoch = ggml_backend_meta_ss_epoch.load(std::memory_order_relaxed);
    if (v.epoch == epoch) {
        return GGML_META_SS_VALID;
    }
    if (v.deps.unknown) {
        return GGML_META_SS_CHANGED;
    }
    if (depth >= ggml_backend_meta_ss_check_depth) {
        return GGML_META_SS_PENDING;
    }
    bool pending = false;
    for (int i = 0; i < v.deps.n; i++) {
        const ggml_backend_meta_ss_dep & d = v.deps.at(i);
        uint64_t stamp = 0;
        const ggml_backend_meta_ss_status st = ggml_backend_meta_ss_peek(plan_ctx, d.t, d.sync, d.kind, depth + 1, stamp, nullptr);
        if (st == GGML_META_SS_CHANGED || (st == GGML_META_SS_VALID && stamp != d.stamp)) {
            return GGML_META_SS_CHANGED;
        }
        pending = pending || st == GGML_META_SS_PENDING;
    }
    if (pending) {
        return GGML_META_SS_PENDING;
    }
    v.epoch = epoch;
    return GGML_META_SS_VALID;
}

// The split a lookup of t would return now without deriving anything, and its stamp: VALID; PENDING, it would derive it
//   again first; CHANGED, nothing is cached for the current bytes of t (its next split gets a new stamp).
static ggml_backend_meta_ss_status ggml_backend_meta_ss_peek(ggml_backend_meta_buffer_type_context * plan_ctx,
        const ggml_tensor * t, bool sync, uint8_t kind, int depth, uint64_t & stamp, const ggml_backend_meta_ss_cached ** ss) {
    auto status_of = [&](ggml_backend_meta_ss_validity & v, const ggml_backend_meta_ss_cached & ss_cached) {
        if (ggml_backend_meta_ss_check(plan_ctx, v, depth) != GGML_META_SS_VALID) {
            return GGML_META_SS_PENDING;
        }
        stamp = v.stamp;
        if (ss != nullptr) {
            *ss = &ss_cached;
        }
        return GGML_META_SS_VALID;
    };
    switch (kind) {
        case GGML_META_SS_DEP_HOST: {
            if (t->buffer == nullptr || ggml_backend_buffer_is_meta(t->buffer)) {
                return GGML_META_SS_CHANGED;
            }
            stamp = (uint64_t) ggml_backend_expert_cache_generation(); // what a gathered weight's split depends on
            return GGML_META_SS_VALID;
        }
        case GGML_META_SS_DEP_PLAN: {
            if (plan_ctx == nullptr) {
                return GGML_META_SS_CHANGED;
            }
            auto * entry = plan_ctx->plan_cache.find(t);
            if (entry == nullptr) {
                return GGML_META_SS_CHANGED;
            }
            char sig[ggml_backend_meta_tensor_sig_size];
            ggml_backend_meta_plan_sig(t, sig);
            if (memcmp(entry->sig, sig, sizeof(sig)) != 0) {
                return GGML_META_SS_CHANGED;
            }
            return status_of(entry->v, entry->ss);
        }
        case GGML_META_SS_DEP_RUN: {
            if (t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
                return GGML_META_SS_CHANGED;
            }
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) t->buffer->context;
            auto & cache = buf_ctx->split_state_cache;
            ggml_backend_meta_ss_status st = GGML_META_SS_CHANGED;
            auto * entry = cache.find(t, sync);
            if (entry != nullptr && ggml_backend_meta_run_sig_eq(entry->tensor_bytes, t)) {
                st = status_of(entry->v, entry->ss);
            }
            if (st != GGML_META_SS_VALID && !sync) {
                // without sync a lookup takes the split with sync unless a reduction decided it (split_state_cache_entry)
                auto * entry_sync = cache.find(t, true);
                if (entry_sync != nullptr && !entry_sync->sync_dependent &&
                        ggml_backend_meta_run_sig_eq(entry_sync->tensor_bytes, t)) {
                    if (status_of(entry_sync->v, entry_sync->ss) == GGML_META_SS_VALID) {
                        return GGML_META_SS_VALID;
                    }
                    st = GGML_META_SS_PENDING;
                }
            }
            return st;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

// a derivation looked at the srcs in host memory (a MoE weight that the expert cache gathers), and through them at the cap
static void ggml_backend_meta_ss_add_host_deps(ggml_backend_meta_ss_deps & deps, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = tensor->src[i];
        if (src != nullptr && src != tensor && src->buffer != nullptr && !ggml_backend_buffer_is_meta(src->buffer)) {
            deps.add(src, true, GGML_META_SS_DEP_HOST, (uint64_t) ggml_backend_expert_cache_generation());
        }
    }
}

// the stamp a split derived again gets: its old one if it came out the same for the same bytes
static uint64_t ggml_backend_meta_ss_next_stamp(const ggml_backend_meta_ss_validity & v_old, bool same) {
    return v_old.stamp != 0 && same ? v_old.stamp : ggml_backend_meta_ss_stamp.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Cache the split state of every transitive src whose cached one does not hold, deepest first.
// One frame of the derivation below is several kiB, so deriving a deep node against a cold cache walks the
// whole graph and runs out of stack. After this the derivation finds its srcs cached and stays one level deep.
// Only a derivation that runs inside another one does this first (ggml_backend_meta_ss_depth): the srcs of a new
// node are nearly always cached, and one that is not does the walk for itself.
static void ggml_backend_meta_warm_split_state_srcs(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor) {
    std::vector<std::pair<const ggml_tensor *, bool>> stack; // tensor, srcs already pushed
    std::set<const ggml_tensor *> done;                      // cached, or found to hold

    stack.emplace_back(tensor, false);
    while (!stack.empty()) {
        const ggml_tensor * t = stack.back().first;
        if (stack.back().second) {
            stack.pop_back();
            if (t != tensor && done.insert(t).second) {
                ggml_backend_meta_get_split_state(stc, t, /*assume_sync =*/ true);
            }
            continue;
        }
        if (t != tensor && done.count(t) != 0) {
            stack.pop_back(); // another consumer pushed it again above and it was cached there
            continue;
        }
        stack.back().second = true;
        if (!ggml_backend_meta_split_state_from_srcs(t)) {
            continue;
        }
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * src = t->src[i];
            if (src == nullptr || src == t || !ggml_backend_buffer_is_meta(src->buffer) || done.count(src) != 0) {
                continue;
            }
            uint64_t stamp = 0;
            if (ggml_backend_meta_ss_peek(nullptr, src, /*sync =*/ true, GGML_META_SS_DEP_RUN, 0, stamp, nullptr) == GGML_META_SS_VALID) {
                done.insert(src);
                continue;
            }
            // even if a sibling pushed it already: that entry is lower in the stack and would be cached after t
            stack.emplace_back(src, false);
        }
    }
}

// What the derivation below reads besides the tensor itself: whether its split comes from its srcs, the split of a src
//   (or of the view source), and the split the model gives a tensor by name. At run time they come from the buffers the
//   tensors are in. While ggml-alloc plans a compute buffer its tensors have no buffer yet, and the buffer type answers
//   for them (ggml_backend_meta_plan_split_state), with the same rules.
struct ggml_backend_meta_ss_resolver {
    size_t             n_bufs;
    ggml_backend_dev_t meta_dev;
    bool               soft; // planning: a src with no split (UNKNOWN) gives the tensor none instead of aborting
    void *             ud;
    bool                          (*from_srcs)(const ggml_tensor * tensor);
    ggml_backend_meta_ss (*src)(void * ud, const ggml_tensor * src, bool assume_sync);
    ggml_backend_meta_ss (*leaf)(void * ud, const ggml_tensor * tensor);
};

// segments that are the same block several times over (the conv columns of a NemoChonk replay row): one segment that
//   repeats, so that a reshape or view that takes the blocks apart finds the split inside a block
static void ggml_backend_meta_merge_repeated_segments(ggml_backend_meta_ss & ss, size_t n_bufs) {
    for (uint32_t len = 1; len <= ss.n_segments/2; len++) {
        bool repeats = ss.n_segments % len == 0;
        for (size_t s = len; repeats && s < ss.n_segments; s++) {
            repeats = ss.nr[s] == ss.nr[s - len] &&
                std::equal(ss.ne + s*n_bufs, ss.ne + (s + 1)*n_bufs, ss.ne + (s - len)*n_bufs);
        }
        if (!repeats) {
            continue;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t ne = 0;
            for (size_t s = 0; s < len; s++) {
                ne += ss.ne[s*n_bufs + j]*ss.nr[s];
            }
            ss.ne[j] = ne;
        }
        ss.nr[0]      = ss.n_segments/len;
        ss.n_segments = 1;
        return;
    }
}

static ggml_backend_meta_ss ggml_backend_meta_derive_split_state(
        const ggml_backend_meta_ss_resolver & res, const struct ggml_tensor * tensor, bool assume_sync, bool & sync_dependent) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = res.n_bufs;
    sync_dependent = false; // see split_state_cache_entry

    auto split_states_equal = [&](const ggml_backend_meta_ss & a, const ggml_backend_meta_ss & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_ss> & src_ss, bool scalar_only) -> ggml_backend_meta_ss {
        ggml_backend_meta_ss ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            // the srcs disagree about how the data is distributed, name them to make the bad split configurable
            std::string srcs;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                srcs += std::string("\n  src[") + std::to_string(i) + "]=" + tensor->src[i]->name
                     +  " axis " + std::to_string(int(src_ss[i].axis)) + " ne{";
                for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        srcs += std::to_string(src_ss[i].ne[s*n_bufs + j]) + "x" + std::to_string(src_ss[i].nr[s]) + " ";
                    }
                }
                srcs += "}";
            }
            GGML_ABORT("incompatible src splits for %s (op %s):%s", tensor->name, ggml_op_name(tensor->op), srcs.c_str());
        }
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // A sum over a row that is itself split gives each device an exact partial sum of the whole row,
    //   which is the one row reduction that survives the split (a mean would need the global width,
    //   and every other reduction here is not additive). Any other split keeps whole rows per device.
    auto handle_sum_rows = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            sync_dependent = true;
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        return handle_per_row(src_ss);
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // a mirrored src over the whole split dim: each device reads its own slice of it, see slice_replicated
        for (int i : {0, 1}) {
            const ggml_backend_meta_ss & ss = src_ss[1 - i];
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && ss.axis >= 0 && ss.axis < GGML_MAX_DIMS &&
                    ss.n_segments == 1 && ss.nr[0] == 1 && tensor->src[i]->ne[ss.axis] == tensor->ne[ss.axis]) {
                return ss;
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        // both split along the concat axis: every device concatenates its own slices, [slice of src0 | slice of src1],
        //   which is the segmented layout of a weight split in the same segments (NemoChonk's [q|k|v] projections into
        //   its conv); the sizes follow from the srcs' ratio, which calculate_split_state checks is the same for both
        if (src_ss[0].axis == concat_axis && src_ss[1].axis == concat_axis) {
            return {concat_axis, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_ss ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            sync_dependent = true;
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        // dims 2 and 3 are batch dims that are not reduced over, if both srcs are split the same way along one of
        //   them then each device simply does its share of the batch (linear attention splits the heads like this)
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        // and a replicated first operand broadcast over the batches of the second, which are split (MLA's decompressed
        //   keys and values: the latents of all cells times each device's heads of the up-projection)
        if (src_ss[1].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis < GGML_MAX_DIMS &&
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && tensor->src[0]->ne[src_ss[1].axis] == 1) {
            return src_ss[1];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    // The ssm_scan result is the flat concatenation of y and the new states, so a view of it cannot be
    //   mapped by shape alone - the generic reshape logic would take the split to the outermost dim of the
    //   view, while the heads sit in the middle. Use the layout the op guarantees instead: y is
    //   [head_dim, n_head] repeated per token and sequence, the states are [d_state, head_dim, n_head]
    //   repeated per sequence, and both are split by head. Find the dim of the view that holds a whole
    //   head block; anything above it is repetition.
    auto handle_ssm_scan_view = [&]() -> ggml_backend_meta_ss {
        const ggml_tensor * scan = tensor->src[0];
        const int64_t head_dim = scan->src[1]->ne[0];
        const int64_t n_head   = scan->src[1]->ne[1];
        const int64_t d_state  = scan->src[0]->ne[0];

        const size_t y_bytes = ggml_nelements(scan->src[1]) * ggml_type_size(scan->type);
        const int64_t block  = tensor->view_offs >= y_bytes ? d_state*head_dim*n_head : head_dim*n_head;

        int64_t ne_acc = 1;
        for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
            ne_acc *= tensor->ne[dim];
            if (ne_acc % block == 0) {
                return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(ne_acc/block)}, 1};
            }
        }
        GGML_ABORT("view %s of an ssm_scan result does not contain a whole head", tensor->name);
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (tensor->src[0] != nullptr && tensor->src[0]->op == GGML_OP_SSM_SCAN &&
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            return handle_ssm_scan_view();
        }
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (tensor->src[0] != nullptr && tensor->src[0]->op == GGML_OP_SSM_SCAN &&
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            return handle_ssm_scan_view();
        }
        const int axis = src_ss[0].axis;
        const bool contiguous = ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0]);
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            // a contiguous reshape of a segmented split goes through handle_reshape, which rescales the segments
            const bool segmented = src_ss[0].n_segments != 1 || src_ss[0].nr[0] != 1;
            if (all_strides_the_same && !(contiguous && segmented)) {
                return src_ss[0];
            }
        }
        if (contiguous) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_ss ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        // batched rows: dims 2 and 3 of src0 are dims 1 and 2 of src1, a batch split the same way in both stays split
        if ((src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3) &&
                int(src_ss[1].axis) == int(src_ss[0].axis) - 1) {
            ggml_backend_meta_ss ss1 = src_ss[1];
            ss1.axis = src_ss[0].axis;
            if (split_states_equal(src_ss[0], ss1)) {
                return src_ss[0];
            }
        }
        // batched rows with replicated indices: each device gathers from its own batches with its slice of the
        //   indices, which ggml_backend_meta_buffer_init_tensor_impl cuts out (MiniMax-M3 MSA, k/v split by group)
        if ((src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3) &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1 &&
                tensor->src[1]->ne[int(src_ss[0].axis) - 1] == tensor->src[0]->ne[src_ss[0].axis]) {
            return src_ss[0];
        }
        // replicated rows picked by split indices: each device gathers the rows of its own indices, dim d of src1 is dim
        //   d + 1 of dst (MiniMax-M3 MSA decode, the picked blocks of each indexer head)
        if (tensor->op == GGML_OP_GET_ROWS && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[1].axis >= GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis < GGML_BACKEND_SPLIT_AXIS_3) {
            ggml_backend_meta_ss ret = src_ss[1];
            ret.axis = ggml_backend_meta_split_axis(int(src_ss[1].axis) + 1);
            return ret;
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[1].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
                !split_states_equal(src_ss[0], src_ss[2])) {
            handle_generic(src_ss, /*scalar_only =*/ true); // names the srcs
            GGML_ABORT("unsupported SET_ROWS split for %s", tensor->name);
        }
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        // Partial attention over shares of the cells (ggml_flash_attn_ext_set_lse): q is the same for every share along
        //   dim 3 and k/v/mask hold one share each there, all replicated. Each device takes one share, its views are cut
        //   in ggml_backend_meta_buffer_init_tensor_impl, and the model combines the shares by their log-sum-exp.
        if (ggml_get_op_params_i32(tensor, 7) != 0 && tensor->ne[3] == int64_t(n_bufs)) {
            for (int i = 0; i < 4; i++) {
                GGML_ASSERT(tensor->src[i] == nullptr || src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            GGML_ASSERT(tensor->src[4] == nullptr && tensor->src[5] == nullptr && tensor->src[6] == nullptr && tensor->src[7] == nullptr &&
                tensor->src[8] == nullptr);
            ggml_backend_meta_ss ret = {GGML_BACKEND_SPLIT_AXIS_3, {0}, {1}, 1};
            for (size_t j = 0; j < n_bufs; j++) {
                ret.ne[j] = 1;
            }
            return ret;
        }
        // a mask split along dim 3 like q: the problems along dim 3 below, each device made the mask of its own
        const bool mask_split = tensor->src[3] != nullptr && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3 &&
            split_states_equal(src_ss[3], src_ss[0]);
        // a mask per q head (relative-position bias) split by head like q: each device made the mask of its own heads
        const bool mask_heads = tensor->src[3] != nullptr && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
            src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_2 && split_states_equal(src_ss[3], src_ss[0]);
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || mask_split || mask_heads);
        // a replicated mask per q head is cut to the heads of the device in ggml_backend_meta_buffer_init_tensor_impl
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
            tensor->src[3]->ne[2] == 1 || tensor->src[3]->ne[2] == tensor->src[0]->ne[2]);
        // the KV ranges of the mask rows (ggml_flash_attn_ext_set_kv_ranges) go with the mask
        GGML_ASSERT(tensor->src[6] == nullptr || (src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && !mask_split));
        // the chunk lists of page-sparse decode (ggml_flash_attn_ext_set_chunk_list), one row per q head: split like q
        //   (dim 1 of the list is the head, dim 2 of q), the ratio check below holds them to the same heads
        GGML_ASSERT(tensor->src[7] == nullptr ||
            (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) ||
            (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1));
        // the cell rows of ggml_flash_attn_ext_rows: every device reads its K/V heads through the full row lists
        //   (not used under -sm tensor while auto_fkvr stays off there)
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // the relative-position bias of each q head (ggml_flash_attn_ext_set_rel_pos): the table split by head like q (dim 2
        //   of both), the positions replicated
        GGML_ASSERT(!ggml_flash_attn_ext_has_rel_pos(tensor) || (src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (
            (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) ||
            (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && split_states_equal(src_ss[8], src_ss[0])))));
        // the cell and query positions in place of the mask (ggml_flash_attn_ext_set_mask_pos): replicated like the mask
        //   they stand for, cut to the device's share of dim 3 in ggml_backend_meta_buffer_init_tensor_impl
        GGML_ASSERT(!ggml_flash_attn_ext_has_mask_pos(tensor) || (src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
            src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED));

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        // Independent attention problems along dim 3, split the same way in q, k and v (MiniMax-M3 MSA puts its
        //   kv groups there): each device solves its own. A replicated mask is cut to the device's share of
        //   dim 3 by ggml_backend_meta_buffer_init_tensor_impl, a split one is the device's share already.
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]) && split_states_equal(src_ss[0], src_ss[2]));
            GGML_ASSERT(src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
            GGML_ASSERT(tensor->src[4] == nullptr);
            GGML_ASSERT(tensor->src[3] == nullptr || tensor->src[3]->ne[3] == 1 ||
                        tensor->src[3]->ne[3] == tensor->src[0]->ne[3]);
            GGML_ASSERT(!ggml_flash_attn_ext_has_mask_pos(tensor) || tensor->src[8]->ne[3] == 1 ||
                        tensor->src[8]->ne[3] == tensor->src[0]->ne[3]);
            return src_ss[0];
        }

        // Q is always split by head. K and V are split the same way, except when a single kv head is
        //   broadcast over all of them (MQA, and MLA after the absorption optimization) - then they are
        //   replicated and every device attends its own heads against the full kv.
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        // the sinks, one per q head: split like q, or replicated and cut to the device's heads (see init_tensor_impl)
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0 ||
            (src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && tensor->src[4]->ne[0] == tensor->src[0]->ne[2]));
        if (kv_mirrored && tensor->src[1]->ne[2] > 1) {
            // ggml_backend_meta_buffer_init_tensor_impl gives each device only the kv heads of its own q heads
            for (size_t j = 0; j < n_bufs; j++) {
                int64_t kv_head_0, n_kv_heads;
                if (!ggml_backend_meta_fattn_kv_heads(tensor, src_ss[0], n_bufs, j, kv_head_0, n_kv_heads)) {
                    GGML_ABORT("%s: the q heads of device %zu do not map onto whole kv heads of the mirrored %s",
                        tensor->name, j, tensor->src[1]->name);
                }
            }
        }
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    // The indexer's inputs are all mirrored (one key head, mirrored projections), and so was its output - every
    //   device scored every query against every key, n_devices times the work. The score rows are independent
    //   per query, so split the queries instead: each device scores n_tokens/n_devices of them from views of
    //   the mirrored q/weights/mask (ggml_backend_meta_buffer_init_tensor_impl builds those), top-k stays per
    //   row, and the model gathers the top-k rows back (GGML_TENSOR_FLAG_MIRRORED on their flattening).
    //   Prefill only: a decode-sized batch is not worth the gather. An even split only, so that no device is
    //   left with a zero-sized slice. GGML_META_LID_SPLIT=0 restores the mirrored indexer for A/B.
    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        static const bool lid_split = getenv("GGML_META_LID_SPLIT") == nullptr || atoi(getenv("GGML_META_LID_SPLIT")) != 0;
        const int64_t n_tokens = tensor->ne[1]; // score is [n_kv, n_tokens, 1, n_stream]
        if (lid_split && n_bufs > 1 && n_tokens >= 64*int64_t(n_bufs) && n_tokens % int64_t(n_bufs) == 0) {
            ggml_backend_meta_ss ret = {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            for (size_t j = 0; j < n_bufs; j++) {
                ret.ne[j] = n_tokens / int64_t(n_bufs);
            }
            return ret;
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_ssm_scan = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        //   s  [d_state, head_dim, n_head, n_kv]  x [head_dim, n_head, n_seq_tokens, n_seqs]
        //   dt [n_head, n_seq_tokens, n_seqs]     A [1 or d_state, n_head]
        //   B, C [d_state, n_group, n_seq_tokens, n_seqs]   ids [n_seqs]
        // The heads are independent, so they are what gets split. B and C are shared by all heads of a
        //   group, so they are either replicated, or split along their group dim when the head split
        //   gives every device whole groups - the op takes the group as h/(n_head/n_group), which that
        //   split leaves unchanged.
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        const int axis_want[7] = {
            GGML_BACKEND_SPLIT_AXIS_2,        // s
            GGML_BACKEND_SPLIT_AXIS_1,        // x
            GGML_BACKEND_SPLIT_AXIS_0,        // dt
            GGML_BACKEND_SPLIT_AXIS_1,        // A
            GGML_BACKEND_SPLIT_AXIS_MIRRORED, // B
            GGML_BACKEND_SPLIT_AXIS_MIRRORED, // C
            GGML_BACKEND_SPLIT_AXIS_MIRRORED, // ids
        };
        for (int i = 0; i < 7; i++) {
            if ((i == 4 || i == 5) && src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                continue; // B/C split by group
            }
            if (src_ss[i].axis != axis_want[i]) {
                static const char * src_name[7] = {"s", "x", "dt", "A", "B", "C", "ids"};
                GGML_ABORT("ssm_scan src[%d] (%s = %s) is split along axis %d, expected %d",
                    i, src_name[i], tensor->src[i]->name, (int) src_ss[i].axis, axis_want[i]);
            }
        }
        // The result is the flat concatenation of y and the new states. Both of them scale linearly with
        //   the head count, so slicing the whole thing by the same fraction gives each device exactly its
        //   own heads of both parts - the same reason a single axis works for the gated delta net.
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_ss> & src_ss) -> ggml_backend_meta_ss {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_ss {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        // the data of a mirrored node comes from an all-gather of its src, not from running its op
        if (tensor->flags & GGML_TENSOR_FLAG_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        // Graph inputs have no op to derive a split from, so they are configured by name like the weights are.
        //   Models that feed per-head data into a split tensor (decay rates, slopes, ...) need this,
        //   everything else falls through to the mirrored default of the callback.
        //   A leaf in a compute buffer is always an input; note that GGML_TENSOR_FLAG_INPUT cannot be used to
        //   detect them because ggml_backend_sched strips the flag from the input copies it creates.
        if (!res.from_srcs(tensor)) {
            return res.leaf(res.ud, tensor);
        }

        // a full view of a tensor (ggml_view_tensor) splits as the tensor, whatever other srcs it has: the scheduler gives
        //   one the tensors an alloc dep keeps allocated, which need not split alike
        if (tensor->op == GGML_OP_NONE && tensor->view_src != nullptr && tensor->view_offs == 0 &&
                ggml_are_same_shape(tensor, tensor->view_src)) {
            return res.src(res.ud, tensor->view_src, assume_sync);
        }

        // A split state is ~2 kiB: a vector of them allocated and filled for every node of a new graph was most of
        //   the cost of deriving its split. One per depth of the recursion, every entry is written below.
        thread_local std::vector<std::unique_ptr<std::vector<ggml_backend_meta_ss>>> src_ss_pool;
        thread_local size_t src_ss_depth = 0;
        if (src_ss_pool.size() <= src_ss_depth) {
            src_ss_pool.emplace_back(new std::vector<ggml_backend_meta_ss>(GGML_MAX_SRC));
        }
        std::vector<ggml_backend_meta_ss> & src_ss = *src_ss_pool[src_ss_depth];
        struct depth_guard {
            size_t & depth;
            ~depth_guard() { depth--; }
        } src_ss_guard = {++src_ss_depth};
        static const ggml_backend_meta_ss ss_unknown = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                src_ss[i] = ss_unknown;
                continue;
            }
            // a MoE weight in host memory that the device-side expert cache reads: split as the model says
            if (tensor->op == GGML_OP_MUL_MAT_ID && i == 0 && !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
                ggml_backend_meta_ss ss_w;
                if (ggml_backend_meta_gathers_weight(res.meta_dev, tensor->src[i], &ss_w)) {
                    src_ss[i] = ss_w;
                    continue;
                }
            }
            src_ss[i] = res.src(res.ud, tensor->src[i], /*assume_sync =*/ true);
            if (res.soft && src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                return ss_unknown;
            }
            ggml_backend_meta_merge_repeated_segments(src_ss[i], n_bufs);
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        ggml_backend_meta_ss split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr) {
                    // full-tensor view created with ggml_view_tensor, transparent for the split state
                    split_state = res.src(res.ud, tensor->view_src, assume_sync);
                } else {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS: {
                split_state = handle_sum_rows(src_ss);
            } break;
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                // a scale with one value per row of a weight that is split by rows has to be split with them, any other
                //   scale is whole on every device (scaling is linear, so the partial sums of a split reduction take it too)
                for (int i = 0; i < 2; i++) {
                    const ggml_tensor * s = ggml_get_src_scale(tensor, i);
                    if (s == nullptr) {
                        continue;
                    }
                    const int  i_src   = (tensor->op == GGML_OP_MUL_MAT ? 2 : 3) + i;
                    const bool per_row = i == 0 && ggml_nelements(s) > 1 && s->ne[0] == tensor->src[0]->ne[1] &&
                        (tensor->op == GGML_OP_MUL_MAT || s->ne[1] == tensor->src[0]->ne[2]);
                    const bool by_rows = per_row && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1;
                    if (src_ss[i_src].axis != (by_rows ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_MIRRORED)) {
                        GGML_ABORT("unsupported split of the scale %s of %s: axis %d, its weight %s has axis %d",
                            s->name, tensor->name, (int) src_ss[i_src].axis, tensor->src[0]->name, (int) src_ss[0].axis);
                    }
                }
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS:
            case GGML_OP_GET_ROWS_MEAN: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG:
            case GGML_OP_KQ_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            // kernel [KW, KH, IC, OC], input [W, H, IC, N]: images split over the devices (dim 3) with a replicated kernel
            //   stay split, the rest is not implemented
            case GGML_OP_CONV_2D: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_3) {
                    split_state = src_ss[1];
                } else {
                    split_state = handle_generic(src_ss, /*scalar_only =*/ true);
                }
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            // pools dims 0 and 1 of each matrix: a split of dims 2 and 3 carries through, and one of dim 1 when its window
            //   is one row with stride 1 (MiniMax-M3 MSA block scores, split by indexer head)
            case GGML_OP_POOL_2D: {
                const int32_t * p = tensor->op_params; // op, k0, k1, s0, s1, p0, p1
                const int axis = src_ss[0].axis;
                if (axis == GGML_BACKEND_SPLIT_AXIS_2 || axis == GGML_BACKEND_SPLIT_AXIS_3 ||
                        (axis == GGML_BACKEND_SPLIT_AXIS_1 && p[2] == 1 && p[4] == 1 && ggml_get_op_params_f32(tensor, 6) == 0.0f)) {
                    split_state = src_ss[0];
                } else {
                    split_state = handle_generic(src_ss, /*scalar_only =*/ true);
                }
            } break;
            // a dim that keeps its size is not resampled, a split along it carries through
            case GGML_OP_UPSCALE: {
                const int axis = src_ss[0].axis;
                if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->ne[axis] == tensor->src[0]->ne[axis]) {
                    split_state = src_ss[0];
                } else {
                    split_state = handle_generic(src_ss, /*scalar_only =*/ true);
                }
            } break;
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_COL2IM_1D:
            case GGML_OP_POOL_2D_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            // reduces dim 0 only, so a split along any other axis carries through unchanged
            case GGML_OP_POOL_1D: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN: {
                split_state = handle_ssm_scan(src_ss);
            } break;
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            // MLA's up-projection: the weights split by head (dim 2) or replicated, the latents and the shared part
            //   replicated; the result follows the weights
            case GGML_OP_MLA_UP: {
                GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                split_state = src_ss[0];
            } break;
            // the per-head mask of a relative-position bias: the table split by head (dim 0) or replicated, the sinks
            //   likewise, the positions and the KQ mask replicated; the result has the heads in dim 2
            case GGML_OP_REL_POS_MASK: {
                GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                    src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                // the table as a product: r [n_rel, n_head, n_tokens] split by head (dim 1) or mirrored, the bias mirrored
                if (tensor->src[5] != nullptr) {
                    GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                        ggml_backend_meta_ss heads = src_ss[0];
                        heads.axis = GGML_BACKEND_SPLIT_AXIS_0;
                        GGML_ASSERT(tensor->src[4] == nullptr || split_states_equal(heads, src_ss[4]));
                        split_state = src_ss[0];
                        split_state.axis = GGML_BACKEND_SPLIT_AXIS_2;
                    } else {
                        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                        split_state = src_ss[0];
                    }
                    break;
                }
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                    GGML_ASSERT(tensor->src[4] == nullptr || split_states_equal(src_ss[0], src_ss[4]));
                    split_state = src_ss[0];
                    split_state.axis = GGML_BACKEND_SPLIT_AXIS_2;
                } else {
                    GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    split_state = src_ss[0];
                }
            } break;
            // page statistics, refreshed in place: k [d, n_kv_h, n_kv] and ps [4d, n_kv_h, n_page] split by kv head
            //   (dim 1) or both mirrored, the page list replicated
            case GGML_OP_PAGE_STATS: {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                const bool split  = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1;
                const bool mirror = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                if (!split && !mirror) {
                    GGML_ABORT("%s: page statistics need k and ps split by kv head or both mirrored (axes %d, %d)",
                        tensor->name, int(src_ss[0].axis), int(src_ss[1].axis));
                }
                split_state = src_ss[1];
            } break;
            // page selection: q [d, n_head] split by head (dim 1), the stats view [2d, n_page, n_kv_h] split by kv head
            //   (dim 2), or mirrored and cut to the kv heads of the device's q heads by
            //   ggml_backend_meta_buffer_init_tensor_impl; the page mask and the extra chunks replicated. One row per q head.
            //   The kept lists (src[4]) are whole on every device, which keeps the lists of its own heads in the first rows.
            case GGML_OP_PAGE_TOP_K: {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                } else {
                    GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
                    GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && tensor->src[1]->ne[2] > 1) {
                        for (size_t j = 0; j < n_bufs; j++) {
                            int64_t kv_head_0, n_kv_heads;
                            if (!ggml_backend_meta_q_kv_heads(tensor->src[0]->ne[1], tensor->src[1]->ne[2], src_ss[0], n_bufs, j,
                                    kv_head_0, n_kv_heads)) {
                                GGML_ABORT("%s: the q heads of device %zu do not map onto whole kv heads of the mirrored %s",
                                    tensor->name, j, tensor->src[1]->name);
                            }
                        }
                    }
                    split_state = {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                }
            } break;
            // the picks (src1) split along a dim that the mask broadcasts, everything else replicated: each device masks
            //   for its own picks (MiniMax-M3 MSA prefill, split by indexer head)
            case GGML_OP_TOP_K_MASK: {
                const int axis = src_ss[1].axis;
                if (axis >= GGML_BACKEND_SPLIT_AXIS_1 && axis < GGML_MAX_DIMS && tensor->src[0]->ne[axis] == 1 &&
                        src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                        (tensor->src[2] == nullptr || split_states_equal(src_ss[2], src_ss[1])) &&
                        (tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) &&
                        (tensor->src[4] == nullptr || split_states_equal(src_ss[4], src_ss[1]))) {
                    split_state = src_ss[1];
                } else {
                    split_state = handle_generic(src_ss, /*scalar_only =*/ true);
                }
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        // a split that a handler originated from mirrored srcs (the lightning indexer slicing its queries) has
        //   no src to take the ratio from and filled ne itself
        const bool ne_from_handler = (tensor->op == GGML_OP_LIGHTNING_INDEXER && split_state.axis == GGML_BACKEND_SPLIT_AXIS_1) ||
            (tensor->op == GGML_OP_FLASH_ATTN_EXT && ggml_get_op_params_i32(tensor, 7) != 0 && split_state.axis == GGML_BACKEND_SPLIT_AXIS_3);
        if (!ne_from_handler && split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            if (split_state.ne[j] % div != 0) {
                                GGML_ABORT("cannot scale the split of %s (op %s, axis %d) from src[%zu]=%s (axis %d): "
                                    "%lld is not divisible by %lld on buffer %zu",
                                    tensor->name, ggml_op_name(tensor->op), (int) split_state.axis,
                                    i, tensor->src[i]->name, (int) src_ss[i].axis,
                                    (long long) split_state.ne[j], (long long) div, j);
                            }
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        if (split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                          != sum * tensor->ne[split_state.axis]) {
                            std::string info;
                            for (size_t ii = 0; ii < GGML_MAX_SRC; ii++) {
                                if (tensor->src[ii] == nullptr) {
                                    continue;
                                }
                                info += std::string("\n  src[") + std::to_string(ii) + "]=" + tensor->src[ii]->name
                                     +  " axis " + std::to_string(int(src_ss[ii].axis)) + " ne{";
                                for (size_t s = 0; s < src_ss[ii].n_segments; s++) {
                                    for (size_t jj = 0; jj < n_bufs; jj++) {
                                        info += std::to_string(src_ss[ii].ne[s*n_bufs + jj]) + "x"
                                             +  std::to_string(src_ss[ii].nr[s]) + " ";
                                    }
                                }
                                info += "} of " + std::to_string(tensor->src[ii]->ne[std::max(0, (int) src_ss[ii].axis % GGML_MAX_DIMS)]);
                            }
                            GGML_ABORT("inconsistent split ratio for %s (op %s, axis %d) on buffer %zu:%s",
                                tensor->name, ggml_op_name(tensor->op), (int) split_state.axis, j, info.c_str());
                        }
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    return calculate_split_state();
}

// at run time: the srcs from their buffers, a leaf by name from the model, cached per buffer
struct ggml_backend_meta_run_ss_ud {
    ggml_backend_meta_simple_tensor_container * stc;
    ggml_backend_meta_buffer_context *          buf_ctx;
    size_t                                      n_bufs;
    ggml_backend_meta_ss_deps *                 deps; // the splits the derivation asked for
};

static ggml_backend_meta_ss ggml_backend_meta_run_src_ss(void * ud, const ggml_tensor * src, bool assume_sync) {
    ggml_backend_meta_run_ss_ud * run = (ggml_backend_meta_run_ss_ud *) ud;
    uint64_t stamp = 0;
    const ggml_backend_meta_ss ss = ggml_backend_meta_get_split_state(*run->stc, src, assume_sync, &stamp);
    run->deps->add(src, assume_sync, GGML_META_SS_DEP_RUN, stamp);
    return ss;
}

static ggml_backend_meta_ss ggml_backend_meta_run_leaf_ss(void * ud, const ggml_tensor * tensor) {
    ggml_backend_meta_buffer_context * buf_ctx = ((ggml_backend_meta_run_ss_ud *) ud)->buf_ctx;
    const size_t n_bufs = ((ggml_backend_meta_run_ss_ud *) ud)->n_bufs;

    static const bool leaf_cache_on = [] {
        const char * env = getenv("GGML_META_LEAF_SS_CACHE");
        return env == nullptr || atoi(env) != 0;
    }();
    ggml_backend_meta_buffer_context::leaf_ss_key leaf_key;
    if (leaf_cache_on) {
        leaf_key.name = tensor->name;
        leaf_key.type = tensor->type;
        memcpy(leaf_key.ne, tensor->ne, sizeof(leaf_key.ne));
        const auto it_leaf = buf_ctx->leaf_ss_cache.find(leaf_key);
        if (it_leaf != buf_ctx->leaf_ss_cache.end()) {
            return it_leaf->second; // checked below when it was asked for
        }
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
    const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    ggml_backend_meta_ss ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
        int64_t ne_sum = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                ne_sum += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
    } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
        GGML_ASSERT(ret.n_segments == 1);
        GGML_ASSERT(ret.nr[0] == 1);
    }
    if (leaf_cache_on) {
        buf_ctx->leaf_ss_cache.emplace(std::move(leaf_key), ret);
    }
    return ret;
}

static ggml_backend_meta_ss ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync, uint64_t * stamp_out) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    bool sync_dependent = false; // see split_state_cache_entry

    // the srcs are always derived with assume_sync, so without it only a reduction that leaves partial sums differs:
    //   the graph compute asks for every node once more after the allocation did, take the result from there
    //   (ggml_backend_meta_ss_peek looks there too)
    uint64_t stamp = 0;
    const ggml_backend_meta_ss_cached * cached = nullptr;
    ggml_backend_meta_ss_status st = ggml_backend_meta_ss_peek(nullptr, tensor, assume_sync, GGML_META_SS_DEP_RUN, 0, stamp, &cached);
    bool warmed = false;
    if (st == GGML_META_SS_PENDING) {
        // a split it was derived from is to be derived again first, and may come out the same
        ggml_backend_meta_warm_split_state_srcs(stc, tensor);
        warmed = true;
        st = ggml_backend_meta_ss_peek(nullptr, tensor, assume_sync, GGML_META_SS_DEP_RUN, 0, stamp, &cached);
    }

    ggml_backend_meta_ss ret;
    if (st == GGML_META_SS_VALID) {
        ret = cached->get();
    } else {
        if (!warmed && ggml_backend_meta_ss_depth > 0) {
            ggml_backend_meta_warm_split_state_srcs(stc, tensor);
        }
        ggml_backend_meta_ss_depth_scope depth;
        ggml_backend_meta_ss_deps deps;
        ggml_backend_meta_run_ss_ud ud = {&stc, buf_ctx, n_bufs, &deps};
        const ggml_backend_meta_ss_resolver res = {
            /*.n_bufs    =*/ n_bufs,
            /*.meta_dev  =*/ ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer)),
            /*.soft      =*/ false,
            /*.ud        =*/ &ud,
            /*.from_srcs =*/ ggml_backend_meta_split_state_from_srcs,
            /*.src       =*/ ggml_backend_meta_run_src_ss,
            /*.leaf      =*/ ggml_backend_meta_run_leaf_ss,
        };
        ret = ggml_backend_meta_derive_split_state(res, tensor, assume_sync, sync_dependent);
        ggml_backend_meta_ss_add_host_deps(deps, tensor);

        auto & cache = buf_ctx->split_state_cache;
        if (cache.size() >= ggml_backend_meta_ss_cache_max && cache.find(tensor, assume_sync) == nullptr) {
            cache.clear();
        }
        auto & entry = cache(tensor, assume_sync); // the split cached at this address before, if any
        // a view of an ssm_scan result reads the shapes of the scan's srcs (handle_ssm_scan_view): pass any change on
        const bool same = ggml_backend_meta_run_sig_eq(entry.tensor_bytes, tensor) && entry.sync_dependent == sync_dependent &&
            tensor->op != GGML_OP_SSM_SCAN && ggml_backend_meta_split_states_same(entry.ss.get(), ret, n_bufs);
        entry.ss             = ret;
        entry.sync_dependent = sync_dependent;
        ggml_backend_meta_run_sig(tensor, entry.tensor_bytes);
        entry.v.stamp = ggml_backend_meta_ss_next_stamp(entry.v, same);
        entry.v.epoch = ggml_backend_meta_ss_checking > 0 ? ggml_backend_meta_ss_epoch.load(std::memory_order_relaxed) : 0;
        entry.v.stale = false;
        entry.v.deps  = std::move(deps);
        stamp = entry.v.stamp;
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_ss split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t s = 0; s < split_state.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (!ne_info.empty()) {
                            ne_info += ", ";
                        }
                        ne_info += std::to_string(split_state.ne[s*n_bufs + j]) + "x" + std::to_string(split_state.nr[s]);
                    }
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                ne_info += std::to_string(ret.ne[j]) + "x" + std::to_string(ret.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(ret.axis), ne_info.c_str());
        }
    }

    GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_NONE);
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    if (stamp_out != nullptr) {
        *stamp_out = stamp;
    }
    return ret;
}

// Host-resident tensors reach this graph without per-device counterparts (views of CPU data, and the
// offloaded weights that ggml_backend_sched streams in). They have no meta buffer context, so asking
// for their split state reads a context that is not there.
static bool ggml_backend_meta_has_split_state(const struct ggml_tensor * tensor) {
    return tensor != nullptr && ggml_backend_buffer_is_meta(tensor->buffer);
}

// upstream's name for ggml_backend_meta_view_src_is_host, which also accepts a view_src without a buffer
static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_backend_meta_view_src_is_host(tensor);
}

static ggml_backend_meta_ss ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync,
        uint64_t * stamp) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    return ggml_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync, stamp);
}

// Split states at planning time.
//
// ggml-alloc sizes the tensors of a compute buffer before they have a buffer, which the run-time derivation needs for
//   its caches and device count, so the buffer type derives their splits itself, with the same rules: a src that has a
//   buffer already (a weight, the KV cache) gives the split it has at run time, one without is planned the same way,
//   and a leaf gets the split the model gives it by name. init_tensor derives the split again once the tensor has its
//   buffer and checks that the two agree: get_alloc_size sizes the tensor by the planned one, and a device whose slice
//   came out larger would write past it.

static const ggml_backend_meta_ss ggml_backend_meta_ss_unknown = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};

// the bytes of a tensor its split depends on: all but where it was allocated, and of the flags only the mirrored one
static void ggml_backend_meta_plan_sig(const ggml_tensor * tensor, char * sig) {
    memcpy(sig, tensor, ggml_backend_meta_tensor_sig_size);
    memset(sig + offsetof(ggml_tensor, buffer), 0, sizeof(tensor->buffer));
    memset(sig + offsetof(ggml_tensor, data),   0, sizeof(tensor->data));
    memset(sig + offsetof(ggml_tensor, extra),  0, sizeof(tensor->extra));
    const int32_t flags = tensor->flags & GGML_TENSOR_FLAG_MIRRORED;
    memcpy(sig + offsetof(ggml_tensor, flags), &flags, sizeof(flags));
}

struct ggml_backend_meta_plan_ctx {
    ggml_backend_buffer_type_t              buft;
    ggml_backend_meta_buffer_type_context * buft_ctx;
    size_t                                  n_bufs;
};

// one derivation: the splits it asked for
struct ggml_backend_meta_plan_ud {
    ggml_backend_meta_plan_ctx * pc;
    ggml_backend_meta_ss_deps  * deps;
};

static ggml_backend_meta_ss ggml_backend_meta_plan_get(ggml_backend_meta_plan_ctx & pc, const ggml_tensor * tensor, uint64_t * stamp);

// ggml_backend_meta_split_state_from_srcs for a tensor of a compute buffer
static bool ggml_backend_meta_plan_from_srcs(const ggml_tensor * tensor) {
    if (ggml_nelements(tensor) == 0 || (tensor->flags & GGML_TENSOR_FLAG_MIRRORED)) {
        return false;
    }
    return tensor->view_src != nullptr || tensor->op != GGML_OP_NONE;
}

static ggml_backend_meta_ss ggml_backend_meta_plan_src_ss(void * ud, const ggml_tensor * src, bool assume_sync) {
    ggml_backend_meta_plan_ud * plan = (ggml_backend_meta_plan_ud *) ud;
    uint64_t stamp = 0;
    if (src->buffer != nullptr) {
        // a host tensor is not a src a meta node can have at run time (the expert cache's weights aside, which the
        //   derivation handles before it gets here)
        if (!ggml_backend_buffer_is_meta(src->buffer)) {
            plan->deps->add(src, assume_sync, GGML_META_SS_DEP_HOST, (uint64_t) ggml_backend_expert_cache_generation());
            return ggml_backend_meta_ss_unknown;
        }
        const ggml_backend_meta_ss ss = ggml_backend_meta_get_split_state(src, assume_sync, &stamp);
        plan->deps->add(src, assume_sync, GGML_META_SS_DEP_RUN, stamp);
        return ss;
    }
    GGML_ASSERT(assume_sync); // init_tensor derives a tensor with assume_sync, and so its srcs
    const ggml_backend_meta_ss ss = ggml_backend_meta_plan_get(*plan->pc, src, &stamp);
    plan->deps->add(src, assume_sync, GGML_META_SS_DEP_PLAN, stamp);
    return ss;
}

// ggml_backend_meta_run_leaf_ss, with the buffer type's cache; a split the run-time derivation would reject plans nothing
static ggml_backend_meta_ss ggml_backend_meta_plan_leaf_ss(void * ud, const ggml_tensor * tensor) {
    const ggml_backend_meta_plan_ctx & pc = *((const ggml_backend_meta_plan_ud *) ud)->pc;
    ggml_backend_meta_ss ss;
    if (!ggml_backend_meta_leaf_split_state(pc.buft, tensor, ss)) {
        return ggml_backend_meta_ss_unknown;
    }
    if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
        const int64_t granularity = ss.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
        int64_t ne_sum = 0;
        for (size_t s = 0; s < ss.n_segments; s++) {
            for (size_t j = 0; j < pc.n_bufs; j++) {
                if (ss.ne[s*pc.n_bufs + j] % granularity != 0) {
                    return ggml_backend_meta_ss_unknown;
                }
                ne_sum += ss.ne[s*pc.n_bufs + j] * ss.nr[s];
            }
        }
        if (ne_sum != tensor->ne[ss.axis]) {
            return ggml_backend_meta_ss_unknown;
        }
    } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL && (ss.n_segments != 1 || ss.nr[0] != 1)) {
        return ggml_backend_meta_ss_unknown;
    }
    return ss;
}

static ggml_backend_meta_ss ggml_backend_meta_plan_derive(ggml_backend_meta_plan_ctx & pc, const ggml_tensor * tensor,
        ggml_backend_meta_ss_deps & deps) {
    ggml_backend_meta_plan_ud ud = {&pc, &deps};
    const ggml_backend_meta_ss_resolver res = {
        /*.n_bufs    =*/ pc.n_bufs,
        /*.meta_dev  =*/ ggml_backend_buft_get_device(pc.buft),
        /*.soft      =*/ true,
        /*.ud        =*/ &ud,
        /*.from_srcs =*/ ggml_backend_meta_plan_from_srcs,
        /*.src       =*/ ggml_backend_meta_plan_src_ss,
        /*.leaf      =*/ ggml_backend_meta_plan_leaf_ss,
    };
    bool sync_dependent = false;
    const ggml_backend_meta_ss r = ggml_backend_meta_derive_split_state(res, tensor, /*assume_sync =*/ true, sync_dependent);
    ggml_backend_meta_ss_add_host_deps(deps, tensor);
    return r;
}

static std::string ggml_backend_meta_split_state_str(const ggml_backend_meta_ss & ss, size_t n_bufs);

// the planned split of a tensor if it still holds (ggml_backend_meta_ss_validity)
static ggml_backend_meta_ss_status ggml_backend_meta_plan_peek(ggml_backend_meta_plan_ctx & pc, const ggml_tensor * tensor,
        uint64_t & stamp, const ggml_backend_meta_ss_cached ** ss) {
    return ggml_backend_meta_ss_peek(pc.buft_ctx, tensor, /*sync =*/ true, GGML_META_SS_DEP_PLAN, 0, stamp, ss);
}

// derive the planned split of a tensor again and cache it; the srcs without a buffer hold already
static ggml_backend_meta_ss ggml_backend_meta_plan_refresh(ggml_backend_meta_plan_ctx & pc, const ggml_tensor * tensor,
        uint64_t & stamp) {
    ggml_backend_meta_ss_depth_scope depth;
    ggml_backend_meta_ss_deps deps;
    const ggml_backend_meta_ss ss = ggml_backend_meta_plan_derive(pc, tensor, deps);

    char sig[ggml_backend_meta_tensor_sig_size];
    ggml_backend_meta_plan_sig(tensor, sig);
    auto & cache = pc.buft_ctx->plan_cache;
    if (cache.size() >= ggml_backend_meta_ss_cache_max && cache.find(tensor) == nullptr) {
        cache.clear();
    }
    ggml_backend_meta_buffer_type_context::plan_entry & entry = cache(tensor); // the split planned at this address before
    // a view of an ssm_scan result reads the shapes of the scan's srcs (handle_ssm_scan_view): pass any change on
    const bool same = memcmp(entry.sig, sig, sizeof(sig)) == 0 && tensor->op != GGML_OP_SSM_SCAN &&
        ggml_backend_meta_split_states_same(entry.ss.get(), ss, pc.n_bufs);
    entry.ss = ss;
    memcpy(entry.sig, sig, sizeof(sig));
    entry.v.stamp = ggml_backend_meta_ss_next_stamp(entry.v, same);
    entry.v.epoch = ggml_backend_meta_ss_checking > 0 ? ggml_backend_meta_ss_epoch.load(std::memory_order_relaxed) : 0;
    entry.v.stale = false;
    entry.v.deps  = std::move(deps);
    stamp = entry.v.stamp;

    static const bool debug = getenv("GGML_META_DEBUG") != nullptr && atoi(getenv("GGML_META_DEBUG")) > 0;
    if (debug) {
        GGML_LOG_DEBUG("PLAN_SPLIT: %s[%s, %s] %.3f MiB whole\n", tensor->name, ggml_op_desc(tensor),
            ggml_backend_meta_split_state_str(ss, pc.n_bufs).c_str(), ggml_nbytes(tensor)/1024.0/1024.0);
    }
    return ss;
}

static ggml_backend_meta_ss ggml_backend_meta_plan_get(ggml_backend_meta_plan_ctx & pc, const ggml_tensor * tensor, uint64_t * stamp_out) {
    uint64_t stamp = 0;
    const ggml_backend_meta_ss_cached * cached = nullptr;
    const ggml_backend_meta_ss_status st = ggml_backend_meta_plan_peek(pc, tensor, stamp, &cached);
    if (st == GGML_META_SS_VALID) {
        if (stamp_out != nullptr) {
            *stamp_out = stamp;
        }
        return cached->get();
    }

    if (st == GGML_META_SS_CHANGED && ggml_backend_meta_ss_depth == 0) {
        const ggml_backend_meta_ss ss = ggml_backend_meta_plan_refresh(pc, tensor, stamp);
        if (stamp_out != nullptr) {
            *stamp_out = stamp;
        }
        return ss;
    }

    // The srcs without a buffer whose planned split does not hold first, deepest first, so that the derivation finds them
    //   planned and stays one level deep (see ggml_backend_meta_warm_split_state_srcs).
    std::vector<std::pair<const ggml_tensor *, bool>> stack; // tensor, srcs already pushed
    std::set<const ggml_tensor *> done;                      // planned, or found to hold
    stack.emplace_back(tensor, false);
    while (!stack.empty()) {
        const ggml_tensor * t = stack.back().first;
        if (stack.back().second) {
            stack.pop_back();
            if (t != tensor && done.insert(t).second) {
                uint64_t stamp_t = 0;
                if (ggml_backend_meta_plan_peek(pc, t, stamp_t, nullptr) != GGML_META_SS_VALID) {
                    ggml_backend_meta_plan_refresh(pc, t, stamp_t);
                }
            }
            continue;
        }
        if (t != tensor && done.count(t) != 0) {
            stack.pop_back(); // another consumer pushed it again above and it was planned there
            continue;
        }
        stack.back().second = true;
        if (!ggml_backend_meta_plan_from_srcs(t)) {
            continue;
        }
        for (int i = 0; i <= GGML_MAX_SRC; i++) {
            const ggml_tensor * s = i < GGML_MAX_SRC ? t->src[i] : t->view_src;
            if (s == nullptr || s == t || s->buffer != nullptr || done.count(s) != 0) {
                continue;
            }
            uint64_t stamp_s = 0;
            if (ggml_backend_meta_plan_peek(pc, s, stamp_s, nullptr) == GGML_META_SS_VALID) {
                done.insert(s);
                continue;
            }
            // even if a sibling pushed it already: that entry is lower in the stack and would be planned after t
            stack.emplace_back(s, false);
        }
    }

    // a split it was derived from was to be derived again first, and may have come out the same
    if (st == GGML_META_SS_PENDING && ggml_backend_meta_plan_peek(pc, tensor, stamp, &cached) == GGML_META_SS_VALID) {
        if (stamp_out != nullptr) {
            *stamp_out = stamp;
        }
        return cached->get();
    }
    const ggml_backend_meta_ss ss = ggml_backend_meta_plan_refresh(pc, tensor, stamp);
    if (stamp_out != nullptr) {
        *stamp_out = stamp;
    }
    return ss;
}

// The split that a tensor of a compute buffer of this type gets, derived before it has a buffer; UNKNOWN if it cannot be
//   derived yet, the tensor is then sized whole.
static ggml_backend_meta_ss ggml_backend_meta_plan_split_state(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_meta_buffer_type_context * buft_ctx = (ggml_backend_meta_buffer_type_context *) buft->context;
    ggml_backend_meta_plan_ctx pc = {buft, buft_ctx, buft_ctx->simple_bufts.size()};
    std::lock_guard<std::mutex> lock(buft_ctx->plan_mutex);
    return ggml_backend_meta_plan_get(pc, tensor, nullptr);
}

static bool ggml_backend_meta_split_states_same(
        const ggml_backend_meta_ss & a, const ggml_backend_meta_ss & b, size_t n_bufs);

static std::string ggml_backend_meta_split_state_str(const ggml_backend_meta_ss & ss, size_t n_bufs) {
    std::string str = ggml_backend_meta_split_axis_name(ss.axis);
    if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
        str += " {";
        for (size_t s = 0; s < ss.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                str += (s > 0 || j > 0 ? " " : "") + std::to_string(ss.ne[s*n_bufs + j]) + "x" + std::to_string(ss.nr[s]);
            }
        }
        str += "}";
    }
    return str;
}

// A tensor of a compute buffer was sized by the split planned for it (get_alloc_size), and now has its per-device
//   slices from the split derived at run time: they must be the same split, or a device writes past its slice. The
//   tensors sized whole (below GGML_META_NODE_SPLIT_MIN_KIB, see ggml_backend_meta_sized_by_plan) have room for any
//   slice and are not planned here either, most of a graph's nodes are. A leaf is sized by the split the model gives it
//   by name, which is the one it gets at run time.
static void ggml_backend_meta_check_planned_split(ggml_backend_buffer_t buffer, ggml_backend_meta_simple_tensor_container & stc,
        const ggml_tensor * tensor) {
    if (ggml_nelements(tensor) == 0 || ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            !ggml_backend_meta_sized_by_plan(tensor)) {
        return;
    }
    const ggml_backend_meta_ss planned = ggml_backend_meta_plan_split_state(buffer->buft, tensor);
    if (planned.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
        return; // sized whole
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_ss actual = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    if (!ggml_backend_meta_split_states_same(planned, actual, n_bufs)) {
        GGML_ABORT("%s (op %s): sized by the split %s planned for it, but split %s at run time "
            "(GGML_META_NODE_FULL_SIZE=1 sizes the tensors of compute buffers whole)", tensor->name, ggml_op_desc(tensor),
            ggml_backend_meta_split_state_str(planned, n_bufs).c_str(), ggml_backend_meta_split_state_str(actual, n_bufs).c_str());
    }
}

// A node marked mirrored is normally filled by the all-gather in ggml_backend_meta_graph_compute rather than by
//   its own op. When its src is already replicated on every device there is nothing to gather - the gather would
//   mistake each device's full-size copy for a slice - so let the op run locally on every device instead.
static bool ggml_backend_meta_mirrored_needs_gather(const struct ggml_tensor * tensor) {
    if ((tensor->flags & GGML_TENSOR_FLAG_MIRRORED) == 0 || ggml_nelements(tensor) == 0) {
        return false;
    }
    if (tensor->src[0] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[0]->buffer)) {
        return true;
    }
    return ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ false).axis
        != GGML_BACKEND_SPLIT_AXIS_MIRRORED;
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_ss split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
        ne[k] = tensor->ne[k];
        nb[k] = tensor->nb[k];
    }

    // the per-device tensors of the view source and of the srcs, and the split of the view source, looked up once
    const bool view_src_is_meta = tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer);
    const ggml_backend_meta_simple_tensors * view_src_simple = view_src_is_meta ?
        ggml_backend_meta_buffer_simple_tensors(tensor->view_src) : nullptr;
    const int split_dim_view_src = view_src_is_meta && tensor->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS ?
        ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis : GGML_BACKEND_SPLIT_AXIS_UNKNOWN;
    const ggml_backend_meta_simple_tensors * src_simple[GGML_MAX_SRC] = {};
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] != nullptr && tensor->src[i] != tensor && ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            src_simple[i] = ggml_backend_meta_buffer_simple_tensors(tensor->src[i]);
        }
    }

    ggml_backend_meta_simple_tensors simple_tensors;
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctx(j, 5); // the tensor and up to 4 views of its srcs
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ggml_backend_meta_slice_shape(tensor, split_state, n_simple_bufs, j, ne, nb);
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (view_src_is_meta) {
            t_ij->view_src = view_src_simple != nullptr ? (*view_src_simple)[j] : nullptr;
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                if (split_dim_view_src < 0 || split_dim_view_src >= GGML_MAX_DIMS) {
                    GGML_ABORT("%s is split along dim %d but its view source %s is not split (axis %d)",
                        tensor->name, split_dim, tensor->view_src->name, split_dim_view_src);
                }

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                // An offset that stays inside the first slice of the split dim addresses the same bytes on every device,
                //   e.g. the v part of a fused per-head [q|k|v] projection viewed with the head as the split dim.
                const bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src] ||
                                                   t_ij->view_offs <  tensor->nb[split_dim];
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (src_simple[i] != nullptr) {
                t_ij->src[i] = (*src_simple[i])[j];
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = nullptr; // no per-device tensors yet, as ggml_backend_meta_buffer_simple_tensor says
            }
        }

        // A MoE weight in host memory read through the device expert cache: this device computes on its pool
        if (tensor->op == GGML_OP_MUL_MAT_ID && tensor->src[0] != nullptr && !ggml_backend_buffer_is_meta(tensor->src[0]->buffer)) {
            ggml_backend_meta_gathered_weight * gw =
                ggml_backend_meta_gathered_weight_get(ggml_backend_buffer_get_type(tensor->buffer), tensor->src[0]);
            if (gw != nullptr) {
                if (gw->pool_tensors[j] != nullptr) {
                    t_ij->src[0] = gw->pool_tensors[j];
                } else {
                    t_ij->flags &= ~GGML_TENSOR_FLAG_COMPUTE; // this device holds none of the weight
                }
            }
        }

        // Mirrored k/v under a q split by head: cut out the kv heads that the q heads of this device belong to.
        //   The op takes the gqa ratio from the shapes it sees, with the full k/v it would spread the q heads
        //   of the device over every kv head.
        if (tensor->op == GGML_OP_FLASH_ATTN_EXT && tensor->src[1]->ne[2] > 1 &&
                ggml_backend_buffer_is_meta(tensor->src[0]->buffer) && ggml_backend_buffer_is_meta(tensor->src[1]->buffer)) {
            const ggml_backend_meta_ss ss_q = ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ true);
            const ggml_backend_meta_ss ss_k = ggml_backend_meta_get_split_state(tensor->src[1], /*assume_sync =*/ true);
            if (ss_q.axis == GGML_BACKEND_SPLIT_AXIS_2 && ss_k.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                int64_t kv_head_0, n_kv_heads;
                const bool ok = ggml_backend_meta_fattn_kv_heads(tensor, ss_q, n_simple_bufs, j, kv_head_0, n_kv_heads);
                GGML_ASSERT(ok);
                if (n_kv_heads > 0 && n_kv_heads < tensor->src[1]->ne[2]) {
                    for (int i = 1; i <= 2; i++) {
                        ggml_tensor * kv = t_ij->src[i];
                        if (kv == nullptr) {
                            continue;
                        }
                        ggml_tensor * kv_slice = ggml_view_4d(simple_ctx, kv, kv->ne[0], kv->ne[1], n_kv_heads, kv->ne[3],
                            kv->nb[1], kv->nb[2], kv->nb[3], kv_head_0*kv->nb[2]);
                        kv_slice->buffer = kv->buffer;
                        t_ij->src[i] = kv_slice;
                    }
                }
            }
        }

        // Page selection with q split by head over mirrored page statistics: likewise only the kv heads of this
        //   device's q heads, the op takes the gqa ratio from q and the stats view [2d, n_page, n_kv_h].
        if (tensor->op == GGML_OP_PAGE_TOP_K && tensor->src[1]->ne[2] > 1 &&
                ggml_backend_buffer_is_meta(tensor->src[0]->buffer) && ggml_backend_buffer_is_meta(tensor->src[1]->buffer)) {
            const ggml_backend_meta_ss ss_q  = ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ true);
            const ggml_backend_meta_ss ss_st = ggml_backend_meta_get_split_state(tensor->src[1], /*assume_sync =*/ true);
            if (ss_q.axis == GGML_BACKEND_SPLIT_AXIS_1 && ss_st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                int64_t kv_head_0, n_kv_heads;
                const bool ok = ggml_backend_meta_q_kv_heads(tensor->src[0]->ne[1], tensor->src[1]->ne[2], ss_q, n_simple_bufs, j,
                    kv_head_0, n_kv_heads);
                GGML_ASSERT(ok);
                ggml_tensor * st = t_ij->src[1];
                if (st != nullptr && n_kv_heads > 0 && n_kv_heads < tensor->src[1]->ne[2]) {
                    ggml_tensor * st_slice = ggml_view_4d(simple_ctx, st, st->ne[0], st->ne[1], n_kv_heads, st->ne[3],
                        st->nb[1], st->nb[2], st->nb[3], kv_head_0*st->nb[2]);
                    st_slice->buffer = st->buffer;
                    t_ij->src[1] = st_slice;
                }
            }
        }

        // The lightning indexer under a token split (handle_lightning_indexer) scores this device's queries only:
        //   hand it views of the mirrored q [n_embd, n_head, n_tokens, n_stream], weights [n_head, n_tokens, 1, n_stream]
        //   and mask [n_kv, n_tokens, 1, n_stream_mask] restricted to those tokens. The kernel reads all three by
        //   (i_batch, i_stream) strides, so a view with the original nb and a token offset is all it needs.
        if (tensor->op == GGML_OP_LIGHTNING_INDEXER && split_state.axis == GGML_BACKEND_SPLIT_AXIS_1) {
            GGML_ASSERT(split_state.n_segments == 1);
            int64_t t0 = 0;
            for (size_t jj = 0; jj < j; jj++) {
                t0 += split_state.ne[jj];
            }
            const int64_t nt = split_state.ne[j];
            auto slice_tokens = [&](int i, int dim) {
                ggml_tensor * src = t_ij->src[i];
                if (src == nullptr) {
                    return;
                }
                int64_t ne[GGML_MAX_DIMS] = { src->ne[0], src->ne[1], src->ne[2], src->ne[3] };
                ne[dim] = nt;
                ggml_tensor * v = ggml_view_4d(simple_ctx, src, ne[0], ne[1], ne[2], ne[3],
                    src->nb[1], src->nb[2], src->nb[3], t0*src->nb[dim]);
                v->buffer = src->buffer;
                t_ij->src[i] = v;
            };
            slice_tokens(0, 2); // q
            slice_tokens(2, 1); // weights
            slice_tokens(3, 1); // mask
        }

        // A replicated src of an op split along a batch dim (handle_get_rows, handle_flash_attn_ext): this device
        //   reads its share of that dim only. The kernels address it by strides, so a view with an offset will do.
        auto slice_replicated = [&](int i, int dim) {
            ggml_tensor * src = t_ij->src[i];
            if (src == nullptr || src->ne[dim] == 1 || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer) ||
                    ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                return;
            }
            GGML_ASSERT(split_state.n_segments == 1 && split_state.nr[0] == 1);
            // A device reads a strided slice of the src and writes a contiguous output. If ggml-alloc runs the op in place
            //   over the src (the meta tensors have the same layout), blocks overwrite src rows that other blocks did not read yet.
            {
                const char * src_lo = (const char *) tensor->src[i]->data;
                const char * dst_lo = (const char *) tensor->data;
                const size_t src_size = ggml_nbytes(tensor->src[i]);
                const size_t dst_size = ggml_nbytes(t_ij); // only the slice of this device: split tensors are allocated by it
                if (src_lo != nullptr && dst_lo != nullptr && src_size > 0 && dst_size > 0 &&
                        dst_lo < src_lo + src_size && src_lo < dst_lo + dst_size) {
                    GGML_ABORT("%s (%s) would write over the replicated src %s it reads a slice of on each device",
                        tensor->name, ggml_op_desc(tensor), tensor->src[i]->name);
                }
            }
            int64_t i0 = 0;
            for (size_t jj = 0; jj < j; jj++) {
                i0 += split_state.ne[jj];
            }
            int64_t ne[GGML_MAX_DIMS] = { src->ne[0], src->ne[1], src->ne[2], src->ne[3] };
            ne[dim] = split_state.ne[j];
            ggml_tensor * v = ggml_view_4d(simple_ctx, src, ne[0], ne[1], ne[2], ne[3],
                src->nb[1], src->nb[2], src->nb[3], i0*src->nb[dim]);
            v->buffer = src->buffer;
            t_ij->src[i] = v;
        };
        if (tensor->op == GGML_OP_GET_ROWS &&
                (split_state.axis == GGML_BACKEND_SPLIT_AXIS_2 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_3)) {
            slice_replicated(1, int(split_state.axis) - 1); // indices
        }
        if (tensor->op == GGML_OP_FLASH_ATTN_EXT && split_state.axis == GGML_BACKEND_SPLIT_AXIS_3) {
            if (ggml_get_op_params_i32(tensor, 7) != 0) {
                slice_replicated(0, 3); // q
                slice_replicated(1, 3); // k
                slice_replicated(2, 3); // v
            }
            slice_replicated(3, 3); // mask
            if (ggml_flash_attn_ext_has_mask_pos(tensor)) {
                slice_replicated(8, 3); // cell positions
                slice_replicated(9, 3); // query positions
            }
        }
        // q split by head (dst split along dim 1): a replicated mask per head and replicated sinks
        if (tensor->op == GGML_OP_FLASH_ATTN_EXT && split_state.axis == GGML_BACKEND_SPLIT_AXIS_1) {
            slice_replicated(3, 2); // mask
            slice_replicated(4, 0); // sinks
        }
        if ((tensor->op == GGML_OP_ADD || tensor->op == GGML_OP_SUB || tensor->op == GGML_OP_MUL || tensor->op == GGML_OP_DIV ||
                tensor->op == GGML_OP_CONCAT) && split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            slice_replicated(0, int(split_state.axis));
            slice_replicated(1, int(split_state.axis));
        }

        simple_tensors.push_back(t_ij);
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }
        if (src_simple[i] != nullptr) {
            bool empty = false;
            for (size_t j = 0; j < n_simple_bufs && !empty; j++) {
                empty = ggml_is_empty((*src_simple[i])[j]);
            }
            if (!empty) {
                continue;
            }
        }

        const ggml_backend_meta_ss split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // a mirrored node is filled by the all-gather in ggml_backend_meta_graph_compute, never by its own op.
    // with a single device there is nothing to gather, so let the op run as usual.
    if (ggml_backend_meta_mirrored_needs_gather(tensor) && n_simple_bufs > 1) {
        GGML_ASSERT(tensor->src[0] != nullptr && ggml_are_same_shape(tensor, tensor->src[0]));
        for (size_t j = 0; j < n_simple_bufs; j++) {
            simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        }
    }

    stc.simple_tensors(tensor) = simple_tensors;

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    if (buf_ctx->persistent && tensor->view_src != nullptr &&
            buf_ctx->stc_static.simple_tensors.find(tensor) == nullptr) {
        // the ops that wrap their per-device srcs in views of their own (kv slice, indexer token slice) never
        //   produce a view of a persistent buffer, so a view mirror is one tensor per device with no helpers
        GGML_ASSERT(tensor->op != GGML_OP_FLASH_ATTN_EXT && tensor->op != GGML_OP_LIGHTNING_INDEXER);
        ggml_backend_meta_simple_tensor_container & scratch = buf_ctx->stc_scratch;
        scratch.reset();
        const enum ggml_status status = ggml_backend_meta_buffer_init_tensor_impl(scratch, tensor);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        const ggml_backend_meta_simple_tensors & fresh = *scratch.simple_tensors.find(tensor);
        ggml_backend_meta_simple_tensors & stable = buf_ctx->stc_views.simple_tensors(tensor);
        // a new view cannot be in any cached decomposition yet, but a new tensor at the address of a dead one
        //   can meet that one's decomposition again, so both it and a changed view invalidate the decompositions
        //   that read the view
        bool changed = stable.empty();
        for (size_t j = 0; j < fresh.size(); j++) {
            if (stable.size() <= j) {
                stable.push_back(buf_ctx->alloc_view_mirror(j));
            }
            ggml_tensor tmp = *fresh[j];
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (tmp.src[i] == fresh[j]) {
                    tmp.src[i] = stable[j];
                }
            }
            if (memcmp(stable[j], &tmp, sizeof(ggml_tensor)) != 0) {
                changed = true;
                *stable[j] = tmp;
            }
        }
        scratch.simple_tensors.clear();
        if (changed) {
            buf_ctx->view_gens[tensor] = ++buf_ctx->view_clock;
        }
        return status;
    }
    buf_ctx->mirror_gen++;
    buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    const enum ggml_status status = ggml_backend_meta_buffer_init_tensor_impl(stc, tensor);
    if (status == GGML_STATUS_SUCCESS) {
        ggml_backend_meta_check_planned_split(buffer, stc, tensor);
    }
    return status;
}

// bumped by every reshape: the per-device graphs of a decomposition hold the rewritten tensors, so their uids go
static std::atomic<uint64_t> g_meta_reshape_epoch{0};

static bool ggml_backend_meta_split_states_same(
        const ggml_backend_meta_ss & a, const ggml_backend_meta_ss & b, size_t n_bufs) {
    if (a.axis != b.axis || a.n_segments != b.n_segments) {
        return false;
    }
    for (size_t s = 0; s < a.n_segments; s++) {
        if (a.nr[s] != b.nr[s]) {
            return false;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            if (a.ne[s*n_bufs + j] != b.ne[s*n_bufs + j]) {
                return false;
            }
        }
    }
    return true;
}

// The per-device tensors are rewritten where they are, so the cached decompositions that hold them stay valid. A
//   reader that cut per-device views of a src of its own (the kv slice of flash attention) gets those rewritten too.
bool ggml_backend_meta_buffer_reshape_tensor(ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context * ) tensor->buffer->context;
    const size_t n_bufs = buf_ctx->bufs.size();

    // the cached split of the old shape no longer matches the tensor: derive it again, it must not have moved (a reader
    //   whose shape stayed keeps its stamp, see ggml_backend_meta_ss_validity)
    bool have_old = false;
    ggml_backend_meta_ss ss_old;
    for (const bool sync : {true, false}) {
        auto * entry = buf_ctx->split_state_cache.find(tensor, sync);
        if (entry == nullptr) {
            continue;
        }
        if (sync) {
            ss_old   = entry->ss.get();
            have_old = true;
        }
        entry->v.stale = true;
    }
    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    const ggml_backend_meta_ss ss_new = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    if (have_old && !ggml_backend_meta_split_states_same(ss_old, ss_new, n_bufs)) {
        return false;
    }

    const ggml_backend_meta_simple_tensors * mirrors_ptr = stc.simple_tensors.find(tensor);
    if (mirrors_ptr == nullptr) {
        return false;
    }
    const ggml_backend_meta_simple_tensors & mirrors = *mirrors_ptr;

    ggml_backend_meta_simple_tensor_container & scratch = buf_ctx->stc_scratch;
    if (scratch.ctxs.empty()) {
        // a compute buffer gets its scratch on its first reshape: the tensor and up to 3 views per device
        const ggml_init_params params_scratch = {
            /*.mem_size   =*/ 16*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        scratch = ggml_backend_meta_simple_tensor_container(params_scratch, (int) n_bufs);
    }
    scratch.reset();
    if (ggml_backend_meta_buffer_init_tensor_impl(scratch, tensor) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const ggml_backend_meta_simple_tensors & fresh = *scratch.simple_tensors.find(tensor);
    bool ok = fresh.size() == mirrors.size();
    for (size_t j = 0; ok && j < fresh.size(); j++) {
        ggml_tensor tmp = *fresh[j];
        for (int i = 0; ok && i < GGML_MAX_SRC; i++) {
            ggml_tensor * f = fresh[j]->src[i];
            ggml_tensor * m = mirrors[j]->src[i];
            if (f == fresh[j]) {
                tmp.src[i] = mirrors[j];
                continue;
            }
            if (f == m) {
                continue;
            }
            // two different per-device srcs: both must be views the reader cut for this device
            const ggml_tensor * src = tensor->src[i];
            const ggml_tensor * reg = src != nullptr && ggml_backend_buffer_is_meta(src->buffer) ?
                ggml_backend_meta_buffer_simple_tensor(src, j) : nullptr;
            ok = f != nullptr && m != nullptr && reg != nullptr && f != reg && m != reg &&
                f->view_src != nullptr && m->view_src == f->view_src;
            if (ok) {
                *m = *f; // its view source is the mirror of the src, which stays where it is
                tmp.src[i] = m;
            }
        }
        if (ok) {
            *mirrors[j] = tmp;
        }
    }
    scratch.simple_tensors.clear();
    g_meta_reshape_epoch++;
    return ok;
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_ss split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

// Per-device part of a buffer operation, on a live backend's launch workers when there is one (defined after the
//   backend context). The synchronous per-device copies of a graph input otherwise run one after the other.
static void ggml_backend_meta_buffer_for_each_device(ggml_backend_buffer_t buffer, size_t n_dev, const std::function<void(size_t)> & f);

// One device's share of a copy between host memory and a split meta tensor: n_rows rows of nbytes, stride_simple apart in
//   the device's tensor and stride_data apart in the host layout.
struct ggml_backend_meta_copy_part {
    size_t j;
    size_t data_off;
    size_t simple_off;
    size_t nbytes;
    size_t n_rows;
    size_t stride_simple;
    size_t stride_data;
};

// The parts of a range of a tensor split along a real axis; set and get use the same arithmetic.
static std::vector<ggml_backend_meta_copy_part> ggml_backend_meta_copy_parts(
        const ggml_tensor * tensor, const ggml_backend_meta_ss & split_state, size_t n_bufs, size_t offset, size_t size) {
    std::vector<ggml_backend_meta_copy_part> parts;

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 || tensor->ne[2] == 1);

        // axis 0 cuts every row, axis 1 every matrix
        const int    dim_row    = split_state.axis + 1;
        const size_t row_stride = tensor->nb[dim_row];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[dim_row]);

        const int64_t blck_size = ggml_blck_size(tensor->type);
        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    size_t nbytes;
                    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                    } else {
                        nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    }
                    parts.push_back({ j, offset_data, simple_offsets[j] + row_start * simple_tensor->nb[dim_row], nbytes,
                        (size_t) row_count, simple_tensor->nb[dim_row], row_stride });
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);

        // One row (a state save or restore of one cell): the parts of a device follow each other in its tensor and lie
        //   a fixed stride apart in the host layout, so a run of them is one 2-D copy. A recurrent row cut into many
        //   segments (the replay conv history, 45 per device on Qwen 3.5) was one copy per segment.
        if (row_count == 1) {
            std::vector<ggml_backend_meta_copy_part> merged;
            for (size_t j = 0; j < n_bufs; j++) {
                size_t run = SIZE_MAX; // index in merged of the open run of device j
                for (const auto & p : parts) {
                    if (p.j != j || p.nbytes == 0) {
                        continue;
                    }
                    if (run != SIZE_MAX && merged[run].nbytes == p.nbytes) {
                        auto & r = merged[run];
                        const size_t last_simple = r.simple_off + (r.n_rows - 1)*r.stride_simple;
                        const size_t last_data   = r.data_off   + (r.n_rows - 1)*r.stride_data;
                        if (p.simple_off >= last_simple + p.nbytes && p.data_off >= last_data + p.nbytes) {
                            const size_t ds = p.simple_off - last_simple;
                            const size_t dd = p.data_off   - last_data;
                            if (r.n_rows == 1 || (ds == r.stride_simple && dd == r.stride_data)) {
                                r.stride_simple = ds;
                                r.stride_data   = dd;
                                r.n_rows++;
                                continue;
                            }
                        }
                    }
                    merged.push_back(p);
                    run = merged.size() - 1;
                }
            }
            return merged;
        }
        return parts;
    }

    // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
    GGML_ASSERT(split_state.axis >= GGML_BACKEND_SPLIT_AXIS_0 && split_state.axis <= GGML_BACKEND_SPLIT_AXIS_3);
    // a split of the outermost dim is one chunk, the whole tensor
    auto nb_next = [&](const ggml_tensor * t) {
        return split_state.axis + 1 < GGML_MAX_DIMS ? t->nb[split_state.axis + 1] : t->nb[GGML_MAX_DIMS - 1]*t->ne[GGML_MAX_DIMS - 1];
    };
    const size_t chunk_size_full = nb_next(tensor);
    GGML_ASSERT(offset % chunk_size_full == 0);
    GGML_ASSERT(size   % chunk_size_full == 0);
    const int64_t i_start =  offset        /chunk_size_full;
    const int64_t i_stop  = (offset + size)/chunk_size_full;
    size_t offset_j = 0;
    for (size_t j = 0; j < n_bufs; j++) {
        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        const size_t chunk_size_j = nb_next(simple_tensor);
        if (chunk_size_j == 0) {
            continue;
        }
        parts.push_back({ j, offset_j, i_start * chunk_size_j, chunk_size_j, (size_t) (i_stop - i_start), chunk_size_j, chunk_size_full });
        offset_j += chunk_size_j;
    }
    GGML_ASSERT(offset_j == chunk_size_full);
    return parts;
}

// from this size on a copy between host memory and a meta tensor runs one device per launch worker
static constexpr size_t ggml_backend_meta_copy_parallel_min = 1024*1024;

// A large copy (a state save or restore) runs one device per launch worker: the host layout interleaves the devices'
//   parts, but their copies are independent and each syncs its own stream. Small ones (graph inputs) stay on this thread.
template <typename F>
static void ggml_backend_meta_buffer_copy_run(ggml_backend_buffer_t buffer, size_t n_bufs, size_t size,
        const std::vector<ggml_backend_meta_copy_part> & parts, F && copy) {
    if (size < ggml_backend_meta_copy_parallel_min) {
        for (const auto & p : parts) {
            copy(p);
        }
        return;
    }
    ggml_backend_meta_buffer_for_each_device(buffer, n_bufs, [&](size_t j) {
        for (const auto & p : parts) {
            if (p.j == j) {
                copy(p);
            }
        }
    });
}

// The bytes of a mirrored tensor are the same on every device, so a large copy from pageable memory crosses it once per
//   device. Through pinned memory they cross it once: the devices each move a slice between it and the caller's memory,
//   and the transfers run at the speed of pinned memory. Only a persistent buffer (the KV cache, the recurrent state)
//   gets one, at its first large copy, from the first device's host buffer type; nullptr when it has none.
static constexpr size_t ggml_backend_meta_stage_size = 32*1024*1024;

static uint8_t * ggml_backend_meta_buffer_stage(ggml_backend_buffer_t buffer) {
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    if (!buf_ctx->stage_tried) {
        buf_ctx->stage_tried = true;
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf_ctx->bufs[0].get()));
        ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (buft != nullptr) {
            buf_ctx->stage.reset(ggml_backend_buft_alloc_buffer(buft, ggml_backend_meta_stage_size));
        }
    }
    return buf_ctx->stage ? (uint8_t *) ggml_backend_buffer_get_base(buf_ctx->stage.get()) : nullptr;
}

// A 2-D upload of narrow rows (a column slice of a table with short rows, the PLE table of Qwen4: 34 bytes) moves one
//   row per DMA descriptor, ~0.3 GB/s on PCIe 3. Where the device's rows are back to back, pack them on the host and
//   copy them as one block instead. Synchronous; false if the part is not such a copy.
static bool ggml_backend_meta_set_narrow_rows(ggml_tensor * simple_tensor, const void * data, size_t data_off, size_t simple_off,
        size_t nbytes, size_t n_rows, size_t stride_simple, size_t stride_data) {
    if (nbytes == 0 || nbytes >= 512 || n_rows < 4096 || stride_simple != nbytes || stride_data == nbytes) {
        return false;
    }
    const size_t rows_per_pack = std::max<size_t>(1, (size_t(64) << 20) / nbytes);
    std::vector<uint8_t> pack(std::min(n_rows, rows_per_pack) * nbytes);
    for (size_t r0 = 0; r0 < n_rows; r0 += rows_per_pack) {
        const size_t n = std::min(rows_per_pack, n_rows - r0);
        const uint8_t * src = (const uint8_t *) data + data_off + r0*stride_data;
        for (size_t r = 0; r < n; r++) {
            memcpy(pack.data() + r*nbytes, src + r*stride_data, nbytes);
        }
        ggml_backend_tensor_set(simple_tensor, pack.data(), simple_off + r0*nbytes, n*nbytes);
    }
    return true;
}

// The experts of a unit-major weight (ggml-unit-major.h) that a copy of [offset, offset + size) covers, see
//   ggml_backend_meta_dm_range
static void ggml_backend_meta_unit_major_range(const ggml_unit_major & um, const void * data, size_t offset, size_t size,
        int64_t & e0, int64_t & n_e) {
    GGML_ASSERT(offset % um.expert_bytes == 0 && (size_t) ((const char *) data - um.base) == offset &&
        "a copy of a unit-major expert weight must start at an expert of that weight");
    e0  = (int64_t) (offset/um.expert_bytes);
    n_e = std::min<int64_t>((int64_t) ((size + um.expert_bytes - 1)/um.expert_bytes), um.n_expert - e0);
}

// the slow way, for a split or a backend that cannot take the layout: set(rows, offset, size) per expert, done when it returns
template <typename F>
static void ggml_backend_meta_unit_major_set_rows(const ggml_unit_major & um, const void * data, size_t offset, size_t size, F set) {
    int64_t e0, n_e;
    ggml_backend_meta_unit_major_range(um, data, offset, size, e0, n_e);
    std::vector<char> rows(um.expert_bytes);
    for (int64_t e = e0; e < e0 + n_e; e++) {
        ggml_unit_major_to_rows(um.base + e*um.expert_bytes, rows.data(), um.n_rows, um.n_blocks);
        set(rows.data(), e*um.expert_bytes, um.expert_bytes);
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_unit_major um;
    if (size > 0 && ggml_unit_major_find(data, &um)) {
        ggml_backend_meta_unit_major_set_rows(um, data, offset, size, [&](const void * rows, size_t offset_e, size_t size_e) {
            ggml_backend_meta_buffer_set_tensor(buffer, tensor, rows, offset_e, size_e);
        });
        return;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_ss split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    const bool segmented = split_state.n_segments != 1 || split_state.nr[0] != 1;
    // an offloaded expert weight stored device by device, see set_tensor_async_impl
    if (const auto dm = !segmented && split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_backend_meta_dm_find(data) : nullptr) {
        int64_t e0, n_e;
        ggml_backend_meta_dm_range(*dm, data, offset, size, e0, n_e);
        for (size_t j = 0; j < n_bufs; j++) {
            ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
            const size_t  slice         = dm->chunk[j]*dm->n_rows;
            GGML_ASSERT(simple_tensor->nb[1] == dm->chunk[j] && simple_tensor->nb[2] == slice);
            if (slice > 0) {
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + dm->dst[j], e0*slice, slice, n_e, slice,
                    dm->expert_bytes);
            }
        }
        return;
    }
    if (segmented || (split_state.axis >= GGML_BACKEND_SPLIT_AXIS_0 && split_state.axis <= GGML_BACKEND_SPLIT_AXIS_3)) {
        ggml_backend_meta_buffer_copy_run(buffer, n_bufs, size, ggml_backend_meta_copy_parts(tensor, split_state, n_bufs, offset, size),
                [&](const ggml_backend_meta_copy_part & p) {
            ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, p.j);
            if (ggml_backend_meta_set_narrow_rows(simple_tensor, data, p.data_off, p.simple_off, p.nbytes, p.n_rows, p.stride_simple, p.stride_data)) {
                return;
            }
            ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + p.data_off, p.simple_off, p.nbytes, p.n_rows, p.stride_simple, p.stride_data);
        });
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
            std::unique_lock<std::mutex> lock(buf_ctx->stage_mutex, std::defer_lock);
            uint8_t * stage = nullptr;
            if (buf_ctx->persistent && size >= ggml_backend_meta_copy_parallel_min && n_bufs > 1 && lock.try_lock()) {
                stage = ggml_backend_meta_buffer_stage(buffer);
            }
            if (stage == nullptr) {
                // every graph input of a token comes through here; each device's copy syncs its own stream, so
                // spread them over the launch workers instead of paying four round trips in a row
                ggml_backend_meta_buffer_for_each_device(buffer, n_bufs, [&](size_t j) {
                    ggml_backend_tensor_set(ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                });
                break;
            }
            for (size_t off = 0; off < size; off += ggml_backend_meta_stage_size) {
                const size_t n     = std::min(ggml_backend_meta_stage_size, size - off);
                const size_t slice = GGML_PAD((n + n_bufs - 1)/n_bufs, 256);
                ggml_backend_meta_buffer_for_each_device(buffer, n_bufs, [&](size_t j) {
                    const size_t b0 = std::min(n, j*slice);
                    const size_t b1 = std::min(n, b0 + slice);
                    memcpy(stage + b0, (const char *) data + off + b0, b1 - b0);
                });
                ggml_backend_meta_buffer_for_each_device(buffer, n_bufs, [&](size_t j) {
                    ggml_backend_tensor_set(ggml_backend_meta_buffer_simple_tensor(tensor, j), stage, offset + off, n);
                });
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_ss split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    const bool segmented = split_state.n_segments != 1 || split_state.nr[0] != 1;
    if (segmented || (split_state.axis >= GGML_BACKEND_SPLIT_AXIS_0 && split_state.axis <= GGML_BACKEND_SPLIT_AXIS_3)) {
        ggml_backend_meta_buffer_copy_run(buffer, n_bufs, size, ggml_backend_meta_copy_parts(tensor, split_state, n_bufs, offset, size),
                [&](const ggml_backend_meta_copy_part & p) {
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, p.j);
            ggml_backend_tensor_get_2d(simple_tensor, (char *) data + p.data_off, p.simple_off, p.nbytes, p.n_rows, p.stride_simple, p.stride_data);
        });
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            if (size < ggml_backend_meta_copy_parallel_min || n_bufs == 1) {
                // TODO other simple backend may be better
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
                ggml_backend_tensor_get(simple_tensor, data, offset, size);
                break;
            }
            // every device holds the bytes, so a large read takes one slice from each at the same time
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
            std::unique_lock<std::mutex> lock(buf_ctx->stage_mutex, std::defer_lock);
            uint8_t * stage = buf_ctx->persistent && lock.try_lock() ? ggml_backend_meta_buffer_stage(buffer) : nullptr;
            const size_t chunk = stage != nullptr ? ggml_backend_meta_stage_size : size;
            for (size_t off = 0; off < size; off += chunk) {
                const size_t n     = std::min(chunk, size - off);
                const size_t slice = GGML_PAD((n + n_bufs - 1)/n_bufs, 256);
                ggml_backend_meta_buffer_for_each_device(buffer, n_bufs, [&](size_t j) {
                    const size_t b0 = std::min(n, j*slice);
                    const size_t b1 = std::min(n, b0 + slice);
                    if (b0 == b1) {
                        return;
                    }
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    if (stage == nullptr) {
                        ggml_backend_tensor_get(simple_tensor, (char *) data + off + b0, offset + off + b0, b1 - b0);
                        return;
                    }
                    ggml_backend_tensor_get(simple_tensor, stage + b0, offset + off + b0, b1 - b0);
                    memcpy((char *) data + off + b0, stage + b0, b1 - b0);
                });
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

size_t ggml_backend_meta_tensor_n_simple(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return 0;
    }
    return ggml_backend_meta_buffer_n_bufs(tensor->buffer);
}

bool ggml_backend_meta_tensor_simple_range(
        const ggml_tensor * tensor, size_t offset, size_t size, size_t j,
        ggml_tensor ** simple, size_t * offset_j, size_t * size_j) {
    *simple   = nullptr;
    *offset_j = 0;
    *size_j   = 0;

    if (tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return false;
    }
    if (j >= ggml_backend_meta_buffer_n_bufs(tensor->buffer)) {
        return false;
    }

    ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
    if (st == nullptr) {
        return false;
    }

    const ggml_backend_meta_ss ss = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);

    if (ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        *simple   = st;
        *offset_j = offset;
        *size_j   = size;
        return true;
    }

    // Same rule as ggml_backend_meta_buffer_get_tensor: above the split axis the tensor is a sequence of
    // "chunks" of nb[axis + 1] bytes, and device j holds a contiguous st->nb[axis + 1] bytes of every chunk
    // (for a multi-segment split the segments are laid out back to back inside that). So a range of whole
    // chunks is one contiguous run on every device. get_tensor needs the 2-D copy only to interleave those
    // runs into the host layout - device to device there is nothing to interleave.
    switch (ss.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2:
            break;
        default:
            return false; // PARTIAL holds a partial sum per device, UNKNOWN/NONE are not a layout
    }
    if (!ggml_is_contiguous(tensor) || !ggml_is_contiguous(st)) {
        return false;
    }

    const size_t chunk_full = tensor->nb[ss.axis + 1];
    if (chunk_full == 0 || offset % chunk_full != 0 || size % chunk_full != 0) {
        return false;
    }
    const size_t i_start  = offset / chunk_full;
    const size_t n_chunks = size   / chunk_full;
    if ((i_start + n_chunks) * chunk_full > ggml_nbytes(tensor)) {
        return false;
    }

    const size_t chunk_j = st->nb[ss.axis + 1];

    *simple   = st;
    *offset_j = i_start  * chunk_j;
    *size_j   = n_chunks * chunk_j; // 0 for a device whose slice is empty
    return true;
}

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 16*1024*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const size_t grow_size = 64*1024*ggml_tensor_overhead();
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute_0(params, n_simple_bufts, grow_size);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params, n_simple_bufts, grow_size);

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);

    // the main scheduler's compute buffer: into the lent region of the expert arena when it fits
    bool lend = false;
    ggml_backend_meta_expert_arena & arena = ggml_backend_meta_arena();
    if (((const ggml_backend_meta_buffer_type_context *) buft->context)->lend && arena.active) {
        if (arena.compute_used || size > arena.compute_cap || arena.bufs.size() != n_simple_bufts) {
            ggml_backend_meta_expert_lend_spill("the main compute buffer", size, arena.compute_used ? 0 : arena.compute_cap);
        } else {
            for (size_t i = 0; i < n_simple_bufts; i++) {
                ggml_backend_buffer_t b = arena.from_dev_ptr(ggml_backend_meta_dev_simple_dev(arena.meta_dev, i),
                    arena.base[i] + arena.lend_off[i], size);
                GGML_ASSERT(b != nullptr);
                bufs.push_back(b);
                max_size = std::max(max_size, ggml_backend_buffer_get_size(b));
            }
            lend = true;
            arena.compute_used = true;
        }
    }

    for (size_t i = 0; !lend && i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        if (bufs.back() == nullptr) {
            // out of memory: report it like any other backend and let the caller recover (ggml-alloc and
            //   llama.cpp handle a failed buffer allocation, e.g. by reserving a smaller graph) - aborting
            //   here would turn a recoverable OOM into a crash
            GGML_LOG_ERROR("%s: failed to allocate %.2f MiB on %s\n", __func__, size/(1024.0*1024.0),
                ggml_backend_buft_name(ggml_backend_meta_buft_simple_buft(buft, i)));
            bufs.pop_back();
            for (ggml_backend_buffer_t buf : bufs) {
                ggml_backend_buffer_free(buf);
            }
            return nullptr;
        }
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);
    buf_ctx->lend = lend;

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 16; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static   (params_static,  n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_0(params_compute, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params_compute, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);
    {
        const ggml_init_params params_scratch = {
            /*.mem_size   =*/ 16*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        meta_buf_ctx->persistent  = true;
        meta_buf_ctx->stc_scratch = ggml_backend_meta_simple_tensor_container(params_scratch, n_simple_bufts);
        meta_buf_ctx->view_pools.resize(n_simple_bufts);
    }

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        if (!meta_buf_ctx->bufs[i]) {
            // as above: a failed allocation is reported, not fatal
            GGML_LOG_ERROR("%s: failed to allocate the tensors of %s\n", __func__,
                ggml_backend_buft_name(simple_buft));
            ggml_backend_buffer_free(meta_buf);
            return nullptr;
        }
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

// Host-side timing, enabled with GGML_META_STATS=<n>: report every <n> graph_compute calls.
// The point of interest is how much host time a token costs and where it goes:
//   - enqueue is the CPU work to launch the subgraphs and collectives, it is what limits
//     throughput when the per-device kernels are too small to hide it (e.g. batch-1 decode)
//   - rebuild re-derives the split state of every node for every device, it should only
//     happen when the graph topology changes. A high rebuild rate means graph reuse is broken.
//   - sync is the time actually spent waiting for the GPUs
struct ggml_backend_meta_stats {
    int64_t n_compute    = 0;
    int64_t n_rebuild    = 0;
    int64_t t_enqueue_us = 0;
    int64_t t_rebuild_us = 0;
    int64_t t_sync_us    = 0;
    int64_t t_launch_us  = 0; // subset of enqueue: per-device subgraph launches
    int64_t t_comm_us    = 0; // subset of enqueue: collectives
    // graph of the last counted call: a line prints at the start of the next call, whose graph can be another one
    int     last_n_nodes     = 0;
    size_t  last_n_subgraphs = 0;

    static int interval() {
        static const int interval = [] {
            const char * env = getenv("GGML_META_STATS");
            return env ? atoi(env) : 0;
        }();
        return interval;
    }

    static bool enabled() {
        return interval() > 0;
    }

    void report(const char * name, size_t n_decs, size_t dec_bytes) {
        if (n_compute == 0) {
            return;
        }
        const int    n_nodes     = last_n_nodes;
        const size_t n_subgraphs = last_n_subgraphs;
        const double inv    = 1e-3 / n_compute;                              // us total -> ms per call
        const double inv_sg = n_subgraphs ? 1.0/(n_compute*n_subgraphs) : 0.0; // us total -> us per subgraph

        // WARN, not INFO: llama.cpp's logger filters ggml INFO out of the server log, and this only
        // prints at all when GGML_META_STATS asked for it
        GGML_LOG_WARN("%s: %s: %" PRId64 " calls, %" PRId64 " rebuilds (%.1f%%), per call: "
                "enqueue %.2f ms (launch %.2f, comm %.2f, other %.2f, rebuild %.2f), sync %.2f ms | "
                "%d nodes, %zu subgraphs, per subgraph: launch %.1f us, comm %.1f us | %zu decompositions, %.1f MiB\n",
            "ggml_backend_meta", name, n_compute, n_rebuild, 100.0*n_rebuild/n_compute,
            t_enqueue_us*inv, t_launch_us*inv, t_comm_us*inv,
            (t_enqueue_us - t_launch_us - t_comm_us - t_rebuild_us)*inv, t_rebuild_us*inv, t_sync_us*inv,
            n_nodes, n_subgraphs, t_launch_us*inv_sg, t_comm_us*inv_sg, n_decs, dec_bytes/1048576.0);

        n_compute = n_rebuild = t_enqueue_us = t_rebuild_us = t_sync_us = t_launch_us = t_comm_us = 0;
    }
};

struct ggml_backend_meta_context {
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    // Lifetime state for one device: the backend and its reduction scratch buffers. Everything
    // derived from a particular graph lives in `decomposition` instead, so it can be cached.
    struct backend_config {
        ggml_backend_t backend;

        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };

    // Per-device half of a decomposition.
    struct backend_graphs {
        std::vector<cgraph_config> cgraphs;
        std::vector<ggml_tensor *> nodes;
        std::vector<ggml_cgraph *> session_cgraphs; // the cgraph_main of each subgraph, for a session
    };
    // collective that has to run after a subgraph to make its last node usable by the next subgraph
    enum subgraph_comm_type {
        SUBGRAPH_COMM_NONE,
        SUBGRAPH_COMM_ALLREDUCE,
        SUBGRAPH_COMM_ALLGATHER,
    };

    // Parallel per-device subgraph launch.
    //
    // The launches within one subgraph are independent - each only touches its own device's backend,
    // and ggml_backend_cuda_graph_compute sets the CUDA device itself, which is per-thread state. But
    // they were issued serially from the one thread that drives graph_compute, and with expert
    // offload that thread is the bottleneck: measured 529 cudaGraphLaunch per token at ~32 us each
    // (17.9 ms) with the GPUs only 35-41% busy.
    //
    // Workers take devices 1..n-1 and the calling thread keeps device 0, so a 1-device meta backend
    // spawns nothing. The rendezvous spins and then yields rather than using a condition variable:
    // a subgraph launch is ~130 us apart, and a CV wakeup (10-30 us) against ~130 subgraphs per token
    // would give back a third of what this saves. Workers park on the condition variable only after
    // the spin budget runs out, so an idle server does not hold a core per device.
    struct launch_pool {
        std::vector<std::thread> threads;
        std::atomic<uint64_t>    epoch{0};
        std::atomic<int>         done{0};
        std::atomic<bool>        stop{false};
        std::atomic<int>         n_parked{0};
        std::atomic<uint64_t>    nudges{0};
        std::mutex               mtx;
        std::condition_variable  cv;
        // the work of the current round: the workers run it for devices 1.., the caller for device 0
        const std::function<void(size_t)> * task = nullptr;

        void run(size_t n_dev, const std::function<void(size_t)> & t) {
            GGML_ASSERT(task == nullptr); // not reentrant: a task must not run another round
            task = &t;
            done.store(0, std::memory_order_relaxed);
            epoch.fetch_add(1, std::memory_order_seq_cst);
            wake();
            t(0);
            for (int spin = 0; done.load(std::memory_order_acquire) != (int) n_dev - 1; ++spin) {
                if (spin > 512) {
                    std::this_thread::yield();
                }
            }
            task = nullptr;
        }

        // must cover the gap between two subgraph launches (~130 us) and the host work between tokens
        static constexpr int64_t spin_budget_us = 5000;

        // returns only for a new round: a nudge sends a parked worker back to spinning
        void wait(uint64_t seen) {
            while (true) {
                for (int spin = 0; spin < 512; ++spin) {
                    if (epoch.load(std::memory_order_acquire) != seen) {
                        return;
                    }
                }
                const int64_t t_park_us = ggml_time_us() + spin_budget_us;
                while (ggml_time_us() < t_park_us) {
                    if (epoch.load(std::memory_order_acquire) != seen) {
                        return;
                    }
                    std::this_thread::yield();
                }
                // seq_cst here and on the epoch load below pairs with wake(): if wake() misses this park,
                // then this thread sees the new epoch and does not wait
                const uint64_t nudges_seen = nudges.load(std::memory_order_seq_cst);
                n_parked.fetch_add(1, std::memory_order_seq_cst);
                {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv.wait(lock, [&] {
                        return epoch.load(std::memory_order_seq_cst) != seen ||
                            nudges.load(std::memory_order_seq_cst) != nudges_seen;
                    });
                }
                n_parked.fetch_sub(1, std::memory_order_relaxed);
                if (epoch.load(std::memory_order_acquire) != seen) {
                    return;
                }
            }
        }

        void wake() {
            if (n_parked.load(std::memory_order_seq_cst) == 0) {
                return;
            }
            std::lock_guard<std::mutex> lock(mtx);
            cv.notify_all();
        }

        // Get parked workers spinning before the next round is due. A worker parks during the GPU wait of every
        //   decode token, and unparking it in run() then costs ~150 us with the GPUs idle; after a synchronize
        //   that wakeup overlaps with the host work for the next graph instead.
        void nudge() {
            if (n_parked.load(std::memory_order_seq_cst) == 0) {
                return;
            }
            nudges.fetch_add(1, std::memory_order_seq_cst);
            std::lock_guard<std::mutex> lock(mtx);
            cv.notify_all();
        }

        ~launch_pool() {
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_seq_cst);
            wake();
            for (std::thread & t : threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
        }
    };
    std::unique_ptr<launch_pool> lpool;

    // Run f(j) for every device, on the launch workers when they exist. The per-device CUDA calls of
    // one step (copies, events, launches) are issued from one thread otherwise, and at decode that
    // thread is what the GPUs wait for. GGML_META_DEV_WORK_SERIAL=1 keeps them on the calling thread.
    void for_each_device(size_t n_dev, const std::function<void(size_t)> & f) {
        static const bool serial = getenv("GGML_META_DEV_WORK_SERIAL") != nullptr;
        if (lpool && !serial && n_dev > 1) {
            lpool->run(n_dev, f);
            return;
        }
        for (size_t j = 0; j < n_dev; j++) {
            f(j);
        }
    }

    // Staging for offloaded weights. The copies run on a second backend instance per device, which owns a
    // separate stream, so they overlap with work already queued for compute. Slots rotate so a copy never
    // lands on weights a running kernel still reads; the ready/release events order the two streams.
    struct stage_slot {
        std::vector<ggml_backend_buffer_ptr> bufs;
        std::vector<ggml_backend_event_t>    ready;   // the copy into this slot has finished
        std::vector<ggml_backend_event_t>    release; // the compute that read this slot has finished
        // Which tensor's bytes this slot currently holds. A partial (per-expert) copy only writes the
        // experts one ubatch routes to, and MMQ's mul_mat_id reads outside them, so the rest of the
        // slot has to be valid data for *this* tensor. That holds while a slot keeps being handed to
        // the same tensor - it accumulates that tensor's experts - and breaks the moment a different
        // one lands in it, because the leftovers are then another tensor's quantized rows, whose F16
        // block scales can decode to inf. So a partial copy is only safe into a slot we already own.
    };
    // A staging slot holds a whole tensor and rotates, so the experts it accumulates are lost as soon
    // as another tensor lands in it. An expert pool instead belongs to one tensor for the whole run and
    // holds only `cap` experts, so a ubatch moves just the experts it is missing. Slot s holds the same
    // expert in every pool of one layer, which lets one remapped ids tensor serve all its mul_mat_id.
    struct expert_pool {
        std::vector<ggml_backend_buffer_ptr> bufs;
        std::vector<ggml_backend_event_t>    ready;
        std::vector<ggml_backend_event_t>    release;
        int     cap      = 0;
        int64_t orig_ne2 = 0;
        // ggml_backend_sched cycles cur_copy, so one weight reaches us as several tensors that all
        // have to point at the same pool - keying the pool on any one of them loses it every token.
        std::vector<ggml_tensor *> bound_dsts;
    };
    std::unordered_map<const ggml_tensor *, expert_pool> expert_pools;
    std::vector<expert_pool *>                           expert_pools_pending;

    std::vector<ggml_backend_t> stage_backends;
    std::vector<stage_slot>     stage_slots;
    std::vector<int>            stage_pending; // slots whose compute is queued but not yet marked released
    size_t                      stage_slot_size = 0;
    int                         stage_next      = 0;
    bool                        stage_failed    = false;
    // recorded on the compute streams after the gathers queued up to g_meta_gather_gen == fill_after_gen
    std::vector<ggml_backend_event_t> fill_after;
    uint64_t                          fill_after_gen = 0;
    // g_meta_gather_gen when the last full synchronize started: every gather up to it has run
    uint64_t                          synced_gen = 0;
    // pooled weights staged whole into this split with a warm tag, see ggml_backend_meta_stage_weight
    std::vector<ggml_backend_meta_gathered_weight *> warm_pending;

    std::string                 name;
    std::vector<backend_config> backend_configs;

    // Everything derived from one graph. Splitting a graph across the devices is expensive - 30% of
    // decode time on a 4x V100 expert-offload run - and the result stays valid as long as the graph
    // and the per-device tensor mirrors behind it are unchanged.
    struct decomposition {
        ggml_context_ptr                ctx;           // cgraphs_aux and nodes_aux
        ggml_context_ptr                ctx_main;      // the cgraph_main of each subgraph, made again by every rebuild
        std::vector<backend_graphs>     graphs;        // [n_backends]
        std::vector<ggml_cgraph *>      cgraphs_aux;
        std::vector<ggml_tensor *>      nodes_aux;
        std::vector<subgraph_comm_type> subgraph_comm;
        size_t                          n_subgraphs = 0;

        uint64_t uid        = 0;  // the split graph this was built for, 0 = empty
        // the meta buffers this entry mirrors, each with its mirror_gen when it was built
        std::vector<std::pair<ggml_backend_meta_buffer_context *, uint64_t>> used_bufs;
        // the view_clock of each used buffer when the views below were last found unchanged, and the views of
        //   persistent buffers this entry reads with their generations
        std::vector<uint64_t>                              used_view_clocks;
        std::vector<std::pair<const uint64_t *, uint64_t>> used_views;
        uint64_t used       = 0;  // for LRU eviction
        // what this entry was sized for, so a recycled one knows to grow
        int      sized_nnodes    = 0;
        size_t   sized_subgraphs = 0;
        bool     gathers         = false; // a MUL_MAT_ID reads a host weight through the device expert cache
        uint64_t reshape_epoch   = 0;     // g_meta_reshape_epoch when the per-device uids were last minted
        uint64_t gather_bind_gen = 0;     // g_meta_gather_bind_gen when the per-device uids were last minted
        // what session_allreduce_supported said about the all-reduce after each subgraph, -1 = not asked yet: it looks
        //   at the shapes, layout and devices of the tensors, which only a reshape changes for a decomposition
        std::vector<int8_t> session_ar_ok;
        uint64_t            session_ar_epoch = 0; // g_meta_reshape_epoch when session_ar_ok was filled
    };
    // unique_ptr so growing the pool never invalidates a decomposition pointer
    std::vector<std::unique_ptr<decomposition>> decs;
    decomposition * cur       = nullptr;
    uint64_t        dec_clock = 0;

    size_t                      n_reduce_steps;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    // scratch buffers replaced by bigger ones: queued work may still read them and freeing one waits for its device, so
    //   they go at the next synchronize, where the devices are idle
    std::vector<ggml_backend_buffer_ptr> tmp_bufs_retired;
    size_t                      max_subgraphs = 0;
    uint64_t                    uid           = 0;
    ggml_backend_meta_stats     stats;

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;
    ggml_backend_comm_allgather_tensor_t comm_allgather = nullptr;
    // optional two-step allreduce, so each launch thread can issue its own rank's part
    ggml_backend_comm_allreduce_prepare_t comm_allreduce_prepare = nullptr;
    ggml_backend_comm_allreduce_launch_t  comm_allreduce_launch  = nullptr;
    // one per backend, recorded before the fallback all-gather copies so that no src stream writes into a dst
    //   device that is still busy (created on first use, nullptr where the backend has no events)
    std::vector<ggml_backend_event_t>     gather_events;
    std::vector<ggml_tensor *>            session_ar_nodes; // [subgraph][device], the tensors each session all-reduce sums
    std::vector<int>                      session_modes;    // [device][chunk], what each device's plan asked for

    // optional: the subgraphs of a device and the all-reduces between them as one graph launch (ggml-cuda's sessions);
    //   GGML_META_NO_SESSION=1 keeps a launch per subgraph. A plan returns one of these, slowest first.
    enum { SESSION_EAGER = 0, SESSION_CAPTURE = 1, SESSION_REPLAY = 2 };
    typedef int  (*session_plan_t)(ggml_backend_t backend, ggml_cgraph ** cgraphs, int n_cgraphs);
    // next: the first subgraph of the next chunk, which reads the all-reduce after the last one, nullptr for the last chunk
    typedef void (*session_begin_t)(ggml_backend_t backend, ggml_cgraph ** cgraphs, int n_cgraphs, int mode, ggml_cgraph * next);
    typedef bool (*session_allreduce_supported_t)(void * comm_ctx, ggml_tensor ** tensors);
    typedef void (*session_allreduce_t)(void * comm_ctx, ggml_tensor ** tensors, size_t rank);
    typedef void (*session_end_t)(ggml_backend_t backend);
    typedef void (*session_launch_t)(ggml_backend_t backend, ggml_cgraph ** cgraphs, int n_cgraphs);
    session_plan_t                session_plan                = nullptr;
    session_begin_t               session_begin               = nullptr;
    session_allreduce_supported_t session_allreduce_supported = nullptr;
    session_allreduce_t           session_allreduce           = nullptr;
    session_end_t                 session_end                 = nullptr;
    session_launch_t              session_launch              = nullptr;
    // optional: told before a subgraph runs which all-reduce follows it, so its last node can take part in it
    session_allreduce_t           session_allreduce_next      = nullptr;

    // optional: several host inputs of a device in one copy, false when it did not take them
    typedef bool (*set_tensors_batch_t)(ggml_backend_t backend, int n, ggml_tensor * const * tensors, const void * const * data,
        const size_t * sizes);
    set_tensors_batch_t set_tensors_batch = nullptr;

    // optional: the alloc deps the fusions of the devices need, declared for a meta graph without moving its nodes
    typedef void (*graph_alloc_deps_t)(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
    graph_alloc_deps_t graph_alloc_deps = nullptr;

    // optional: puts experts copied in the unit-major layout of the host (ggml-unit-major.h) into rows
    typedef void (*unit_major_to_rows_t)(ggml_backend_t backend, const ggml_tensor * tensor, int64_t e0, int64_t n_e);
    unit_major_to_rows_t unit_major_to_rows = nullptr;

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        set_tensors_batch = (set_tensors_batch_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_set_tensors_batch");
        graph_alloc_deps = (graph_alloc_deps_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_graph_alloc_deps");
        unit_major_to_rows = (unit_major_to_rows_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_unit_major_to_rows");

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr && static_cast<const ggml_backend_meta_device_context *>(meta_dev->context)->reduce_f32) {
            auto set_reduce_f32 = (ggml_backend_comm_set_reduce_f32_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_set_reduce_f32");
            if (set_reduce_f32 != nullptr) {
                set_reduce_f32(comm_ctx, true);
            }
        }
        if (comm_ctx != nullptr) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0]));

            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);

            // optional, the generic fallback is used if the backend does not provide it
            comm_allgather = (ggml_backend_comm_allgather_tensor_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allgather_tensor");

            // optional; GGML_META_AR_SERIAL=1 keeps the one-step form, four launches from one thread
            if (getenv("GGML_META_AR_SERIAL") == nullptr) {
                comm_allreduce_prepare = (ggml_backend_comm_allreduce_prepare_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_prepare");
                comm_allreduce_launch = (ggml_backend_comm_allreduce_launch_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_launch");
                if (comm_allreduce_prepare == nullptr || comm_allreduce_launch == nullptr) {
                    comm_allreduce_prepare = nullptr;
                    comm_allreduce_launch  = nullptr;
                }
            }

            if (getenv("GGML_META_NO_SESSION") == nullptr) {
                session_plan                = (session_plan_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_session_plan");
                session_begin               = (session_begin_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_session_begin");
                session_allreduce_supported = (session_allreduce_supported_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_session_allreduce_supported");
                session_allreduce           = (session_allreduce_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_session_allreduce");
                session_end                 = (session_end_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_session_end");
                session_launch              = (session_launch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_session_launch");
                session_allreduce_next      = (session_allreduce_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_session_allreduce_next");
                if (!session_plan || !session_begin || !session_allreduce_supported || !session_allreduce || !session_end ||
                        !session_launch) {
                    session_plan = nullptr;
                }
            }
        }
    }

    ~ggml_backend_meta_context() {
        for (auto & slot : stage_slots) {
            for (ggml_backend_event_t ev : slot.ready) {
                ggml_backend_event_free(ev);
            }
            for (ggml_backend_event_t ev : slot.release) {
                ggml_backend_event_free(ev);
            }
        }
        stage_slots.clear();
        for (ggml_backend_event_t ev : gather_events) {
            ggml_backend_event_free(ev);
        }
        for (ggml_backend_event_t ev : fill_after) {
            ggml_backend_event_free(ev);
        }
        for (ggml_backend_t b : stage_backends) {
            ggml_backend_free(b);
        }
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    if (backend->device != nullptr) {
        std::vector<ggml_backend_t> & live = ((ggml_backend_meta_device_context *) backend->device->context)->live_backends;
        live.erase(std::remove(live.begin(), live.end(), backend), live.end());
    }
    delete backend_ctx;
    delete backend;
    // the device expert pools outlive one context but not the last one
    ggml_backend_meta_gather_registry & reg = ggml_backend_meta_gather_reg();
    if (--reg.n_backends == 0) {
        ggml_backend_meta_gather_release_all();
    }
}

static void ggml_backend_meta_buffer_for_each_device(ggml_backend_buffer_t buffer, size_t n_dev, const std::function<void(size_t)> & f) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    if (!dev_ctx->live_backends.empty()) {
        ((ggml_backend_meta_context *) dev_ctx->live_backends.front()->context)->for_each_device(n_dev, f);
        return;
    }
    for (size_t j = 0; j < n_dev; j++) {
        f(j);
    }
}

// One device's part of a chunk-split copy: the [offset, offset+size) range of a tensor split along
// axis is a whole number of chunks of nb[axis+1], and device j holds the same slice of every chunk.
// Split out so the launch workers can each copy their own device's slice.
static void ggml_backend_meta_set_tensor_async_dev(ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, int axis, ggml_backend_t backend_j, size_t j) {
    const size_t  chunk_size_full = tensor->nb[axis + 1];
    const int64_t i_start         =  offset        /chunk_size_full;
    const int64_t i_stop          = (offset + size)/chunk_size_full;

    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
    const size_t chunk_size_j = simple_tensor->nb[axis + 1];
    if (chunk_size_j == 0) {
        return;
    }
    size_t offset_j = 0;
    for (size_t jj = 0; jj < j; jj++) {
        offset_j += ggml_backend_meta_buffer_simple_tensor(tensor, jj)->nb[axis + 1];
    }
    if (chunk_size_j < 512 && i_stop - i_start >= 4096 && chunk_size_j != chunk_size_full) {
        // narrow rows: packed on the host after the copies already queued on this device
        ggml_backend_synchronize(backend_j);
        if (ggml_backend_meta_set_narrow_rows(simple_tensor, data, offset_j, i_start*chunk_size_j, chunk_size_j,
                i_stop - i_start, chunk_size_j, chunk_size_full)) {
            return;
        }
    }
    ggml_backend_tensor_set_2d_async(backend_j, simple_tensor, (const char *) data + offset_j,
        i_start*chunk_size_j, chunk_size_j,
        i_stop - i_start, chunk_size_j, chunk_size_full);
}

// whether every device can put its part of a unit-major weight into rows: it owns whole blocks of units, one run of every expert
static bool ggml_backend_meta_unit_major_on_device(ggml_backend_t backend, const ggml_backend_meta_ss & split_state) {
    return ((ggml_backend_meta_context *) backend->context)->unit_major_to_rows != nullptr &&
        split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 && split_state.n_segments == 1 && split_state.nr[0] == 1;
}

// Puts the experts of a unit-major weight that a copy of [offset, offset + size) from data covers into rows, on the compute
//   streams: on a staging stream it would wait for the kernels of the compute stream, and the next copies with it.
//   Once per copied expert. Nothing to do for any other weight.
static void ggml_backend_meta_unit_major_to_rows(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_unit_major um;
    if (size == 0 || !ggml_unit_major_find(data, &um) ||
            !ggml_backend_meta_unit_major_on_device(backend, ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false))) {
        return;
    }
    int64_t e0, n_e;
    ggml_backend_meta_unit_major_range(um, data, offset, size, e0, n_e);
    for (size_t j = 0; j < ggml_backend_meta_n_backends(backend); j++) {
        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        if (ggml_nelements(simple_tensor) > 0) {
            ((ggml_backend_meta_context *) backend->context)->unit_major_to_rows(
                ggml_backend_meta_simple_backend(backend, j), simple_tensor, e0, n_e);
        }
    }
}

// with backends_override the caller calls ggml_backend_meta_unit_major_to_rows once the compute streams have waited for the copy
static void ggml_backend_meta_set_tensor_async_impl(ggml_backend_t backend, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, const std::vector<ggml_backend_t> * backends_override) {
    if (size == 0) {
        return; // nothing to splice; see the note in get_tensor_async
    }
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    auto backend_j = [&](size_t j) {
        return backends_override ? (*backends_override)[j] : ggml_backend_meta_simple_backend(backend, j);
    };
    const ggml_backend_meta_ss split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);

    ggml_unit_major um;
    if (ggml_unit_major_find(data, &um)) {
        if (!ggml_backend_meta_unit_major_on_device(backend, split_state)) {
            ggml_backend_meta_unit_major_set_rows(um, data, offset, size, [&](const void * rows, size_t offset_e, size_t size_e) {
                ggml_backend_meta_set_tensor_async_impl(backend, tensor, rows, offset_e, size_e, backends_override);
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_backend_synchronize(backend_j(j));
                }
            });
            return;
        }
        int64_t e0, n_e;
        ggml_backend_meta_unit_major_range(um, data, offset, size, e0, n_e);
        size_t src = 0;
        for (size_t j = 0; j < n_backends; j++) {
            ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
            const size_t  slice         = ggml_nelements(simple_tensor) > 0 ? simple_tensor->nb[2] : 0;
            if (slice > 0) {
                ggml_backend_tensor_set_2d_async(backend_j(j), simple_tensor, (const char *) data + src,
                    e0*slice, slice, n_e, slice, um.expert_bytes);
            }
            src += slice;
        }
        GGML_ASSERT(src == um.expert_bytes);
        if (backends_override == nullptr) {
            ggml_backend_meta_unit_major_to_rows(backend, tensor, data, offset, size);
        }
        return;
    }

    // partial copies are allowed; offset and size must land on chunk boundaries, asserted below. Only
    // the chunk splicing needs a contiguous tensor - a mirrored write goes to every device as-is, so a
    // view (the ids rows of a multi-token ubatch) is fine there, as in get_tensor_async.
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        GGML_ASSERT(ggml_is_contiguous(tensor));
    }

    // Segmented or repeated splits. A fused weight - gemma4's ffn_gate_up_exps is one segment repeated
    // twice - lays each repetition's per-device slices side by side inside one row, so a device owns
    // several disjoint ranges of a row instead of one: the same strided pieces as the buffer's set_tensor
    // (ggml_backend_meta_copy_parts, which merges the pieces of a one-row restore into one copy per device).
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        for (const auto & p : ggml_backend_meta_copy_parts(tensor, split_state, n_backends, offset, size)) {
            if (p.nbytes > 0 && p.n_rows > 0) {
                if (p.nbytes < 512 && p.n_rows >= 4096 && p.stride_simple == p.nbytes) {
                    ggml_backend_synchronize(backend_j(p.j));
                    if (ggml_backend_meta_set_narrow_rows(ggml_backend_meta_buffer_simple_tensor(tensor, p.j), data, p.data_off,
                            p.simple_off, p.nbytes, p.n_rows, p.stride_simple, p.stride_data)) {
                        continue;
                    }
                }
                ggml_backend_tensor_set_2d_async(backend_j(p.j), ggml_backend_meta_buffer_simple_tensor(tensor, p.j),
                    (const char *) data + p.data_off, p.simple_off, p.nbytes, p.n_rows, p.stride_simple, p.stride_data);
            }
        }
        return;
    }

    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // an offloaded expert weight stored device by device: one run per expert and device
            if (const auto dm = split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_backend_meta_dm_find(data) : nullptr) {
                int64_t e0, n_e;
                ggml_backend_meta_dm_range(*dm, data, offset, size, e0, n_e);
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t  slice         = dm->chunk[j]*dm->n_rows;
                    GGML_ASSERT(simple_tensor->nb[1] == dm->chunk[j] && simple_tensor->nb[2] == slice);
                    if (slice > 0) {
                        ggml_backend_tensor_set_2d_async(backend_j(j), simple_tensor, (const char *) data + dm->dst[j],
                            e0*slice, slice, n_e, slice, dm->expert_bytes);
                    }
                }
                break;
            }
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            size_t chunk_size_sum = 0;
            for (size_t j = 0; j < n_backends; j++) {
                chunk_size_sum += ggml_backend_meta_buffer_simple_tensor(tensor, j)->nb[split_state.axis + 1];
                ggml_backend_meta_set_tensor_async_dev(tensor, data, offset, size, split_state.axis, backend_j(j), j);
            }
            GGML_ASSERT(chunk_size_sum == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // the ids of a cached MoE layer come through here once per token, so spread the copies
            ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
            ctx->for_each_device(n_backends, [&](size_t j) {
                ggml_backend_tensor_set_async(backend_j(j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            });
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_backend_meta_set_tensors(ggml_backend_t backend, size_t n, ggml_tensor * const * tensors, const void * const * data) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    std::vector<size_t> mirrored;
    bool split_copies = false;
    for (size_t i = 0; i < n; i++) {
        const size_t size = ggml_nbytes(tensors[i]);
        if (size == 0) {
            continue;
        }
        const ggml_backend_meta_ss ss = ggml_backend_meta_get_split_state(tensors[i], /*assume_sync =*/ false);
        const bool plain = ss.n_segments == 1 && ss.nr[0] == 1;
        if (plain && ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            mirrored.push_back(i);
        } else if ((plain && ss.axis >= GGML_BACKEND_SPLIT_AXIS_0 && ss.axis <= GGML_BACKEND_SPLIT_AXIS_2) ||
                   (!plain && (ss.axis == GGML_BACKEND_SPLIT_AXIS_0 || ss.axis == GGML_BACKEND_SPLIT_AXIS_1))) {
            // on the device streams, which the round below waits for
            ggml_backend_meta_set_tensor_async_impl(backend, tensors[i], data[i], 0, size, /*backends_override =*/ nullptr);
            split_copies = true;
        } else {
            ggml_backend_tensor_set(tensors[i], data[i], 0, size); // PARTIAL: only the buffer path divides the value
        }
    }
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    ctx->for_each_device(n_backends, [&](size_t j) {
        ggml_backend_t backend_j = ggml_backend_meta_simple_backend(backend, j);
        constexpr size_t max_batch = 64;
        bool batched = false;
        if (ctx->set_tensors_batch != nullptr && mirrored.size() > 1 && mirrored.size() <= max_batch) {
            ggml_tensor * dsts[max_batch];
            const void *  srcs[max_batch];
            size_t        sizes[max_batch];
            for (size_t k = 0; k < mirrored.size(); k++) {
                const size_t i = mirrored[k];
                dsts[k]  = ggml_backend_meta_buffer_simple_tensor(tensors[i], j);
                srcs[k]  = data[i];
                sizes[k] = ggml_nbytes(tensors[i]);
            }
            batched = ctx->set_tensors_batch(backend_j, (int) mirrored.size(), dsts, srcs, sizes);
        }
        for (size_t k = 0; k < mirrored.size() && !batched; k++) {
            const size_t i = mirrored[k];
            ggml_backend_tensor_set_async(backend_j, ggml_backend_meta_buffer_simple_tensor(tensors[i], j), data[i], 0,
                ggml_nbytes(tensors[i]));
        }
        // a batch is staged in host memory the caller does not own, there is nothing to wait for
        if (!batched || split_copies) {
            ggml_backend_synchronize(backend_j);
        }
    });
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_meta_set_tensor_async_impl(backend, tensor, data, offset, size, /*backends_override =*/ nullptr);
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    // A zero-byte read has nothing to splice. Bail before the checks below: an empty tensor has
    // no usable split state - calculate_split_state maps zero elements to UNKNOWN - and a
    // zero-element view reports as non-contiguous, so they would reject it on the way to doing
    // nothing. Reached with an empty ids tensor, e.g. a layer with no tokens routed at -ncmoe 99.
    if (size == 0) {
        return;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(backend);

    const ggml_backend_meta_ss split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);

    // Only the chunk-splicing paths below need contiguity; a mirrored read is forwarded
    // to one device as-is, so a view of the ids tensor is fine there.
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        if (!ggml_is_contiguous(tensor)) {
            GGML_ABORT("%s: cannot splice a read of %s (op %s): axis=%d offset=%zu size=%zu "
                "ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] "
                "nb=[%zu,%zu,%zu,%zu] contiguous=%d nbytes=%zu",
                __func__, tensor->name, ggml_op_name(tensor->op), (int) split_state.axis, offset, size,
                tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3],
                (int) ggml_is_contiguous(tensor), ggml_nbytes(tensor));
        }
    }

    // the same parts as the buffer's get_tensor: any range of whole rows, also of a segmented split (a state save)
    const bool segmented = split_state.n_segments != 1 || split_state.nr[0] != 1;
    if (segmented || (split_state.axis >= GGML_BACKEND_SPLIT_AXIS_0 && split_state.axis <= GGML_BACKEND_SPLIT_AXIS_3)) {
        for (const auto & p : ggml_backend_meta_copy_parts(tensor, split_state, n_backends, offset, size)) {
            // a device with an empty slice may have no allocation
            if (p.nbytes == 0 || p.n_rows == 0) {
                continue;
            }
            ggml_backend_tensor_get_2d_async(ggml_backend_meta_simple_backend(backend, p.j), ggml_backend_meta_buffer_simple_tensor(tensor, p.j),
                (char *) data + p.data_off, p.simple_off, p.nbytes, p.n_rows, p.stride_simple, p.stride_data);
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

// Wait only for the devices a read of this tensor touched. get_tensor_async forwards a mirrored read
// to device 0, so the other three have nothing to wait for - and the router ids are mirrored.
void ggml_backend_meta_synchronize_get(ggml_backend_t backend, const ggml_tensor * tensor) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (ggml_nbytes(tensor) > 0) {
        const ggml_backend_meta_ss ss = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
        if (ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && ss.n_segments == 1 && ss.nr[0] == 1) {
            ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, 0));
            return;
        }
    }
    for (size_t j = 0; j < n_backends; j++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
    }
}

// More slots let the host queue more copies ahead, at one expert tensor of VRAM each. On 4x V100 with
// DeepSeek V4 Flash, 4 slots reach 94% of the compute-bound ceiling and 12 reach 99%; below 2 the
// staging is pointless and is turned off.
static int ggml_backend_meta_stage_n_slots() {
    static const int n = []{
        const char * env = getenv("GGML_META_STAGE_SLOTS");
        return env ? atoi(env) : 4;
    }();
    return n;
}

// Staging is given up on for the whole run, so the global the offload decision reads is set here
// with it - the two must not disagree, or decode keeps copying whole weights it could compute.
static bool ggml_backend_meta_stage_fail(ggml_backend_meta_context * ctx) {
    ctx->stage_failed = true;
    g_meta_stage_failed.store(true, std::memory_order_relaxed);
    return false;
}

// Build the staging backends and slots on first use. Returns false when the devices cannot support it,
// and the caller then copies on the compute stream as before.
static bool ggml_backend_meta_stage_ensure(ggml_backend_t backend, size_t need) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    if (ctx->stage_failed) {
        return false;
    }
    const int    n_slots = ggml_backend_meta_stage_n_slots();
    const size_t n_dev   = ggml_backend_meta_n_backends(backend);
    if (n_slots < 2) {
        return ggml_backend_meta_stage_fail(ctx);
    }

    if (ctx->stage_backends.empty()) {
        for (size_t j = 0; j < n_dev; j++) {
            ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, j));
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            ggml_backend_t stage_backend = props.caps.events ? ggml_backend_dev_init(dev, nullptr) : nullptr;
            if (stage_backend == nullptr) {
                GGML_LOG_INFO("%s: no staging stream for %s, offloaded weights stay on the compute stream\n",
                    __func__, ggml_backend_dev_name(dev));
                return ggml_backend_meta_stage_fail(ctx);
            }
            ctx->stage_backends.push_back(stage_backend);
        }
        ctx->stage_slots.resize(n_slots);
        for (auto & slot : ctx->stage_slots) {
            slot.bufs.resize(n_dev);
            for (size_t j = 0; j < n_dev; j++) {
                ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, j));
                slot.ready.push_back(ggml_backend_event_new(dev));
                slot.release.push_back(ggml_backend_event_new(dev));
                if (slot.ready.back() == nullptr || slot.release.back() == nullptr) {
                    return ggml_backend_meta_stage_fail(ctx);
                }
            }
        }
    }

    if (need > ctx->stage_slot_size) {
        // Kernels queued earlier may still be reading the slots that are about to be freed, and the
        // release events only cover slots that have been handed out, not the buffers themselves.
        for (size_t j = 0; j < n_dev; j++) {
            ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
            ggml_backend_synchronize(ctx->stage_backends[j]);
        }
        // lending: the first slots are in the lent region of the expert arena when they fit
        ggml_backend_meta_expert_arena & arena = ggml_backend_meta_arena();
        const bool lend = arena.active && arena.owner == ctx && arena.n_stage > 0 && arena.base.size() == n_dev;
        if (lend && need > arena.stage_size) {
            ggml_backend_meta_expert_lend_spill("a staging slot", need, arena.stage_size);
        }
        for (size_t i = 0; i < ctx->stage_slots.size(); i++) {
            auto & slot = ctx->stage_slots[i];
            for (size_t j = 0; j < n_dev; j++) {
                slot.bufs[j].reset(); // free first, the old slot is not needed and the new one is larger
                ggml_backend_buffer_t buf = nullptr;
                if (lend && (int) i < arena.n_stage && need <= arena.stage_size) {
                    buf = arena.from_dev_ptr(ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, j)),
                        arena.base[j] + arena.lend_off[j] + arena.compute_cap + i*arena.stage_size, need);
                } else {
                    buf = ggml_backend_alloc_buffer(ggml_backend_meta_simple_backend(backend, j), need);
                }
                if (buf == nullptr) {
                    GGML_LOG_INFO("%s: could not allocate %.0f MiB of staging memory, offloaded weights stay on the compute stream\n",
                        __func__, need/1024.0/1024.0);
                    return ggml_backend_meta_stage_fail(ctx);
                }
                ggml_backend_buffer_clear(buf, 0); // the row padding is read by MMQ, it must not hold NaNs
                slot.bufs[j].reset(buf);
            }
        }
        ctx->stage_slot_size = need;
    }
    return true;
}

// Put a staged tensor's per-device data pointers back in its own buffers. Staging rebinds them to a
// rotating slot and nothing else ever restores them, so every path that gives up on staging must call
// this first: the caller's fallback writes through dst->data, and without this it would write a whole
// layer into whichever slot this tensor last used - a slot another tensor now owns, on the compute
// stream, with no wait on that slot's release event. Silent weight corruption, not a crash.
// The pointer is recomputed the way ggml_backend_meta_buffer_init_tensor_impl derives it, so nothing
// has to be remembered.
static void ggml_backend_meta_stage_restore(ggml_backend_t backend, ggml_tensor * dst) {
    if (!ggml_backend_buffer_is_meta(dst->buffer)) {
        return;
    }
    const size_t n_dev  = ggml_backend_meta_n_backends(backend);
    const size_t offset = size_t(dst->data) - size_t(ggml_backend_buffer_get_base(dst->buffer));
    for (size_t j = 0; j < n_dev; j++) {
        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(dst, j);
        // views take their data from view_src and are never staged, so leave them alone
        if (simple_tensor == nullptr || simple_tensor->view_src != nullptr || simple_tensor->buffer == nullptr) {
            continue;
        }
        simple_tensor->data  = (char *) ggml_backend_buffer_get_base(simple_tensor->buffer) + offset;
        simple_tensor->extra = nullptr; // a warm tag of an earlier whole staging
    }
}

// The extra of each device's staged copy of dst: the warm tag of gw, or none.
static void ggml_backend_meta_stage_tag(ggml_backend_t backend, ggml_tensor * dst, const ggml_backend_meta_gathered_weight * gw) {
    const size_t n_dev = ggml_backend_meta_n_backends(backend);
    for (size_t j = 0; j < n_dev; j++) {
        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (simple_tensor != nullptr && simple_tensor->view_src == nullptr) {
            simple_tensor->extra = gw != nullptr && j < gw->warm_tags.size() ? gw->warm_tags[j] : nullptr;
        }
    }
}

// A slot cannot be recycled inside one scheduler split. ggml_backend_sched copies every input of a
// split before submitting that split's graph, and stage_pending is only cleared once the graph has
// been submitted (end of ggml_backend_meta_graph_compute). So while the inputs are being copied, the
// slots already handed out belong to a graph that does not exist yet: no amount of synchronising
// frees them, because the work that will read them has not been queued.
//
// The pool therefore needs at least as many slots as the split has host-resident weight inputs -
// three for a MoE layer (ffn_gate_exps, ffn_up_exps, ffn_down_exps). That is a hard requirement, not
// a tuning knob. Running short is reported once and the tensor is copied unstaged, which costs the
// overlap for that one tensor and is correct.
// GGML_META_STAGE_TRACE=N logs the first N staging events: which tensor took which slot, and where
// each split ends and releases. Reveals how many slots one split consumes and how soon a slot is reused.
static int ggml_backend_meta_stage_trace_budget() {
    static int n = []{
        const char * env = getenv("GGML_META_STAGE_TRACE");
        return env ? atoi(env) : 0;
    }();
    return n > 0 ? n-- : 0;
}

static void ggml_backend_meta_stage_report_starved(int n_slots) {
    static bool reported = false;
    if (reported) {
        return;
    }
    reported = true;
    GGML_LOG_INFO("%s: all %d staging slots are held by the split being assembled; copying this weight "
        "on the compute stream instead. Raise GGML_META_STAGE_SLOTS to at least the number of "
        "host-resident weight tensors in one split (3 for MoE) to keep the overlap.\n",
        __func__, n_slots);
}

// Headroom a pool must leave free on its device. This exists ONLY so that the allocations which
// follow the pools - cudaGraphInstantiate above all, which aborts instead of falling back - still
// have somewhere to go; it is not meant to decide whether a cap fits. Keep it well under a single
// pool: at 512 MiB it refused 34 MiB pools with half a gigabyte free, which just moved the point
// where an over-large cap gave up without changing the outcome. Measured on 4x V100: cap 48 at
// -ncmoe 24 aborts in cudaGraphInstantiate with no reserve, and degrades cleanly with this one.
static const size_t GGML_META_EXPERT_POOL_MARGIN = 256ull*1024*1024;

// Buffers free themselves with the pool, but the events are raw handles - dropping the map entry
// without this leaks four per pool, and expert_pools_pending would keep a dangling pointer to it.
static void ggml_backend_meta_expert_pool_release(ggml_backend_meta_context * ctx, const ggml_tensor * key) {
    auto it = ctx->expert_pools.find(key);
    if (it == ctx->expert_pools.end()) {
        return;
    }
    ggml_backend_meta_context::expert_pool & pool = it->second;
    for (ggml_backend_event_t ev : pool.ready) {
        ggml_backend_event_free(ev);
    }
    for (ggml_backend_event_t ev : pool.release) {
        ggml_backend_event_free(ev);
    }
    ctx->expert_pools_pending.erase(
        std::remove(ctx->expert_pools_pending.begin(), ctx->expert_pools_pending.end(), &pool),
        ctx->expert_pools_pending.end());
    ctx->expert_pools.erase(it);
}

bool ggml_backend_meta_cache_experts(ggml_backend_t backend, const ggml_tensor * key, ggml_tensor * dst,
        const void * base, int cap, const int32_t * miss_expert, const int32_t * miss_slot, size_t n_miss) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    const size_t n_dev = ggml_backend_meta_n_backends(backend);

    const bool dbg = getenv("GGML_META_EXPERT_CACHE_DEBUG") != nullptr;
    auto bail = [&](const char * why) {
        if (dbg) { fprintf(stderr, "expert-cache bail %s: %s\n", dst->name, why); fflush(stderr); }
        return false;
    };
    if (cap <= 0 || !ggml_backend_meta_stage_ensure(backend, 0)) {
        return bail("cap<=0 or stage_ensure");
    }

    const ggml_backend_meta_ss ss = ggml_backend_meta_get_split_state(dst, /*assume_sync =*/ false);
    if (ss.axis < 0 || ss.axis >= GGML_MAX_DIMS || ss.n_segments != 1 || ss.nr[0] != 1) {
        return bail("split state");
    }
    if (dst->ne[2] < cap) {
        return bail("ne2 < cap");
    }

    // set_tensor_async_impl splices by chunks of nb[axis+1]; one expert is a whole number of them,
    // so an expert can be written to any slot by giving it that slot's offset instead of its own.
    const size_t chunk_full   = dst->nb[ss.axis + 1];
    const size_t expert_bytes = dst->nb[2];
    if (chunk_full == 0 || expert_bytes == 0 || expert_bytes % chunk_full != 0) {
        return bail("chunk geometry");
    }

    // A cap change (a tuner sweeping it in one model load) leaves this pool the wrong width. Drop it
    // and build a fresh one at the new size rather than giving up, which would switch the cache off
    // for the rest of the run. unbind first: the weight's tensors still point into the old pool.
    if (auto it = ctx->expert_pools.find(key);
            it != ctx->expert_pools.end() && it->second.cap != 0 && it->second.cap != cap) {
        ggml_backend_meta_cache_unbind(backend, key);
        ggml_backend_meta_expert_pool_release(ctx, key);
    }
    ggml_backend_meta_context::expert_pool & pool = ctx->expert_pools[key];
    if (pool.orig_ne2 == 0) {
        pool.orig_ne2 = ggml_backend_meta_buffer_simple_tensor(dst, 0)->ne[2];
    }

    // Shorten the tensors to the experts the pool holds before sizing it. The kernels take the
    // allocation size from the shape, and mul_mat_vec_q memsets everything between ggml_nbytes and
    // that size to clear row padding - a pool sized for the expert bytes alone gets written past.
    const int64_t orig_ne2 = pool.orig_ne2;
    for (size_t j = 0; j < n_dev; j++) {
        ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(dst, j);
        st->ne[2] = cap;
        st->nb[3] = st->nb[2]*cap;
    }
    auto give_up = [&]() {
        for (size_t j = 0; j < n_dev; j++) {
            ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(dst, j);
            st->ne[2] = orig_ne2;
            st->nb[3] = st->nb[2]*orig_ne2;
        }
        ggml_backend_meta_expert_pool_release(ctx, key);
        return false;
    };

    if (pool.bufs.empty()) {
        pool.bufs.resize(n_dev);
        pool.cap = cap;
        for (size_t j = 0; j < n_dev; j++) {
            ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(dst, j);
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
            ggml_backend_dev_t dev = ggml_backend_get_device(simple_backend);

            pool.ready.push_back(ggml_backend_event_new(dev));
            pool.release.push_back(ggml_backend_event_new(dev));
            if (pool.ready.back() == nullptr || pool.release.back() == nullptr) {
                return give_up();
            }

            // one chunk of headroom on top: MMQ reads a little past the last row it is handed
            const size_t chunk_j = st->nb[ss.axis + 1];
            size_t need = chunk_j*(expert_bytes/chunk_full)*cap + chunk_j;
            if (st->buffer != nullptr) {
                need = std::max(need, ggml_backend_buffer_get_alloc_size(st->buffer, st));
            }

            size_t free_mem = 0, total_mem = 0;
            ggml_backend_dev_memory(dev, &free_mem, &total_mem);
            if (free_mem < need + GGML_META_EXPERT_POOL_MARGIN) {
                GGML_LOG_WARN("%s: only %.0f MiB free, not enough for a %.0f MiB expert pool for %s "
                    "plus the %.0f MiB reserve\n", __func__, free_mem/1024.0/1024.0,
                    need/1024.0/1024.0, dst->name, GGML_META_EXPERT_POOL_MARGIN/1024.0/1024.0);
                return give_up();
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(simple_backend, need);
            if (buf == nullptr) {
                GGML_LOG_WARN("%s: no room for a %.0f MiB expert pool for %s, using whole-layer staging\n",
                    __func__, need/1024.0/1024.0, dst->name);
                return give_up();
            }
            ggml_backend_buffer_clear(buf, 0); // MMQ reads the padding, it must not hold NaNs
            pool.bufs[j].reset(buf);
        }
    }

    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_meta_buffer_simple_tensor(dst, j)->data = ggml_backend_buffer_get_base(pool.bufs[j].get());
    }
    if (std::find(pool.bound_dsts.begin(), pool.bound_dsts.end(), dst) == pool.bound_dsts.end()) {
        pool.bound_dsts.push_back(dst);
    }
    // the release event has to follow every graph that reads the pool, hits included, or a later
    // miss waits on an event recorded tokens ago while these kernels may still be reading its slot
    if (std::find(ctx->expert_pools_pending.begin(), ctx->expert_pools_pending.end(), &pool)
            == ctx->expert_pools_pending.end()) {
        ctx->expert_pools_pending.push_back(&pool);
    }

    if (n_miss == 0) {
        return true; // every routed expert is already resident
    }

    // the pool still holds live experts, so wait for the compute that read them before overwriting
    GGML_ASSERT(ss.axis <= GGML_BACKEND_SPLIT_AXIS_2);
    ctx->for_each_device(n_dev, [&](size_t j) {
        ggml_backend_event_wait(ctx->stage_backends[j], pool.release[j]);
        for (size_t m = 0; m < n_miss; m++) {
            ggml_backend_meta_set_tensor_async_dev(dst,
                (const char *) base + size_t(miss_expert[m])*expert_bytes,
                size_t(miss_slot[m])*expert_bytes, expert_bytes, ss.axis, ctx->stage_backends[j], j);
        }
        ggml_backend_event_record(pool.ready[j], ctx->stage_backends[j]);
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), pool.ready[j]);
    });
    return true;
}

void ggml_backend_meta_cache_unbind(ggml_backend_t backend, const ggml_tensor * key) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    auto it = ctx->expert_pools.find(key);
    if (it == ctx->expert_pools.end() || it->second.bound_dsts.empty()) {
        return;
    }
    ggml_backend_meta_context::expert_pool & pool = it->second;
    const size_t n_dev = ggml_backend_meta_n_backends(backend);
    for (ggml_tensor * dst : pool.bound_dsts) {
        const size_t offset = size_t(dst->data) - size_t(ggml_backend_buffer_get_base(dst->buffer));
        for (size_t j = 0; j < n_dev; j++) {
            ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(dst, j);
            if (simple_tensor == nullptr || simple_tensor->view_src != nullptr || simple_tensor->buffer == nullptr) {
                continue;
            }
            simple_tensor->data  = (char *) ggml_backend_buffer_get_base(simple_tensor->buffer) + offset;
            simple_tensor->ne[2] = pool.orig_ne2;
            simple_tensor->nb[3] = simple_tensor->nb[2]*pool.orig_ne2;
        }
    }
    pool.bound_dsts.clear();
}

void ggml_backend_meta_cache_unbind_all(ggml_backend_t backend) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    std::vector<const ggml_tensor *> keys;
    for (auto & kv : ctx->expert_pools) {
        keys.push_back(kv.first);
    }
    for (const ggml_tensor * k : keys) {
        ggml_backend_meta_cache_unbind(backend, k);
    }
}

// Unbinding alone leaves the pools allocated, which is right while the cache stays on but wrong
// when it is giving up for the rest of the run: the pools it already filled would hold their VRAM
// with nothing reading them, and the next allocation to fail is fatal.
void ggml_backend_meta_cache_release_all(ggml_backend_t backend) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    if (!g_meta_expert_cache_gave_up.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("%s: the expert cache could not be set up for every offloaded weight and is "
            "off for the rest of the run; MoE experts will be computed on the CPU at small batch "
            "unless the byte budget prefers the offload. Lower GGML_META_EXPERT_CACHE to one that "
            "fits, or free VRAM.\n", __func__);
    }
    ggml_backend_meta_cache_unbind_all(backend); // restore the tensors before the pools go away
    std::vector<const ggml_tensor *> keys;
    for (auto & kv : ctx->expert_pools) {
        keys.push_back(kv.first);
    }
    for (const ggml_tensor * k : keys) {
        ggml_backend_meta_expert_pool_release(ctx, k);
    }
}

// Same as ggml_backend_meta_stage_weight, but moves only the given byte ranges of dst - the experts this
// ubatch actually uses. The slot holds the whole tensor, so ranges land at their real offsets and the
// rest is simply not read. Going through a slot also gives MMQ the padded, zeroed destination it needs;
// copying into dst's own buffer instead reads out of bounds.
bool ggml_backend_meta_stage_weight_ranges(ggml_backend_t backend, ggml_tensor * dst, const void * base,
        const size_t * offsets, const size_t * sizes, size_t n_ranges) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    const size_t n_dev = ggml_backend_meta_n_backends(backend);
    if (n_ranges == 0 || ggml_backend_meta_expert_lend_blocks_staging(ctx)) {
        ggml_backend_meta_stage_restore(backend, dst);
        return false;
    }
    const ggml_backend_meta_ss ss_ranges =
        ggml_backend_meta_get_split_state(dst, /*assume_sync =*/ false);
    if (ss_ranges.axis < 0 || ss_ranges.axis >= GGML_MAX_DIMS) {
        ggml_backend_meta_stage_restore(backend, dst);
        return false;
    }
    const int split_axis_for_ranges = ss_ranges.axis;

    size_t need = 0;
    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
        need = std::max(need, ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(simple_backend),
            ggml_backend_meta_buffer_simple_tensor(dst, j)));
    }
    if (need == 0 || !ggml_backend_meta_stage_ensure(backend, need)) {
        ggml_backend_meta_stage_restore(backend, dst);
        return false;
    }

    const int n_slots = (int) ctx->stage_slots.size();
    int slot_id = -1;
    for (int i = 0; i < n_slots && slot_id < 0; i++) {
        const int cand = (ctx->stage_next + i) % n_slots;
        if (std::find(ctx->stage_pending.begin(), ctx->stage_pending.end(), cand) == ctx->stage_pending.end()) {
            slot_id = cand;
        }
    }
    if (slot_id < 0) {
        ggml_backend_meta_stage_report_starved(n_slots);
        ggml_backend_meta_stage_restore(backend, dst);
        return false;
    }
    ctx->stage_next = (slot_id + 1) % n_slots;
    if (ggml_backend_meta_stage_trace_budget()) {
        GGML_LOG_INFO("stage: RANGES %-30s slot %d  n_ranges %zu  pending %zu\n",
            dst->name, slot_id, n_ranges, ctx->stage_pending.size());
    }

    auto & slot = ctx->stage_slots[slot_id];
    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_event_wait(ctx->stage_backends[j], slot.release[j]);
        ggml_backend_meta_buffer_simple_tensor(dst, j)->data = ggml_backend_buffer_get_base(slot.bufs[j].get());
    }
    ggml_backend_meta_stage_tag(backend, dst, nullptr); // only the routed experts: nothing to warm from

    // MMQ's mul_mat_id reads a little past the rows it is handed. It multiplies those bytes by
    // zero-padded activations, so finite garbage there is harmless - but a stale F16 block scale that
    // decodes to inf is not, and inf*0 is NaN. Slots rotate between tensors of different types
    // (Q6_K gate/up vs Q8_0 down here), so the bytes after a range are the previous occupant's rows
    // read as the wrong quantization, which is exactly where those inf scales come from.
    //
    // So extend each range far enough to cover the over-read with this tensor's own data. Only a
    // tensor whose per-device row length is not a multiple of MATRIX_ROW_PADDING has an over-read at
    // all - that is precisely when the CUDA buffer type adds row padding - and the extension has to
    // stay a whole number of chunks to keep the strided copy's alignment.
    //
    // The over-read past the very last row lands in that allocation padding, above ggml_nbytes.
    // Nothing writes there: the only tensor with padding is also the largest staged tensor, so its
    // padding sits above every other tensor's data and keeps the zeros from ggml_backend_buffer_clear.
    const size_t chunk_full = dst->nb[split_axis_for_ranges + 1];
    size_t pad_max = 0;
    for (size_t j = 0; j < n_dev; j++) {
        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (simple_tensor == nullptr || ggml_nbytes(simple_tensor) == 0) {
            continue;
        }
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
        const size_t alloc_j = ggml_backend_buft_get_alloc_size(
            ggml_backend_get_default_buffer_type(simple_backend), simple_tensor);
        pad_max = std::max(pad_max, alloc_j - std::min(alloc_j, ggml_nbytes(simple_tensor)));
    }
    const size_t extra = (pad_max == 0 || chunk_full == 0) ? 0 :
        ((pad_max + chunk_full - 1)/chunk_full)*chunk_full;
    const size_t span = ggml_nbytes(dst);

    for (size_t r = 0; r < n_ranges; r++) {
        size_t size_r = sizes[r];
        if (extra > 0) {
            size_r = std::min(size_r + extra, span - std::min(span, offsets[r]));
        }
        ggml_backend_meta_set_tensor_async_impl(backend, dst, (const char *) base + offsets[r],
            offsets[r], size_r, &ctx->stage_backends);
    }

    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_event_record(slot.ready[j], ctx->stage_backends[j]);
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), slot.ready[j]);
    }
    // the ranges are in order, but one can reach into the next with what it copies extra
    size_t done = 0;
    for (size_t r = 0; r < n_ranges; r++) {
        const size_t begin = std::max(done, offsets[r]);
        const size_t end   = std::min(offsets[r] + (sizes[r] + extra + dst->nb[2] - 1)/dst->nb[2]*dst->nb[2], span);
        if (begin < end) {
            ggml_backend_meta_unit_major_to_rows(backend, dst, (const char *) base + begin, begin, end - begin);
            done = end;
        }
    }
    ctx->stage_pending.push_back(slot_id);
    return true;
}

// Mark every gather queued so far, for fill_slots to wait on before it reads the residency; a fill on the staging
//   streams also orders them after it, before it reads the pools. Only the first fill after new gathers records the
//   event, on compute streams that then also hold whatever part of the current ubatch is queued; decode pays nothing
//   and a prefill waits once. False when the devices have no events.
static bool ggml_backend_meta_fill_after_gathers(ggml_backend_t backend) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    const size_t n_dev = ggml_backend_meta_n_backends(backend);
    if (ctx->fill_after.empty()) {
        for (size_t j = 0; j < n_dev; j++) {
            ggml_backend_event_t ev = ggml_backend_event_new(ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, j)));
            if (ev == nullptr) {
                for (ggml_backend_event_t e : ctx->fill_after) {
                    ggml_backend_event_free(e);
                }
                ctx->fill_after.clear();
                return false;
            }
            ctx->fill_after.push_back(ev);
        }
    }
    const uint64_t gen = g_meta_gather_gen.load();
    if (ctx->fill_after_gen != gen) {
        // after a full synchronize the event recorded last (or never) has completed and orders nothing that is still queued
        for (size_t j = 0; !(gen == ctx->synced_gen && ggml_backend_meta_fill_sync_epoch_on()) && j < n_dev; j++) {
            ggml_backend_event_record(ctx->fill_after[j], ggml_backend_meta_simple_backend(backend, j));
        }
        ctx->fill_after_gen = gen;
    }
    for (size_t j = 0; ggml_backend_meta_expert_cache_fill_on_staging() && j < n_dev; j++) {
        ggml_backend_event_wait(ctx->stage_backends[j], ctx->fill_after[j]);
    }
    return true;
}

// The residency a fill copies by: which experts the pools hold, read once after new gathers, when the host has
//   waited for them to run. No gather runs during a wide ubatch, so it holds for every fill until the next decode.
//   Every device assigns the same slots, so one device's copy is enough. Call after fill_after_gathers.
//   A warm changes the pools of its weight during a prompt: the fill follows the last one on the device (the compute
//   stream orders it, a staging stream waits for it) and reads the slots again (by then long done, it was one ubatch ago).
static bool ggml_backend_meta_fill_slots(ggml_backend_t backend, ggml_backend_meta_gathered_weight * gw, int64_t n_expert) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    if (gw->warm_seq != 0 && ggml_backend_meta_expert_cache_fill_on_staging()) {
        for (size_t j = 0; j < gw->warm_done.size() && j < ctx->stage_backends.size(); j++) {
            if (gw->warm_done[j] != nullptr) {
                ggml_backend_event_wait(ctx->stage_backends[j], gw->warm_done[j]);
            }
        }
    }
    if (gw->slots_gen == ctx->fill_after_gen && gw->slots_warm_seq == gw->warm_seq && (int64_t) gw->slots.size() == n_expert) {
        return true;
    }
    size_t j0 = 0;
    while (j0 < gw->caches.size() && gw->caches[j0] == nullptr) {
        j0++;
    }
    if (j0 == gw->caches.size() || j0 >= ctx->fill_after.size()) {
        return false;
    }
    ggml_backend_event_synchronize(ctx->fill_after[j0]);
    if (gw->warm_seq != 0 && j0 < gw->warm_done.size() && gw->warm_done[j0] != nullptr) {
        ggml_backend_event_synchronize(gw->warm_done[j0]);
    }
    gw->slots.resize(n_expert);
    if (!gw->cache_read_slots(gw->caches[j0], gw->slots.data())) {
        return false;
    }
    gw->slots_gen      = ctx->fill_after_gen;
    gw->slots_warm_seq = gw->warm_seq;
    return true;
}

// Move an offloaded weight into a rotating staging slot on the staging stream, so that the transfer runs
// while the compute stream works through what is already queued.
static bool ggml_backend_meta_stage_weight(ggml_backend_t backend, ggml_tensor * dst, const ggml_tensor * src) {
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    const size_t n_dev = ggml_backend_meta_n_backends(backend);
    const void * data = src->data;
    const size_t size = ggml_nbytes(src);

    // the buffer type decides the real size: CUDA pads quantized rows and MMQ reads into that padding
    size_t need = 0;
    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
        need = std::max(need, ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(simple_backend),
            ggml_backend_meta_buffer_simple_tensor(dst, j)));
    }
    if (need == 0 || ggml_backend_meta_expert_lend_blocks_staging(ctx) || !ggml_backend_meta_stage_ensure(backend, need)) {
        ggml_backend_meta_stage_restore(backend, dst);
        return false;
    }

    const int n_slots = (int) ctx->stage_slots.size();
    int slot_id = -1;
    for (int i = 0; i < n_slots && slot_id < 0; i++) {
        const int cand = (ctx->stage_next + i) % n_slots;
        if (std::find(ctx->stage_pending.begin(), ctx->stage_pending.end(), cand) == ctx->stage_pending.end()) {
            slot_id = cand;
        }
    }
    if (slot_id < 0) {
        // no slot free: restore dst's own pointers first, or the caller's unstaged copy below writes
        // into whichever slot this tensor last used
        ggml_backend_meta_stage_report_starved(n_slots);
        ggml_backend_meta_stage_restore(backend, dst);
        return false;
    }
    ctx->stage_next = (slot_id + 1) % n_slots;
    if (ggml_backend_meta_stage_trace_budget()) {
        GGML_LOG_INFO("stage: WHOLE  %-30s slot %d  pending %zu\n",
            dst->name, slot_id, ctx->stage_pending.size());
    }

    auto & slot = ctx->stage_slots[slot_id];
    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_event_wait(ctx->stage_backends[j], slot.release[j]);
        ggml_backend_meta_buffer_simple_tensor(dst, j)->data = ggml_backend_buffer_get_base(slot.bufs[j].get());
    }

    // A pooled weight staged whole can also warm its pools: the MUL_MAT_ID that reads this copy brings the experts the
    //   ubatch routes to most into them, so the decode after a prompt does not start from whatever the pools held before
    ggml_backend_meta_gathered_weight * gw_warm = ggml_backend_meta_warm_source(backend, src, dst);
    ggml_backend_meta_stage_tag(backend, dst, gw_warm);
    if (gw_warm != nullptr) {
        ctx->warm_pending.push_back(gw_warm);
    }

    ggml_backend_meta_gathered_weight * gw      = ggml_backend_meta_fill_source(backend, src, dst);
    ggml_backend_meta_gathered_weight * gw_fill = nullptr; // copy the resident experts from these pools
    if (gw != nullptr && ggml_backend_meta_fill_after_gathers(backend) && ggml_backend_meta_fill_slots(backend, gw, src->ne[2])) {
        // the experts the pools do not hold come from host memory, in runs of consecutive ids
        const size_t  expert_size  = src->nb[2];
        const int64_t n_expert     = src->ne[2];
        int64_t       n_resident   = 0;
        for (int64_t e0 = 0; e0 < n_expert; ) {
            if (gw->slots[e0] >= 0) {
                n_resident++;
                e0++;
                continue;
            }
            int64_t e1 = e0 + 1;
            while (e1 < n_expert && gw->slots[e1] < 0) {
                e1++;
            }
            ggml_backend_meta_set_tensor_async_impl(backend, dst, (const char *) data + e0*expert_size, e0*expert_size,
                (e1 - e0)*expert_size, &ctx->stage_backends);
            e0 = e1;
        }
        // and the others from the pools, on the compute streams once they have waited for the staging below
        if (n_resident > 0) {
            gw_fill = gw;
        }
        static bool reported = false;
        if (!reported) {
            reported = true;
            GGML_LOG_INFO("%s: wide ubatch: %s staged with %lld of %lld experts from its pools\n", __func__, src->name,
                (long long) n_resident, (long long) n_expert);
        }
    } else {
        ggml_backend_meta_set_tensor_async_impl(backend, dst, data, 0, size, &ctx->stage_backends);
    }

    // the pool copy: on the staging stream before the ready event, or on the compute stream after it waited for it
    //   (see ggml_backend_meta_expert_cache_fill_on_staging)
    const bool fill_staging = ggml_backend_meta_expert_cache_fill_on_staging();
    auto fill = [&](size_t j, ggml_backend_t on) {
        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (ggml_nbytes(simple_tensor) == 0) {
            return;
        }
        const bool ok = gw_fill->cache_fill(on, gw_fill->caches[j], gw_fill->pool_tensors[j]->data, simple_tensor->data);
        GGML_ASSERT(ok && "the staging slot is not aligned for the expert cache fill");
    };
    for (size_t j = 0; j < n_dev; j++) {
        if (gw_fill != nullptr && fill_staging) {
            fill(j, ctx->stage_backends[j]);
        }
        ggml_backend_event_record(slot.ready[j], ctx->stage_backends[j]);
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), slot.ready[j]);
        if (gw_fill != nullptr && !fill_staging) {
            fill(j, ggml_backend_meta_simple_backend(backend, j));
        }
    }
    ggml_backend_meta_unit_major_to_rows(backend, dst, data, 0, size);
    ctx->stage_pending.push_back(slot_id);
    return true;
}

static bool ggml_backend_meta_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
        const ggml_tensor * src, ggml_tensor * dst) {
    // A copy between two tensors of one of the devices, e.g. a state snapshot of that device's part of a split
    // tensor, goes behind the work queued on the device's stream.
    if (backend_src == backend_dst && src->buffer != nullptr && dst->buffer != nullptr &&
            !ggml_backend_buffer_is_meta(src->buffer) && !ggml_backend_buffer_is_meta(dst->buffer)) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src->buffer));
        if (dev != ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst->buffer))) {
            return false;
        }
        for (size_t j = 0; j < ggml_backend_meta_n_backends(backend_dst); j++) {
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend_dst, j);
            if (ggml_backend_get_device(simple_backend) == dev) {
                ggml_backend_tensor_copy_async(simple_backend, simple_backend, src, dst);
                return true;
            }
        }
        return false;
    }
    // Only host -> meta, which is how ggml_backend_sched moves offloaded weights into the split.
    // The point is the fan-out below: it leaves one async copy per device in flight, so every link runs at
    // the same time. The buffer set_tensor path syncs after each device instead, which uses one link at a time.
    if (!ggml_backend_buffer_is_host(src->buffer) || !ggml_backend_buffer_is_meta(dst->buffer)) {
        return false;
    }
    // Only weights. Everything else copied into a split lives for a different span than the staging
    // slots assume, and a graph input handed a rotating slot is read after the slot moves on.
    if (ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    const ggml_backend_meta_ss split_state = ggml_backend_meta_get_split_state(dst, /*assume_sync =*/ false);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        return false;
    }
    // the async fan-out only knows the plain axis splits and mirroring; anything else (a PARTIAL tensor
    // needs its value divided over the devices) has to go through the synchronous buffer path
    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2:
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            break;
        default:
            return false;
    }
    if (!ggml_backend_meta_stage_weight(backend_dst, dst, src)) {
        ggml_backend_meta_set_tensor_async(backend_dst, dst, src->data, 0, ggml_nbytes(src));
    }
    return true;
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const int64_t t_start_us = ggml_backend_meta_stats::enabled() ? ggml_time_us() : 0;
    const uint64_t gather_gen = g_meta_gather_gen.load();
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    backend_ctx->synced_gen = gather_gen;
    backend_ctx->tmp_bufs_retired.clear();
    if (ggml_backend_meta_stats::enabled()) {
        backend_ctx->stats.t_sync_us += ggml_time_us() - t_start_us;
    }
    // the host is about to build the next graph; GGML_META_NO_PREWAKE=1 leaves the workers parked
    static const bool no_prewake = getenv("GGML_META_NO_PREWAKE") != nullptr;
    if (backend_ctx->lpool && !no_prewake) {
        backend_ctx->lpool->nudge();
    }
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    // a graph in the main compute buffer while the expert cache owns it would overwrite cached experts
    if (ggml_backend_meta_arena().given && cgraph->n_nodes > 0) {
        for (const ggml_tensor * node : { cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1] }) {
            const ggml_backend_buffer_t buf = node->view_src != nullptr ? node->view_src->buffer : node->buffer;
            if (buf != nullptr && ggml_backend_buffer_is_meta(buf) && ((const ggml_backend_meta_buffer_context *) buf->context)->lend) {
                GGML_ABORT("a graph of the main scheduler ran while its compute buffer was lent to the expert cache "
                    "(ggml_backend_meta_expert_lend_take was not called)");
            }
        }
    }

    // Reuse the decomposition built for this graph if there is one. ggml_backend_sched hands the same
    // few split graphs round-robin, so a single cached slot missed on every call - keep one per graph.
    // Depends on stable uids from ggml_backend_sched_split_graph; a fresh uid per eval defeats it.
    ggml_backend_meta_context::decomposition * D = nullptr;
    // an entry of this uid whose mirrors moved on: the generations only grow, so it can never match again
    ggml_backend_meta_context::decomposition * D_stale = nullptr;
    if (cgraph->uid != 0) {
        for (auto & d : backend_ctx->decs) {
            if (d->uid != cgraph->uid) {
                continue;
            }
            bool mirrors_ok  = true;
            bool views_moved = false;
            for (size_t k = 0; k < d->used_bufs.size(); k++) {
                const auto & ub = d->used_bufs[k];
                if (ub.first->mirror_gen != ub.second) {
                    mirrors_ok = false;
                    break;
                }
                views_moved = views_moved || ub.first->view_clock != d->used_view_clocks[k];
            }
            if (mirrors_ok && views_moved) {
                for (const auto & uv : d->used_views) {
                    if (*uv.first != uv.second) {
                        mirrors_ok = false;
                        break;
                    }
                }
                if (mirrors_ok) {
                    for (size_t k = 0; k < d->used_bufs.size(); k++) {
                        d->used_view_clocks[k] = d->used_bufs[k].first->view_clock;
                    }
                }
            }
            if (mirrors_ok) {
                D = d.get();
                break;
            }
            D_stale = d.get();
        }
    }
    const bool needs_rebuild = D == nullptr;
    if (needs_rebuild) {
        // The pool has to cover the whole working set or LRU misses every time: ggml_backend_sched
        // hands the splits round-robin, so a pool smaller than the split count thrashes and gives up
        // the entire benefit silently. There are roughly 3 splits per offloaded MoE layer - 7 at
        // -ncmoe 2, ~37 at -ncmoe 12, ~130 at -ncmoe 43 - so size for the largest, not the common
        // case. Entries are created on demand and sized to their own graph, so a high ceiling costs
        // nothing when it is not reached.
        static const size_t n_max = [] {
            const char * env = getenv("GGML_META_DEC_CACHE");
            return (size_t) (env ? std::max(1, atoi(env)) : 256);
        }();
        D = D_stale;
        for (size_t k = 0; D == nullptr && k < backend_ctx->decs.size(); k++) {
            if (backend_ctx->decs[k]->uid == 0) { D = backend_ctx->decs[k].get(); }
        }
        if (D == nullptr && backend_ctx->decs.size() < n_max) {
            backend_ctx->decs.emplace_back(new ggml_backend_meta_context::decomposition());
            D = backend_ctx->decs.back().get();
        }
        if (D == nullptr) {
            auto it = std::min_element(backend_ctx->decs.begin(), backend_ctx->decs.end(),
                [](const std::unique_ptr<ggml_backend_meta_context::decomposition> & a,
                   const std::unique_ptr<ggml_backend_meta_context::decomposition> & b) { return a->used < b->used; });
            D = it->get();
            static bool evict_reported = false;
            if (!evict_reported) {
                evict_reported = true;
                GGML_LOG_INFO("%s: decomposition cache is full at %zu entries and evicting; a graph "
                    "with more splits than that will miss every time - raise GGML_META_DEC_CACHE.\n",
                    __func__, n_max);
            }
        }
        D->uid = 0; // invalid until the rebuild below completes

        // the scheduler copies every other host weight into the split, so one read in place is gathered
        D->gathers = false;
        D->reshape_epoch = g_meta_reshape_epoch.load();
        // the per-device MUL_MAT_IDs were bound to the pools when the graph was allocated, before this
        D->gather_bind_gen = g_meta_gather_bind_gen.load();
        D->session_ar_ok.clear();
        for (int i = 0; i < cgraph->n_nodes && !D->gathers; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            D->gathers = node->op == GGML_OP_MUL_MAT_ID && node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
                !ggml_backend_buffer_is_meta(node->src[0]->buffer);
        }
    }
    D->used = ++backend_ctx->dec_clock;
    backend_ctx->cur = D;

    // graph_compute has multiple exit points, so accumulate the enqueue time from a scope guard
    struct enqueue_timer {
        ggml_backend_meta_stats & stats;
        int64_t t_start_us;

        ~enqueue_timer() {
            if (ggml_backend_meta_stats::enabled()) {
                stats.t_enqueue_us += ggml_time_us() - t_start_us;
            }
        }
    } timer_enqueue = {backend_ctx->stats, ggml_backend_meta_stats::enabled() ? ggml_time_us() : 0};

    D->graphs.resize(n_backends);

    if (ggml_backend_meta_stats::enabled()) {
        // report for the previous calls, by now their sync time has been accounted for as well
        if (backend_ctx->stats.n_compute >= ggml_backend_meta_stats::interval()) {
            size_t dec_bytes = 0;
            for (const auto & d : backend_ctx->decs) {
                dec_bytes += (d->ctx ? ggml_get_mem_size(d->ctx.get()) : 0) + (d->ctx_main ? ggml_get_mem_size(d->ctx_main.get()) : 0);
            }
            backend_ctx->stats.report(backend_ctx->name.c_str(), backend_ctx->decs.size(), dec_bytes);
        }
        backend_ctx->stats.n_compute++;
        backend_ctx->stats.n_rebuild += needs_rebuild;
    }

    // sizing is per decomposition now: a recycled entry can be smaller than this graph needs even
    // when the backend has already seen a bigger graph
    if (cgraph->n_nodes > D->sized_nnodes) {
        assert(needs_rebuild);
        for (size_t j = 0; j < n_backends; j++) {
            D->graphs[j].nodes.resize(cgraph->n_nodes);
            D->graphs[j].cgraphs.resize(cgraph->n_nodes);
        }
        D->sized_nnodes = cgraph->n_nodes;
        backend_ctx->max_nnodes = std::max(backend_ctx->max_nnodes, cgraph->n_nodes);
    }

    const int64_t t_rebuild_start_us = ggml_backend_meta_stats::enabled() && needs_rebuild ? ggml_time_us() : 0;

    if (needs_rebuild) {
        // the splits of a new graph, asked for without sync now: check them like its allocation did (same epoch)
        struct split_cache_scope {
            split_cache_scope()  { ggml_backend_meta_ss_checking++; }
            ~split_cache_scope() { ggml_backend_meta_ss_checking--; }
        } split_cache_guard;
        std::set<ggml_backend_buffer_t> used_buffers;
        ggml_backend_buffer_t buf_last[2] = {nullptr, nullptr}; // most tensors are in one of two buffers
        auto use_buffer = [&](ggml_backend_buffer_t buf) {
            if (buf == buf_last[0] || buf == buf_last[1]) {
                return;
            }
            if (ggml_backend_buffer_is_meta(buf)) {
                used_buffers.emplace(buf);
            }
            buf_last[1] = buf_last[0];
            buf_last[0] = buf;
        };
        for (int i = 0; i < cgraph->n_leafs; i++) {
            use_buffer(cgraph->leafs[i]->buffer);
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            use_buffer(node->buffer);
            // The sources also need to be considered: the scheduler can allocate views of them that are not nodes of this graph,
            //     e.g. the alloc_dep nodes for the weights, which would otherwise never be freed.
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * src = node->src[j];
                if (src != nullptr) {
                    use_buffer(src->buffer);
                }
            }
        }
        D->used_bufs.clear();
        for (ggml_backend_buffer_t buf : used_buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            D->used_bufs.emplace_back(buf_ctx, 0);
            buf_ctx->stc_compute_index_next = buf_ctx->stc_compute_index ^ 1;
            buf_ctx->stc_compute[buf_ctx->stc_compute_index_next].reset();
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;

        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];
            if (ggml_backend_meta_view_src_is_host(node)) {
                // Views of host-resident data end up in this graph even though the meta backend has
                //   nothing to do with them (s_copy_main, and the reshape of an embedding lookup that
                //   was scheduled on the CPU). They carry no computation, so pass them through as they
                //   are - asking for their per-device tensors would crash, they have none.
                for (size_t j = 0; j < n_backends; j++) {
                    D->graphs[j].nodes[i] = node;
                }
                continue;
            }
            const ggml_backend_meta_simple_tensors * simple = ggml_backend_meta_buffer_simple_tensors(node);
            GGML_ASSERT(simple != nullptr && simple->size() >= n_backends);
            for (size_t j = 0; j < n_backends; j++) {
                D->graphs[j].nodes[i] = (*simple)[j];
                GGML_ASSERT(D->graphs[j].nodes[i]);
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (!ggml_backend_meta_has_split_state(next) ||
                                ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (!ggml_backend_meta_has_split_state(next->src[s]) ||
                                    ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (next->op == GGML_OP_MUL && next->src[0] == node &&
                                ggml_backend_meta_has_split_state(next->src[1]) &&
                                ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_has_split_state(next->src[1]) && ggml_backend_meta_has_split_state(next->src[2]) &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                // the partial sums have one reader each; the full sum is all-reduced before any of its readers runs, so it
                //   may have more (Inkling 2: its short convolution and the residual add of it)
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] ||
                            (n_used > 2 && ggml_node_get_use_count(cgraph, id+1) != 1)) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] ||
                            (k < n_used - 3 && ggml_node_get_use_count(cgraph, id+1) != 1)) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // W*AllReduce(a) == AllReduce(W*a) for a MIRRORED W, e.g. the projection of latent experts back to n_embd
            auto is_mirrored_projection = [&](const int id, const ggml_tensor * node) -> bool {
                const ggml_tensor * proj = cgraph->nodes[id];
                return proj->op == GGML_OP_MUL_MAT && proj->src[1] == node && proj->src[0] != node &&
                    ggml_backend_meta_has_split_state(proj->src[0]) &&
                    ggml_backend_meta_get_split_state(proj->src[0], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                    ggml_node_get_use_count(cgraph, id) == 1;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            // The first branch may have a projection before the sum. It is only delayed past it to share the AllReduce of the
            //   second branch: on its own, the AllReduce of the narrower input is the cheaper one.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];
                bool projected = false;

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (!projected && is_mirrored_projection(id, node)) {
                        node      = next;
                        projected = true;
                        continue;
                    }
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_meta_view_src_is_host(next)) {
                        continue;
                    }
                    if (!ggml_backend_meta_has_split_state(next) ||
                            ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = D->graphs[j].nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = D->graphs[j].nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            D->subgraph_comm.assign(cgraph->n_nodes, ggml_backend_meta_context::SUBGRAPH_COMM_NONE);

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (ggml_backend_meta_view_src_is_host(node)) {
                    continue; // see the matching skip where the per-device node lists are built
                }
                const ggml_backend_meta_ss split_state = ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                const bool needs_gather = ggml_backend_meta_mirrored_needs_gather(node);
                const bool new_subgraph = i + 1 == cgraph->n_nodes || needs_gather ||
                    split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL;
                if (!new_subgraph) {
                    continue;
                }

                // the gather reads the last node's src, so it must not be delayed past that node
                const int i_delayed = needs_gather ? i : get_i_delayed(i);

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the dependent nodes until that point also need to have their compute flag disabled,
                //     while unrelated nodes skipped over by get_i_delayed must keep their compute flag intact.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        auto & graph_j = D->graphs[j];
                        if ((graph_j.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            std::set<const ggml_tensor *> disabled;
                            disabled.insert(graph_j.nodes[i]);
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                ggml_tensor * node_ii = graph_j.nodes[ii];
                                if ((node_ii->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                    disabled.insert(node_ii);
                                    continue;
                                }
                                bool depends = node_ii->view_src != nullptr && disabled.count(node_ii->view_src);
                                for (int s = 0; !depends && s < GGML_MAX_SRC; s++) {
                                    if (node_ii->src[s] != nullptr && disabled.count(node_ii->src[s])) {
                                        depends = true;
                                    }
                                }
                                if (depends) {
                                    node_ii->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                                    disabled.insert(node_ii);
                                }
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    D->graphs[j].cgraphs[n_subgraphs].offset = i_start;
                }
                D->subgraph_comm[n_subgraphs] = needs_gather
                    ? ggml_backend_meta_context::SUBGRAPH_COMM_ALLGATHER
                    : ggml_backend_meta_context::SUBGRAPH_COMM_ALLREDUCE;
                n_subgraphs++;
                i_start = i + 1;
            }
            // The communication for a subgraph happens after its last node, and the last subgraph is the one
            //   that needs none - see the loop in ggml_backend_meta_graph_compute. Nodes skipped above (views
            //   of host leaves) can trail the final boundary, which would both append them to the subgraph the
            //   boundary belongs to (so the all-gather would target the wrong node) and make that subgraph the
            //   last one (so its all-reduce would be dropped). Give the trailing nodes a subgraph of their own.
            if (i_start < cgraph->n_nodes) {
                for (size_t j = 0; j < n_backends; j++) {
                    D->graphs[j].cgraphs[n_subgraphs].offset = i_start;
                }
                D->subgraph_comm[n_subgraphs] = ggml_backend_meta_context::SUBGRAPH_COMM_NONE;
                n_subgraphs++;
                i_start = cgraph->n_nodes;
            }
            if (i_start != cgraph->n_nodes) {
                GGML_ABORT("subgraph partitioning ended at node %d of %d", i_start, cgraph->n_nodes);
            }
        }

        backend_ctx->uid         = cgraph->uid;
        D->uid         = cgraph->uid;
        // only now that every mirror exists is the generation the one this entry matches
        D->used_view_clocks.clear();
        for (auto & ub : D->used_bufs) {
            ub.second = ub.first->mirror_gen;
            D->used_view_clocks.push_back(ub.first->view_clock);
        }
        D->used_views.clear();
        for (int pass = 0; pass < 2; pass++) {
            ggml_tensor ** ts = pass == 0 ? cgraph->leafs   : cgraph->nodes;
            const int      n  = pass == 0 ? cgraph->n_leafs : cgraph->n_nodes;
            for (int i = 0; i < n; i++) {
                const ggml_tensor * t = ts[i];
                if (t->view_src == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
                    continue;
                }
                const ggml_backend_meta_buffer_context * buf_ctx = (const ggml_backend_meta_buffer_context *) t->buffer->context;
                const auto it = buf_ctx->view_gens.find(t);
                if (it != buf_ctx->view_gens.end()) {
                    D->used_views.emplace_back(&it->second, it->second);
                }
            }
        }
        D->n_subgraphs = n_subgraphs;

        // the scratch grows when the generic all-reduce first needs it (set_tmp_data), a backend all-reduce never does:
        //   regrowing it here freed the old one first, which waited for the devices (26-47 ms idle at a longer ubatch)
        backend_ctx->max_tmp_size = std::max(backend_ctx->max_tmp_size, max_tmp_size);

        // A graph per subgraph and device, sized for that subgraph and made again by every rebuild. Sized for the whole
        //   graph (any partition then fits), an entry took n_backends*n_subgraphs*overhead(n_nodes), ~68 MiB for
        //   gemma-4-31B (2461 nodes, 122 subgraphs): faulted in on every new graph shape, kept until LRU eviction.
        {
            auto subgraph_n_nodes = [&](size_t i) -> size_t {
                const size_t i_stop = i + 1 < n_subgraphs ? D->graphs[0].cgraphs[i + 1].offset : cgraph->n_nodes;
                return i_stop - D->graphs[0].cgraphs[i].offset;
            };
            size_t mem_main = 0;
            for (size_t i = 0; i < n_subgraphs; i++) {
                mem_main += ggml_graph_overhead_custom(subgraph_n_nodes(i), /*grads =*/ false);
            }
            mem_main *= n_backends;
            if (!D->ctx_main || ggml_get_mem_size(D->ctx_main.get()) < mem_main) {
                const ggml_init_params params = {
                    /*.mem_size   =*/ mem_main,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                D->ctx_main.reset(ggml_init(params));
            } else {
                ggml_reset(D->ctx_main.get());
            }
            for (size_t j = 0; j < n_backends; j++) {
                for (size_t i = 0; i < std::max(n_subgraphs, D->sized_subgraphs); i++) {
                    D->graphs[j].cgraphs[i].cgraph_main = i < n_subgraphs ?
                        ggml_new_graph_custom(D->ctx_main.get(), subgraph_n_nodes(i), /*grads =*/ false) : nullptr;
                }
            }
        }

        if (n_subgraphs > D->sized_subgraphs) {
            D->sized_subgraphs = n_subgraphs;
            backend_ctx->max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*D->sized_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*D->sized_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            D->ctx.reset(ggml_init(params));
            D->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*D->sized_subgraphs);
            for (size_t k = 0; k < D->cgraphs_aux.size(); k++) {
                D->cgraphs_aux[k] = ggml_new_graph_custom(D->ctx.get(), 1, cgraph->grads);
            }
            D->nodes_aux.resize(n_backends*n_nodes_per_device*D->sized_subgraphs);
            for (size_t k = 0; k < D->nodes_aux.size(); k++) {
                D->nodes_aux[k] = ggml_new_tensor_1d(D->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        std::vector<int32_t> use_counts(cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            use_counts[i] = cgraph->use_counts[ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i])];
        }
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = D->graphs[j].cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = D->graphs[j].cgraphs[i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? D->graphs[j].cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = D->graphs[j].nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = use_counts[i_node];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
    }

    if (ggml_backend_meta_stats::enabled()) {
        if (needs_rebuild) {
            backend_ctx->stats.t_rebuild_us += ggml_time_us() - t_rebuild_start_us;
        }
        backend_ctx->stats.last_n_nodes     = cgraph->n_nodes;
        backend_ctx->stats.last_n_subgraphs = D->n_subgraphs;
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = D->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            if (buf_ptr) {
                backend_ctx->tmp_bufs_retired.push_back(std::move(buf_ptr));
            }
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = D->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = D->graphs[j].cgraphs[i].cgraph_main->nodes[D->graphs[j].cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];
            auto & bgj_src = D->graphs[j_src];
            auto & bgj_dst = D->graphs[j_dst];

            ggml_tensor * node_src = bgj_src.cgraphs[i].cgraph_main->nodes[bgj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bgj_dst.cgraphs[i].cgraph_main->nodes[bgj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];
            auto & bgj_src = D->graphs[j - 2*offset_j_max];
            auto & bgj_dst = D->graphs[j];

            ggml_tensor * node_src = bgj_src.cgraphs[i].cgraph_main->nodes[bgj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bgj_dst.cgraphs[i].cgraph_main->nodes[bgj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };


    // the last node of the subgraph is split along dim 0 and its data is needed in full on every device
    auto get_allgather_nodes = [&](size_t i, std::vector<ggml_tensor *> & srcs, std::vector<ggml_tensor *> & dsts) {
        srcs.resize(n_backends);
        dsts.resize(n_backends);
        for (size_t j = 0; j < n_backends; j++) {
            ggml_cgraph * cgraph_ij = D->graphs[j].cgraphs[i].cgraph_main;
            dsts[j] = cgraph_ij->nodes[cgraph_ij->n_nodes - 1];
            srcs[j] = dsts[j]->src[0];
            GGML_ASSERT(srcs[j] != nullptr);
            GGML_ASSERT(ggml_is_contiguous(srcs[j]) && ggml_is_contiguous(dsts[j]));
            GGML_ASSERT(ggml_nrows(srcs[j]) == ggml_nrows(dsts[0]));
        }
    };

    // Preferentially use a backend-specific allgather_tensor (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allgather_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_tensor *> srcs, dsts;
        get_allgather_nodes(i, srcs, dsts);

        // describe one contiguous row segment of t, so that both sides of the copy have the same layout
        auto make_chunk = [](const ggml_tensor * t, size_t offset, int64_t ne0) -> ggml_tensor {
            ggml_tensor chunk = *t;
            chunk.op = GGML_OP_NONE;
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                chunk.src[k] = nullptr;
            }
            chunk.view_src  = nullptr;
            chunk.view_offs = 0;
            chunk.data      = (char *) t->data + offset;
            for (int k = 0; k < GGML_MAX_DIMS; k++) {
                chunk.ne[k] = k == 0 ? ne0 : 1;
                chunk.nb[k] = k == 0 ? t->nb[0] : ne0*t->nb[0];
            }
            return chunk;
        };

        std::vector<int64_t> offset(n_backends + 1, 0);
        for (size_t s = 0; s < n_backends; s++) {
            offset[s + 1] = offset[s] + srcs[s]->ne[0];
        }
        GGML_ASSERT(offset[n_backends] == dsts[0]->ne[0]);

        const int64_t n_rows = ggml_nrows(dsts[0]);

        // ggml_backend_tensor_copy_async runs each copy on the src stream and only makes the dst stream wait
        //   for it afterwards. Nothing stops the copy from landing while the dst device is still executing
        //   earlier nodes whose memory the gather output aliases, and a late write there garbles the gathered
        //   rows (seen as an illegal set_rows on the lightning indexer's top-k lists). So every src stream
        //   first waits until every dst stream has drained what it has queued up to here.
        if (backend_ctx->gather_events.empty()) {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend_ctx->backend_configs[j].backend);
                backend_ctx->gather_events.push_back(ggml_backend_event_new(dev));
            }
        }
        bool have_events = true;
        for (ggml_backend_event_t ev : backend_ctx->gather_events) {
            have_events = have_events && ev != nullptr;
        }
        if (have_events) {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_event_record(backend_ctx->gather_events[j], backend_ctx->backend_configs[j].backend);
            }
            for (size_t s = 0; s < n_backends; s++) {
                for (size_t j = 0; j < n_backends; j++) {
                    if (j != s) {
                        ggml_backend_event_wait(backend_ctx->backend_configs[s].backend, backend_ctx->gather_events[j]);
                    }
                }
            }
        } else {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
            }
        }

        for (size_t s = 0; s < n_backends; s++) {
            if (srcs[s]->ne[0] == 0) {
                continue;
            }
            for (size_t j = 0; j < n_backends; j++) {
                for (int64_t r = 0; r < n_rows; r++) {
                    ggml_tensor chunk_src = make_chunk(srcs[s], r*srcs[s]->nb[1], srcs[s]->ne[0]);
                    ggml_tensor chunk_dst = make_chunk(dsts[j], r*dsts[j]->nb[1] + offset[s]*dsts[j]->nb[0], srcs[s]->ne[0]);
                    ggml_backend_tensor_copy_async(backend_ctx->backend_configs[s].backend,
                        backend_ctx->backend_configs[j].backend, &chunk_src, &chunk_dst);
                }
            }
        }

        return GGML_STATUS_SUCCESS;
    };

    const bool stats_enabled = ggml_backend_meta_stats::enabled();

    // start the launch workers on first use; GGML_META_SERIAL_LAUNCH=1 keeps the old serial path
    if (n_backends > 1 && !backend_ctx->lpool) {
        static const bool serial_launch = getenv("GGML_META_SERIAL_LAUNCH") != nullptr;
        if (!serial_launch) {
            backend_ctx->lpool.reset(new ggml_backend_meta_context::launch_pool());
            ggml_backend_meta_context::launch_pool * lpp = backend_ctx->lpool.get();
            for (size_t j = 1; j < n_backends; j++) {
                lpp->threads.emplace_back([backend_ctx, lpp, j]() {
                    uint64_t seen = 0;
                    while (true) {
                        lpp->wait(seen);
                        seen = lpp->epoch.load(std::memory_order_acquire);
                        if (lpp->stop.load(std::memory_order_acquire)) {
                            return;
                        }
                        // the epoch release/acquire publishes the task run() set before bumping it
                        (*lpp->task)(j);
                        lpp->done.fetch_add(1, std::memory_order_release);
                    }
                });
            }
        }
    }

    // A gather reads the pools its MUL_MAT_ID was bound to when the graph was allocated, and the per-token state of the
    //   cache (plan, remap, misses) lives in device memory, so a replay of the captured graph is exact until the pools
    //   change. Retiring the uids every token cost ~90 us of host time per Qwen3.8-Flash decode token in
    //   ggml_cuda_graph_update_required, with the GPUs idle. GGML_META_GATHER_KEEP_UIDS=0 retires them every token.
    static const bool gather_keep_uids = [] {
        const char * env = getenv("GGML_META_GATHER_KEEP_UIDS");
        return env == nullptr || atoi(env) != 0;
    }();
    const uint64_t reshape_epoch   = g_meta_reshape_epoch.load();
    const uint64_t gather_bind_gen = g_meta_gather_bind_gen.load();
    const bool     gathers_rebound = D->gathers && (!gather_keep_uids || D->gather_bind_gen != gather_bind_gen);
    if (!needs_rebuild && (gathers_rebound || !backend_ctx->stage_pending.empty() || !backend_ctx->expert_pools_pending.empty() ||
            D->reshape_epoch != reshape_epoch)) {
        // a reshape rewrote per-device tensors of this decomposition in place, ggml-cuda must look at them again
        D->reshape_epoch   = reshape_epoch;
        D->gather_bind_gen = gather_bind_gen;
        // The decomposition is reusable but its contents are not static: staged expert weights get
        // their per-device data pointer rebound to a different slot on every eval. ggml-cuda skips
        // ggml_cuda_graph_update_required - and so misses that - whenever a subgraph uid matches the
        // one it captured, which it now would, because the rebuild that used to mint a fresh uid per
        // eval is exactly what we are skipping. Retire the uids so it revalidates node properties.
        // Without staged weights, pools or rebound gathers nothing is rebound (the staging of
        // this eval is done by now), and the kept uids spare ggml-cuda comparing every node again.
        for (size_t j = 0; j < n_backends; j++) {
            for (size_t i = 0; i < D->n_subgraphs; i++) {
                ggml_cgraph * cgraph_ij = D->graphs[j].cgraphs[i].cgraph_main;
                if (cgraph_ij) {
                    cgraph_ij->uid = ggml_graph_next_uid();
                }
            }
        }
    }

    // Graph launches per device that hold its subgraphs and the all-reduces between them (ggml-cuda's sessions), when
    //   nothing else comes between them: no all-gather, nothing staged, and every all-reduce one the backend can
    //   capture. The all-reduce kernels synchronize the devices, so a device must not wait on the host for anything
    //   while a peer may wait on the GPU for an all-reduce it has not launched yet: a pool allocation can synchronize
    //   with the peers (3 GPUs hung that way, every device ran eagerly and the threads drifted ~50 all-reduces apart).
    //   So only replayed graphs go out without a barrier; a captured graph goes out with the round after its capture,
    //   and subgraphs that run eagerly get a round each, as below.
    // The session covers the subgraphs up to the first boundary that is not such an all-reduce (n_sess of them), and the
    //   loop after it does that boundary and the rest: a backend sampler gathers the logits, and the all-gather before
    //   it made every subgraph of a decode run eagerly - 92 graph launches and 90 eager all-reduce kernels a token on
    //   Goetia, ~0.4 ms of idle GPU between them.
    bool   session_done = false;
    size_t n_sess       = 0; // > 0: the first n_sess subgraphs ran in a session, without the communication after the last
    if (backend_ctx->session_plan != nullptr && backend_ctx->lpool && n_backends > 1 && D->n_subgraphs > 1 &&
            backend_ctx->stage_pending.empty() && backend_ctx->expert_pools_pending.empty()) {
        std::vector<ggml_tensor *> & ar_nodes = backend_ctx->session_ar_nodes;
        ar_nodes.resize((D->n_subgraphs - 1)*n_backends);
        // GGML_META_SESSION_AR_CACHE=0 asks the backend about every all-reduce on every eval, ~40 us a Qwen3.8-Flash token
        static const bool ar_cache = [] {
            const char * env = getenv("GGML_META_SESSION_AR_CACHE");
            return env == nullptr || atoi(env) != 0;
        }();
        if (!ar_cache || D->session_ar_ok.size() != D->n_subgraphs || D->session_ar_epoch != reshape_epoch) {
            D->session_ar_ok.assign(D->n_subgraphs, -1);
            D->session_ar_epoch = reshape_epoch;
        }
        bool   session_ok = true;
        size_t n_ok       = 0; // subgraphs a session can run
        for (size_t i = 0; i < D->n_subgraphs && session_ok; i++) {
            for (size_t j = 0; j < n_backends && session_ok; j++) {
                const ggml_cgraph * cgraph_ij = D->graphs[j].cgraphs[i].cgraph_main;
                session_ok = cgraph_ij != nullptr && cgraph_ij->n_nodes > 0;
                if (session_ok && i + 1 < D->n_subgraphs) {
                    ar_nodes[i*n_backends + j] = cgraph_ij->nodes[cgraph_ij->n_nodes - 1];
                }
            }
            if (!session_ok) {
                break;
            }
            n_ok = i + 1;
            if (i + 1 < D->n_subgraphs && D->subgraph_comm[i] == ggml_backend_meta_context::SUBGRAPH_COMM_ALLREDUCE &&
                    D->session_ar_ok[i] < 0) {
                D->session_ar_ok[i] = backend_ctx->session_allreduce_supported(backend_ctx->comm_ctx, &ar_nodes[i*n_backends]) ? 1 : 0;
            }
            if (i + 1 < D->n_subgraphs &&
                    !(D->subgraph_comm[i] == ggml_backend_meta_context::SUBGRAPH_COMM_ALLREDUCE && D->session_ar_ok[i] == 1)) {
                break; // the communication after subgraph i is for the loop below
            }
        }
        n_sess     = n_ok;
        session_ok = n_sess > 1;

        if (session_ok) {
            const int64_t t_launch_start_us = stats_enabled ? ggml_time_us() : 0;

            // a graph per 8 subgraphs: one graph for all was slower (its nodes start ~0.6 us apart instead of ~0.3);
            //   GGML_META_SESSION_CHUNK sets it
            static const size_t chunk = getenv("GGML_META_SESSION_CHUNK") ?
                (size_t) std::max(1, atoi(getenv("GGML_META_SESSION_CHUNK"))) : 8;
            // the GPUs wait for the plan and the launch of the first chunk only, so a smaller one starts them earlier:
            //   2 subgraphs keep the GPUs busy while the next chunk is planned (Ornith decode: ~35 us less idle between
            //   tokens than 8); GGML_META_SESSION_CHUNK0 sets it
            static const size_t chunk0 = getenv("GGML_META_SESSION_CHUNK0") ?
                (size_t) std::max(1, atoi(getenv("GGML_META_SESSION_CHUNK0"))) : std::min<size_t>(2, chunk);
            const size_t n_chunks = n_sess <= chunk0 ? 1 : 1 + (n_sess - chunk0 + chunk - 1) / chunk;
            // the first subgraph of chunk c, and the one after its last
            auto chunk_begin = [&](size_t c) { return std::min(n_sess, c == 0 ? (size_t) 0 : chunk0 + (c - 1)*chunk); };
            auto chunk_end   = [&](size_t c) { return std::min(n_sess, chunk0 + c*chunk); };
            std::vector<int> & modes = backend_ctx->session_modes;
            modes.resize(n_backends*n_chunks);

            auto plan = [&](size_t j, size_t c) {
                const size_t i0 = chunk_begin(c);
                const size_t i1 = chunk_end(c);
                modes[j*n_chunks + c] = backend_ctx->session_plan(backend_ctx->backend_configs[j].backend,
                    D->graphs[j].session_cgraphs.data() + i0, (int) (i1 - i0));
            };
            // the slowest mode of any device for all of them
            auto reduce = [&](size_t c) {
                for (size_t j = 1; j < n_backends; j++) {
                    modes[c] = std::min(modes[c], modes[j*n_chunks + c]);
                }
            };

            // the first chunk is planned alone and launched while the others are planned: the GPUs wait for one plan
            backend_ctx->lpool->run(n_backends, [&](size_t j) {
                std::vector<ggml_cgraph *> & cgraphs_j = D->graphs[j].session_cgraphs;
                cgraphs_j.resize(n_sess);
                for (size_t i = 0; i < n_sess; i++) {
                    cgraphs_j[i] = D->graphs[j].cgraphs[i].cgraph_main;
                }
                plan(j, 0);
            });
            reduce(0);
            const bool replay_0 = modes[0] == ggml_backend_meta_context::SESSION_REPLAY;
            // while every chunk so far replays, a chunk launches as soon as all devices planned it, so the GPUs wait for the
            //   plan of chunk 0 only (Qwen3.8-Flash: planning all first idled them ~0.28 ms a token); GGML_META_SESSION_NO_PIPELINE=1 off
            constexpr size_t max_chunks = 64;
            static const size_t max_pipelined = getenv("GGML_META_SESSION_NO_PIPELINE") ? 1 : max_chunks;
            std::array<std::atomic<int>, max_chunks> n_planned;
            for (size_t c = 0; c < std::min(n_chunks, max_pipelined); c++) {
                n_planned[c].store(0, std::memory_order_relaxed);
            }
            std::atomic<size_t> n_launched{replay_0 ? size_t(1) : size_t(0)};
            backend_ctx->lpool->run(n_backends, [&](size_t j) {
                ggml_backend_t backend_j = backend_ctx->backend_configs[j].backend;
                bool launching = replay_0;
                if (launching) {
                    backend_ctx->session_launch(backend_j, D->graphs[j].session_cgraphs.data(), 1);
                }
                for (size_t c = 1; c < n_chunks; c++) {
                    plan(j, c);
                    if (!launching) {
                        continue;
                    }
                    launching = c < max_pipelined;
                    if (launching) {
                        n_planned[c].fetch_add(1, std::memory_order_acq_rel);
                        for (int spin = 0; n_planned[c].load(std::memory_order_acquire) < (int) n_backends; ++spin) {
                            if (spin > 512) {
                                std::this_thread::yield();
                            }
                        }
                        for (size_t k = 0; k < n_backends; k++) {
                            launching = launching && modes[k*n_chunks + c] == ggml_backend_meta_context::SESSION_REPLAY;
                        }
                    }
                    if (launching) {
                        backend_ctx->session_launch(backend_j, D->graphs[j].session_cgraphs.data() + chunk_begin(c), 1);
                        if (j == 0) {
                            n_launched.store(c + 1, std::memory_order_relaxed);
                        }
                    }
                }
            });
            for (size_t c = 1; c < n_chunks; c++) {
                reduce(c);
            }

            ggml_status status[GGML_BACKEND_META_MAX_DEVICES];
            for (size_t j = 0; j < n_backends; j++) {
                status[j] = GGML_STATUS_SUCCESS;
            }
            // subgraph i of device j, and the all-reduce after it
            auto run_subgraph = [&](size_t j, size_t i) {
                ggml_backend_t backend_j = backend_ctx->backend_configs[j].backend;
                if (status[j] == GGML_STATUS_SUCCESS && i + 1 < n_sess && backend_ctx->session_allreduce_next != nullptr) {
                    backend_ctx->session_allreduce_next(backend_ctx->comm_ctx, &ar_nodes[i*n_backends], j);
                }
                if (status[j] == GGML_STATUS_SUCCESS) {
                    status[j] = ggml_backend_graph_compute_async(backend_j, D->graphs[j].session_cgraphs[i]);
                }
                if (status[j] == GGML_STATUS_SUCCESS && i + 1 < n_sess) {
                    backend_ctx->session_allreduce(backend_ctx->comm_ctx, &ar_nodes[i*n_backends], j);
                }
            };

            size_t c = n_launched.load(std::memory_order_relaxed);
            size_t c_launch = n_chunks; // a captured chunk to launch with the next round
            while (c < n_chunks || c_launch < n_chunks) {
                size_t c_end = c;
                while (c_end < n_chunks && modes[c_end] == ggml_backend_meta_context::SESSION_REPLAY) {
                    c_end++;
                }
                const int    next = c_end < n_chunks ? modes[c_end] : -1;
                const size_t i0   = chunk_begin(c_end);
                const size_t i1   = chunk_end(c_end);

                // launches, then a capture or the first eager subgraph
                backend_ctx->lpool->run(n_backends, [&](size_t j) {
                    ggml_backend_t backend_j  = backend_ctx->backend_configs[j].backend;
                    ggml_cgraph ** cgraphs_j  = D->graphs[j].session_cgraphs.data();
                    if (c_launch < n_chunks) {
                        backend_ctx->session_launch(backend_j, cgraphs_j + chunk_begin(c_launch), 1);
                    }
                    for (size_t cc = c; cc < c_end; cc++) {
                        backend_ctx->session_launch(backend_j, cgraphs_j + chunk_begin(cc), 1);
                    }
                    if (next < 0) {
                        return;
                    }
                    backend_ctx->session_begin(backend_j, cgraphs_j + i0, (int) (i1 - i0), next, i1 < n_sess ? cgraphs_j[i1] : nullptr);
                    const size_t i_end = next == ggml_backend_meta_context::SESSION_CAPTURE ? i1 : i0 + 1;
                    for (size_t i = i0; i < i_end; i++) {
                        run_subgraph(j, i);
                    }
                    if (i_end == i1) {
                        backend_ctx->session_end(backend_j);
                    }
                });
                c_launch = next == ggml_backend_meta_context::SESSION_CAPTURE ? c_end : n_chunks;

                if (next == ggml_backend_meta_context::SESSION_EAGER) {
                    for (size_t i = i0 + 1; i < i1; i++) {
                        backend_ctx->lpool->run(n_backends, [&](size_t j) {
                            run_subgraph(j, i);
                            if (i + 1 == i1) {
                                backend_ctx->session_end(backend_ctx->backend_configs[j].backend);
                            }
                        });
                    }
                }
                c = next < 0 ? n_chunks : c_end + 1;
            }

            if (stats_enabled) {
                backend_ctx->stats.t_launch_us += ggml_time_us() - t_launch_start_us;
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (status[j] != GGML_STATUS_SUCCESS) {
                    return status[j];
                }
            }
            // an all-gather after the last subgraph is left to the loop below as well
            session_done = n_sess == D->n_subgraphs &&
                D->subgraph_comm[D->n_subgraphs - 1] != ggml_backend_meta_context::SUBGRAPH_COMM_ALLGATHER;
        } else {
            n_sess = 0;
        }
    }

    for (size_t i = n_sess > 0 ? n_sess - 1 : 0; i < D->n_subgraphs && !session_done; i++) {
        const int64_t t_launch_start_us = stats_enabled ? ggml_time_us() : 0;

        // the last subgraph of a session ran in it, only the communication after it is left
        const bool computed = n_sess > 0 && i + 1 == n_sess;

        bool allreduce_done = false;
        if (backend_ctx->lpool) {
            // the allreduce after this subgraph goes out with the graph launches, one rank per thread,
            // instead of four kernel launches in a row from this thread once the round is over
            bool          ar_pending = false;
            ggml_tensor * ar_nodes[GGML_BACKEND_META_MAX_DEVICES];
            if (n_backends > 1 && i < D->n_subgraphs - 1 &&
                    D->subgraph_comm[i] != ggml_backend_meta_context::SUBGRAPH_COMM_ALLGATHER &&
                    backend_ctx->comm_ctx && backend_ctx->comm_allreduce_prepare) {
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_cgraph * cgraph_ij = D->graphs[j].cgraphs[i].cgraph_main;
                    ar_nodes[j] = cgraph_ij->nodes[cgraph_ij->n_nodes-1];
                }
                ar_pending = backend_ctx->comm_allreduce_prepare(backend_ctx->comm_ctx, ar_nodes);
            }

            ggml_status status[GGML_BACKEND_META_MAX_DEVICES];
            backend_ctx->lpool->run(n_backends, [&](size_t j) {
                auto & bcj = backend_ctx->backend_configs[j];
                status[j] = computed ? GGML_STATUS_SUCCESS :
                    ggml_backend_graph_compute_async(bcj.backend, D->graphs[j].cgraphs[i].cgraph_main);
                if (ar_pending && status[j] == GGML_STATUS_SUCCESS) {
                    backend_ctx->comm_allreduce_launch(backend_ctx->comm_ctx, ar_nodes, j);
                }
            });
            allreduce_done = ar_pending;

            for (size_t j = 0; j < n_backends; j++) {
                if (status[j] != GGML_STATUS_SUCCESS) {
                    return status[j];
                }
            }
        } else {
            for (size_t j = 0; j < n_backends && !computed; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, D->graphs[j].cgraphs[i].cgraph_main);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }

        const int64_t t_comm_start_us = stats_enabled ? ggml_time_us() : 0;
        if (stats_enabled) {
            backend_ctx->stats.t_launch_us += t_comm_start_us - t_launch_start_us;
        }

        // the subgraph body has several exits (continue / early return), so use a scope guard
        struct comm_timer {
            ggml_backend_meta_stats & stats;
            int64_t t_start_us;
            bool    enabled;

            ~comm_timer() {
                if (enabled) {
                    stats.t_comm_us += ggml_time_us() - t_start_us;
                }
            }
        } timer_comm = {backend_ctx->stats, t_comm_start_us, stats_enabled};

        if (n_backends > 1 && D->subgraph_comm[i] == ggml_backend_meta_context::SUBGRAPH_COMM_ALLGATHER) {
            bool backend_allgather_success = false;
            // GGML_META_ALLGATHER_FALLBACK=1 skips the backend collective, to exercise the generic copy path
            static const bool force_fallback = getenv("GGML_META_ALLGATHER_FALLBACK") != nullptr;
            if (!force_fallback && backend_ctx->comm_ctx && backend_ctx->comm_allgather) {
                std::vector<ggml_tensor *> srcs, dsts;
                get_allgather_nodes(i, srcs, dsts);
                backend_allgather_success = backend_ctx->comm_allgather(backend_ctx->comm_ctx, srcs.data(), dsts.data());
            }

            if (!backend_allgather_success) {
                const ggml_status status = allgather_fallback(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            continue;
        }

        if (n_backends > 1 && i < D->n_subgraphs - 1 && !allreduce_done) {
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                std::vector<ggml_tensor *> nodes;
                nodes.reserve(n_backends);
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_cgraph * cgraph_ij = D->graphs[j].cgraphs[i].cgraph_main;
                    nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                }
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
            }

            if (!backend_allreduce_success) {
                const ggml_status status = allreduce_fallback(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }

    // the kernels that read the staged weights are queued now, so those slots can take a new copy
    if (!backend_ctx->stage_pending.empty() && ggml_backend_meta_stage_trace_budget()) {
        std::string ids;
        for (int s : backend_ctx->stage_pending) { ids += " " + std::to_string(s); }
        GGML_LOG_INFO("stage: -- split end, releasing%s\n", ids.c_str());
    }
    // same for the expert pools: their resident experts have been read, so the next ubatch may evict
    if (!backend_ctx->stage_pending.empty() || !backend_ctx->expert_pools_pending.empty()) {
        backend_ctx->for_each_device(n_backends, [&](size_t j) {
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
            for (int slot_id : backend_ctx->stage_pending) {
                ggml_backend_event_record(backend_ctx->stage_slots[slot_id].release[j], simple_backend);
            }
            for (ggml_backend_meta_context::expert_pool * pool : backend_ctx->expert_pools_pending) {
                ggml_backend_event_record(pool->release[j], simple_backend);
            }
        });
    }
    if (D->gathers) {
        g_meta_gather_ctx.store(backend_ctx);
        g_meta_gather_gen.fetch_add(1);
    }
    // the MUL_MAT_IDs that warm pools are queued too: the next staging of those weights fills from the pools after them
    if (!backend_ctx->warm_pending.empty()) {
        for (ggml_backend_meta_gathered_weight * gw : backend_ctx->warm_pending) {
            if (gw->warm_done.size() != n_backends) {
                gw->warm_done.assign(n_backends, nullptr);
                for (size_t j = 0; j < n_backends; j++) {
                    if (j < gw->caches.size() && gw->caches[j] != nullptr) {
                        gw->warm_done[j] = ggml_backend_event_new(ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, j)));
                    }
                }
            }
        }
        backend_ctx->for_each_device(n_backends, [&](size_t j) {
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
            for (ggml_backend_meta_gathered_weight * gw : backend_ctx->warm_pending) {
                if (gw->warm_done[j] != nullptr) {
                    ggml_backend_event_record(gw->warm_done[j], simple_backend);
                }
            }
        });
        for (ggml_backend_meta_gathered_weight * gw : backend_ctx->warm_pending) {
            gw->warm_seq++;
        }
        g_meta_gather_ctx.store(backend_ctx);
        backend_ctx->warm_pending.clear();
    }
    backend_ctx->stage_pending.clear();
    backend_ctx->expert_pools_pending.clear();

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    const std::vector<ggml_backend_event_t> & events = *(std::vector<ggml_backend_event_t> *) event->context;
    GGML_ASSERT(events.size() == ggml_backend_meta_n_backends(backend));
    for (size_t j = 0; j < events.size(); j++) {
        ggml_backend_event_record(events[j], ggml_backend_meta_simple_backend(backend, j));
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    const std::vector<ggml_backend_event_t> & events = *(std::vector<ggml_backend_event_t> *) event->context;
    GGML_ASSERT(events.size() == ggml_backend_meta_n_backends(backend));
    for (size_t j = 0; j < events.size(); j++) {
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), events[j]);
    }
}

// The scheduler allocates the meta graph, and the tensors of a device sit at the offsets of the meta tensors: the alloc deps
//   that keep the fusions of the devices off ggml-alloc layout luck are made here (see GGML_CUDA_ALLOC_DEPS). The nodes
//   keep their order.
static void ggml_backend_meta_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    const ggml_backend_meta_context * ctx = (const ggml_backend_meta_context *) backend->context;
    if (ctx->graph_alloc_deps != nullptr) {
        ctx->graph_alloc_deps(cgraph, params);
    }
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ ggml_backend_meta_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ ggml_backend_meta_event_record,
    /* .event_wait              = */ ggml_backend_meta_event_wait,
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);
    ggml_backend_meta_gather_reg().n_backends++;

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    ((ggml_backend_meta_device_context *) dev->context)->live_backends.push_back(backend);
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}
