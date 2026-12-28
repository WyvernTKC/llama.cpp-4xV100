#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// ggml-alloc places the output of a fused chain as if the elided nodes ran on their own, so it can land partly over an
// input the chain still reads. Sitting exactly on a same-shape input is fine when each element is read before the same
// thread writes it; a partial overlap lets one block overwrite input rows another block has not read yet.
static bool ggml_cuda_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data || !ggml_cuda_tensors_overlap(a, b);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};

// An LL all-reduce folded into the kernels around it (see ggml_cuda_ar_fold_push in allreduce-p2p.cuh): the matmul
//   that makes this rank's partial sum writes it as the LL lines of every rank, the kernel that reads the sum polls them
struct ggml_cuda_ar_fold_args {
    uint4 *        ll[4]     = {};      // the LL staging of every rank
    uint4 *        own       = nullptr; // that of this rank, ll[rank]
    unsigned int * ll_seq    = nullptr; // this rank's sequence number per LL block
    int64_t        ll_stride = 0;       // lines per (slot, rank) region
    int            rank      = 0;
    int            n_devs    = 0;
};

// such an all-reduce of a session, see ggml_backend_cuda_context::ar_fold
struct ggml_cuda_ar_fold_call {
    void *                 comm_ctx = nullptr;
    ggml_tensor *          tensors[GGML_CUDA_MAX_DEVICES] = {};
    size_t                 rank = 0;
    ggml_cuda_ar_fold_args args;
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// A DeepSeek-V4 compressor (llama_model_deepseek4::graph::build_*compressed_kv_from_state) folded into one launch at
//   its row sum, see ggml_cuda_dsv4_compress_fold_step. A half is the values or the scores: the rows of
//   CONCAT(state, cur) (with extra, the SCALE of its row 0, appended as one more row) read through idx.
struct ggml_cuda_dsv4_compress_half {
    const ggml_tensor * state = nullptr;
    const ggml_tensor * cur   = nullptr;
    const ggml_tensor * extra = nullptr;
    const ggml_tensor * idx   = nullptr;
};
struct ggml_cuda_dsv4_compress_fold {
    int              target = -1; // the SUM_ROWS node
    std::vector<int> skip;        // the chain's nodes before it
    ggml_cuda_dsv4_compress_half kv;
    ggml_cuda_dsv4_compress_half score;
    bool    overlap  = false;     // the first r of 2r entries from the first half of a row, the rest from its second
    int64_t hd       = 0;         // pooled values per block
    int64_t r        = 0;         // rows per block
    int64_t nb       = 0;         // blocks
    float   sm_scale = 1.0f;
};

// the MoE all-reduce folded into the expert down projection of one token, q8_0 / q4 / q5 ones also of a few (see
//   mul_mat_vec_q_short_ar_moe): a block sums the experts' rows and the gated shared expert as moe_weighted_reduction does
//   and pushes the sums as the LL lines of ar
struct ggml_cuda_ar_fold_moe_args {
    ggml_cuda_ar_fold_args ar;
    const float *  weights = nullptr; // [n_used, n_tokens]
    const float *  gate    = nullptr; // the shared expert's gate (one value a token), its output being the sibling's dst
    int            n_used  = 0;
    uint32_t       stride_token_y   = 0; // of the experts' input, in floats
    uint32_t       stride_token_ids = 0;
};

// A GLU whose two inputs are ADDs of one bias row each to x and g (gate/up matmuls on cuBLAS): the ADDs are skipped and
//   the GLU adds the rows as it reads x and g, see ggml_cuda_try_fuse_glu_bias
struct ggml_cuda_glu_bias {
    const ggml_tensor * glu = nullptr;
    const ggml_tensor * x   = nullptr; // in place of glu->src[0]
    const float *       bx  = nullptr;
    const ggml_tensor * g   = nullptr; // in place of glu->src[1]
    const float *       bg  = nullptr;
};

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    // the contexts on this device: more than one may run launches at once, so that none can count on the whole GPU
    static int n_on_device(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    // see ggml_backend_cuda_session_plan; the order is that of ggml-backend-meta's session modes
    enum session_mode_t { SESSION_OFF = -1, SESSION_EAGER = 0, SESSION_CAPTURE = 1, SESSION_REPLAY = 2 };
    session_mode_t session_mode = SESSION_OFF;
    const void *   session_key  = nullptr;

    // the MoE weighted sum (plus a gated shared expert) that ends a subgraph of a session, left to the all-reduce of its
    //   output right after it, which computes it as its input; see ggml_cuda_try_fuse_moe_down_shexp
    struct session_reduction_t {
        const ggml_tensor * experts = nullptr; // [n_embd, n_used], one token
        const ggml_tensor * weights = nullptr; // [n_used]
        const ggml_tensor * add_g   = nullptr; // the shared expert's gate (one value)
        ggml_tensor *       dst     = nullptr; // the sum
        std::unique_ptr<ggml_cuda_pool_alloc<float>> add_x; // the shared expert's down projection
    } session_red;

    // an all-reduce of a session folded into the kernels around it: next is the node it reduces, announced before its
    //   subgraph runs (ggml_backend_cuda_session_allreduce_next); a matmul writing it pushes its rows as the LL lines of
    //   every rank (pushed), the all-reduce then launches nothing and recv is left for the next subgraph, whose residual
    //   add and norm poll the lines, else a kernel that only receives (ggml_cuda_ar_fold_consume). The lines of the
    //   all-reduce after the last subgraph of a session can be left to the next session (carry, see
    //   ggml_backend_cuda_session_end).
    using ar_fold_call_t = ggml_cuda_ar_fold_call;
    struct ar_fold_t {
        ar_fold_call_t      next_call;
        const ggml_tensor * next   = nullptr;
        bool                pushed = false;
        ar_fold_call_t      recv_call;
        bool                recv   = false;
        bool                hc_session = false; // the session has hyper-connection posts, see ggml_backend_cuda_session_begin
        bool                hc     = false; // and the launch after next does not poll its lines: a matvec does not push
        bool                l2pf   = false; // the folded norms prefetch the router after them, see ggml_backend_cuda_session_begin
        ar_fold_call_t      carry_call;
        bool                carry       = false;   // lines a session left to the next one
        bool                carry_in    = false;   // the session started with such lines
        ggml_tensor *       bound       = nullptr; // the tensor of the all-reduce after the last subgraph, if a session follows
        bool                bound_poll  = false;   // the first launch of the next session can poll its lines
        int                 bound_match = -1;      // the carry_in of the next session's graph if that is replayed, else -1
        bool                bound_carry = false;   // its lines are left to the next session
        const void *        captured    = nullptr; // the session graph captured last: its launch moves nothing on
    } ar_fold;

    // the CONCAT of a build_conv_state whose chain the qkv projection already ran (ggml_cuda_gdn_conv_fold), and the
    //   nodes to skip from it, up to its last slot CPY
    const ggml_tensor * conv_folded_concat = nullptr;
    int                 conv_folded_skip   = 0;

    // the first node of a topk_moe that a router's launch already ran (ggml_cuda_topk_moe_fold), and its other nodes
    const ggml_tensor * topk_folded_node  = nullptr;
    int                 topk_folded_skip  = 0;
    const ggml_tensor * topk_folded_defer = nullptr; // the GLU whose gate/up the fold relied on being deferred

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

    // two flags for a kernel whose blocks wait on its first block (see rms_norm_emit_q8_1), then the ticket of the
    //   topk_moe in a router's launch (ggml_cuda_topk_moe_fold), all zero between launches; then the epoch and the
    //   tagged slots of a row split over blocks (row_split_reduce in norm.cu); from GGML_CUDA_TOPK_SLOTS the tagged logit
    //   slots, their epoch and the scratch of a router launch with a waiting block (mul_mat_vec_f_router); from
    //   GGML_CUDA_Q8_1_SLOTS the slots of the q8_1 copy of a matvec output, empty between launches (ggml_cuda_mmvq_q8_args)
    unsigned int * block_flags[GGML_CUDA_MAX_DEVICES] = { nullptr };

    // Called before a capture begins (graph_compute, session_begin): a memset in a capture would run again at every replay.
    // The zeroing goes on the compute stream, a cudaMemset on the legacy stream is not ordered with it.
    void flags_alloc() {
        if (block_flags[device] != nullptr) {
            return;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&block_flags[device], GGML_CUDA_BLOCK_FLAGS*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(block_flags[device], 0, GGML_CUDA_BLOCK_FLAGS*sizeof(unsigned int), stream()));
    }

    unsigned int * block_flags_get() {
        flags_alloc();
        return block_flags[device];
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }

    // q8_1-quantized copies of matmul inputs, reused by later matmuls that read the same tensor.
    // One norm output typically feeds several projections, which would otherwise quantize it once
    // each. Entries live for one graph_compute and own their pool allocation until it ends.
    struct q8_1_input {
        const ggml_tensor * src1 = nullptr;
        int64_t ne[GGML_MAX_DIMS] = {0};
        int64_t nb[GGML_MAX_DIMS] = {0};
        int64_t ne_padded = 0;
        int stream_no = -1; // reuse only on the producing stream, nothing orders the other ones
        std::unique_ptr<ggml_cuda_pool_alloc<char>> buf;
    };

    std::unordered_map<const void *, q8_1_input> q8_1_inputs;

    // a node is about to overwrite this buffer, so any quantized copy of it is stale
    void q8_1_input_invalidate(const ggml_tensor * node) {
        if (q8_1_inputs.empty()) {
            return;
        }
        q8_1_inputs.erase(node->data);
        // a node that writes in place into part of a live tensor (a view at an offset) changes bytes of a copy that
        //   is keyed at another address; other nodes only reuse memory of tensors nothing reads again
        if (node->view_src == nullptr) {
            return;
        }
        const char * a0 = (const char *) node->data;
        const char * a1 = a0 + ggml_nbytes(node);
        for (auto it = q8_1_inputs.begin(); it != q8_1_inputs.end();) {
            const char * b0 = (const char *) it->first;
            int64_t nbytes = it->second.nb[0];
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                nbytes += (it->second.ne[i] - 1)*it->second.nb[i];
            }
            it = a0 < b0 + nbytes && b0 < a1 ? q8_1_inputs.erase(it) : std::next(it);
        }
    }

    void q8_1_input_reset() {
        q8_1_inputs.clear();
        q8_1_pending.clear();
        q8_1_emit    = nullptr;
        q8_1_emit_as = nullptr;
    }

    // The remapped ids of expert-cache pools gathered ahead, with the first MUL_MAT_ID of the same ids in the subgraph
    //   (see ggml_cuda_try_gather_expert_group); ggml_cuda_mul_mat_id takes them instead of gathering.
    struct expert_cache_gathered {
        const ggml_tensor * pool = nullptr;
        const ggml_tensor * ids  = nullptr;
        ggml_tensor         remap;
    };
    std::vector<expert_cache_gathered> expert_cache_ahead;

    // GGML_CUDA_EXPERT_CPU: a gather of this subgraph may have asked the CPU for experts, whose sum is added to the input
    //   of the all-reduce that ends it (n_embd floats), see ggml_cuda_expert_cpu_merge
    bool expert_cpu_merge  = false;
    int  expert_cpu_n_embd = 0;
    // or to the sum of the experts, whose last node is expert_cpu_sum_at, where that sum does not end the subgraph
    ggml_tensor * expert_cpu_sum    = nullptr;
    int           expert_cpu_sum_at = -1;

    // A one-token gate/up GLU deferred to the MUL_MAT_ID gate/up GLU of the same input that follows it (node target),
    //   which runs it as one more channel; see ggml_cuda_try_defer_glu. Launched on its own if that does not happen.
    struct deferred_glu {
        const ggml_tensor * up     = nullptr;
        const ggml_tensor * gate   = nullptr;
        ggml_tensor *       glu    = nullptr;
        int                 target = -1;
    } glu_deferred;

    // the GLU of a gate/up pair whose bias ADDs ggml_cuda_try_fuse_glu_bias skipped, run by ggml_cuda_glu_with_f16_copy
    ggml_cuda_glu_bias glu_bias;

    ggml_cuda_dsv4_compress_fold dsv4_fold;

    // the sigmoid gate after a FLASH_ATTN_EXT, sigmoid(gate) * attn in the CONT, UNARY and MUL after it (qwen35): the
    //   combine of a split KV applies it, writes the MUL output and sets done (see ggml_cuda_try_fuse_fattn_gate)
    struct fattn_gate_args {
        const ggml_tensor * cont = nullptr;
        ggml_tensor *       mul  = nullptr;
        bool                done = false;
    } fattn_gate;

    // A kernel can write the q8_1 copy of its output for the MMVQ matmul that reads it next, which then
    //   skips its quantize launch. ggml_cuda_q8_1_request names the output and the tensor the matmul reads it as (the
    //   output or a view of all of it); the launcher takes the buffer with q8_1_emit_alloc. The copy waits in
    //   q8_1_pending until the evaluate loop has invalidated the copies of the nodes the kernel replaced.
    const ggml_tensor * q8_1_emit    = nullptr;
    const ggml_tensor * q8_1_emit_as = nullptr;
    std::vector<std::pair<const void *, q8_1_input>> q8_1_pending;

    // the buffer for the q8_1 copy of t if t is the named output, else nullptr; ne_padded is the padded row length, the
    //   rows follow each other at that stride. A kernel that writes only one row passes max_rows 1.
    void * q8_1_emit_alloc(const ggml_tensor * t, int64_t & ne_padded, const int64_t max_rows = 1) {
        if (q8_1_emit == nullptr || q8_1_emit != t) {
            return nullptr;
        }
        const ggml_tensor * y = q8_1_emit_as;
        q8_1_emit    = nullptr;
        q8_1_emit_as = nullptr;
        if (ggml_nrows(y) > max_rows) {
            return nullptr;
        }
        ne_padded = GGML_PAD(y->ne[0], MATRIX_ROW_PADDING);
        q8_1_input entry;
        entry.buf       = std::make_unique<ggml_cuda_pool_alloc<char>>(pool(), ggml_nrows(y)*ne_padded*sizeof(block_q8_1)/QK8_1);
        entry.src1      = y->view_src ? y->view_src : y;
        entry.ne_padded = ne_padded;
        entry.stream_no = curr_stream_no;
        std::copy_n(y->ne, GGML_MAX_DIMS, entry.ne);
        std::copy_n(y->nb, GGML_MAX_DIMS, entry.nb);
        void * ptr = entry.buf->get();
        q8_1_pending.emplace_back(y->data, std::move(entry));
        return ptr;
    }

    void q8_1_commit_pending() {
        for (auto & p : q8_1_pending) {
            q8_1_inputs[p.first] = std::move(p.second);
        }
        q8_1_pending.clear();
        q8_1_emit    = nullptr;
        q8_1_emit_as = nullptr;
    }

    // The f16 (or bf16) copy of an f32 matmul input that cuBLAS reads, kept for the next matmul of the same input: the
    // q/k/v projections of one norm convert it once instead of three times. One entry, replaced by the next conversion.
    // Its pool allocation outlives the matmul, so it is only kept where the pool frees in any order (not vmm).
    struct cublas_input {
        const ggml_tensor * owner = nullptr; // the tensor that owns the memory, the source of a view
        const void * data = nullptr;
        size_t nbytes = 0; // of the f32 input
        ggml_type type = GGML_TYPE_COUNT;
        int64_t ne[GGML_MAX_DIMS] = {0};
        size_t  nb[GGML_MAX_DIMS] = {0};
        int stream_no = -1;
        int64_t s11 = 0; // the strides of the copy, in elements
        int64_t s12 = 0;
        int64_t s13 = 0;
        bool cont_2 = false;
        const int32_t * shifts = nullptr; // per row, in buf, see ggml_cuda_f32_to_fp16_shift_rows; null: a plain conversion
        std::unique_ptr<ggml_cuda_pool_alloc<char>> buf;
    };

    cublas_input cublas_src1;

    // The expert lists and the quantized activations of an MMQ MUL_MAT_ID, kept for the next one that reads the same
    // activations with the same ids: the up projection of an expert FFN after its gate. One entry, replaced by the next,
    // on a pool that frees in any order, as above.
    struct mmq_ids_input {
        const ggml_tensor * src1_owner = nullptr;
        const void * src1_data   = nullptr;
        size_t       src1_nbytes = 0;
        int64_t      src1_ne[GGML_MAX_DIMS] = {0};
        size_t       src1_nb[GGML_MAX_DIMS] = {0};
        const void * ids_data    = nullptr;
        size_t       ids_nbytes  = 0;
        int64_t      ids_ne[GGML_MAX_DIMS] = {0};
        size_t       ids_nb[GGML_MAX_DIMS] = {0};
        ggml_type    type      = GGML_TYPE_COUNT;
        int          prec      = -1;
        int64_t      n_experts = 0;
        size_t       nbytes    = 0; // of the quantized activations, with the tile padding of the type
        int          stream_no = -1;
        std::unique_ptr<ggml_cuda_pool_alloc<char>> ids_src1, ids_dst, expert_bounds, q8_1, scale;

        void reset() {
            ids_src1.reset();
            ids_dst.reset();
            expert_bounds.reset();
            q8_1.reset();
            scale.reset();
        }
    };

    mmq_ids_input mmq_ids;

    // The KV ranges that the vec and tile FA kernels read from a mask scan (see flash_attn_mask_to_KV_range), kept for
    // the next FA with the same mask and Q tiling: the layers of a model share one mask per cache, so it is scanned
    // once per graph instead of once per layer. A few entries, for models that interleave sliding-window and global
    // layers, replaced in turn; on a pool that frees in any order, as above.
    struct fattn_range_input {
        const void * data   = nullptr;
        size_t       nbytes = 0;
        int64_t      ne[GGML_MAX_DIMS] = {0};
        size_t       nb[GGML_MAX_DIMS] = {0};
        int64_t      n_kv      = 0;
        int          ncols1    = 0;
        int          ntiles_x  = 0;
        int64_t      n_seq     = 0;
        int          stream_no = -1;
        std::unique_ptr<ggml_cuda_pool_alloc<int>> buf;
    };

    static constexpr int FATTN_RANGE_ENTRIES = 4;
    fattn_range_input fattn_range[FATTN_RANGE_ENTRIES];
    int fattn_range_next = 0;

    // a node is about to write its memory
    void cublas_input_invalidate(const ggml_tensor * node) {
        const auto overlaps = [node](const void * data, const size_t nbytes) {
            const char * a = (const char *) node->data;
            const char * b = (const char *) data;
            return a < b + nbytes && b < a + ggml_nbytes(node);
        };
        if (cublas_src1.buf && overlaps(cublas_src1.data, cublas_src1.nbytes)) {
            cublas_src1.buf.reset();
        }
        if (mmq_ids.q8_1 && (overlaps(mmq_ids.src1_data, mmq_ids.src1_nbytes) || overlaps(mmq_ids.ids_data, mmq_ids.ids_nbytes))) {
            mmq_ids.reset();
        }
        for (fattn_range_input & e : fattn_range) {
            if (e.buf && overlaps(e.data, e.nbytes)) {
                e.buf.reset();
            }
        }
    }

    void cublas_input_reset() {
        cublas_src1.buf.reset();
        mmq_ids.reset();
        for (fattn_range_input & e : fattn_range) {
            e.buf.reset();
        }
    }
};

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    // gated delta net gate and beta instead of a GLU: dst = softplus(x*y + gdn_dt) * gdn_a, gdn_beta = sigmoid(gate*y)
    // with gdn_x (mmvq, one token): these are the rows of gdn_x into gdn_dst, after the rows of src0 and sib
    const ggml_tensor * gdn_dt = nullptr;
    const ggml_tensor * gdn_a = nullptr;
    ggml_tensor * gdn_beta = nullptr;
    const ggml_tensor * gdn_x = nullptr;
    ggml_tensor * gdn_dst = nullptr;
    // mmvq with gdn_x, one token: the d_conv 4 convolution of build_conv_state in the epilogue of the rows of src0, each
    //   row one channel: conv_dst = silu(conv(window)), the window being the 3 columns of the cache row conv_states (at
    //   conv_ids[0]) and the row's value; the windows from column s on go to conv_slot[s], see ggml_cuda_gdn_conv_fold
    const float * conv_states = nullptr;
    const int32_t * conv_ids = nullptr;
    int64_t conv_row_stride = 0; // floats
    const float * conv_w = nullptr;
    int64_t conv_w_stride = 0; // floats
    float * conv_dst = nullptr;
    float * conv_slot[2] = { nullptr, nullptr };
    // mmvf, f32, one token: the topk_moe of the expert logits in dst, run by the block of the launch that ends last
    //   (ggml_cuda_topk_moe_fold); topk_ticket is a zeroed counter that block resets
    // with topk_slots the launch has a block that waits for the tagged logits in them instead (mul_mat_vec_f_router)
    float * topk_weights = nullptr;
    int32_t * topk_ids = nullptr;
    unsigned int * topk_ticket = nullptr;
    unsigned long long * topk_slots = nullptr;
    int topk_n_expert = 0;
    int topk_n_used = 0;
    float topk_clamp = 0.0f;
    float topk_norm_bias = 0.0f;
    float topk_scale = 1.0f;
    bool topk_sigmoid = false;
    bool topk_sqrt_softplus = false;
    bool topk_with_norm = false;
    bool topk_delayed_softmax = false;
    // a sibling matrix of one row with the same input, computed as one more row: sib_dst = sib*y (f32, one token)
    // mmvq without ids and nothing else fused: a sibling matrix of the same type and K with the same input, its rows
    //   computed after those of src0 in the same launch: sib_dst = sib*y (one token)
    // mmvq with ids and a gate: a sibling pair of the same shape as one expert, computed as one more channel past the
    //   used experts: sib_dst = glu(sib_gate*y, sib*y) (one token)
    // mmvq with ids, short q8_0 rows: a sibling of the same shape as one expert with its own f32 input, computed as one
    //   more channel past the used experts: sib_out = sib*sib_y (one token)
    const ggml_tensor * sib = nullptr;
    const ggml_tensor * sib_gate = nullptr;
    ggml_tensor * sib_dst = nullptr;
    const ggml_tensor * sib_y = nullptr;
    float * sib_out = nullptr;
    // mmvq with ids, short q8_0 rows and sib_y: the all-reduce of the experts' weighted sum (weights [n_used]) plus the
    //   sibling gated by sigmoid(ar_gate) folded into the launch, see ggml_cuda_ar_fold_moe_args
    const ggml_tensor * ar_weights = nullptr;
    const ggml_tensor * ar_gate    = nullptr;
    // mmvq without ids, with sib: a second sibling of the same kind, its rows after those of sib (sib2_dst = sib2*y)
    const ggml_tensor * sib2 = nullptr;
    ggml_tensor * sib2_dst = nullptr;
    // mmvf: sib (and sib2) are sibling matrices of the same type and K whose rows follow those of src0, as for mmvq
    //   without ids; without it a sib of mmvf is the f32 single row above
    bool sib_rows = false;
    // mmvf with sib_rows and sib2: a third sibling, its rows after those of sib2 (in the gdn_x rows of the device args)
    const ggml_tensor * sib3 = nullptr;
    ggml_tensor * sib3_dst = nullptr;
    // one value per token gating the product before the bias: dst = x_bias + sigmoid(x_sigmoid)*(x*y), one token
    const ggml_tensor * x_sigmoid = nullptr;
    // mmvq, one token without ids: a gate per row of dst, dst = sigmoid(row_gate)*(x*y), not over dst. Sets *row_gated
    //   if it was applied, else the caller has to
    const ggml_tensor * row_gate  = nullptr;
    bool *              row_gated = nullptr;
    // mmvq with ids, a gate and nothing else: the gate's own ids, of the same layout (pools of cached experts that each
    //   hold the used experts in their own slots)
    const ggml_tensor * gate_ids = nullptr;
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
    // mmvq without ids: the CONCAT along the rows of the products of src0, sib and sib2, written there instead of into dst,
    //   sib_dst and sib2_dst
    ggml_tensor * cat = nullptr;
    // mmvf, one token: src1 is the gated output norm of a gated delta net layer, rms_norm(norm_x)*norm_w*silu(norm_z)
    //   over rows of 128, which the launch computes from norm_x as it reads it instead of reading src1, see
    //   ggml_cuda_mul_mat_vec_f_norm_gated
    const ggml_tensor * norm_x = nullptr;
    const ggml_tensor * norm_z = nullptr;
    const ggml_tensor * norm_w = nullptr;
    float norm_eps = 0.0f;
};
struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const float * gdn_dt = nullptr;
    const float * gdn_a = nullptr;
    float * gdn_beta = nullptr;
    const void * sib_x = nullptr;
    const void * sib_gate = nullptr;
    float * sib_dst = nullptr;
    const float * sib_y = nullptr;
    uint32_t sib_block0 = 0; // mmvq without ids: the first block of the sibling's rows, and their count
    uint32_t sib_nrows  = 0;
    const void * sib2_x = nullptr; // and of the second sibling's rows
    float * sib2_dst = nullptr;
    uint32_t sib2_block0 = 0;
    uint32_t sib2_nrows  = 0;
    const void * gdn_x = nullptr; // and of the gated delta net gate's rows
    float * gdn_dst = nullptr;
    uint32_t gdn_block0 = 0;
    uint32_t gdn_nrows  = 0;
    const float * x_sigmoid = nullptr;
    const int32_t * gate_ids = nullptr;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    float * shared_dst = nullptr;
    uint32_t shared_stride_col_dst = 0;
    uint32_t cat_stride = 0; // mmvq without ids: see ggml_cuda_mm_fusion_args_host::cat
};

// The convolution in the epilogue of a one-token mmvq (ggml_cuda_gdn_conv_fold) and the topk_moe in the last block of a
//   router's mmvf launch (ggml_cuda_topk_moe_fold) are parameters of their own kernels only: every byte of
//   ggml_cuda_mm_fusion_args_device is one of every mmvq and mmvf launch (120 bytes more cost Goetia 1.3% of its tg).
struct ggml_cuda_mmvq_conv_args {
    const float *   states     = nullptr; // see ggml_cuda_mm_fusion_args_host
    const int32_t * ids        = nullptr;
    int64_t         row_stride = 0;
    const float *   w          = nullptr;
    int64_t         w_stride   = 0;
    float *         dst        = nullptr;
    float *         slot0      = nullptr;
    float *         slot1      = nullptr;
};
// The q8_1 copy of a one-token mmvq output for the matvec that reads it next (see ggml_cuda_q8_1_request), in the order of
//   the output's elements. A block stores each of its rows with a tag in one 64-bit slot; the blocks from block0 on in each
//   channel wait, one per group of 32 rows, until all its slots hold a row, quantize them as quantize_q8_1 does and empty
//   the slots for the next launch: no ticket, fence or epoch (as mul_mat_vec_f_router, but its epoch load cost 1 us here)
struct ggml_cuda_mmvq_q8_args {
    block_q8_1 *         dst    = nullptr;
    unsigned long long * slots  = nullptr; // block_flags + GGML_CUDA_Q8_1_SLOTS
    uint32_t             block0 = 0;
    const float *        gate   = nullptr; // per row, dst = sigmoid(gate)*(x*y); see row_gate of ggml_cuda_mm_fusion_args_host
};
struct ggml_cuda_mmvf_topk_args {
    const float *  logits          = nullptr; // see ggml_cuda_mm_fusion_args_host
    float *        weights         = nullptr;
    int32_t *      ids             = nullptr;
    union {
        unsigned int *       ticket = nullptr;
        unsigned long long * slots; // mul_mat_vec_f_router
    };
    int            n_expert        = 0;
    int            n_used          = 0;
    float          clamp           = 0.0f;
    float          norm_bias       = 0.0f;
    float          scale           = 1.0f;
    bool           sigmoid         = false;
    bool           sqrt_softplus   = false;
    bool           with_norm       = false;
    bool           delayed_softmax = false;
};
// mmvf with the gated output norm of a gated delta net layer applied to y as the launch reads it (see
//   ggml_cuda_mm_fusion_args_host::norm_x), and the all-reduce of the launch if it has one
struct ggml_cuda_mmvf_norm_args {
    ggml_cuda_ar_fold_args ar;
    const float *          z     = nullptr; // laid out as y
    const float *          w     = nullptr; // one row of 128
    int                    ncols = 0;       // the norm's row, 128
    float                  eps   = 0.0f;
};
// in place of either in the other kernels
struct ggml_cuda_no_args {
    ggml_cuda_no_args() = default;
    template <typename T>
    ggml_cuda_no_args(const T &) {}
};
// the device arguments as the host code of mmvq and mmvf carries them to the launch
struct ggml_cuda_mm_fusion_args_launch : ggml_cuda_mm_fusion_args_device {
    ggml_cuda_mmvq_conv_args conv;
    ggml_cuda_mmvf_topk_args topk;
    ggml_cuda_mmvf_norm_args norm; // its ar is that of the launch's fold, see ar below
    // with ar_pushed: a launch that can push its rows as the LL lines of ar does so and sets *ar_pushed; with ar_moe the
    //   expert down projection of a MoE pushes the sum of its experts instead
    ggml_cuda_ar_fold_args   ar;
    bool *                   ar_pushed = nullptr;
    bool                     ar_moe    = false;
    const float *            ar_weights = nullptr;
    const float *            ar_gate    = nullptr;
    int                      ar_n_used  = 0;
    int                      ar_n_tokens         = 1;
    uint32_t                 ar_stride_token_y   = 0;
    uint32_t                 ar_stride_token_ids = 0;
    // with q8.dst: a launch that can write the q8_1 copy of its output does so and sets *q8_written
    ggml_cuda_mmvq_q8_args   q8;
    bool *                   q8_written = nullptr;
};
