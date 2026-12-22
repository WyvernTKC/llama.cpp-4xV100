#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

// the values of softcap_f32, the fused RELU + SQR and quantize_q8_1 apart
static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, const float scale, const float softcap, const int k,
        block_q8_1 * q8) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const float y = tanhf(scale * x[i]) * softcap;
    const float r = fmaxf(y, 0.0f);
    const float v = r * r;
    dst[i] = v;
    if (q8 != nullptr) {
        // k is a multiple of 32
        quantize_q8_1_lane(v, q8 + i/QK8_1, i % QK8_1);
    }
}

void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * scale, ggml_tensor * scale2, ggml_tensor * sqr) {
    const ggml_tensor * x = scale->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && sqr->type == GGML_TYPE_F32 && ggml_nelements(sqr) <= INT_MAX);

    int64_t      ne_padded = 0;
    block_q8_1 * q8        = nullptr;
    if (sqr->ne[0] % MATRIX_ROW_PADDING == 0) {
        q8 = (block_q8_1 *) ctx.q8_1_emit_alloc(sqr, ne_padded, ggml_nrows(sqr));
    }
    const int k          = (int) ggml_nelements(sqr);
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    softcap_relu_sqr_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream()>>>((const float *) x->data, (float *) sqr->data,
        ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale2, 0), k, q8);
    CUDA_CHECK(cudaGetLastError());
}
