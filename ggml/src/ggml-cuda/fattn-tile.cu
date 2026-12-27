#include "common-context.cuh"
#include "fattn-tile.cuh"

GGML_CUDA_SPIN_SETTER(fattn_tile)

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 40,  40>(ctx, dst);
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64>(ctx, dst);
        } break;
        case  72: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 72,  72>(ctx, dst);
        } break;
        case  80: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 80,  80>(ctx, dst);
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96>(ctx, dst);
        } break;
        case 112: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<112, 112>(ctx, dst);
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128>(ctx, dst);
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

bool ggml_cuda_flash_attn_ext_mla_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * fa, const ggml_tensor * get_rows) {
    ggml_cuda_set_device(ctx.device);
    const ggml_tensor * cache = get_rows->src[0];
    const ggml_tensor * rows  = get_rows->src[1];

    // K and V as they are, but in the cache
    ggml_tensor K = *fa->src[1];
    ggml_tensor V = *fa->src[2];
    if (K.ne[2] != 1 || K.ne[3] != 1 || K.nb[1] != get_rows->nb[1] || V.nb[1] != get_rows->nb[1]) {
        return false;
    }
    for (ggml_tensor * t : { &K, &V }) {
        t->data  = cache->data;
        t->nb[1] = cache->nb[1];
        t->nb[2] = t->nb[3] = cache->nb[1]*t->ne[1];
    }
    ggml_tensor dst = *fa;
    dst.src[1] = &K;
    dst.src[2] = &V;
    dst.src[5] = const_cast<ggml_tensor *>(rows);
    if (fa->src[5] != nullptr || !ggml_cuda_fattn_volta_mla_applies(ggml_cuda_info().devices[ctx.device].cc, &dst)) {
        return false;
    }
    if (K.type == GGML_TYPE_F16) {
        ggml_cuda_flash_attn_ext_volta_mla<GGML_TYPE_F16>(ctx, &dst);
    } else {
        ggml_cuda_flash_attn_ext_volta_mla<GGML_TYPE_Q8_0>(ctx, &dst);
    }
    return true;
}
