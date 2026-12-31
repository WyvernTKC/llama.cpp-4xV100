#ifdef GGML_USE_NCCL
#include <nccl.h>
#endif // GGML_USE_NCCL
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/allreduce-p2p.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/expert-cache.cuh"
#include "ggml-cuda/unit-major.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/kq-mask.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mm-small-k.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-mla.cuh"
#include "ggml-cuda/mmvq-group.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/topk-moe-rank.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/gated_delta_net_io.cuh"
#include "ggml-cuda/stream_mix.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/dsv4-compress.cuh"
#include "ggml-cuda/spin.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/page-top-k.cuh"
#include "ggml-cuda/page-stats.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    // the log callback is async and GGML_ABORT kills the process before it flushes, so the message
    // is otherwise lost; write it synchronously first
    fprintf(stderr, "%s error: %s\n  current device: %d, in function %s at %s:%d\n  %s\n",
        GGML_CUDA_NAME, msg, id, func, file, line, stmt);
    fflush(stderr);
    // a kernel that trapped after a spin wait passed its limit left a record of it
    ggml_cuda_spin_print();

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

// peer access between every pair of devices at init: on by default, GGML_CUDA_P2P=0 turns it off
static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_P2P", 1) != 0;
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    GGML_LOG_INFO("%s: driver %d.%d, runtime %d.%d\n", __func__,
                  info.driver_version / 1000, info.driver_version % 1000 / 10,
                  info.runtime_version / 1000, info.runtime_version % 1000 / 10);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#elif defined(GGML_USE_HGGC)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_HGGC + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// one kernel per module (common.cuh), registered during static initialization
static std::vector<const void *> & ggml_cuda_module_anchors() {
    static std::vector<const void *> anchors;
    return anchors;
}

int ggml_cuda_register_module(const void * kernel) {
    std::vector<const void *> & anchors = ggml_cuda_module_anchors();
    anchors.push_back(kernel);
    return (int) anchors.size();
}

// Load every module of the backend on a device in a background thread, started at the first buffer or backend of the
// device, i.e. while the model loads. Otherwise the first launch from a module that only big batches use waits for the
// module to load with the GPUs idle: 25-50 ms per module in the first long prompt on 4 GPUs. Loading all modules takes
// ~0.85 s on the first device (the fatbins are decompressed once) and ~0.2 s on each other one. The driver does one
// module load at a time and the weight upload waits behind them, so the devices go one after another with a pause after
// each module: without it the model load took ~1 s longer, started later (backend creation) it slowed the first requests.
// The kernel code is still copied to the device at its first use; the modules add a few MiB of data and can raise the
// local memory reserve to the largest stack of any kernel.
//
// Off by default, GGML_CUDA_PRELOAD_MODULES=1 turns it on: Qwen3.6 MoE decoded 0.2% slower with it on 4 V100s (13 of
// 13 rounds), Ornith not. The preload puts that reserve and the module data between the weights and the KV and compute
// buffers; a 40 MiB allocation at the same place without the preload cost part of it, CUDA_MODULE_LOADING=EAGER none.
//
// The preload ends when the backend starts to compute (ggml_cuda_preload_modules_close): a module load can wait for the
// device to be idle, and a kernel that spins until the other devices reach it (P2P all-reduce, NCCL) then never ends
// while the launch of its peer waits behind the load. A 4-device test model hung like that in its first all-reduce.
struct ggml_cuda_module_preloader {
    std::mutex               mutex;
    std::mutex               serial; // one device at a time; held across each module load
    std::vector<std::thread> threads;
    std::atomic<bool>        stop{false};
    bool                     started[GGML_CUDA_MAX_DEVICES] = {};

    ~ggml_cuda_module_preloader() {
        stop.store(true);
        for (std::thread & t : threads) {
            t.join();
        }
    }
};

// constructed at the first preload, after the CUDA runtime, so it is destroyed before it
static ggml_cuda_module_preloader & ggml_cuda_module_preloader_get() {
    static ggml_cuda_module_preloader p;
    return p;
}

static std::atomic<bool> g_cuda_preload_closed{false};  // the backend computed: no preload starts any more
static std::atomic<bool> g_cuda_preload_pending{false}; // a preload may run

static void ggml_cuda_preload_modules(int device) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool enabled = [] {
        const char * env  = getenv("GGML_CUDA_PRELOAD_MODULES");
        const char * mode = getenv("CUDA_MODULE_LOADING");
        // eager loading loaded everything when the context was created
        return env != nullptr && atoi(env) != 0 && (mode == nullptr || strcmp(mode, "EAGER") != 0);
    }();
    if (!enabled || g_cuda_preload_closed.load()) {
        return;
    }

    ggml_cuda_module_preloader & p = ggml_cuda_module_preloader_get();
    const int physical_device = ggml_cuda_get_physical_device(device);

    std::lock_guard<std::mutex> lock(p.mutex);
    if (p.stop.load() || p.started[physical_device]) {
        return;
    }
    // pending before closed is read again, and the other way round in ggml_cuda_preload_modules_close: one of them sees
    // the other's store
    g_cuda_preload_pending.store(true);
    if (g_cuda_preload_closed.load()) {
        return;
    }
    p.started[physical_device] = true;
    p.threads.emplace_back([physical_device] {
        ggml_cuda_module_preloader & p = ggml_cuda_module_preloader_get();
        const int64_t t_start_us = ggml_time_us();
        size_t n_loaded = 0;
        if (cudaSetDevice(physical_device) == cudaSuccess) {
            for (const void * kernel : ggml_cuda_module_anchors()) {
                std::lock_guard<std::mutex> serial(p.serial);
                if (p.stop.load()) {
                    return;
                }
                // loads the module of the kernel on this device
                cudaFuncAttributes attr;
                n_loaded += cudaFuncGetAttributes(&attr, kernel) == cudaSuccess;
                // the pause lets the weight upload in
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        (void) cudaGetLastError();
        GGML_LOG_DEBUG("ggml_cuda_preload_modules: loaded %zu of %zu modules on device %d in %.1f ms\n",
            n_loaded, ggml_cuda_module_anchors().size(), physical_device, (ggml_time_us() - t_start_us) / 1000.0);
    });
#else
    GGML_UNUSED(device);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// Called before the backend computes: stops the preload and waits for the module load in flight.
static void ggml_cuda_preload_modules_close() {
    // not relaxed: a closed seen here must come with the pending of a preload the closing thread is still stopping
    if (g_cuda_preload_closed.load() && !g_cuda_preload_pending.load()) {
        return;
    }
    g_cuda_preload_closed.store(true);
    if (!g_cuda_preload_pending.load()) {
        return;
    }
    ggml_cuda_module_preloader & p = ggml_cuda_module_preloader_get();
    {
        std::lock_guard<std::mutex> lock(p.mutex);
        p.stop.store(true);
    }
    // the threads check stop with serial held, so none loads a module after this
    { std::lock_guard<std::mutex> serial(p.serial); }
    g_cuda_preload_pending.store(false);
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)

#ifdef USE_CUDA_GRAPH
static void ggml_cuda_graph_pause_captures(int device);
#endif // USE_CUDA_GRAPH

// GGML_CUDA_POOL_TEST_OOM=n: every n-th device allocation of a pool fails as if the device had no memory, and neither the
//   pools nor the captures pause
static int ggml_cuda_pool_test_oom() {
    static const int n = ggml_cuda_env_int("GGML_CUDA_POOL_TEST_OOM", 0);
    return n;
}

struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    // pinned host memory in place of device memory, see alloc_host
    std::vector<ggml_cuda_buffer>      host_pool; // free
    std::unordered_map<void *, size_t> host_used;
    int64_t                            host_until = 0; // no device allocation before this time
    int64_t                            host_warn  = 0; // time of the last warning

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
        GGML_ASSERT(host_used.empty());
        if (!host_pool.empty()) {
            CUDA_CHECK(cudaDeviceSynchronize());
            for (const ggml_cuda_buffer & b : host_pool) {
                CUDA_CHECK(cudaFreeHost(b.ptr));
            }
        }
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    // clear_pool and invalidate_cuda_graphs: not while a CUDA graph is captured or about to be replayed
    bool can_flush() {
#ifdef USE_CUDA_GRAPH
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
        if (status != cudaStreamCaptureStatusNone) {
            return false;
        }
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            if (graph->session_planned) {
                return false;
            }
        }
#endif // USE_CUDA_GRAPH
        return true;
    }

    cudaError_t device_malloc(void ** ptr, size_t size) {
        if (ggml_cuda_pool_test_oom() > 0) {
            static std::atomic<int> n_test{0};
            if (++n_test % ggml_cuda_pool_test_oom() == 0) {
                return cudaErrorMemoryAllocation;
            }
        }
        return ggml_cuda_device_malloc(ptr, size, device);
    }

    // The device has no memory left, and the evaluation cannot stop here: with -sm tensor the other devices wait for this
    //   one. The kernels read and write pinned host memory over the bus: slower, with the same results.
    void * alloc_host(size_t size, size_t * actual_size) {
        size_t ibest = host_pool.size();
        for (size_t i = 0; i < host_pool.size(); ++i) {
            if (host_pool[i].size >= size && (ibest == host_pool.size() || host_pool[i].size < host_pool[ibest].size)) {
                ibest = i;
            }
        }
        ggml_cuda_buffer b;
        if (ibest < host_pool.size()) {
            b = host_pool[ibest];
            host_pool.erase(host_pool.begin() + ibest);
        } else {
            b.size = GGML_PAD(size, (size_t) 1 << 20);
            CUDA_CHECK(cudaHostAlloc(&b.ptr, b.size, cudaHostAllocPortable | cudaHostAllocMapped));
        }
        host_used[b.ptr] = b.size;
        *actual_size = b.size;
        return b.ptr;
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        if (host_until != 0 && ggml_time_us() < host_until) {
            return alloc_host(size, actual_size);
        }
        cudaError_t err = device_malloc(&ptr, look_ahead_size);
        if (err == cudaErrorMemoryAllocation && can_flush()) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            // only this context uses the buffers, and its graphs. cudaDeviceSynchronize is an error while another context captures one
            for (cudaStream_t stream : ctx.streams[device]) {
                if (stream != nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
            clear_pool();
            invalidate_cuda_graphs();
            err = device_malloc(&ptr, look_ahead_size);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const int64_t t_now = ggml_time_us();
            // one warning for failures that follow each other
            if (host_warn == 0 || t_now - host_warn > 60'000'000) {
                GGML_LOG_WARN("%s: device %d has no free memory for a buffer of %.2f MiB, using host memory (slower)\n", __func__,
                    device, size/1024.0/1024.0);
            }
            host_warn = t_now;
            if (ggml_cuda_pool_test_oom() == 0) {
                host_until = t_now + 10'000'000;
#ifdef USE_CUDA_GRAPH
                ggml_cuda_graph_pause_captures(device); // a graph would keep the host memory
#endif // USE_CUDA_GRAPH
            }
            return alloc_host(size, actual_size);
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        if (!host_used.empty()) {
            const auto it = host_used.find(ptr);
            if (it != host_used.end()) {
                host_pool.push_back({ it->first, it->second });
                host_used.erase(it);
                return;
            }
        }
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

static std::array<std::atomic<int>, GGML_CUDA_MAX_DEVICES> ggml_cuda_n_contexts = {};

int ggml_backend_cuda_context::n_on_device(int device) {
    return ggml_cuda_n_contexts[device].load(std::memory_order_relaxed);
}

bool ggml_cuda_has_concurrent_events(ggml_backend_cuda_context & ctx) {
    return !ctx.stream_context().concurrent_events.empty();
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
    ggml_cuda_n_contexts[device]++;
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // sweep every 5s during active use, evicting cuda graphs unused for >=10 min: a server between requests a person
    //   makes would otherwise capture its decode graphs again for every request (~50 ms at 4 GPUs); the keys are the
    //   first nodes of graphs built over the same tensors each time, so the map does not grow with that
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 600'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

// staging of ggml_backend_cuda_set_tensors_batch, per backend context
struct ggml_cuda_set_batch {
    void *         host     = nullptr; // pinned and mapped
    void *         host_dev = nullptr; // host as the device sees it
    void *         dev      = nullptr;
    size_t         size     = 0;
    unsigned int * done     = nullptr; // in host: the last batch the kernel finished
    unsigned int * done_dev = nullptr;
    unsigned int   seq      = 0;       // the last batch launched
};
static std::mutex ggml_cuda_set_batch_mutex;
static std::unordered_map<const ggml_backend_cuda_context *, ggml_cuda_set_batch> ggml_cuda_set_batches;

static void ggml_cuda_set_batch_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(ggml_cuda_set_batch_mutex);
    auto it = ggml_cuda_set_batches.find(ctx);
    if (it == ggml_cuda_set_batches.end()) {
        return;
    }
    ggml_cuda_set_device(ctx->device);
    // the kernel may still read the staging buffer
    CUDA_CHECK(cudaDeviceSynchronize());
    if (it->second.host != nullptr) {
        CUDA_CHECK(cudaFreeHost(it->second.host));
        CUDA_CHECK(cudaFree(it->second.dev));
    }
    ggml_cuda_set_batches.erase(it);
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    ggml_cuda_n_contexts[device]--;
    ggml_cuda_set_batch_free(this);

    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
        if (block_flags[i] != nullptr) {
            CUDA_CHECK(cudaFree(block_flags[i]));
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;
    bool owned = true; // false: device memory of the caller, see ggml_backend_cuda_buffer_from_dev_ptr

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        char       * dst;
        const char * src;
        size_t       row_size;
        size_t       stride_src;
        size_t       n_rows;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        if (c->stride_src == c->row_size || c->n_rows == 1) {
            memcpy(c->dst, c->src, c->row_size * c->n_rows);
        } else {
            for (size_t r = 0; r < c->n_rows; r++) {
                memcpy(c->dst + r*c->row_size, c->src + r*c->stride_src, c->row_size);
            }
        }
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        cudaStream_t strm[2] = { stream, staged_stream };
        std::vector<upload_chunk> chunks;

        if (row_size < staged_memcpy_chunk_size && n_rows > 1) {
            const size_t rows_per_chunk = staged_memcpy_chunk_size / row_size;
            const size_t n_chunks       = (n_rows + rows_per_chunk - 1) / rows_per_chunk;
            chunks.reserve(n_chunks);

            for (size_t r = 0, i = 0; r < n_rows; r += rows_per_chunk, i++) {
                const size_t chunk_rows = std::min(rows_per_chunk, n_rows - r);
                const int    s          = i % 2;
                char *       h          = staged_host_buf + s*staged_memcpy_chunk_size;

                chunks.push_back({ h, src + r*stride_src, row_size, stride_src, chunk_rows });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                if (stride_dst == row_size) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst + r*stride_dst, h, row_size*chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst + r*stride_dst, stride_dst, h, row_size, row_size, chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        } else {
            const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
            const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
            chunks.reserve(n_rows * chunks_per_row);

            for (size_t r = 0; r < n_rows; r++) {
                for (size_t c = 0; c < chunks_per_row; c++) {
                    const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                    const int    s      = (r*chunks_per_row + c) % 2;
                    char *       h      = staged_host_buf + s*staged_memcpy_chunk_size;

                    chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes, nbytes, 1 });
                    CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                    CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
        if (owned) {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    ggml_cuda_preload_modules(buft_ctx->device);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Latency path for small messages, tried ahead of try_allreduce. Null when peer access is
    // unavailable or the user disabled it, in which case try_allreduce handles every call.
    ggml_cuda_p2p_ar *          p2p_ar = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Reduce in F32 at every size: no BF16 round trip for large tensors (ggml_backend_meta_device_set_reduce_f32)
    bool                        reduce_f32 = false;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms; // never destroyed, see ggml_cuda_nccl_comms
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
        ggml_cuda_ar_pipeline_free(ar_pipeline);
        ggml_cuda_p2p_ar_free(p2p_ar);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
// Compress the payload to a 16-bit type for the reduction. Which one is faster is hardware dependent:
//   BF16 keeps the full FP32 exponent range, but before Ampere neither its conversion nor its addition
//   has native instructions, so both are emulated. FP16 is native as far back as Volta and carries three
//   more mantissa bits, but saturates at 65504 - a partial sum above that would turn into an infinity.
template <typename T>
static void ggml_backend_cuda_comm_allreduce_nccl_16bit(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, const int64_t ne,
        to_t_cuda_t<T> to_16, to_fp32_cuda_t to_fp32, ncclDataType_t nccl_type) {
    const size_t n_backends = comm_ctx->backends.size();

    ggml_cuda_pool_alloc<T> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(T), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }
}

static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    // the reductions below read and write F32, other types take the generic implementation of the meta backend
    if (tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // Type used to reduce large tensors. GGML_CUDA_AR_DTYPE selects it: bf16 (default), f16 or f32.
    enum ar_dtype { AR_BF16, AR_F16, AR_F32 };
    static const ar_dtype ar_dt = [] {
        const char * env = getenv("GGML_CUDA_AR_DTYPE");
        if (env == nullptr)          return AR_BF16;
        if (strcmp(env, "f32") == 0) return AR_F32;
        if (strcmp(env, "f16") == 0) return AR_F16;
        return AR_BF16;
    }();

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if (ar_dt == AR_F32 || comm_ctx->reduce_f32 ||
            (n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to 16 bit for the reduction:
    if (ar_dt == AR_F16) {
        ggml_backend_cuda_comm_allreduce_nccl_16bit<half>(comm_ctx, tensors, ne,
            ggml_get_to_fp16_cuda(GGML_TYPE_F32), ggml_get_to_fp32_cuda(GGML_TYPE_F16), ncclFloat16);
    } else {
        ggml_backend_cuda_comm_allreduce_nccl_16bit<nv_bfloat16>(comm_ctx, tensors, ne,
            ggml_get_to_bf16_cuda(GGML_TYPE_F32), ggml_get_to_fp32_cuda(GGML_TYPE_BF16), ncclBfloat16);
    }

    return true;
}

// AllGather via NCCL. srcs[i] holds device i's slice along dim 0, dsts[i] receives all slices concatenated.
// NCCL has no allgatherv, so uneven slices are handled with one broadcast per source inside a group.
static bool ggml_backend_cuda_comm_allgather_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** srcs, struct ggml_tensor ** dsts) {
    const size_t n_backends = comm_ctx->backends.size();

    const ggml_type type = dsts[0]->type;
    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32: nccl_type = ncclFloat; break;
        case GGML_TYPE_F16: nccl_type = ncclHalf;  break;
        case GGML_TYPE_I32: nccl_type = ncclInt32; break; // the top-k index rows of a token-split lightning indexer
        default:            return false;
    }

    const int64_t ne0    = dsts[0]->ne[0];
    const int64_t n_rows = ggml_nrows(dsts[0]);
    if (ne0 == 0 || n_rows == 0) {
        return true;
    }

    int64_t offset[GGML_CUDA_MAX_DEVICES + 1] = {0};
    bool    slices_equal = true;
    for (size_t i = 0; i < n_backends; ++i) {
        if (srcs[i] == nullptr || dsts[i] == nullptr) {
            return false;
        }
        if (srcs[i]->type != type || dsts[i]->type != type) {
            return false;
        }
        if (!ggml_is_contiguously_allocated(srcs[i]) || !ggml_is_contiguously_allocated(dsts[i])) {
            return false;
        }
        if (dsts[i]->ne[0] != ne0 || ggml_nrows(dsts[i]) != n_rows || ggml_nrows(srcs[i]) != n_rows) {
            return false;
        }
        offset[i + 1] = offset[i] + srcs[i]->ne[0];
        slices_equal &= srcs[i]->ne[0] == srcs[0]->ne[0];
    }
    if (offset[n_backends] != ne0) {
        return false;
    }

    // a single row is laid out exactly as an allgather wants it, no per-source offsets needed
    if (slices_equal && n_rows == 1) {
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllGather(srcs[i]->data, dsts[i]->data, srcs[i]->ne[0], nccl_type,
                comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t s = 0; s < n_backends; ++s) {
        if (srcs[s]->ne[0] == 0) {
            continue;
        }
        for (int64_t r = 0; r < n_rows; ++r) {
            for (size_t i = 0; i < n_backends; ++i) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                const void * sendbuf = (const char *) srcs[i]->data + r*srcs[i]->nb[1];
                void       * recvbuf =       (char *) dsts[i]->data + r*dsts[i]->nb[1] + offset[s]*dsts[i]->nb[0];
                NCCL_CHECK(ncclBroadcast(sendbuf, recvbuf, srcs[s]->ne[0], nccl_type, s,
                    comm_ctx->comms[i], cuda_ctx->stream()));
            }
        }
    }
    NCCL_CHECK(ncclGroupEnd());

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    // the pipeline sends F32 tensors as BF16; the meta backend's own reduction stays in F32
    if (comm_ctx->reduce_f32) {
        return false;
    }
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

#ifdef GGML_USE_NCCL
// NCCL allocates the buffers of some kernels at the first all-reduce that uses them (132 MiB per GPU for GenK at 12 channels).
//   Without memory that all-reduce fails, and the communicator with it: run one while the contexts are created, a failure
//   there still leaves the other implementations.
static ncclResult_t ggml_cuda_nccl_claim_memory(const std::vector<ncclComm_t> & comms, const std::vector<int> & dev_ids) {
    constexpr size_t ne = 1024*1024; // F32, enough for NCCL to pick the kernels of the large reductions

    std::vector<void *>       data(dev_ids.size(), nullptr);
    std::vector<cudaStream_t> streams(dev_ids.size(), nullptr);

    bool ok = true;
    for (size_t i = 0; i < dev_ids.size() && ok; ++i) {
        ggml_cuda_set_device(dev_ids[i]);
        ok = cudaMalloc(&data[i], ne*sizeof(float)) == cudaSuccess &&
             cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking) == cudaSuccess &&
             cudaMemsetAsync(data[i], 0, ne*sizeof(float), streams[i]) == cudaSuccess;
    }

    ncclResult_t rc = ncclSuccess;
    if (ok) {
        rc = ncclGroupStart();
        for (size_t i = 0; i < dev_ids.size() && rc == ncclSuccess; ++i) {
            rc = ncclAllReduce(data[i], data[i], ne, ncclFloat, ncclSum, comms[i], streams[i]);
        }
        const ncclResult_t rc_end = ncclGroupEnd();
        rc = rc == ncclSuccess ? rc_end : rc;
    }

    for (size_t i = 0; i < dev_ids.size(); ++i) {
        ggml_cuda_set_device(dev_ids[i]);
        if (streams[i] != nullptr) {
            if (rc == ncclSuccess) {
                ok = cudaStreamSynchronize(streams[i]) == cudaSuccess && ok;
            }
            (void)cudaStreamDestroy(streams[i]);
        }
        if (data[i] != nullptr && rc == ncclSuccess) {
            (void)cudaFree(data[i]); // after a failure a rank may still use its buffer
        }
    }
    if (!ok) {
        (void)cudaGetLastError();
    }
    return rc;
}

// One set of communicators per set of devices for the whole process, shared by its contexts and never destroyed:
//   ncclCommDestroy, and ncclCommAbort alike, could wait forever on a proxy thread (NCCL 2.32 on Windows) when a
//   context was freed before the process exited. NCCL orders the operations of a communicator across streams.
static const std::vector<ncclComm_t> * ggml_cuda_nccl_comms(const std::vector<int> & dev_ids, ncclResult_t & rc) {
    static std::mutex mtx;
    static std::map<std::vector<int>, std::vector<ncclComm_t>> cliques;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cliques.find(dev_ids);
    if (it != cliques.end()) {
        return &it->second;
    }
    std::vector<ncclComm_t> comms(dev_ids.size());
    rc = ncclCommInitAll(comms.data(), (int) comms.size(), dev_ids.data());
    if (rc == ncclSuccess) {
        rc = ggml_cuda_nccl_claim_memory(comms, dev_ids);
    }
    if (rc != ncclSuccess) {
        return nullptr;
    }
    return &cliques.emplace(dev_ids, std::move(comms)).first->second;
}
#endif // GGML_USE_NCCL

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    ncclResult_t rc = ncclSuccess;
    const std::vector<ncclComm_t> * comms = ggml_cuda_nccl_comms(ret->dev_ids, rc);
    if (comms != nullptr) {
        ret->comms = *comms;
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    ggml_cuda_preload_modules_close();
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Default: NCCL where it is compiled in, on every platform (its init falls back to internal itself). The internal
        //   pipeline takes 2 devices only, so with more it ends on the meta-backend butterfly: on Windows at 4 GPUs that
        //   cost prefill 37-53% (Qwen3.8-27B F16, gemma-4-31B, Muse-Glimmer).
#if defined(GGML_USE_NCCL)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(GGML_USE_NCCL)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    // Independent of the mode above: small messages are latency-bound, where a ring loses badly
    // to a single round of direct peer writes. Declines fall through to the selected mode.
    ret->p2p_ar = ggml_cuda_p2p_ar_init(ret->dev_ids.data(), ret->dev_ids.size());

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    ggml_cuda_preload_modules_close();
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    // The one-shot P2P path only claims small, contiguous F32 messages; anything it declines
    // falls through to the mode chosen by the init chain.
    if (comm_ctx->p2p_ar != nullptr &&
            ggml_cuda_p2p_ar_allreduce(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors)) {
        return true;
    }

    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// Two-step form for the meta backend's launch threads: only the one-shot P2P path can be split by
// rank, so prepare declines whatever that path declines and the caller uses the one-step form.
static bool ggml_backend_cuda_comm_allreduce_prepare(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    ggml_cuda_preload_modules_close();
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->p2p_ar != nullptr &&
        ggml_cuda_p2p_ar_prepare(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors);
}

static void ggml_backend_cuda_comm_set_reduce_f32(void * comm_ctx_v, bool reduce_f32) {
    if (comm_ctx_v != nullptr) {
        static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v)->reduce_f32 = reduce_f32;
    }
}

static void ggml_backend_cuda_comm_allreduce_launch(void * comm_ctx_v, struct ggml_tensor ** tensors, size_t rank) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    ggml_cuda_p2p_ar_launch(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors, rank);
}

static bool ggml_backend_cuda_comm_allgather_tensor(void * comm_ctx_v, struct ggml_tensor ** srcs, struct ggml_tensor ** dsts) {
    ggml_cuda_preload_modules_close();
    if (comm_ctx_v == nullptr) {
        return false;
    }
#ifdef GGML_USE_NCCL
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->backends.size() > GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    // the logits of a backend sampler, every decoded token: ~15 us through peer memory against ~45 us for NCCL's ring
    if (ggml_cuda_p2p_ar_allgather(comm_ctx->p2p_ar, comm_ctx->backends.data(), srcs, dsts)) {
        return true;
    }
    // no communicators with GGML_CUDA_ALLREDUCE=internal/none or a failed NCCL init: the meta backend gathers with copies
    if (comm_ctx->comms.empty()) {
        return false;
    }
    return ggml_backend_cuda_comm_allgather_nccl(comm_ctx, srcs, dsts);
#else
    GGML_UNUSED(srcs);
    GGML_UNUSED(dsts);
    return false;
#endif // GGML_USE_NCCL
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (!ggml_cuda_expert_cpu_host_free(buffer->context)) {
        CUDA_CHECK(cudaFreeHost(buffer->context));
    }
}

// a buffer from ggml_cuda_expert_cpu_host_alloc: its expert weights go on the NUMA nodes before anything writes them
static enum ggml_status ggml_backend_cuda_host_buffer_place_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src == nullptr) {
        ggml_cuda_expert_cpu_place(tensor);
    }
    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(buffer);
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // GGML_CUDA_EXPERT_CPU: the host experts are placed on the NUMA nodes first and pinned later, see expert-cpu.cuh
    void * ptr = ggml_cuda_expert_cpu_host_alloc(size);
    const bool place = ptr != nullptr;
    if (!place) {
        ptr = ggml_cuda_host_malloc(size);
    }

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;
    if (place) {
        buffer->iface.init_tensor = ggml_backend_cuda_host_buffer_place_tensor;
    }

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ NULL, // SIZE_MAX: on Windows 4 GiB parts run out of pinned memory long before one large allocation does
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// whether the converted src1 of a cuBLAS matmul is kept in ctx.cublas_src1. Only the memory of graph tensors is followed
//   by the invalidation, not a pool copy that a caller passes in (the experts of MUL_MAT_ID)
static bool ggml_cuda_cublas_keep_src1(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const char * src1_base = src1->buffer ? (const char *) ggml_backend_buffer_get_base(src1->buffer) : nullptr;
    return !ggml_cuda_info().devices[ctx.device].vmm && src1_base != nullptr && (const char *) src1->data >= src1_base &&
        (const char *) src1->data + ggml_nbytes(src1) <= src1_base + ggml_backend_buffer_get_size(src1->buffer);
}

// the key of the converted src1 in ctx.cublas_src1, and the strides of the copy in elements
static void ggml_cuda_cublas_store_src1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type compute_type,
        const int64_t s11, const int64_t s12, const int64_t s13, const bool cont_2, const int32_t * shifts) {
    auto & cached = ctx.cublas_src1;
    cached.owner     = src1->view_src ? src1->view_src : src1;
    cached.data      = src1->data;
    cached.nbytes    = ggml_nbytes(src1);
    cached.type      = compute_type;
    cached.stream_no = ctx.curr_stream_no;
    std::copy_n(src1->ne, GGML_MAX_DIMS, cached.ne);
    std::copy_n(src1->nb, GGML_MAX_DIMS, cached.nb);
    cached.s11       = s11;
    cached.s12       = s12;
    cached.s13       = s13;
    cached.cont_2    = cont_2;
    cached.shifts    = shifts;
}

// whether a cuBLAS matmul in f16 has to accept src1 values past the f16 range: the graph asked for BF16
static bool ggml_cuda_cublas_src1_needs_shifts(const ggml_type compute_type, const ggml_tensor * src1, const ggml_tensor * dst) {
    return compute_type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && ggml_prec_get_acc(dst) == GGML_PREC_BF16;
}

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    // the matmul before may have converted the same input, e.g. q, k and v of one norm, or a GLU written it
    auto & cached = ctx.cublas_src1;
    const ggml_tensor * src1_owner = src1->view_src ? src1->view_src : src1;
    const bool keep_src1 = ggml_cuda_cublas_keep_src1(ctx, src1);
    const bool shift_src1 = ggml_cuda_cublas_src1_needs_shifts(compute_type, src1, dst);
    const int32_t * src1_shifts = nullptr;

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else if (keep_src1 && cached.buf && cached.owner == src1_owner && cached.data == src1->data &&
            cached.type == compute_type && cached.stream_no == ctx.curr_stream_no && (!shift_src1 || cached.shifts != nullptr) &&
            std::equal(std::begin(cached.ne), std::end(cached.ne), src1->ne) &&
            std::equal(std::begin(cached.nb), std::end(cached.nb), src1->nb)) {
        src1_ptr       = (const cuda_t *) cached.buf->get();
        s11            = cached.s11;
        s12            = cached.s12;
        s13            = cached.s13;
        is_src1_cont_2 = cached.cont_2;
        src1_shifts    = cached.shifts;
    } else {
        // the shifts of the rows follow the copy
        const size_t shifts_offset = GGML_PAD(ggml_nelements(src1)*sizeof(cuda_t), sizeof(int32_t));
        const size_t src1_size     = shifts_offset + (shift_src1 ? ggml_nrows(src1)*sizeof(int32_t) : 0);
        cuda_t * src1_conv = nullptr;
        if (keep_src1) {
            cached.buf.reset();
            cached.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), src1_size);
            src1_conv  = (cuda_t *) cached.buf->get();
        } else {
            src1_conv  = src1_alloc.alloc(src1_size/sizeof(cuda_t));
        }

        if (shift_src1) {
            if constexpr (compute_type == GGML_TYPE_F16) {
                int32_t * shifts = (int32_t *) ((char *) src1_conv + shifts_offset);
                ggml_cuda_f32_to_fp16_shift_rows((const float *) src1->data, src1_conv, shifts, ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
                src1_shifts = shifts;
            }
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        } else if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_conv, ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_conv, ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_conv;

        if (keep_src1) {
            ggml_cuda_cublas_store_src1(ctx, src1, compute_type, s11, s12, s13, is_src1_cont_2, src1_shifts);
        }
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && ne03 == 1 && ne02 > 1 && is_src0_cont_2 && is_src1_cont_2) {
        // src0 is broadcast across dim 3 only and src0, src1 are contiguous across dim 2
        // use one cublasGemmStridedBatchedEx per dim 3 index
        const int64_t stride_c = nb2 / sizeof(float); // in elements, also for an output in the compute type
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            CUBLAS_CHECK(
            cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr,           cu_data_type_a, s01, s02,       // strideA
                           src1_ptr + i13*s13, cu_data_type_b, s11, s12,       // strideB
                    beta,   dst_ptr + i13*nbd3, cu_data_type,   ldc, stride_c, // strideC
                    ne12,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else {
        const size_t nb02_eff = s02 * sizeof(cuda_t);
        const size_t nb03_eff = s03 * sizeof(cuda_t);
        const size_t nb12_eff = s12 * sizeof(cuda_t);
        const size_t nb13_eff = s13 * sizeof(cuda_t);

        // cublasGemmBatchedEx receives device pointer arrays and cannot inspect per-batch alignment on the host;
        // on architectures with 16-byte-aligned kernels (e.g. Blackwell TMA), unaligned batch pointers silently corrupt results.
        const bool batched_ptrs_aligned =
            ((uintptr_t) src0_ptr % 16 == 0) && (ne02 == 1 || nb02_eff % 16 == 0) && (ne03 == 1 || nb03_eff % 16 == 0) &&
            ((uintptr_t) src1_ptr % 16 == 0) && (ne12 == 1 || nb12_eff % 16 == 0) && (ne13 == 1 || nb13_eff % 16 == 0) &&
            ((uintptr_t)  dst_ptr % 16 == 0) && (ne12 == 1 || nbd2     % 16 == 0) && (ne13 == 1 || nbd3     % 16 == 0);

        if (batched_ptrs_aligned) {
            // use cublasGemmBatchedEx
            const int64_t ne23 = ne12*ne13;

            ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
            ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

            const int threads_x = 16;
            const int threads_y = 16;
            const dim3 block_dims(threads_x, threads_y);

            const dim3 grid_dims(
                (ne13 + threads_x - 1) / threads_x,
                (ne12 + threads_y - 1) / threads_y
            );
            k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                    src0_ptr, src1_ptr, dst_ptr,
                    ptrs_src.get(), ptrs_dst.get(),
                    ne12, ne13,
                    ne23,
                    nb02_eff, nb03_eff,
                    nb12_eff, nb13_eff,
                    nbd2, nbd3,
                    r2, r3);

            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
            cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                           (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                    beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                    ne23,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const int64_t i03 = i13 / r3;
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i02 = i12 / r2;
                    const char * a_i = (const char *) src0_ptr + i02*nb02_eff + i03*nb03_eff;
                    const char * b_i = (const char *) src1_ptr + i12*nb12_eff + i13*nb13_eff;
                          char * c_i = (      char *)  dst_ptr + i12*nbd2     + i13*nbd3;
                    if (compute_type == GGML_TYPE_F32) {
                        CUBLAS_CHECK(
                            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    (const float *) alpha, (const float *) a_i, s01,
                                                           (const float *) b_i, s11,
                                    (const float *) beta,  (float       *) c_i, ldc));
                    } else {
                        CUBLAS_CHECK(
                            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    alpha, a_i, cu_data_type_a, s01,
                                           b_i, cu_data_type_b, s11,
                                    beta,  c_i, cu_data_type,   ldc,
                                    cu_compute_type,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                }
            }
        }
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }

    if (src1_shifts != nullptr) {
        ggml_cuda_unshift_rows(dst_ddf, src1_shifts, ne0, ggml_nrows(dst), main_stream);
    }
}

// the type cuBLAS runs a MUL_MAT in, which src1 is converted to unless it has it
static ggml_type ggml_cuda_mul_mat_cublas_compute_type(const int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16, except on Volta: its F16 GEMM accumulates in F32
    //   (prefer_f32_output) and an F32 src1 is converted with ggml_cuda_f32_to_fp16_shift_rows, which keeps its range
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16 && (cc != GGML_CUDA_CC_VOLTA || src1->type == GGML_TYPE_BF16)) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    // read once: a getenv takes a lock and scans the environment, and this runs for every cuBLAS matmul
    static const ggml_type env_type = [] {
        const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        if (env_c == nullptr) {
            return GGML_TYPE_COUNT;
        }
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            return GGML_TYPE_F32;
        }
        if (env_cpp == "f16" || env_cpp == "fp16") {
            return GGML_TYPE_F16;
        }
        if (env_cpp == "bf16") {
            return GGML_TYPE_BF16;
        }
        if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
        return GGML_TYPE_COUNT;
    }();
    if (env_type != GGML_TYPE_COUNT) {
        compute_type = env_type;
    }
    return compute_type;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;

    const ggml_type compute_type = ggml_cuda_mul_mat_cublas_compute_type(ctx.device, src0, src1, dst);

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

// A quantized gate and up only fuse on mul_mat_vec_q, which reads the activations through the q8_1 copy that it makes
//   before its kernel writes: the GLU output may take their memory, as ggml-alloc does once the up projection is the
//   last reader (the gemma 4 MoE dense MLP)
static const ggml_tensor * ggml_cuda_glu_activations_may_alias(const ggml_tensor * ffn_up) {
    return ggml_is_quantized(ffn_up->src[0]->type) ? ffn_up->src[1] : nullptr;
}

// a matmul with quantization scales or a BF16 src1: only its own op and ggml_cuda_try_fuse_mm_ext run one
static bool ggml_cuda_mm_is_ext(const ggml_tensor * mm) {
    return (mm->op == GGML_OP_MUL_MAT || mm->op == GGML_OP_MUL_MAT_ID) &&
        (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr || mm->src[1]->type == GGML_TYPE_BF16);
}

// ext_ok: for a caller that passes the scales on to the kernel
static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr, const bool ext_ok = false) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (!ext_ok && (ggml_cuda_mm_is_ext(tensor) || (gate != nullptr && ggml_cuda_mm_is_ext(gate)))) {
        return false;
    }

    // a pool of cached experts is gathered inside ggml_cuda_mul_mat_id, the fused path would read it stale
    if (ggml_cuda_expert_cache_is(src0)) {
        return false;
    }

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    // the fused MMVF kernels read an F32 src1 only, a BF16 src1 runs unfused
    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID keeps the MUL_MAT rule here
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

// cache_ok: the caller passes a pool of cached experts its gathered ids, see ggml_cuda_expert_cache_remap
// ext_ok: for a caller that passes the scales on to the kernel
static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const bool with_gate = false, const bool cache_ok = false,
        const bool ext_ok = false) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (!ext_ok && ggml_cuda_mm_is_ext(tensor)) {
        return false;
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // a pool of cached experts is gathered inside ggml_cuda_mul_mat_id, the fused path would read it stale
    if (ggml_cuda_expert_cache_is(src0) && !cache_ok) {
        return false;
    }

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    // a fused gate can lose to two launches, depending on the arch, type and grid
    if (with_gate) {
        const bool    mul_mat_id    = tensor->op == GGML_OP_MUL_MAT_ID;
        const int64_t nchannels_dst = mul_mat_id ? dst->ne[1] : dst->ne[2];
        if ((!mul_mat_id || dst->ne[2] == 1) &&
                !ggml_cuda_should_fuse_mmvq_gate(src0->type, cc, src0->ne[1], nchannels_dst, dst->ne[3], mul_mat_id)) {
            return false;
        }
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_cuda_mm_is_ext(up) || ggml_cuda_mm_is_ext(gate) || ggml_cuda_mm_is_ext(shared_up) || ggml_cuda_mm_is_ext(shared_gate) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= ggml_cuda_mmvq_get_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

enum ggml_cuda_mul_mat_path {
    GGML_CUDA_MUL_MAT_PATH_CUBLAS,
    GGML_CUDA_MUL_MAT_PATH_SHORT_ROWS,
    GGML_CUDA_MUL_MAT_PATH_SMALL_K,
    GGML_CUDA_MUL_MAT_PATH_MMVF,
    GGML_CUDA_MUL_MAT_PATH_MMVF_TRANSPOSED,
    GGML_CUDA_MUL_MAT_PATH_MMF,
    GGML_CUDA_MUL_MAT_PATH_MMVQ,
    GGML_CUDA_MUL_MAT_PATH_MMQ_FEW,
    GGML_CUDA_MUL_MAT_PATH_MMQ,
};

// the kernel ggml_cuda_mul_mat runs a MUL_MAT without the Hadamard hint on
static ggml_cuda_mul_mat_path ggml_cuda_mul_mat_choose(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // rows of a few values (the weighted sum of a depth mix): one thread per row beats a warp per row and batched cuBLAS
    if (ggml_cuda_should_use_mul_mat_short_rows(src0, src1, dst)) {
        return GGML_CUDA_MUL_MAT_PATH_SHORT_ROWS;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return GGML_CUDA_MUL_MAT_PATH_CUBLAS;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ (Ampere+,
    //   never Volta)
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        return GGML_CUDA_MUL_MAT_PATH_MMVF;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        return GGML_CUDA_MUL_MAT_PATH_MMVF_TRANSPOSED;
    }
    // a tiny inner dimension and few rows over many columns (the hyper-connection stream mix): one thread per column
    if (ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {
        return GGML_CUDA_MUL_MAT_PATH_SMALL_K;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        return GGML_CUDA_MUL_MAT_PATH_MMF;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        return GGML_CUDA_MUL_MAT_PATH_MMVQ;
    }
    if (use_mmq_few) {
        return GGML_CUDA_MUL_MAT_PATH_MMQ_FEW;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        return GGML_CUDA_MUL_MAT_PATH_MMQ;
    }
    return GGML_CUDA_MUL_MAT_PATH_CUBLAS;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue or cuBLASLt fp8 fold),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    switch (ggml_cuda_mul_mat_choose(ctx, src0, src1, dst)) {
        case GGML_CUDA_MUL_MAT_PATH_CUBLAS:
            // cuBLASLt FP8 GEMM, Ada+ only: on Volta it returns false and FP8 goes through the f16 conversion for cuBLAS
            if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
                const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
                const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
                if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
                    return weight_scale != nullptr;
                }
            }
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
            break;
        case GGML_CUDA_MUL_MAT_PATH_SMALL_K:
            ggml_cuda_mul_mat_small_k(ctx, src0, src1, dst);
            break;
        case GGML_CUDA_MUL_MAT_PATH_SHORT_ROWS:
            ggml_cuda_mul_mat_short_rows(ctx, src0, src1, dst);
            break;
        case GGML_CUDA_MUL_MAT_PATH_MMVF:
            ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
            break;
        case GGML_CUDA_MUL_MAT_PATH_MMVF_TRANSPOSED: {
            ggml_tensor dst_vec = *dst;
            dst_vec.ne[0] = src1->ne[1];
            dst_vec.ne[1] = 1;
            dst_vec.nb[1] = dst_vec.nb[0]*src1->ne[1];
            dst_vec.nb[2] = dst_vec.nb[1];
            dst_vec.nb[3] = dst_vec.nb[1];
            ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        } break;
        case GGML_CUDA_MUL_MAT_PATH_MMF:
            ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
            break;
        case GGML_CUDA_MUL_MAT_PATH_MMVQ: {
            const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst, /*with_gate =*/ false, /*cache_ok =*/ false, /*ext_ok =*/ true);
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
            return fold;
        }
        case GGML_CUDA_MUL_MAT_PATH_MMQ_FEW:
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        case GGML_CUDA_MUL_MAT_PATH_MMQ:
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
    }
    return false;
}

// The GLU of an FFN whose down projection follows on cuBLAS in f16 also writes the f16 copy of its output that the
//   matmul would convert, as the entry of ctx.cublas_src1 the matmul looks up
//   A GLU whose bias ADDs ggml_cuda_try_fuse_glu_bias skipped (ctx.glu_bias) always runs here, with or without the copy.
static bool ggml_cuda_glu_with_f16_copy(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * glu = cgraph->nodes[i];
    ggml_cuda_glu_bias bias;
    if (ctx.glu_bias.glu == glu && glu != nullptr) {
        bias = ctx.glu_bias;
        ctx.glu_bias = {};
    }
    const auto plain = [&]() {
        if (bias.glu != nullptr) {
            ggml_cuda_op_glu_bias(ctx, glu, bias, nullptr);
            return true;
        }
        return false;
    };
    if (glu->op != GGML_OP_GLU || i + 1 >= cgraph->n_nodes || !ggml_cuda_op_glu_f16_copy_supported(glu)) {
        return plain();
    }
    const ggml_tensor * mm = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != glu || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            ggml_cuda_op_mul_mat_use_fwht(mm) || !ggml_cuda_cublas_keep_src1(ctx, glu)) {
        return plain();
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (ggml_cuda_mul_mat_choose(ctx, mm->src[0], glu, mm) != GGML_CUDA_MUL_MAT_PATH_CUBLAS ||
            ggml_cuda_mul_mat_cublas_compute_type(ctx.device, mm->src[0], glu, mm) != GGML_TYPE_F16 ||
            ggml_cuda_cublas_src1_needs_shifts(GGML_TYPE_F16, glu, mm)) {
        return plain();
    }

    auto & cached = ctx.cublas_src1;
    cached.buf.reset();
    cached.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), ggml_nelements(glu)*sizeof(half));
    if (bias.glu != nullptr) {
        ggml_cuda_op_glu_bias(ctx, glu, bias, (half *) cached.buf->get());
    } else {
        ggml_cuda_op_glu_f16_copy(ctx, glu, (half *) cached.buf->get());
    }
    // a contiguous input keeps its strides through the conversion
    ggml_cuda_cublas_store_src1(ctx, glu, GGML_TYPE_F16, glu->nb[1]/sizeof(float), glu->nb[2]/sizeof(float),
        glu->nb[3]/sizeof(float), ggml_is_contiguous_2(glu), /*shifts =*/ nullptr);
    return true;
}

// A float MUL_MAT_ID of ne2 <= MMVF_MAX_BATCH_SIZE tokens on mul_mat_vec_f. On Volta mul_mat_f launches a block per row
//   tile and expert, and at one token nearly all of them only scan the ids: F16 256 experts, 8 used, down 2048 x 128
//   27.6 -> 7.0 us, gate 128 x 2048 15.4 -> 9.6. From 2 tokens the down loses (31.7 vs 55.1 us), so F16 stays on
//   mul_mat_f where it takes the matrix. BF16 and F32 have no mul_mat_f there and would sort on the host instead (BF16
//   down at 1/8 tokens 123/711 -> 7.7/203 us). GGML_CUDA_NO_MMID_MMVF=1 restores that on Volta.
static bool ggml_cuda_mul_mat_id_use_mmvf(const ggml_tensor * src0, const ggml_type type_src1, const int64_t ne2, const int cc) {
    // FP8 experts, float experts on AMD, BF16 experts with a BF16 src1
    if (ggml_cuda_should_use_mmvf(src0, type_src1, cc, WARP_SIZE, ne2, /*mul_mat_id =*/ true)) {
        return true;
    }
    static const bool disabled = getenv("GGML_CUDA_NO_MMID_MMVF") != nullptr;
    const bool is_volta = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
    if (disabled || !is_volta || type_src1 != GGML_TYPE_F32 ||
            (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16)) {
        return false;
    }
    // the half2/float2 loads of mul_mat_vec_f
    const size_t ts = ggml_type_size(src0->type);
    if (src0->ne[0] % 2 != 0 || src0->nb[0] != ts || src0->nb[1] % (2*ts) != 0 || src0->nb[2] % (2*ts) != 0 ||
            src0->nb[3] % (2*ts) != 0) {
        return false;
    }
    return src0->type != GGML_TYPE_F16 || ne2 == 1 ||
        !ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, ne2, /*mul_mat_id=*/true);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_mul_mat_id_use_mmvf(src0, src1->type, dst->ne[2], cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    // looked up here, not on entry: ggml_cuda_graph_check_compability calls this for every MUL_MAT_ID
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (src1->type == GGML_TYPE_F32 &&
            ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true, dst->src[2]->ne[0])) {
        return false;
    }

    return true;
}

// A pool of cached experts: bring in the routed ones and return the ids to read the pool with, unless an earlier
//   MUL_MAT_ID of the same ids has done that for it
static void ggml_cuda_expert_cache_remap(ggml_backend_cuda_context & ctx, const ggml_tensor * pool, const ggml_tensor * ids,
        ggml_tensor * ids_remap) {
    for (size_t k = 0; k < ctx.expert_cache_ahead.size(); k++) {
        if (ctx.expert_cache_ahead[k].pool == pool && ctx.expert_cache_ahead[k].ids == ids) {
            *ids_remap = ctx.expert_cache_ahead[k].remap;
            ctx.expert_cache_ahead.erase(ctx.expert_cache_ahead.begin() + k);
            return;
        }
    }
    ggml_cuda_expert_cache_gather(ctx, pool, ids, ids_remap);
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    // src0 is a pool of cached experts: read it through remapped ids
    ggml_tensor ids_remap;
    if (ggml_cuda_expert_cache_is(src0)) {
        // the weight scales are per expert of the model, a pool has fewer slots than that
        GGML_ASSERT(ggml_get_src_scale(dst, 0) == nullptr && "a pool of cached experts does not support weight scales");
        ggml_cuda_expert_cache_remap(ctx, src0, ids, &ids_remap);
        ids = &ids_remap;
    } else if (ggml_cuda_expert_cache_is_warm(src0)) {
        // a whole staged copy of a pooled weight: its pool takes the experts this ubatch routed to most
        ggml_cuda_expert_cache_warm(ctx, src0, ids);
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    // the scales are per expert of the graph, so not with the remapped ids of a pool of cached experts
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL && ids == dst->src[2] &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst, /*with_gate =*/ false, /*cache_ok =*/ false, /*ext_ok =*/ true);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_mul_mat_id_use_mmvf(src0, src1->type, ne2, cc)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 &&
                ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true, ids->ne[0])) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    // the gather indices for the sorted src1 rows, then the scatter indices back to dst
    std::vector<int32_t> ids_to_sorted_host(2*ne_get_rows);
    int32_t * ids_from_sorted_host = ids_to_sorted_host.data() + ne_get_rows;

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // every slot of a token that names the expert gets a row of its own, also when an expert repeats within the row.
    //   A counting sort: count the rows of each expert, then place the slots in (token, slot) order, so the rows of an
    //   expert keep that order. A scan of experts x tokens x slots took 24 ms for 4096 tokens of 8 of 256 experts.
    //   A skipped slot (id -1) has no sorted row, it takes the zero row after the sorted rows.
    const auto expert_of = [&](const int64_t i12, const int64_t iex) {
        return *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
    };
    int64_t ne_sorted = 0;
    for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = expert_of(i12, iex);
            GGML_ASSERT(expert_to_use >= -1 && expert_to_use < ne02);
            if (expert_to_use >= 0) {
                tokens_per_expert[expert_to_use]++;
                ne_sorted++;
            }
        }
    }
    std::vector<int32_t> expert_next_row(ne02);
    for (int64_t i02 = 1; i02 < ne02; ++i02) {
        expert_next_row[i02] = expert_next_row[i02 - 1] + tokens_per_expert[i02 - 1];
    }
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = expert_of(i12, iex);
            if (expert_to_use < 0) {
                ids_from_sorted_host[i12*n_expert_used + iex] = (int32_t) ne_sorted;
                continue;
            }
            const int32_t row = expert_next_row[expert_to_use]++;
            ids_from_sorted_host[i12*n_expert_used + iex] = row;
            ids_to_sorted_host[row] = i12*ne11 + iex % ne11;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
static __global__ void mul_mat_scale_dense(float * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] *= *(const float *) ((const char *) scale + si);
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
static __global__ void mul_mat_scale_id(float * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] *= *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride);
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float       * dst_d   = (float       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

// MLA's up-projection to f16 keys or values (ggml_mla_up): one strided-batched GEMM over the heads, the latents shared
//   by all of them (stride 0), f32 accumulation, f16 output straight into the rows of the result; then the shared part
//   (the rope part of the keys) copied after the projected rows of each head. A q8_0 cache is converted to f16 rows in
//   the pool first (the latents of 131072 cells: 128 MiB).
static __global__ void ggml_cuda_mla_up_pe(const half * pe, const int64_t s_pe, half * dst, const int64_t s1, const int64_t s2,
        const int m, const int n_pe) {
    const int64_t j = blockIdx.x;
    const int64_t h = blockIdx.y;
    for (int k = threadIdx.x; k < n_pe; k += blockDim.x) {
        dst[h*s2 + j*s1 + m + k] = pe[j*s_pe + k];
    }
}

static bool ggml_cuda_mla_up_supported(const ggml_tensor * op) {
    const ggml_tensor * w  = op->src[0];
    const ggml_tensor * c  = op->src[1];
    const ggml_tensor * pe = op->src[2];
    const auto rows_ok = [](const ggml_tensor * t) {
        return (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0) && t->nb[1] % ggml_type_size(t->type) == 0;
    };
    return op->type == GGML_TYPE_F16 && ggml_is_contiguous(op) && w->type == GGML_TYPE_F16 && ggml_is_contiguous(w) &&
        rows_ok(c) && (pe == nullptr || rows_ok(pe));
}

static void ggml_cuda_op_mla_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w  = dst->src[0];
    const ggml_tensor * c  = dst->src[1];
    const ggml_tensor * pe = dst->src[2];

    const int64_t n_lat  = w->ne[0];
    const int64_t m      = w->ne[1];
    const int64_t n_head = w->ne[2];
    const int64_t n_cell = c->ne[1];
    const size_t  ts     = sizeof(half);

    cudaStream_t   stream   = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(cublas_h, stream));

    // the rows of c and pe as f16 and their stride in halves: in place, or a q8_0 cache converted to contiguous rows
    ggml_cuda_pool_alloc<half> c_f16(ctx.pool());
    ggml_cuda_pool_alloc<half> pe_f16(ctx.pool());
    const auto f16_rows = [&](const ggml_tensor * t, ggml_cuda_pool_alloc<half> & buf, int64_t & ld) -> const half * {
        if (t->type == GGML_TYPE_F16) {
            ld = t->nb[1]/ts;
            return (const half *) t->data;
        }
        const size_t tts = ggml_type_size(t->type);
        buf.alloc(t->ne[0]*t->ne[1]);
        ggml_get_to_fp16_nc_cuda(t->type)(t->data, buf.get(), t->ne[0], t->ne[1], 1, 1,
            t->nb[1]/tts, t->nb[2]/tts, t->nb[3]/tts, stream);
        ld = t->ne[0];
        return buf.get();
    };
    int64_t ld_c = 0;
    const half * c_rows = f16_rows(c, c_f16, ld_c);

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    // column-major: w_h is n_lat x m (lda n_lat), c is n_lat x n_cell (ldb its row stride), the result of head h is
    //   (m + n_pe) x n_cell, of which the GEMM writes the first m rows
    CUBLAS_CHECK(
    cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            m, n_cell, n_lat,
            &alpha, w->data,   CUDA_R_16F, w->nb[1]/ts,   w->nb[2]/ts,
                    c_rows,    CUDA_R_16F, ld_c,          0,
            &beta,  dst->data, CUDA_R_16F, dst->nb[1]/ts, dst->nb[2]/ts,
            n_head, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (pe != nullptr) {
        int64_t ld_pe = 0;
        const half * pe_rows = f16_rows(pe, pe_f16, ld_pe);
        const dim3 blocks(n_cell, n_head, 1);
        ggml_cuda_mla_up_pe<<<blocks, 64, 0, stream>>>(pe_rows, ld_pe, (half *) dst->data,
            dst->nb[1]/ts, dst->nb[2]/ts, (int) m, (int) pe->ne[0]);
        CUDA_CHECK(cudaGetLastError());
    }
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT: {
                const bool scale_folded = ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_MUL_MAT_ID: {
                const bool scale_folded = ggml_cuda_mul_mat_id(ctx, dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_MEAN:
            ggml_cuda_op_get_rows_mean(ctx, dst);
            break;
        case GGML_OP_KQ_MASK:
            ggml_cuda_op_kq_mask(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_PAGE_TOP_K:
            ggml_cuda_op_page_top_k(ctx, dst);
            break;
        case GGML_OP_PAGE_STATS:
            ggml_cuda_op_page_stats(ctx, dst);
            break;
        case GGML_OP_MLA_UP:
            ggml_cuda_op_mla_up(ctx, dst);
            break;
        case GGML_OP_REL_POS_MASK:
            ggml_cuda_op_rel_pos_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

struct ggml_cuda_set_batch_entry {
    char *   dst;
    uint32_t offset; // of the bytes in the staging buffer
    uint32_t size;
};

// block b copies the bytes of entry b from the staging buffer to their tensor; the last block to finish tells the host
//   through done that the staging buffer may be written again
static __global__ void k_set_tensors_batch(const char * __restrict__ staging, unsigned int * ticket,
        volatile unsigned int * done, const unsigned int seq) {
    const ggml_cuda_set_batch_entry e = ((const ggml_cuda_set_batch_entry *) staging)[blockIdx.x];
    const char * src = staging + e.offset;
    if (((uintptr_t) e.dst % 16) == 0 && e.size % 16 == 0) {
        for (uint32_t i = 16*threadIdx.x; i < e.size; i += 16*blockDim.x) {
            *(int4 *) (e.dst + i) = *(const int4 *) (src + i);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < e.size; i += blockDim.x) {
            e.dst[i] = src[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ticket, 1) == gridDim.x - 1) {
            *ticket = 0;
            __threadfence_system();
            *done = seq;
        }
    }
}

// Small host inputs of one graph in one kernel launch instead of a copy each, which costs ~5 us of host time per copy
//   (more when the launch workers of all devices call into the driver at once), with the GPU idle between two decoded
//   tokens. The data is staged in pinned memory, so the caller may write it again at once, and the stream orders the
//   kernel before later work: no sync is needed after it. Up to 64 KiB the kernel reads the staging buffer in host
//   memory, above it a copy to the device goes first. false: nothing was copied (too many, too large or no memory).
//   GGML_CUDA_SET_TENSORS_BATCH=0 turns it off.
static bool ggml_backend_cuda_set_tensors_batch(ggml_backend_t backend, int n, ggml_tensor * const * tensors,
        const void * const * data, const size_t * sizes) {
#if defined(GGML_USE_MUSA)
    // no mapped pinned memory
    GGML_UNUSED_VARS(backend, n, tensors, data, sizes);
    return false;
#else
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_SET_TENSORS_BATCH");
        return env == nullptr || atoi(env) != 0;
    }();
    constexpr size_t max_bytes        = 4u << 20;
    constexpr size_t max_bytes_mapped = 64u << 10;
    constexpr size_t grow_bytes       = 256u << 10; // the inputs of a growing cache do not take a new buffer each time
    if (!enabled || n < 2 || n > 1024) {
        return false;
    }
    const size_t header = GGML_PAD(n*sizeof(ggml_cuda_set_batch_entry), 16);
    size_t total = header;
    for (int i = 0; i < n; i++) {
        total += GGML_PAD(sizes[i], 16);
    }
    if (total > max_bytes) {
        return false;
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_batch * b;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_set_batch_mutex);
        b = &ggml_cuda_set_batches[cuda_ctx];
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    if (b->host != nullptr) {
        // the previous batch has left the staging buffer: done by the time the caller synchronized, else wait
        if (*(volatile unsigned int *) b->done != b->seq) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    if (b->size < total) {
        if (b->host) {
            CUDA_CHECK(cudaFreeHost(b->host));
            CUDA_CHECK(cudaFree(b->dev));
            b->host = nullptr;
            b->dev  = nullptr;
            b->size = 0;
        }
        const size_t size = total <= max_bytes_mapped ? max_bytes_mapped : GGML_PAD(total, grow_bytes);
        // a word after the data for done, and the ticket of the blocks at the start of the device buffer
        const cudaError_t err = cudaMalloc(&b->dev, size + 16);
        if (err == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            b->dev = nullptr;
            return false;
        }
        CUDA_CHECK(err);
        CUDA_CHECK(cudaHostAlloc(&b->host, size + 16, cudaHostAllocPortable | cudaHostAllocMapped));
        b->size = size;
        CUDA_CHECK(cudaMemsetAsync(b->dev, 0, 16, stream));
        b->done = (unsigned int *) ((char *) b->host + b->size);
        *(volatile unsigned int *) b->done = b->seq;
        if (cudaHostGetDevicePointer(&b->host_dev, b->host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            b->host_dev = nullptr;
        }
        b->done_dev = b->host_dev ? (unsigned int *) ((char *) b->host_dev + b->size) : nullptr;
    }
    if (b->done_dev == nullptr) {
        return false; // the kernel cannot tell the host it is done
    }

    ggml_cuda_set_batch_entry * entries = (ggml_cuda_set_batch_entry *) b->host;
    size_t offset = header;
    for (int i = 0; i < n; i++) {
        ggml_tensor * t = tensors[i];
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
        entries[i] = { (char *) t->data, (uint32_t) offset, (uint32_t) sizes[i] };
        memcpy((char *) b->host + offset, data[i], sizes[i]);
        offset += GGML_PAD(sizes[i], 16);
    }

    const char * staging = (const char *) b->host_dev;
    if (total > max_bytes_mapped) {
        CUDA_CHECK(cudaMemcpyAsync((char *) b->dev + 16, b->host, total, cudaMemcpyHostToDevice, stream));
        staging = (const char *) b->dev + 16;
    }
    b->seq++;
    k_set_tensors_batch<<<n, 128, 0, stream>>>(staging, (unsigned int *) b->dev, (volatile unsigned int *) b->done_dev, b->seq);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif // defined(GGML_USE_MUSA)
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

// optional for the meta backend: puts experts copied in the unit-major layout of the host into rows
static void ggml_backend_cuda_unit_major_to_rows(ggml_backend_t backend, const ggml_tensor * tensor, int64_t e0, int64_t n_e) {
    ggml_cuda_unit_major_to_rows(*(ggml_backend_cuda_context *) backend->context, tensor, e0, n_e);
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_internal_async_serve(*cuda_ctx);

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    int  cc             = -1; // looked up at the first MUL_MAT_ID: cudaGetDevice is not free
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            if (cc < 0) {
                cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            }
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                prop.node_src_extra[j]     = cgraph->nodes[i]->src[j]->extra; // e.g. an expert cache warm tag
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    if (res) {
        graph->props_gen++;
    }
    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    // TODO: upper bound once fixed in the CUDA runtime
    if (ggml_cuda_info().runtime_version < 11080 || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

// a device had no memory for the executable of a capture: the last time, and when captures can start again
static std::atomic<int64_t> ggml_cuda_graph_oom_time[GGML_CUDA_MAX_DEVICES];
static std::atomic<int64_t> ggml_cuda_graph_retry_time[GGML_CUDA_MAX_DEVICES];

static bool ggml_cuda_graph_capture_paused(int device) {
    const int64_t t = ggml_cuda_graph_retry_time[device].load(std::memory_order_relaxed);
    return t != 0 && ggml_time_us() < t;
}

static void ggml_cuda_graph_pause_captures(int device) {
    ggml_cuda_graph_retry_time[device].store(ggml_time_us() + 10'000'000);
}

// GGML_CUDA_GRAPH_TEST_OOM=n: every n-th executable fails as if the device had no memory, and captures do not pause
static int ggml_cuda_graph_test_oom() {
    static const int n = ggml_cuda_env_int("GGML_CUDA_GRAPH_TEST_OOM", 0);
    return n;
}

// Create the executable of a captured graph. false: the device has no memory for it, the caller must run the nodes of the
//   capture (ggml_cuda_graph_run_nodes), as nothing of it ran yet.
static bool ggml_cuda_graph_instantiate(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx, cudaGraph_t cuda_graph) {
    const int device = cuda_ctx->device;
    ggml_cuda_graph_instance & instance = graph->instances[idx];
    instance.handle = nullptr;

#ifdef USE_CUDA_GRAPH_RUN_NODES
    if (ggml_cuda_graph_capture_paused(device)) {
        return false; // captures that were planned before the pause
    }
    if (ggml_cuda_graph_test_oom() > 0) {
        static std::atomic<int> n_test{0};
        if (++n_test % ggml_cuda_graph_test_oom() == 0) {
            return false;
        }
    }
#endif // USE_CUDA_GRAPH_RUN_NODES

    cudaError_t err = cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0);

    if (err == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        const int64_t t_now  = ggml_time_us();
        const int64_t t_prev = ggml_cuda_graph_oom_time[device].exchange(t_now);
        // one warning for failures that follow each other
        if (t_prev == 0 || t_now - t_prev > 60'000'000) {
            GGML_LOG_WARN("%s: device %d has no free memory for a CUDA graph, dropping unused graphs or running without one (slower)\n", __func__, device);
        }

        // the executables that were not used for a second, e.g. those of other prompt lengths
        size_t n_dropped = 0;
        for (auto & [key, other] : cuda_ctx->cuda_graphs) {
            if (other.get() != graph && t_now - other->last_used_time > 1'000'000 && !other->session_planned) {
                n_dropped += other->instances.size();
                other->clear_instances();
            }
        }
        if (n_dropped > 0) {
            GGML_LOG_DEBUG("%s: device %d: dropped %zu unused graphs\n", __func__, device, n_dropped);
            instance.handle = nullptr;
            err = cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0);
        }

#ifdef USE_CUDA_GRAPH_RUN_NODES
        if (err == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            instance.handle = nullptr;
            ggml_cuda_graph_pause_captures(device);
            GGML_LOG_DEBUG("%s: device %d: no new CUDA graphs for 10 s\n", __func__, device);
            return false;
        }
#endif // USE_CUDA_GRAPH_RUN_NODES
    }
    CUDA_CHECK(err);

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    instance.clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    return true;
}

// Launch the nodes of a captured graph on a stream, in an order that respects its edges. The launches are the captured ones,
//   so nothing is evaluated again and the kernels that wait for another device find the same launches there.
static void ggml_cuda_graph_run_nodes(cudaGraph_t cuda_graph, cudaStream_t stream, int device) {
#ifdef USE_CUDA_GRAPH_RUN_NODES
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));

    size_t n_edges = 0;
    CUDA_CHECK(cudaGraphGetEdges_v2(cuda_graph, nullptr, nullptr, nullptr, &n_edges));
    std::vector<cudaGraphNode_t>   from(n_edges);
    std::vector<cudaGraphNode_t>   to(n_edges);
    std::vector<cudaGraphEdgeData> edge_data(n_edges);
    if (n_edges > 0) {
        CUDA_CHECK(cudaGraphGetEdges_v2(cuda_graph, from.data(), to.data(), edge_data.data(), &n_edges));
    }

    std::unordered_map<cudaGraphNode_t, size_t> index;
    for (size_t i = 0; i < n_nodes; ++i) {
        index[nodes[i]] = i;
    }
    std::vector<std::vector<size_t>> next(n_nodes);
    std::vector<int>                 n_deps(n_nodes, 0);
    for (size_t i = 0; i < n_edges; ++i) {
        const size_t i_to = index.at(to[i]);
        next[index.at(from[i])].push_back(i_to);
        n_deps[i_to]++;
    }
    std::vector<size_t> order;
    order.reserve(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i) {
        if (n_deps[i] == 0) {
            order.push_back(i);
        }
    }
    for (size_t k = 0; k < order.size(); ++k) {
        for (const size_t i : next[order[k]]) {
            if (--n_deps[i] == 0) {
                order.push_back(i);
            }
        }
    }
    GGML_ASSERT(order.size() == n_nodes);

    if (ggml_cuda_graph_debug_enabled()) {
        GGML_LOG_DEBUG("%s: device %d: %zu nodes\n", __func__, device, n_nodes);
    }

    for (const size_t i : order) {
        // the driver API: the runtime does not know the kernels of cuBLAS
        const CUgraphNode node = nodes[i];
        CUgraphNodeType   type;
        CU_CHECK(cuGraphNodeGetType(node, &type));
        switch (type) {
            case CU_GRAPH_NODE_TYPE_KERNEL: {
                CUDA_KERNEL_NODE_PARAMS p = {};
                CU_CHECK(cuGraphKernelNodeGetParams(node, &p));
                CUlaunchConfig cfg = {};
                cfg.gridDimX       = p.gridDimX;
                cfg.gridDimY       = p.gridDimY;
                cfg.gridDimZ       = p.gridDimZ;
                cfg.blockDimX      = p.blockDimX;
                cfg.blockDimY      = p.blockDimY;
                cfg.blockDimZ      = p.blockDimZ;
                cfg.sharedMemBytes = p.sharedMemBytes;
                cfg.hStream        = stream;
                CUlaunchAttribute attr = {};
                if (ggml_cuda_info().devices[device].cc >= GGML_CUDA_CC_HOPPER) {
                    attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
                    CU_CHECK(cuGraphKernelNodeGetAttribute(node, attr.id, &attr.value));
                    if (attr.value.clusterDim.x*attr.value.clusterDim.y*attr.value.clusterDim.z > 1) {
                        cfg.attrs    = &attr;
                        cfg.numAttrs = 1;
                    }
                }
                CU_CHECK(cuLaunchKernelEx(&cfg, p.func != nullptr ? p.func : (CUfunction) p.kern, p.kernelParams,
                    p.kernelParams != nullptr ? nullptr : p.extra));
            } break;
            case CU_GRAPH_NODE_TYPE_MEMCPY: {
                CUDA_MEMCPY3D p = {};
                CU_CHECK(cuGraphMemcpyNodeGetParams(node, &p));
                CU_CHECK(cuMemcpy3DAsync(&p, stream));
            } break;
            case CU_GRAPH_NODE_TYPE_MEMSET: {
                CUDA_MEMSET_NODE_PARAMS p = {};
                CU_CHECK(cuGraphMemsetNodeGetParams(node, &p));
                const size_t pitch = p.height > 1 ? p.pitch : p.width*p.elementSize;
                switch (p.elementSize) {
                    case 1:  CU_CHECK(cuMemsetD2D8Async (p.dst, pitch, (unsigned char)  p.value, p.width, p.height, stream)); break;
                    case 2:  CU_CHECK(cuMemsetD2D16Async(p.dst, pitch, (unsigned short) p.value, p.width, p.height, stream)); break;
                    default: CU_CHECK(cuMemsetD2D32Async(p.dst, pitch,                  p.value, p.width, p.height, stream)); break;
                }
            } break;
            case CU_GRAPH_NODE_TYPE_HOST: {
                CUDA_HOST_NODE_PARAMS p = {};
                CU_CHECK(cuGraphHostNodeGetParams(node, &p));
                CU_CHECK(cuLaunchHostFunc(stream, p.fn, p.userData));
            } break;
            case CU_GRAPH_NODE_TYPE_EMPTY:
                break;
            default:
                GGML_ABORT("CUDA graph node type %d is not supported", (int) type);
        }
    }
#else
    GGML_UNUSED(cuda_graph);
    GGML_UNUSED(stream);
    GGML_UNUSED(device);
    GGML_ABORT("fatal error");
#endif // USE_CUDA_GRAPH_RUN_NODES
}

// false: as ggml_cuda_graph_instantiate, and the instance has no executable any more
static bool ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx, cudaGraph_t cuda_graph) {
    ggml_cuda_graph_instance & instance = graph->instances[idx];
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    if (instance.clusters != ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device)) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        return ggml_cuda_graph_instantiate(cuda_ctx, graph, idx, cuda_graph);
    }
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure || stat == cudaErrorMemoryAllocation) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        return ggml_cuda_graph_instantiate(cuda_ctx, graph, idx, cuda_graph);
    }
    GGML_ASSERT(stat == cudaSuccess);
    return true;
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it (without memory for it, its nodes)
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    bool ok;
    if (idx < graph->instances.size()) {
        ok = ggml_cuda_graph_update_executable(cuda_ctx, graph, idx, cuda_graph);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        ok = ggml_cuda_graph_instantiate(cuda_ctx, graph, idx, cuda_graph);
    }
    if (!ok) {
        ggml_cuda_graph_run_nodes(cuda_graph, cuda_ctx->stream(), cuda_ctx->device);
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    if (ok) {
        CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
    }

    // the next chunk is instantiated after the host calls of this one: the runtime does not instantiate a graph while a host function waits
    ggml_cuda_internal_async_serve(*cuda_ctx);
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// the norm (and its weight, when mul is set) that the fused rms_norm_mul_rope kernel can apply to its rows
static bool ggml_cuda_rms_norm_mul_fusable_rows(const ggml_tensor * rms_norm, const ggml_tensor * mul) {
    if (rms_norm->op != GGML_OP_RMS_NORM || (mul && mul->op != GGML_OP_MUL)) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
        return false;
    }

    if (mul && (mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32)) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (mul && rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (mul && !ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        (mul && (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])))) {
        return false;
    }

    // rms_norm_mul_rope_cuda puts the channels and samples of the rows on grid y and z
    if (rms_norm->ne[2] > UINT16_MAX || rms_norm->ne[3] > UINT16_MAX) {
        return false;
    }

    return rms_norm->ne[0] % 2 == 0;
}

// the rope that the fused rms_norm_mul_rope kernel can apply to its rows
static bool ggml_cuda_rope_fusable_rows(const ggml_tensor * rope) {
    if (rope->op != GGML_OP_ROPE || rope->type != GGML_TYPE_F32 || rope->src[0]->type != GGML_TYPE_F32) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes and multi-section rope, which rotates the neox pairs
    const int mode = ((const int32_t *) rope->op_params)[2];
    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) && mode != GGML_ROPE_TYPE_VISION;
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !is_mrope) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset (DeepSeek V4 rotates the tail of each head) is handled for the norm pairing only
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0 && (mode != GGML_ROPE_TYPE_NORMAL || n_offs % 2 != 0 || n_offs + n_dims > rope->ne[0])) {
        return false;
    }

    if (rope->ne[2] > UINT16_MAX || rope->ne[3] > UINT16_MAX) {
        return false;
    }

    return true;
}

// mul is null for a norm without weight; reshape, when set, sits between the norm (or its weight) and the rope
static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope,
                                                    const ggml_tensor * reshape = nullptr) {
    if (!ggml_cuda_rms_norm_mul_fusable_rows(rms_norm, mul) || !ggml_cuda_rope_fusable_rows(rope)) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul && mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] != nullptr && (rope->src[i] == rms_norm || (mul && rope->src[i] == mul))) {
            return false;
        }
    }

    const ggml_tensor * normed = mul ? mul : rms_norm;
    if (reshape) {
        // a reshape of packed rows keeps every row intact, but a per-row weight would no longer line up
        const ggml_tensor * x = rms_norm->src[0];
        const ggml_tensor * w = mul ? (mul->src[0] == rms_norm ? mul->src[1] : mul->src[0]) : nullptr;
        if (reshape->op != GGML_OP_RESHAPE || reshape->src[0] != normed || rope->src[0] != reshape ||
            rope->ne[0] != rms_norm->ne[0] || x->nb[2] != x->nb[1]*x->ne[1] || x->nb[3] != x->nb[2]*x->ne[2] ||
            (w && ggml_nrows(w) != 1)) {
            return false;
        }
    } else if (rope->src[0] != normed) {
        return false;
    }

    return true;
}

// a norm without weight whose rows go straight into a cache row per token, the V of gemma 4: the rows of the norm
//   kernel, stored by it as set_rows does
static bool ggml_cuda_should_fuse_rms_norm_set_rows(const ggml_tensor * rms_norm, const ggml_tensor * view,
                                                    const ggml_tensor * set_rows) {
    if (!ggml_cuda_rms_norm_mul_fusable_rows(rms_norm, nullptr) || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }

    const ggml_tensor * idx = set_rows->src[1];
    return rms_norm->ne[3] == 1 && view->view_offs == 0 && ggml_is_contiguous(view) &&
           view->ne[0] == rms_norm->ne[0]*rms_norm->ne[1] && view->ne[1] == rms_norm->ne[2] && view->ne[2] == 1 && view->ne[3] == 1 &&
           ggml_cuda_rms_norm_mul_rope_fused_dst_supported(set_rows->type) && set_rows->ne[0] == view->ne[0] &&
           set_rows->ne[2] == 1 && set_rows->ne[3] == 1 && set_rows->nb[0] == ggml_type_size(set_rows->type) &&
           (!ggml_is_quantized(set_rows->type) || rms_norm->ne[0] % ggml_blck_size(set_rows->type) == 0) &&
           idx->type == GGML_TYPE_I64 && idx->ne[0] == view->ne[1] && ggml_nrows(idx) == 1;
}

// the qwen4exp QSA key pooling: get_rows_mean -> reshape -> rms_norm * weight -> reshape -> multi-section rope,
// one token per pooled row; the caller checked the edges
static bool ggml_cuda_should_fuse_get_rows_mean_norm_rope(const ggml_tensor * get_rows_mean, const ggml_tensor * rms_norm,
                                                          const ggml_tensor * mul, const ggml_tensor * rope) {
    const ggml_tensor * src0 = get_rows_mean->src[0];
    const ggml_tensor * w    = mul->src[1];

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || get_rows_mean->src[1]->nb[0] != sizeof(int32_t)) {
        return false;
    }

    // one warp per row, 4 columns per lane
    if (get_rows_mean->ne[0] != 128 || !ggml_is_contiguous(get_rows_mean) || ggml_nrows(get_rows_mean) > INT32_MAX) {
        return false;
    }

    if (rms_norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(rms_norm, mul) || w->ne[0] != 128 || ggml_nelements(w) != 128 || !ggml_is_contiguous(w)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (!(mode & GGML_ROPE_TYPE_MROPE) || (mode & GGML_ROPE_TYPE_NEOX) || mode == GGML_ROPE_TYPE_VISION) {
        return false;
    }

    // a lane owns both channels of a pair
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if ((n_dims != 64 && n_dims != 128) || n_offs != 0 || rope->src[2] != nullptr) {
        return false;
    }

    const ggml_tensor * x = rope->src[0];
    return x->ne[0] == 128 && x->ne[1] == 1 && x->ne[2] == ggml_nrows(get_rows_mean) && x->ne[3] == 1 &&
        ggml_is_contiguous(rope) && rope->src[1]->type == GGML_TYPE_I32;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows (the kernel stores k per
    //   sequence of v, so not with q and k broadcast over the sequences)
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1 && gdn->src[1]->ne[3] == src_v->ne[3]) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static int32_t ggml_cuda_graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

// the readers of the node at idx that read data, if the others are views of no elements after it and before end: build_rs
//   gathers the states of all sequences once and views the extra ones, no rows when the ubatch has every sequence
static int32_t ggml_cuda_graph_use_count_skip_empty_views(const ggml_cgraph * cgraph, const int idx, const int end) {
    const ggml_tensor * t = cgraph->nodes[idx];
    int32_t n = ggml_cuda_graph_use_count(cgraph, t);
    for (int j = idx + 1; n > 1 && j < end; j++) {
        const ggml_tensor * v = cgraph->nodes[j];
        if (v->op == GGML_OP_VIEW && v->src[0] == t && ggml_nelements(v) == 0) {
            n--;
        }
    }
    return n;
}

// the input of an l2 norm built as rms_norm + scale (build_gdn_l2_norm), if only the n_readers readers of t use the norm
static const ggml_tensor * ggml_cuda_gdn_l2_norm_input(
        const ggml_cgraph * cgraph, const ggml_tensor * t, float & eps, float & post_scale, float & post_bias, const int n_readers = 1) {
    if (t->op != GGML_OP_SCALE || t->src[0]->op != GGML_OP_RMS_NORM) {
        return nullptr;
    }
    const ggml_tensor * norm = t->src[0];
    const ggml_tensor * x    = norm->src[0];
    if (t->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(x) ||
            ggml_cuda_graph_use_count(cgraph, t) != n_readers || ggml_cuda_graph_use_count(cgraph, norm) != 1 ||
            ((t->flags | norm->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    memcpy(&eps,        norm->op_params,                  sizeof(float));
    memcpy(&post_scale, (const float *) t->op_params + 0, sizeof(float));
    memcpy(&post_bias,  (const float *) t->op_params + 1, sizeof(float));
    return x;
}

// A gated delta net at a few tokens whose q and k are their l2 norms: the kernel applies the norms and the two norm
//   launches are skipped. Only with the snapshot cpy fusion, which runs the op in ggml_cuda_try_fuse. At prefill the
//   norms stay apart, as in the kernel they would lengthen its serial loop over the tokens.
//   With replay the cpy that stores k into the pending rows reads the k norm too, directly or through a view that only it
//   reads; that is allowed when the kernel runs the cpy (the fused input stores), as it then stores the k it normalized.
static bool ggml_cuda_gdn_l2_fusion(const ggml_cgraph * cgraph, const int gdn_idx, ggml_cuda_gated_delta_net_l2 & l2) {
    const ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }
    const int64_t S_v       = gdn->src[2]->ne[0];
    const int     warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (warp_size != 32 || (S_v != 16 && S_v != 32 && S_v != 64 && S_v != 128) || gdn->src[2]->ne[2] > 8) {
        return false;
    }
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gdn_idx, cache);
    if (skip == 0) {
        return false;
    }
    int k_readers = 1;
    for (int j = gdn_idx + 1; cache.in_dst[0] != nullptr && j <= gdn_idx + skip; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op != GGML_OP_CPY) {
            continue;
        }
        const ggml_tensor * s0 = n->src[0];
        if (s0 == gdn->src[1] || (s0->op == GGML_OP_VIEW && s0->src[0] == gdn->src[1] && ggml_cuda_graph_use_count(cgraph, s0) == 1)) {
            k_readers++;
        }
    }
    float eps_k, post_scale_k, post_bias_k;
    const ggml_tensor * q = ggml_cuda_gdn_l2_norm_input(cgraph, gdn->src[0], l2.eps, l2.post_scale, l2.post_bias);
    const ggml_tensor * k = ggml_cuda_gdn_l2_norm_input(cgraph, gdn->src[1], eps_k, post_scale_k, post_bias_k, k_readers);
    if (!q || !k || q->ne[0] != S_v || !ggml_are_same_shape(q, gdn->src[0]) || !ggml_are_same_shape(k, gdn->src[1]) ||
            !ggml_are_same_stride(q, k) || eps_k != l2.eps || post_scale_k != l2.post_scale || post_bias_k != l2.post_bias) {
        return false;
    }
    // ggml-alloc frees the norm inputs after the norms, their last readers, so a node from there up to the gated delta
    //   net, the net's own output included, can sit over them. That holds when q and k are separate tensors (kimi-linear
    //   convolves them apart); as views of one convolution output (qwen35) they live on until v is read.
    const ggml_tensor * norms[4] = { gdn->src[0], gdn->src[0]->src[0], gdn->src[1], gdn->src[1]->src[0] };
    int first = gdn_idx;
    int found = 0;
    for (int j = gdn_idx - 1; j >= 0 && j >= gdn_idx - 256 && found < 2; j--) {
        if (cgraph->nodes[j] == norms[1] || cgraph->nodes[j] == norms[3]) {
            first = j;
            found++;
        }
    }
    if (found < 2) {
        return false;
    }
    for (int j = first; j <= gdn_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_op_is_empty(n->op) || n == norms[0] || n == norms[1] || n == norms[2] || n == norms[3]) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(n, q) || ggml_cuda_tensors_overlap(n, k)) {
            return false;
        }
    }
    l2.q = q;
    l2.k = k;
    return true;
}

// build_rs gathers the start state of a recurrent layer with GET_ROWS(states, ids) into a tensor that only the gated
//   delta net reads, and a cpy also stores it to the rollback slot when a batch is shorter than the slots. With one
//   sequence the kernel reads the cache row ids[0] itself and writes that slot, so the GET_ROWS and the cpy do not run.
//   With several, one sequence could read a row that another one writes in the same launch.
//   Only with the snapshot cpy fusion, which runs the net in ggml_cuda_try_fuse; skip_cache is its node count.
//   Returns the extra nodes after those that the net replaces (the cpy), or -1.
static int ggml_cuda_gdn_gather_fusion(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int gdn_idx, const int skip_cache,
        ggml_cuda_gated_delta_net_gather & gather) {
    const ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    const ggml_tensor * v   = gdn->src[2];
    const int64_t       D   = v->ne[0] * v->ne[0] * v->ne[1];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || v->ne[3] != 1 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return -1;
    }

    // the net reads the GET_ROWS output through reshapes
    const ggml_tensor * s  = gdn->src[5];
    const ggml_tensor * gr = s;
    while (gr->op == GGML_OP_RESHAPE || (gr->op == GGML_OP_VIEW && gr->view_offs == 0)) {
        gr = gr->src[0];
        // the readers of the GET_ROWS are counted below, where its node is known
        if (gr->op != GGML_OP_GET_ROWS && ggml_cuda_graph_use_count(cgraph, gr) != 1) {
            return -1;
        }
    }
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            gr->ne[0] != D || ggml_nrows(gr) != 1 || !ggml_is_contiguous(gr) || ggml_nelements(s) != D) {
        return -1;
    }
    const ggml_tensor * states = gr->src[0];
    const ggml_tensor * ids    = gr->src[1];
    if (states->type != GGML_TYPE_F32 || states->ne[0] != D || states->nb[0] != sizeof(float) || states->nb[1] % sizeof(float) != 0 ||
            states->data == nullptr || ids->type != GGML_TYPE_I32 || ggml_nelements(ids) != 1 || ids->data == nullptr) {
        return -1;
    }

    // the kernel reads the cache and the ids when the net runs, so no node from the GET_ROWS to it may write either:
    //   past the GET_ROWS, their last reader in the graph, the ids may share memory with a later tensor
    int gr_idx = -1;
    for (int j = gdn_idx - 1; j >= 0 && j >= gdn_idx - 256; j--) {
        if (cgraph->nodes[j] == gr) {
            gr_idx = j;
            break;
        }
    }
    if (gr_idx < 0 || (gr != s && ggml_cuda_graph_use_count_skip_empty_views(cgraph, gr_idx, gdn_idx) != 1)) {
        return -1;
    }
    for (int j = gr_idx + 1; j < gdn_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (!ggml_op_is_empty(n->op) && (ggml_cuda_tensors_overlap(n, states) || ggml_cuda_tensors_overlap(n, ids))) {
            return -1;
        }
    }

    // the cpy of the start state to its rollback slot, if any, is the first real node after the snapshot cpy. It reads s
    //   whole, directly or through a view of no offset, and has no rows when the net wrote every slot. Replay has no
    //   rollback slots (a rollback drops pending tokens instead), so there any other reader of s stops the fold
    gather = {};
    int extra     = 0;
    int s_readers = 1; // the net
    for (int j = gdn_idx + skip_cache + 1; gdn->src[6] == nullptr && j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        const ggml_tensor * n_src = n->src[0];
        const bool pre_cpy = n->op == GGML_OP_CPY && !(n->flags & GGML_TENSOR_FLAG_OUTPUT) && (n_src == s ||
            (n_src->op == GGML_OP_VIEW && n_src->src[0] == s && n_src->view_offs == 0 && ggml_cuda_graph_use_count(cgraph, n_src) == 1));
        if (pre_cpy) {
            s_readers++;
            if (!ggml_is_empty(n)) {
                const ggml_tensor * pre = n->src[1];
                if (ggml_nelements(n_src) != D || pre->type != GGML_TYPE_F32 || ggml_nelements(pre) != D ||
                        !ggml_is_contiguous(pre) || pre->data == nullptr) {
                    return -1;
                }
                gather.pre = (float *) pre->data;
                extra      = j - (gdn_idx + skip_cache);
            }
            break;
        }
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        break;
    }
    if (ggml_cuda_graph_use_count(cgraph, s) != s_readers) {
        return -1;
    }

    gather.states     = (const float *) states->data;
    gather.ids        = (const int32_t *) ids->data;
    gather.row_stride = (int64_t) (states->nb[1] / sizeof(float));
    return extra;
}

// build_recurrent_attn_replay gathers the pending k, v and gates + betas of its cells (build_rs) into copies that only the
//   gated delta net reads, as the net may store the inputs of the new tokens into those rows while it replays them. With
//   one sequence the kernel reads the cache rows itself, and the last block to read a row stores into it
//   (GGML_CUDA_GDN_OWNERS), so the three GET_ROWS do not run. Only with the snapshot cpy fusion, which runs the net in
//   ggml_cuda_try_fuse. GGML_CUDA_NO_GDN_PEND_FOLD=1 keeps the gathers.
static bool ggml_cuda_gdn_pend_fusion(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int gdn_idx, ggml_cuda_gated_delta_net_gather & gather) {
    static const bool disabled = getenv("GGML_CUDA_NO_GDN_PEND_FOLD") != nullptr;
    const ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (disabled || gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[6] == nullptr || gdn->src[7] == nullptr ||
            gdn->src[8] == nullptr || gdn->src[2]->ne[3] != 1 || gdn->src[2]->ne[1] > GGML_CUDA_GDN_OWNER_HEADS ||
            gdn->src[1]->ne[1] > GGML_CUDA_GDN_OWNER_HEADS || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return false;
    }

    const float *       base[3];
    int64_t             row[3];
    const ggml_tensor * ids = nullptr;
    for (int i = 0; i < 3; ++i) {
        // the net reads the GET_ROWS output, a row of the layout of a cache row, through views and reshapes only
        const ggml_tensor * p  = gdn->src[6 + i];
        const ggml_tensor * gr = p;
        while (gr->op == GGML_OP_RESHAPE || (gr->op == GGML_OP_VIEW && gr->view_offs == 0)) {
            if (ggml_cuda_graph_use_count(cgraph, gr) != 1 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return false;
            }
            gr = gr->src[0];
        }
        if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_nrows(gr) != 1 || !ggml_is_contiguous(gr) || !ggml_is_contiguous(p) || ggml_nelements(p) != gr->ne[0]) {
            return false;
        }
        const ggml_tensor * rows = gr->src[0];
        const ggml_tensor * gids = gr->src[1];
        if (rows->type != GGML_TYPE_F32 || rows->ne[0] != gr->ne[0] || rows->nb[0] != sizeof(float) ||
                rows->nb[1] % sizeof(float) != 0 || rows->ne[2] != 1 || rows->ne[3] != 1 || rows->data == nullptr ||
                gids->type != GGML_TYPE_I32 || ggml_nelements(gids) != 1 || gids->data == nullptr ||
                (ids != nullptr && gids->data != ids->data)) {
            return false;
        }
        ids = gids;

        // its only reader that reads data is the net (build_rs views the extra states of no rows too), and the kernel
        //   reads the cache and the ids when the net runs, so no node from the GET_ROWS to the net may write them
        int gr_idx = -1;
        for (int j = gdn_idx - 1; j >= 0 && j >= gdn_idx - 256; j--) {
            if (cgraph->nodes[j] == gr) {
                gr_idx = j;
                break;
            }
        }
        if (gr_idx < 0 || ggml_cuda_graph_use_count_skip_empty_views(cgraph, gr_idx, gdn_idx) != 1) {
            return false;
        }
        for (int j = gr_idx + 1; j < gdn_idx; j++) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (!ggml_is_empty(n) && !ggml_op_is_empty(n->op) && (ggml_cuda_tensors_overlap(n, rows) || ggml_cuda_tensors_overlap(n, gids))) {
                return false;
            }
        }
        base[i] = (const float *) rows->data;
        row[i]  = (int64_t) (rows->nb[1] / sizeof(float));
    }

    for (int i = 0; i < 3; ++i) {
        gather.pend[i]     = base[i];
        gather.pend_row[i] = row[i];
    }
    gather.pend_ids = (const int32_t *) ids->data;
    gather.owners   = cuda_ctx->block_flags_get() + GGML_CUDA_GDN_OWNERS;
    return true;
}

// whether the GET_ROWS at gr_idx is the state gather of a gated delta net, or one of its pending rows, that reads the cache
//   itself
static bool ggml_cuda_gdn_gather_is_folded(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int gr_idx) {
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return false;
    }
    const ggml_tensor * gr = cgraph->nodes[gr_idx];
    for (int j = gr_idx + 1; j < cgraph->n_nodes && j <= gr_idx + 256; j++) {
        const ggml_tensor * gdn = cgraph->nodes[j];
        if (gdn->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const ggml_tensor * s = gdn->src[5];
        while (s != gr && (s->op == GGML_OP_RESHAPE || (s->op == GGML_OP_VIEW && s->view_offs == 0))) {
            s = s->src[0];
        }
        if (s == gr) {
            ggml_cuda_gated_delta_net_fused_cache cache;
            ggml_cuda_gated_delta_net_gather      gather;
            const int skip_cache = ggml_cuda_try_gdn_cache_fusion(cgraph, j, cache);
            return skip_cache > 0 && ggml_cuda_gdn_gather_fusion(cuda_ctx, cgraph, j, skip_cache, gather) >= 0;
        }
        for (int k = 6; k <= 8 && gdn->src[k] != nullptr; k++) {
            const ggml_tensor * p = gdn->src[k];
            while (p != gr && (p->op == GGML_OP_RESHAPE || (p->op == GGML_OP_VIEW && p->view_offs == 0))) {
                p = p->src[0];
            }
            if (p == gr) {
                ggml_cuda_gated_delta_net_fused_cache cache;
                ggml_cuda_gated_delta_net_gather      gather;
                return ggml_cuda_try_gdn_cache_fusion(cgraph, j, cache) > 0 && ggml_cuda_gdn_pend_fusion(cuda_ctx, cgraph, j, gather);
            }
        }
    }
    return false;
}

// build_conv_state of one sequence: GET_ROWS(states, ids) -> RESHAPE -> CONCAT with the transposed new tokens -> a CPY of
//   a window of the concat to each rollback slot -> ... -> SSM_CONV -> SILU. One kernel at the CONCAT reads the cache row
//   itself and writes the slots and the SILU output, so the GET_ROWS, the CONCAT, the CPYs and the SSM_CONV do not run;
//   past GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS (a prefill batch) the concat, ~0.16 ms a layer at 2048 tokens, is not made
//   either. The SILU output is written before the nodes between the CPYs and the SSM_CONV run, so none of them may read
//   or write its memory. The row may hold the states of several convolutions (bailingmoe3: q, k and v), each a view of
//   the GET_ROWS; it then still runs, and the SILU may read the SSM_CONV through a RESHAPE.
// The LFM2 short conv (kernel width 3) has no SILU: the output is a MUL of the convolution by a gate, and the new tokens
//   are the transpose of a MUL, which the kernel computes from its two inputs, so that MUL does not run either.
struct ggml_cuda_ssm_conv_state_fusion {
    const ggml_tensor * states   = nullptr;
    const ggml_tensor * ids      = nullptr;
    const ggml_tensor * x        = nullptr;
    const ggml_tensor * ssm_conv = nullptr;
    ggml_tensor       * silu     = nullptr; // the output: the SILU, or the MUL by the gate
    const ggml_tensor * gate     = nullptr;
    const ggml_tensor * x_a      = nullptr; // x is the transpose of x_a*x_b
    const ggml_tensor * x_b      = nullptr;
    int                 x_mul_idx = -1;
    int                 d_conv   = 4;
    size_t              state_offs = 0;     // bytes of the row before the state of this convolution
    bool                gr_shared  = false; // the GET_ROWS has other readers
    int                 gr_idx   = -1;
    int                 last_cpy = -1;
    int                 conv_idx = -1;
    int                 silu_idx = -1;
    bool                long_path = false; // more than GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS tokens
    bool                residual  = false; // Inkling 2: the output is (conv + x)*res_scale, silu is that SCALE
    float               res_scale = 1.0f;
    const ggml_tensor * res_r     = nullptr; // and the residual stream added to it: silu is that ADD
    const ggml_tensor * dyn_src   = nullptr; // the dynamic taps (Inkling 2): the tensor the tap views read
    ggml_cuda_ssm_conv_dyn dyn    = {};
    ggml_cuda_ssm_conv_epi epi    = {};      // Inkling 2: the L2 clip or RMS norm of each head of the output, see below
    int                 set_rows_idx = -1;   // and the SET_ROWS that stores it into the KV cache, run in the same launch
    ggml_cuda_ssm_conv_state_slots      slots      = {};
    ggml_cuda_ssm_conv_state_long_slots long_slots = {};
};

// an L2 clip chain (ggml_cuda_l2_clip_chain, with ggml_cuda_try_fuse_l2_clip)
struct ggml_cuda_l2_clip_match {
    const ggml_tensor * x   = nullptr;
    const ggml_tensor * sv  = nullptr; // the per-channel scale, or nullptr
    ggml_tensor       * out = nullptr;
    float scale = 1.0f, bias = 0.0f, t = 0.0f, lo = 0.0f, hi = 0.0f;
};
static int ggml_cuda_l2_clip_chain(const ggml_cgraph * cgraph, const int i, ggml_cuda_l2_clip_match & m);

// The norm of each head of an Inkling 2 K or V conv output, from node j on: a RESHAPE of out into rows of
//   GGML_CUDA_SSM_CONV_EPI_ROW, then the unscaled L2 clip chain or an RMS_NORM of it, the output read only there. Fills epi
//   and returns the index of the norm's output, -1 if none. GGML_CUDA_NO_CONV_NORM_FUSION=1 turns it off.
static int ggml_cuda_ssm_conv_epi_match(const ggml_cgraph * cgraph, const int j, const ggml_tensor * out, ggml_cuda_ssm_conv_epi & epi) {
    static const bool disabled = getenv("GGML_CUDA_NO_CONV_NORM_FUSION") != nullptr;
    if (disabled || j + 1 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * rs = cgraph->nodes[j];
    if (rs->op != GGML_OP_RESHAPE || rs->src[0] != out || rs->ne[0] != GGML_CUDA_SSM_CONV_EPI_ROW ||
            ggml_cuda_graph_use_count(cgraph, out) != 1 || (out->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(out)) {
        return -1;
    }
    const ggml_tensor * nn = cgraph->nodes[j + 1];
    if (nn->op == GGML_OP_RMS_NORM && nn->src[0] == rs && nn->type == GGML_TYPE_F32 && ggml_is_contiguous(nn) &&
            ggml_are_same_shape(nn, rs) && ggml_cuda_graph_use_count(cgraph, rs) == 1 && !(rs->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        epi.mode = GGML_CUDA_SSM_CONV_EPI_RMS_NORM;
        epi.out  = (float *) nn->data;
        epi.eps  = ggml_get_op_params_f32(nn, 0);
        return j + 1;
    }
    ggml_cuda_l2_clip_match m;
    const int n = nn->op == GGML_OP_SQR ? ggml_cuda_l2_clip_chain(cgraph, j + 1, m) : 0;
    if (n == 0 || m.x != rs || m.sv != nullptr || ggml_cuda_graph_use_count(cgraph, rs) != 2 || (rs->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    epi.mode  = GGML_CUDA_SSM_CONV_EPI_L2_CLIP;
    epi.out   = (float *) m.out->data;
    epi.scale = m.scale;
    epi.bias  = m.bias;
    epi.t     = m.t;
    epi.lo    = m.lo;
    epi.hi    = m.hi;
    return j + n;
}

// The SET_ROWS a few nodes after a conv norm (ggml_cuda_ssm_conv_epi_match) that stores the norm's rows into a KV cache
//   (llama_kv_cache::cpy_k/cpy_v: a view of all of eo, rows of the conv's channels, the cells' indices): the launch at the
//   concat then writes the cache rows itself (sets f.set_rows_idx and the cache of f.epi). eo must be read only there,
//   and no node run between the concat and the SET_ROWS may touch the cache or the indices (the conv's own chain does
//   not run). GGML_CUDA_NO_CONV_SET_ROWS_FUSION=1 turns it off.
struct ggml_cuda_ssm_conv_state_fusion;
static void ggml_cuda_ssm_conv_epi_set_rows(const ggml_cgraph * cgraph, ggml_cuda_ssm_conv_state_fusion & f, const ggml_tensor * eo);

static bool ggml_cuda_ssm_conv_state_fusion_match(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int concat_idx, ggml_cuda_ssm_conv_state_fusion & f) {
    const ggml_tensor * concat = cgraph->nodes[concat_idx];
    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 ||
            concat->ne[2] != 1 || concat->ne[3] != 1 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    // the state columns: the GET_ROWS of one cache row through reshapes and views; one fewer than the kernel width
    static const bool no_short_conv = getenv("GGML_CUDA_NO_SHORT_CONV_FUSION") != nullptr;
    const ggml_tensor * st = concat->src[0];
    const int     d_conv = (int) st->ne[0] + 1;
    const int64_t nr     = concat->ne[1];
    const int64_t n_t    = concat->ne[0] - (d_conv - 1);
    if ((d_conv != 4 && (d_conv != 3 || no_short_conv)) || n_t < 1 || n_t > INT32_MAX) {
        return false;
    }
    f = {};
    f.d_conv    = d_conv;
    f.long_path = n_t > GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS;
    if (f.long_path && d_conv != 4) {
        return false;
    }
    if (st->ne[1] != nr || !ggml_is_contiguous(st) || ggml_cuda_graph_use_count(cgraph, st) != 1) {
        return false;
    }
    const ggml_tensor * gr = st;
    while (gr->op == GGML_OP_RESHAPE || gr->op == GGML_OP_VIEW) {
        gr = gr->src[0];
        // the readers of the GET_ROWS are counted below, where its node is known
        f.gr_shared = f.gr_shared || (gr->op != GGML_OP_GET_ROWS && ggml_cuda_graph_use_count(cgraph, gr) != 1);
    }
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_nrows(gr) != 1 || !ggml_is_contiguous(gr) || st->data == nullptr || gr->data == nullptr ||
            (const char *) st->data < (const char *) gr->data) {
        return false;
    }
    f.state_offs = (const char *) st->data - (const char *) gr->data;
    if (f.state_offs % sizeof(float) != 0 || f.state_offs + ggml_nbytes(st) > ggml_nbytes(gr)) {
        return false;
    }
    f.gr_shared = f.gr_shared || ggml_nbytes(st) != ggml_nbytes(gr);
    f.states = gr->src[0];
    f.ids    = gr->src[1];
    if (f.states->type != GGML_TYPE_F32 || f.states->ne[0] != gr->ne[0] || f.states->nb[0] != sizeof(float) ||
            f.states->nb[1] % sizeof(float) != 0 || f.states->data == nullptr ||
            f.ids->type != GGML_TYPE_I32 || ggml_nelements(f.ids) != 1 || f.ids->data == nullptr) {
        return false;
    }

    // the new tokens, read as x[t*nb0 + c*nb1]
    f.x = concat->src[1];
    if (f.x->type != GGML_TYPE_F32 || f.x->ne[0] != n_t || f.x->ne[1] != nr || f.x->ne[2] != 1 ||
            f.x->nb[0] % sizeof(float) != 0 || f.x->nb[1] % sizeof(float) != 0 || f.x->data == nullptr) {
        return false;
    }
    // x = (a*b)^T with nothing else reading the MUL: the kernel reads a and b instead
    if (d_conv == 3 && !f.long_path && f.x->op == GGML_OP_TRANSPOSE && f.x->src[0]->op == GGML_OP_MUL) {
        const ggml_tensor * m = f.x->src[0];
        const ggml_tensor * a = m->src[0];
        const ggml_tensor * b = m->src[1];
        const auto ok = [&](const ggml_tensor * t) {
            return t->type == GGML_TYPE_F32 && ggml_are_same_shape(t, m) && t->nb[0] == sizeof(float) &&
                t->nb[1] % sizeof(float) == 0 && t->data != nullptr;
        };
        if (ok(a) && ok(b) && a->nb[1] == b->nb[1] && !(m->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_cuda_graph_use_count(cgraph, m) == 1 &&
                ggml_cuda_graph_use_count(cgraph, f.x) == 1) {
            for (int j = concat_idx - 1; j >= 0 && j >= concat_idx - 64; j--) {
                if (cgraph->nodes[j] == m) {
                    f.x_mul_idx = j;
                    break;
                }
            }
            // a and b are read at the concat instead of at the MUL
            for (int j = f.x_mul_idx + 1; f.x_mul_idx >= 0 && j < concat_idx; j++) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (!ggml_cuda_is_view_or_noop(n) && (ggml_cuda_tensors_overlap(n, a) || ggml_cuda_tensors_overlap(n, b))) {
                    f.x_mul_idx = -1;
                }
            }
            if (f.x_mul_idx >= 0) {
                f.x_a = a;
                f.x_b = b;
            }
        }
    }

    // the CPYs of the windows to the slots right after the concat, only views between
    int n_cpy = 0;
    for (int j = concat_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_CPY && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == concat) {
            const ggml_tensor * win = n->src[0];
            const ggml_tensor * dst = n->src[1];
            const int64_t       i0  = (int64_t) (win->view_offs / sizeof(float));
            if (win->ne[0] != d_conv - 1 || win->ne[1] != nr || win->ne[2] != 1 || win->nb[1] != concat->nb[1] ||
                    win->view_offs % sizeof(float) != 0 || i0 > n_t ||
                    ggml_cuda_graph_use_count(cgraph, win) != 1 || ggml_cuda_graph_use_count(cgraph, n) != 0 ||
                    (n->flags & GGML_TENSOR_FLAG_OUTPUT) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
                    ggml_nelements(dst) != (d_conv - 1)*nr || dst->data == nullptr || n->data != dst->data) {
                return false;
            }
            if (f.long_path) {
                ggml_cuda_ssm_conv_state_long_slots & ls = f.long_slots;
                for (int k = 0; k < ls.n; ++k) {
                    if (ls.start[k] == (int) i0) {
                        return false;
                    }
                }
                if (ls.n == GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS + 1) {
                    return false;
                }
                ls.start[ls.n] = (int) i0;
                ls.dst  [ls.n] = (float *) dst->data;
                ls.n++;
            } else {
                if (f.slots.dst[i0] != nullptr) {
                    return false;
                }
                f.slots.dst[i0] = (float *) dst->data;
            }
            f.last_cpy      = j;
            n_cpy++;
            continue;
        }
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        break;
    }
    if (n_cpy == 0) {
        return false;
    }

    // the convolution of the concat and its silu, and nothing else reads the concat
    for (int j = f.last_cpy + 1; j < cgraph->n_nodes - 1 && j <= f.last_cpy + 64; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SSM_CONV && cgraph->nodes[j]->src[0] == concat) {
            f.conv_idx = j;
            break;
        }
    }
    if (f.conv_idx < 0) {
        return false;
    }
    f.ssm_conv = cgraph->nodes[f.conv_idx];
    f.silu_idx = f.conv_idx + 1;
    const ggml_tensor * silu_src = f.ssm_conv;
    if (cgraph->nodes[f.silu_idx]->op == GGML_OP_RESHAPE && cgraph->nodes[f.silu_idx]->src[0] == f.ssm_conv &&
            f.silu_idx + 1 < cgraph->n_nodes && ggml_cuda_graph_use_count(cgraph, cgraph->nodes[f.silu_idx]) == 1) {
        silu_src = cgraph->nodes[f.silu_idx++];
    }
    // Inkling 2's dynamic taps (convolve): for each lag, the CONT of the transposed window of the concat at column
    //   d_conv - 1 - lag, its MUL by the view of the taps at lag, and the ADD to the conv, before the residual ADD
    //   (GGML_CUDA_NO_DYN_CONV_FUSION=1 turns it off)
    static const bool no_dyn_conv = getenv("GGML_CUDA_NO_DYN_CONV_FUSION") != nullptr;
    int n_dyn_views = 0;
    if (d_conv == 4 && !f.long_path && !no_dyn_conv) {
        const ggml_tensor * acc = silu_src;
        const ggml_tensor * taps = nullptr;
        int j = f.silu_idx;
        auto next_compute = [&]() -> const ggml_tensor * {
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                j++;
            }
            return j < cgraph->n_nodes ? cgraph->nodes[j++] : nullptr;
        };
        bool ok = true;
        for (int lag = 0; lag < d_conv && ok; ++lag) {
            const ggml_tensor * c = next_compute();
            const ggml_tensor * m = next_compute();
            const ggml_tensor * a = next_compute();
            ok = c && m && a && c->op == GGML_OP_CONT && m->op == GGML_OP_MUL && a->op == GGML_OP_ADD && a->src[0] == acc;
            if (!ok) {
                break;
            }
            const ggml_tensor * tr = c->src[0];
            const ggml_tensor * wv = tr->op == GGML_OP_TRANSPOSE ? tr->src[0] : nullptr;
            const ggml_tensor * mr = m->src[0];
            const ggml_tensor * tp = m->src[1];
            const ggml_tensor * ar = a->src[1];
            ok = wv && wv->op == GGML_OP_VIEW && wv->src[0] == concat && wv->view_offs == (size_t) (d_conv - 1 - lag)*sizeof(float) &&
                wv->ne[0] == n_t && wv->ne[1] == nr && wv->nb[1] == concat->nb[1] &&
                mr->op == GGML_OP_RESHAPE && mr->src[0] == c && ar->op == GGML_OP_RESHAPE && ar->src[0] == m &&
                tp->op == GGML_OP_VIEW && tp->view_src != nullptr && tp->ne[0] == 1 && tp->type == GGML_TYPE_F32 &&
                tp->view_offs % sizeof(float) == 0 && tp->ne[2] == n_t && mr->ne[1] == tp->ne[1] && mr->ne[0]*tp->ne[1] == nr &&
                (taps == nullptr ? tp->view_offs == (size_t) lag*sizeof(float) :
                    tp->view_src == taps->view_src && tp->view_offs == taps->view_offs + lag*sizeof(float) &&
                    tp->nb[1] == taps->nb[1] && tp->nb[2] == taps->nb[2]) &&
                c->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32;
            for (const ggml_tensor * t : { c, mr, m, ar, (const ggml_tensor *) tr, wv }) {
                ok = ok && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_cuda_graph_use_count(cgraph, t) == 1;
            }
            ok = ok && ggml_cuda_graph_use_count(cgraph, a) == 1 && !(a->flags & GGML_TENSOR_FLAG_OUTPUT);
            if (ok) {
                taps = taps == nullptr ? tp : taps;
                acc  = a;
            }
        }
        if (ok && taps != nullptr) {
            f.dyn_src     = taps->view_src;
            f.dyn.taps    = (const float *) ((const char *) taps->view_src->data + taps->view_offs);
            f.dyn.s_head  = taps->nb[1]/sizeof(float);
            f.dyn.s_token = taps->nb[2]/sizeof(float);
            f.dyn.cph     = (int) (nr/taps->ne[1]);
            n_dyn_views   = d_conv;
            silu_src      = acc;
            f.silu_idx    = j;
            while (f.silu_idx < cgraph->n_nodes - 1 && ggml_cuda_is_view_or_noop(cgraph->nodes[f.silu_idx])) {
                f.silu_idx++;
            }
        }
    }
    f.silu     = cgraph->nodes[f.silu_idx];
    // Inkling 2: an ADD of the new tokens (the tensor whose transpose they are) and a SCALE instead of the SILU
    static const bool no_res_conv = getenv("GGML_CUDA_NO_RES_CONV_FUSION") != nullptr;
    if (d_conv == 4 && !no_res_conv && f.silu->op == GGML_OP_ADD && f.silu->src[1] == silu_src &&
            f.x->op == GGML_OP_TRANSPOSE && f.x->src[0]->op == GGML_OP_RESHAPE && f.x->src[0]->src[0] == f.silu->src[0] &&
            f.silu_idx + 1 < cgraph->n_nodes && ggml_cuda_graph_use_count(cgraph, f.silu) == 1 && !(f.silu->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        ggml_tensor * sc = cgraph->nodes[f.silu_idx + 1];
        if (sc->op == GGML_OP_SCALE && sc->src[0] == f.silu && ggml_get_op_params_f32(sc, 1) == 0.0f) {
            f.residual  = true;
            f.res_scale = ggml_get_op_params_f32(sc, 0);
            f.silu      = sc;
            f.silu_idx += 1;
            // the residual add after it: r + out, r of the same shape (GGML_CUDA_NO_RES_ADD_CONV_FUSION=1 turns it off)
            static const bool no_res_add = getenv("GGML_CUDA_NO_RES_ADD_CONV_FUSION") != nullptr;
            ggml_tensor * add = f.silu_idx + 1 < cgraph->n_nodes ? cgraph->nodes[f.silu_idx + 1] : nullptr;
            const ggml_tensor * r = add == nullptr || add->op != GGML_OP_ADD ? nullptr :
                add->src[1] == sc ? add->src[0] : add->src[0] == sc ? add->src[1] : nullptr;
            if (!no_res_add && r != nullptr && r != sc && r->type == GGML_TYPE_F32 && ggml_are_same_shape(r, sc) &&
                    r->nb[0] == sizeof(float) && r->nb[1] % sizeof(float) == 0 && r->data != nullptr &&
                    add->type == GGML_TYPE_F32 && (add->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    ggml_cuda_graph_use_count(cgraph, sc) == 1 && !(sc->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    (!ggml_cuda_tensors_overlap(add, r) || (add->data == r->data && add->nb[1] == r->nb[1]))) {
                f.res_r     = r;
                f.silu      = add;
                f.silu_idx += 1;
            }
        }
    }
    // the LFM2 short conv: a MUL by the gate instead of the SILU
    if (d_conv == 3 && !f.long_path && silu_src == f.ssm_conv && f.silu->op == GGML_OP_MUL) {
        f.gate = f.silu->src[0] == f.ssm_conv ? f.silu->src[1] : f.silu->src[1] == f.ssm_conv ? f.silu->src[0] : nullptr;
        if (f.gate == nullptr || f.gate == f.ssm_conv || f.gate->type != GGML_TYPE_F32 || !ggml_are_same_shape(f.gate, f.ssm_conv) ||
                f.gate->nb[0] != sizeof(float) || f.gate->nb[1] % sizeof(float) != 0 || f.gate->data == nullptr) {
            return false;
        }
    }
    // the width 3 kernel is the LFM2 chain only
    if (d_conv == 3 && (f.gate == nullptr || f.x_a == nullptr)) {
        return false;
    }
    const bool silu_ok = f.gate != nullptr || f.residual ||
        (f.silu->op == GGML_OP_UNARY && ggml_get_unary_op(f.silu) == GGML_UNARY_OP_SILU && f.silu->src[0] == silu_src);
    const ggml_tensor * w = f.ssm_conv->src[1];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != d_conv || w->ne[1] != nr || w->nb[0] != sizeof(float) ||
            f.ssm_conv->ne[0] != nr || f.ssm_conv->ne[1] != n_t || f.ssm_conv->ne[2] != 1 ||
            ggml_cuda_graph_use_count(cgraph, f.ssm_conv) != 1 || (f.ssm_conv->flags & GGML_TENSOR_FLAG_OUTPUT) || !silu_ok ||
            f.silu->type != GGML_TYPE_F32 || !ggml_are_same_shape(f.silu, f.ssm_conv) || !ggml_is_contiguous(f.silu) ||
            ggml_cuda_graph_use_count(cgraph, concat) != n_cpy + 1 + n_dyn_views || (f.dyn_src != nullptr && !f.residual)) {
        return false;
    }

    // the kernel reads the cache and the ids at the concat, so no node from the GET_ROWS to it may write either (as for
    //   ggml_cuda_gdn_gather_fusion)
    for (int j = concat_idx - 1; j >= 0 && j >= concat_idx - 64; j--) {
        if (cgraph->nodes[j] == gr) {
            f.gr_idx = j;
            break;
        }
    }
    if (f.gr_idx < 0) {
        return false;
    }
    f.gr_shared = f.gr_shared || (gr != st && ggml_cuda_graph_use_count_skip_empty_views(cgraph, f.gr_idx, concat_idx) != 1);
    // a write into the cache within one row may only cover the states of other convolutions (their rollback slots)
    const size_t row_bytes = f.states->nb[1];
    const size_t read_end  = f.state_offs + ggml_nbytes(st);
    auto other_columns = [&](const ggml_tensor * n) {
        if (!ggml_is_contiguous(n) || (const char *) n->data < (const char *) f.states->data) {
            return false;
        }
        const size_t o = (size_t) ((const char *) n->data - (const char *) f.states->data) % row_bytes;
        return o + ggml_nbytes(n) <= row_bytes && (o + ggml_nbytes(n) <= f.state_offs || o >= read_end);
    };
    for (int j = f.gr_idx + 1; j < concat_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (!ggml_cuda_is_view_or_noop(n) && ((ggml_cuda_tensors_overlap(n, f.states) && !other_columns(n)) ||
                                              ggml_cuda_tensors_overlap(n, f.ids))) {
            return false;
        }
    }

    // the SILU output is written at the concat: no node until the SSM_CONV may touch its memory, and it may sit on x only
    //   with the same layout, where each thread reads its channel before it writes it
    for (int j = f.last_cpy + 1; j < f.conv_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        // the gate, the residual and the taps are read at the concat too
        if (ggml_cuda_tensors_overlap(n, f.silu) || (f.gate != nullptr && ggml_cuda_tensors_overlap(n, f.gate)) ||
                (f.res_r != nullptr && ggml_cuda_tensors_overlap(n, f.res_r)) ||
                (f.dyn_src != nullptr && ggml_cuda_tensors_overlap(n, f.dyn_src))) {
            return false;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (n->src[k] != nullptr && ggml_cuda_tensors_overlap(n->src[k], f.silu)) {
                return false;
            }
        }
    }
    const bool x_same_layout = f.x->nb[1] == sizeof(float) && f.x->nb[0] == f.silu->nb[1];
    if (f.x_a == nullptr ? ggml_cuda_tensors_overlap(f.silu, f.x) && (f.silu->data != f.x->data || !x_same_layout) :
            ggml_cuda_tensors_overlap(f.silu, f.x_a) || ggml_cuda_tensors_overlap(f.silu, f.x_b) ||
            ggml_cuda_tensors_overlap(f.x_a, f.states) || ggml_cuda_tensors_overlap(f.x_b, f.states)) {
        return false;
    }
    if (f.gate != nullptr && (ggml_cuda_tensors_overlap(f.silu, f.gate) || ggml_cuda_tensors_overlap(f.gate, f.states))) {
        return false;
    }
    if (ggml_cuda_tensors_overlap(f.silu, f.states) || ggml_cuda_tensors_overlap(f.silu, w) ||
            ggml_cuda_tensors_overlap(f.silu, f.ids) || ggml_cuda_tensors_overlap(f.x, f.states)) {
        return false;
    }
    if (f.res_r != nullptr && (ggml_cuda_tensors_overlap(f.res_r, f.states) || ggml_cuda_tensors_overlap(f.res_r, f.ids))) {
        return false;
    }
    if (f.dyn_src != nullptr && (ggml_cuda_tensors_overlap(f.silu, f.dyn_src) || ggml_cuda_tensors_overlap(f.dyn_src, f.states))) {
        return false;
    }

    // Inkling 2: the norm of each head after the output, written in its place (the output is then not written); its output
    //   is written at the concat too, under the same rules as the output
    if (f.residual && f.res_r == nullptr && f.gate == nullptr && !f.long_path && nr % GGML_CUDA_SSM_CONV_EPI_ROW == 0) {
        ggml_cuda_ssm_conv_epi epi;
        const int e = ggml_cuda_ssm_conv_epi_match(cgraph, f.silu_idx + 1, f.silu, epi);
        if (e >= 0) {
            const ggml_tensor * eo = cgraph->nodes[e];
            bool ok = ggml_nbytes(eo) == ggml_nbytes(f.silu) && !ggml_cuda_tensors_overlap(eo, f.states) &&
                !ggml_cuda_tensors_overlap(eo, w) && !ggml_cuda_tensors_overlap(eo, f.ids) &&
                (f.dyn_src == nullptr || !ggml_cuda_tensors_overlap(eo, f.dyn_src)) &&
                (!ggml_cuda_tensors_overlap(eo, f.x) || (eo->data == f.x->data && x_same_layout));
            for (int j = f.last_cpy + 1; ok && j < f.conv_idx; j++) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (ggml_cuda_is_view_or_noop(n)) {
                    continue;
                }
                ok = !ggml_cuda_tensors_overlap(n, eo);
                for (int k = 0; ok && k < GGML_MAX_SRC; k++) {
                    ok = n->src[k] == nullptr || !ggml_cuda_tensors_overlap(n->src[k], eo);
                }
            }
            if (ok) {
                f.epi      = epi;
                f.silu_idx = e;
                ggml_cuda_ssm_conv_epi_set_rows(cgraph, f, eo);
            }
        }
    }
    return true;
}

// The chain of build_conv_state, one token, run in the epilogue of the qkv projection at node qkv_last (the last node of
//   that launch): each row of qkv is one channel, so its block has the channel's value and convolves it, as the kernel at
//   the CONCAT would. The SILU output and the slots are then written that many nodes earlier: no node run in between may
//   touch the SILU, the cache row or the ids (the GET_ROWS, the CONCAT and the CPYs do not run), and the SILU may not
//   sit on any input or output of the projection launch. Returns the CONCAT's index, or -1.
static int ggml_cuda_gdn_conv_fold(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int qkv_last,
                                   const ggml_tensor * qkv, const ggml_tensor * const * launch_tensors, const int n_launch_tensors,
                                   ggml_cuda_ssm_conv_state_fusion & f) {
    static const bool disabled = getenv("GGML_CUDA_NO_CONV_FOLD") != nullptr;
    // mul_mat_vec_f takes it for 2-byte float rows (ggml_cuda_mul_mat_vec_f_gdn_qkv), mul_mat_vec_q where it pays
    const int  cc   = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool pays = ggml_is_quantized(qkv->src[0]->type) ? ggml_cuda_mmvq_conv_epilogue_pays(qkv->src[0]->type, cc) :
        qkv->src[0]->type == GGML_TYPE_F16 || qkv->src[0]->type == GGML_TYPE_BF16;
    if (disabled || !pays) {
        return -1;
    }
    int concat_idx = -1;
    for (int j = qkv_last + 1; j < cgraph->n_nodes && j <= qkv_last + 32; j++) {
        if (cgraph->nodes[j]->op == GGML_OP_CONCAT) {
            concat_idx = j;
            break;
        }
    }
    if (concat_idx < 0 || !ggml_cuda_ssm_conv_state_fusion_match(cuda_ctx, cgraph, concat_idx, f) || f.residual) {
        return -1;
    }
    if (f.long_path || f.gr_shared || f.ssm_conv->ne[1] != 1 || f.gr_idx <= qkv_last ||
            f.x->data != qkv->data || f.x->nb[1] != sizeof(float) || f.x->ne[1] != qkv->ne[0] || ggml_nrows(qkv) != 1 ||
            f.ssm_conv->src[1]->ne[0] != 4) {
        return -1;
    }
    for (int s = 2; s <= GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS; s++) {
        if (f.slots.dst[s] != nullptr) {
            return -1;
        }
    }
    // the SILU may sit exactly on qkv when nothing but the views to the CONCAT read qkv: the block of a row writes the
    //   SILU over it last
    bool silu_on_qkv = f.silu->data == qkv->data && ggml_nbytes(f.silu) == ggml_nbytes(qkv) && ggml_is_contiguous(f.silu) &&
        ggml_is_contiguous(qkv) && f.silu->ne[0] == qkv->ne[0] && ggml_cuda_graph_use_count(cgraph, f.x) == 1;
    for (const ggml_tensor * t = f.x; silu_on_qkv && t != qkv; t = t->src[0]) {
        silu_on_qkv = t->view_src != nullptr && t->src[0] != nullptr && ggml_cuda_graph_use_count(cgraph, t->src[0]) == 1;
    }
    for (int a = 0; a < n_launch_tensors; a++) {
        if (ggml_cuda_tensors_overlap(f.silu, launch_tensors[a]) && !(launch_tensors[a] == qkv && silu_on_qkv)) {
            return -1;
        }
    }
    const auto folded = [&](const int j) {
        if (j == f.gr_idx || j == concat_idx) {
            return true;
        }
        const ggml_tensor * n = cgraph->nodes[j];
        return j <= f.last_cpy && n->op == GGML_OP_CPY && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == cgraph->nodes[concat_idx];
    };
    for (int j = qkv_last + 1; j < f.conv_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || folded(j)) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(n, f.silu) || ggml_cuda_tensors_overlap(n, f.ids) ||
                (j <= f.last_cpy && ggml_cuda_tensors_overlap(n, f.states))) {
            return -1;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (n->src[k] != nullptr && (ggml_cuda_tensors_overlap(n->src[k], f.silu) ||
                    (j <= f.last_cpy && ggml_cuda_tensors_overlap(n->src[k], f.states)))) {
                return -1;
            }
        }
    }
    return concat_idx;
}

// whether node i, the GET_ROWS of a convolution state, the MUL of its new tokens or the SSM_CONV after it, belongs to a
//   fused build_conv_state; n_skip: the nodes after the SSM_CONV up to its SILU
static void ggml_cuda_ssm_conv_epi_set_rows(const ggml_cgraph * cgraph, ggml_cuda_ssm_conv_state_fusion & f, const ggml_tensor * eo) {
    static const bool disabled = getenv("GGML_CUDA_NO_CONV_SET_ROWS_FUSION") != nullptr;
    if (disabled || ggml_cuda_graph_use_count(cgraph, eo) != 1 || (eo->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return;
    }
    const int64_t nr  = f.ssm_conv->ne[0];
    const int64_t n_t = f.ssm_conv->ne[1];
    int s = -1;
    for (int j = f.silu_idx + 1; j < cgraph->n_nodes && j <= f.silu_idx + 64; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_SET_ROWS && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == eo) {
            s = j;
            break;
        }
    }
    if (s < 0) {
        return;
    }
    const ggml_tensor * sr  = cgraph->nodes[s];
    const ggml_tensor * v   = sr->src[0];
    const ggml_tensor * idx = sr->src[1];
    if (v->data != eo->data || !ggml_is_contiguous(v) || v->ne[0] != nr || v->ne[1] != n_t || ggml_nelements(v) != nr*n_t ||
            ggml_cuda_graph_use_count(cgraph, v) != 1 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) || sr->nb[0] != ggml_type_size(sr->type) ||
            sr->ne[0] != nr || sr->nb[1] % ggml_type_size(sr->type) != 0 ||
            (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32) || !ggml_is_contiguous(idx) || idx->ne[0] != n_t ||
            ggml_nelements(idx) != n_t) {
        return;
    }
    // the nodes that run between the concat and the SET_ROWS, the conv's own chain apart
    for (int j = f.last_cpy + 1; j < s; j++) {
        if (j >= f.conv_idx && j <= f.silu_idx) {
            continue;
        }
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(n, sr) || ggml_cuda_tensors_overlap(n, idx)) {
            return;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (n->src[k] != nullptr && ggml_cuda_tensors_overlap(n->src[k], sr)) {
                return;
            }
        }
    }
    f.set_rows_idx    = s;
    f.epi.cache       = sr->data;
    f.epi.cache_row   = (int64_t) (sr->nb[1]/ggml_type_size(sr->type));
    f.epi.cache_f16   = sr->type == GGML_TYPE_F16;
    f.epi.idx         = idx->data;
    f.epi.idx_i64     = idx->type == GGML_TYPE_I64;
}

// a SET_ROWS run in the launch of the conv whose norm it stores (ggml_cuda_ssm_conv_epi_set_rows)
static bool ggml_cuda_ssm_conv_set_rows_is_folded(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * sr = cgraph->nodes[i];
    if (sr->op != GGML_OP_SET_ROWS || sr->src[0]->op != GGML_OP_VIEW) {
        return false;
    }
    const ggml_tensor * eo = sr->src[0]->src[0];
    if (eo->op != GGML_OP_RMS_NORM && eo->op != GGML_OP_MUL) {
        return false;
    }
    for (int e = i - 1; e >= 0 && e >= i - 64; e--) {
        if (cgraph->nodes[e] != eo) {
            continue;
        }
        for (int j = e - 1; j >= 0 && j >= e - 192; j--) {
            if (cgraph->nodes[j]->op != GGML_OP_CONCAT) {
                continue;
            }
            ggml_cuda_ssm_conv_state_fusion f;
            return ggml_cuda_ssm_conv_state_fusion_match(cuda_ctx, cgraph, j, f) && f.silu_idx == e && f.set_rows_idx == i;
        }
        return false;
    }
    return false;
}

static bool ggml_cuda_ssm_conv_state_is_folded(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
                                               int * n_skip = nullptr) {
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    ggml_cuda_ssm_conv_state_fusion f;
    if (node->op == GGML_OP_SSM_CONV) {
        for (int j = i - 1; j >= 0 && j >= i - 128; j--) {
            if (cgraph->nodes[j] == node->src[0]) {
                if (ggml_cuda_ssm_conv_state_fusion_match(cuda_ctx, cgraph, j, f) && f.conv_idx == i) {
                    if (n_skip) {
                        *n_skip = f.silu_idx - f.conv_idx;
                    }
                    return true;
                }
                return false;
            }
        }
        return false;
    }
    if (node->op == GGML_OP_GET_ROWS) {
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 64; j++) {
            const ggml_tensor * concat = cgraph->nodes[j];
            if (concat->op != GGML_OP_CONCAT) {
                continue;
            }
            const ggml_tensor * gr = concat->src[0];
            while (gr != node && (gr->op == GGML_OP_RESHAPE || gr->op == GGML_OP_VIEW)) {
                gr = gr->src[0];
            }
            if (gr == node) {
                if (!ggml_cuda_ssm_conv_state_fusion_match(cuda_ctx, cgraph, j, f) || f.gr_idx != i) {
                    return false;
                }
                break;
            }
        }
        if (f.gr_idx != i) {
            return false;
        }
        if (!f.gr_shared) {
            return true;
        }
        // a row of several convolution states (glm5-next's q, k and v): the GET_ROWS does not run either when each of
        //   its readers, through views and reshapes, is a CONCAT that runs fused (they read the cache row themselves).
        //   Every reader of the GET_ROWS and of the views on the way must be among the next 256 nodes.
        std::vector<std::pair<const ggml_tensor *, int>> parents = { { node, 0 } }; // and their readers found
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 256; j++) {
            const ggml_tensor * n = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (n->src[s] == nullptr) {
                    continue;
                }
                for (size_t p = 0; p < parents.size(); p++) {
                    if (n->src[s] != parents[p].first) {
                        continue;
                    }
                    parents[p].second++;
                    // a view of no elements (build_rs's extra states of a single sequence) reads nothing
                    if (ggml_nelements(n) == 0 && (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW)) {
                        break;
                    }
                    if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW) {
                        parents.push_back({ n, 0 });
                        break;
                    }
                    ggml_cuda_ssm_conv_state_fusion g;
                    if (n->op != GGML_OP_CONCAT || !ggml_cuda_ssm_conv_state_fusion_match(cuda_ctx, cgraph, j, g) || g.gr_idx != i) {
                        return false;
                    }
                    break;
                }
            }
        }
        for (const auto & p : parents) {
            if (p.second != ggml_cuda_graph_use_count(cgraph, p.first)) {
                return false;
            }
        }
        return true;
    }
    // the TRANSPOSE that reads the MUL comes right after it
    if (node->op == GGML_OP_MUL && node->ne[1] <= GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_TRANSPOSE && cgraph->nodes[i + 1]->src[0] == node) {
        for (int j = i + 2; j < cgraph->n_nodes && j <= i + 64; j++) {
            const ggml_tensor * concat = cgraph->nodes[j];
            if (concat->op == GGML_OP_CONCAT && concat->src[1]->op == GGML_OP_TRANSPOSE && concat->src[1]->src[0] == node) {
                return ggml_cuda_ssm_conv_state_fusion_match(cuda_ctx, cgraph, j, f) && f.x_mul_idx == i;
            }
        }
    }
    return false;
}

// build_conv_state_replay of one sequence (rs_replay): GET_ROWS(states, s_copy) -> views to the history [nr, n_hist] of
//   this convolution -> GET_ROWS of its window columns -> CONCAT with the new tokens along the columns -> a VIEW of the
//   last columns CPY'd to the history row of the cell, and later CONT(TRANSPOSE(CONCAT)) -> SSM_CONV -> [RESHAPE] ->
//   SILU. One launch at the CONCAT (ggml_cuda_op_ssm_conv_replay) reads the window from the cache row itself and writes
//   the SILU and the history columns; the GET_ROWS, the CPY, the CONT and the SSM_CONV do not run. The SILU is written
//   that early, so no node until the CONT may touch its memory. GGML_CUDA_NO_REPLAY_CONV_FUSION=1 turns it off.
struct ggml_cuda_ssm_conv_replay_fusion {
    ggml_cuda_ssm_conv_replay_args args = {};
    const ggml_tensor * states   = nullptr;
    const ggml_tensor * ids      = nullptr;
    const ggml_tensor * win_cols = nullptr;
    const ggml_tensor * x        = nullptr;
    const ggml_tensor * ssm_conv = nullptr;
    ggml_tensor       * silu     = nullptr;
    bool gr_shared = false; // the GET_ROWS of the row has other readers (several convolutions in one row)
    int  gr_idx    = -1;
    int  gw_idx    = -1;
    int  cpy_idx   = -1;
    int  cont_idx  = -1;
    int  silu_idx  = -1;
};

static bool ggml_cuda_ssm_conv_replay_match(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int concat_idx,
                                            ggml_cuda_ssm_conv_replay_fusion & f) {
    static const bool disabled = getenv("GGML_CUDA_NO_REPLAY_CONV_FUSION") != nullptr;
    const ggml_tensor * concat = cgraph->nodes[concat_idx];
    if (disabled || concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 1 || concat->type != GGML_TYPE_F32 ||
            concat->ne[2] != 1 || concat->ne[3] != 1 || !ggml_is_contiguous(concat) || (concat->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !cuda_ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    f = {};
    const int64_t nr   = concat->ne[0];
    const ggml_tensor * win = concat->src[0];
    f.x = concat->src[1];
    const int64_t n_t = f.x->ne[1];
    if (win->op != GGML_OP_GET_ROWS || win->type != GGML_TYPE_F32 || win->ne[0] != nr || win->ne[1] != 3 || win->ne[2] != 1 ||
            ggml_cuda_graph_use_count(cgraph, win) != 1 || (win->flags & GGML_TENSOR_FLAG_OUTPUT) || n_t < 1 || n_t > INT32_MAX) {
        return false;
    }
    if (f.x->type != GGML_TYPE_F32 || f.x->ne[0] != nr || f.x->ne[2] != 1 || f.x->nb[0] != sizeof(float) ||
            f.x->nb[1] % sizeof(float) != 0 || f.x->data == nullptr) {
        return false;
    }
    // the history of this convolution, [nr, n_hist] with a column stride, and the window columns
    const ggml_tensor * hist = win->src[0];
    f.win_cols = win->src[1];
    if (hist->type != GGML_TYPE_F32 || hist->ne[0] != nr || hist->nb[0] != sizeof(float) || hist->ne[2] != 1 ||
            hist->nb[1] % sizeof(float) != 0 || hist->data == nullptr ||
            f.win_cols->type != GGML_TYPE_I32 || f.win_cols->ne[0] != 3 || ggml_nrows(f.win_cols) != 1 ||
            f.win_cols->nb[0] != sizeof(int32_t) || f.win_cols->data == nullptr) {
        return false;
    }
    const ggml_tensor * gr = hist;
    while (gr->op == GGML_OP_RESHAPE || gr->op == GGML_OP_VIEW) {
        gr = gr->src[0];
        // the readers of the GET_ROWS are counted below, where its node is known
        f.gr_shared = f.gr_shared || (gr->op != GGML_OP_GET_ROWS && ggml_cuda_graph_use_count(cgraph, gr) != 1);
    }
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_nrows(gr) != 1 || !ggml_is_contiguous(gr) || gr->data == nullptr ||
            (const char *) hist->data < (const char *) gr->data) {
        return false;
    }
    const size_t hist_offs = (const char *) hist->data - (const char *) gr->data;
    if (hist_offs % sizeof(float) != 0 || hist_offs + (hist->ne[1] - 1)*hist->nb[1] + nr*sizeof(float) > ggml_nbytes(gr)) {
        return false;
    }
    f.states = gr->src[0];
    f.ids    = gr->src[1];
    if (f.states->type != GGML_TYPE_F32 || f.states->ne[0] != gr->ne[0] || f.states->nb[0] != sizeof(float) ||
            f.states->nb[1] % sizeof(float) != 0 || f.states->data == nullptr ||
            f.ids->type != GGML_TYPE_I32 || ggml_nelements(f.ids) != 1 || f.ids->data == nullptr) {
        return false;
    }

    // the CPY of the last columns of the concat to the history row, right after it
    for (int j = concat_idx + 1; j < cgraph->n_nodes && j <= concat_idx + 8; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_CPY && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == concat) {
            f.cpy_idx = j;
            break;
        }
        if (!ggml_cuda_is_view_or_noop(n)) {
            break;
        }
    }
    if (f.cpy_idx < 0) {
        return false;
    }
    const ggml_tensor * cpy      = cgraph->nodes[f.cpy_idx];
    const ggml_tensor * tail     = cpy->src[0];
    const ggml_tensor * hist_dst = cpy->src[1];
    const int64_t       n_dst    = tail->ne[1];
    if (tail->ne[0] != nr || tail->ne[2] != 1 || tail->nb[1] != concat->nb[1] || tail->view_offs % concat->nb[1] != 0 ||
            (int64_t) (tail->view_offs / concat->nb[1]) != 3 + n_t - n_dst || n_dst < 1 ||
            ggml_cuda_graph_use_count(cgraph, tail) != 1 || ggml_cuda_graph_use_count(cgraph, cpy) != 0 ||
            (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || hist_dst->type != GGML_TYPE_F32 || hist_dst->ne[0] != nr ||
            hist_dst->ne[1] != n_dst || hist_dst->ne[2] != 1 || hist_dst->nb[0] != sizeof(float) ||
            hist_dst->nb[1] % sizeof(float) != 0 || hist_dst->data == nullptr || cpy->data != hist_dst->data) {
        return false;
    }

    // the CONT of the transposed concat, the SSM_CONV of it right after and its SILU
    for (int j = f.cpy_idx + 1; j < cgraph->n_nodes && j <= f.cpy_idx + 128; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_TRANSPOSE && n->src[0]->src[0] == concat) {
            f.cont_idx = j;
            break;
        }
    }
    if (f.cont_idx < 0 || f.cont_idx + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cont = cgraph->nodes[f.cont_idx];
    const ggml_tensor * tr   = cont->src[0];
    const int conv_idx = f.cont_idx + 1;
    f.ssm_conv = cgraph->nodes[conv_idx];
    if (f.ssm_conv->op != GGML_OP_SSM_CONV || f.ssm_conv->src[0] != cont) {
        return false;
    }
    f.silu_idx = conv_idx + 1;
    const ggml_tensor * silu_src = f.ssm_conv;
    if (cgraph->nodes[f.silu_idx]->op == GGML_OP_RESHAPE && cgraph->nodes[f.silu_idx]->src[0] == f.ssm_conv &&
            f.silu_idx + 1 < cgraph->n_nodes && ggml_cuda_graph_use_count(cgraph, cgraph->nodes[f.silu_idx]) == 1) {
        silu_src = cgraph->nodes[f.silu_idx++];
    }
    f.silu = cgraph->nodes[f.silu_idx];
    const ggml_tensor * w = f.ssm_conv->src[1];
    if (f.silu->op != GGML_OP_UNARY || ggml_get_unary_op(f.silu) != GGML_UNARY_OP_SILU || f.silu->src[0] != silu_src ||
            f.silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(f.silu) || ggml_nelements(f.silu) != nr*n_t ||
            w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != nr || w->nb[0] != sizeof(float) ||
            f.ssm_conv->ne[0] != nr || f.ssm_conv->ne[1] != n_t || f.ssm_conv->ne[2] != 1 ||
            ggml_cuda_graph_use_count(cgraph, f.ssm_conv) != 1 || (f.ssm_conv->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_graph_use_count(cgraph, cont) != 1 || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_graph_use_count(cgraph, tr) != 1 || ggml_cuda_graph_use_count(cgraph, concat) != 2) {
        return false;
    }

    // the kernel reads the cache, the ids and the window columns at the concat, so no node from the GET_ROWS on may write
    //   them (as for ggml_cuda_gdn_gather_fusion)
    for (int j = concat_idx - 1; j >= 0 && j >= concat_idx - 64; j--) {
        if (cgraph->nodes[j] == gr) {
            f.gr_idx = j;
        }
        if (cgraph->nodes[j] == win) {
            f.gw_idx = j;
        }
        if (f.gr_idx >= 0) {
            break;
        }
    }
    if (f.gr_idx < 0 || f.gw_idx < 0) {
        return false;
    }
    f.gr_shared = f.gr_shared || ggml_cuda_graph_use_count_skip_empty_views(cgraph, f.gr_idx, concat_idx) != 1;
    for (int j = f.gr_idx + 1; j < concat_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (!ggml_cuda_is_view_or_noop(n) && j != f.gw_idx && (ggml_cuda_tensors_overlap(n, f.states) ||
                ggml_cuda_tensors_overlap(n, f.ids) || ggml_cuda_tensors_overlap(n, f.win_cols))) {
            return false;
        }
    }

    // the SILU is written at the concat: no node until the CONT may touch its memory; it may sit on x only with its
    //   layout, and on none of the other inputs. The history columns may not sit on an input either.
    for (int j = f.cpy_idx + 1; j < f.cont_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(n, f.silu)) {
            return false;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (n->src[k] != nullptr && ggml_cuda_tensors_overlap(n->src[k], f.silu)) {
                return false;
            }
        }
    }
    const bool x_same_layout = f.silu->data == f.x->data && f.x->nb[1] == (size_t) nr*sizeof(float);
    if ((ggml_cuda_tensors_overlap(f.silu, f.x) && !x_same_layout) || ggml_cuda_tensors_overlap(f.silu, f.states) ||
            ggml_cuda_tensors_overlap(f.silu, f.ids) || ggml_cuda_tensors_overlap(f.silu, f.win_cols) ||
            ggml_cuda_tensors_overlap(f.silu, w) || ggml_cuda_tensors_overlap(f.silu, hist_dst) ||
            ggml_cuda_tensors_overlap(hist_dst, f.x) || ggml_cuda_tensors_overlap(hist_dst, w) ||
            ggml_cuda_tensors_overlap(hist_dst, f.ids) || ggml_cuda_tensors_overlap(hist_dst, f.win_cols)) {
        return false;
    }

    f.args.states      = (const float *) ((const char *) f.states->data + hist_offs);
    f.args.ids         = (const int32_t *) f.ids->data;
    f.args.row_stride  = (int64_t) (f.states->nb[1] / sizeof(float));
    f.args.col_stride  = (int64_t) (hist->nb[1] / sizeof(float));
    f.args.win_cols    = (const int32_t *) f.win_cols->data;
    f.args.dst_hist    = (float *) hist_dst->data;
    f.args.hist_stride = (int64_t) (hist_dst->nb[1] / sizeof(float));
    f.args.n_dst       = (int) n_dst;
    return true;
}

// whether node i belongs to a fused build_conv_state_replay: one of its GET_ROWS, or its CONT (n_skip: the nodes after it
//   up to the SILU)
static bool ggml_cuda_ssm_conv_replay_is_folded(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
                                                int * n_skip = nullptr) {
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    ggml_cuda_ssm_conv_replay_fusion f;
    if (node->op == GGML_OP_GET_ROWS) {
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 64; j++) {
            const ggml_tensor * concat = cgraph->nodes[j];
            if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 1) {
                continue;
            }
            if (ggml_cuda_ssm_conv_replay_match(cuda_ctx, cgraph, j, f) && (f.gw_idx == i || (f.gr_idx == i && !f.gr_shared))) {
                return true;
            }
        }
        return false;
    }
    if (node->op == GGML_OP_CONT && node->src[0]->op == GGML_OP_TRANSPOSE && node->src[0]->src[0]->op == GGML_OP_CONCAT) {
        const ggml_tensor * concat = node->src[0]->src[0];
        for (int j = i - 1; j >= 0 && j >= i - 256; j--) {
            if (cgraph->nodes[j] == concat) {
                if (ggml_cuda_ssm_conv_replay_match(cuda_ctx, cgraph, j, f) && f.cont_idx == i) {
                    if (n_skip) {
                        *n_skip = f.silu_idx - i;
                    }
                    return true;
                }
                return false;
            }
        }
    }
    return false;
}

struct ggml_cuda_rwkv7_output_fusion {
    const ggml_tensor * norm        = nullptr;
    const ggml_tensor * norm_weight = nullptr;
    const ggml_tensor * norm_bias   = nullptr;
    const ggml_tensor * k           = nullptr;
    const ggml_tensor * r           = nullptr;
    const ggml_tensor * r_k         = nullptr;
    const ggml_tensor * v           = nullptr;
    const ggml_tensor * gate        = nullptr;
    ggml_tensor *       dst         = nullptr;
};

static const ggml_tensor * ggml_cuda_other_src(const ggml_tensor * node, const ggml_tensor * src) {
    if (node->src[0] == src) {
        return node->src[1];
    }
    if (node->src[1] == src) {
        return node->src[0];
    }
    return nullptr;
}

static int ggml_cuda_try_rwkv7_output_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_rwkv7_output_fusion & fusion) {
    static const ggml_op ops[] = {
        GGML_OP_NORM,
        GGML_OP_RESHAPE,
        GGML_OP_MUL,
        GGML_OP_ADD,
        GGML_OP_MUL,
        GGML_OP_RESHAPE,
        GGML_OP_MUL,
        GGML_OP_SUM_ROWS,
        GGML_OP_MUL,
        GGML_OP_RESHAPE,
        GGML_OP_ADD,
    };

    constexpr int node_count = sizeof(ops) / sizeof(ops[0]);
    if (node_idx + node_count > cgraph->n_nodes) {
        return 0;
    }

    bool has_gate = false;
    if (node_idx + node_count < cgraph->n_nodes) {
        const ggml_tensor * maybe_gate = cgraph->nodes[node_idx + node_count];
        has_gate = maybe_gate->op == GGML_OP_MUL &&
                   (maybe_gate->src[0] == cgraph->nodes[node_idx + node_count - 1] ||
                    maybe_gate->src[1] == cgraph->nodes[node_idx + node_count - 1]);
    }

    std::array<ggml_op, node_count + 1> matched_ops;
    std::copy(std::begin(ops), std::end(ops), matched_ops.begin());
    if (has_gate) {
        matched_ops[node_count] = GGML_OP_MUL;
    }

    const int matched_count = node_count + (has_gate ? 1 : 0);
    const int out_idx       = node_idx + matched_count - 1;

    // op / compute-flag / output-flag / use-count checks, plus the view_src
    // containment check that keeps an elided reshape from aliasing a tensor
    // produced outside the fused range
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, matched_count, matched_ops.data(), &out_idx, 1)) {
        return 0;
    }

    const ggml_tensor * norm         = cgraph->nodes[node_idx + 0];
    const ggml_tensor * reshape_norm = cgraph->nodes[node_idx + 1];
    const ggml_tensor * mul_norm     = cgraph->nodes[node_idx + 2];
    const ggml_tensor * add_norm     = cgraph->nodes[node_idx + 3];
    const ggml_tensor * mul_kr       = cgraph->nodes[node_idx + 4];
    const ggml_tensor * reshape_r_k  = cgraph->nodes[node_idx + 5];
    const ggml_tensor * mul_krrk     = cgraph->nodes[node_idx + 6];
    const ggml_tensor * sum_rk       = cgraph->nodes[node_idx + 7];
    const ggml_tensor * mul_v        = cgraph->nodes[node_idx + 8];
    const ggml_tensor * reshape_v    = cgraph->nodes[node_idx + 9];
    const ggml_tensor * add_out      = cgraph->nodes[node_idx + 10];
    const ggml_tensor * gate_out     = has_gate ? cgraph->nodes[node_idx + 11] : nullptr;

    if (reshape_norm->src[0] != norm || add_norm->src[0] != mul_norm || reshape_r_k->src[0] == nullptr ||
        sum_rk->src[0] != mul_krrk || reshape_v->src[0] != mul_v) {
        return 0;
    }

    const ggml_tensor * norm_weight = ggml_cuda_other_src(mul_norm, reshape_norm);
    const ggml_tensor * norm_bias   = ggml_cuda_other_src(add_norm, mul_norm);
    const ggml_tensor * r_k_view    = ggml_cuda_other_src(mul_krrk, mul_kr);
    const ggml_tensor * v           = ggml_cuda_other_src(mul_v, sum_rk);
    if (norm_weight == nullptr || norm_bias == nullptr || r_k_view != reshape_r_k || v == nullptr ||
        ggml_cuda_other_src(add_out, add_norm) != reshape_v) {
        return 0;
    }

    const ggml_tensor * gate = nullptr;
    ggml_tensor *       dst  = const_cast<ggml_tensor *>(add_out);
    if (has_gate) {
        gate = ggml_cuda_other_src(gate_out, add_out);
        if (gate == nullptr) {
            return 0;
        }
        dst = const_cast<ggml_tensor *>(gate_out);
    }

    const ggml_tensor * x   = norm->src[0];
    const ggml_tensor * k   = mul_kr->src[0];
    const ggml_tensor * r   = mul_kr->src[1];
    const ggml_tensor * r_k = reshape_r_k->src[0];

    // Every value read by the fused kernel must already exist before this
    // range is executed. In particular, do not reinterpret an elided compute
    // node as a weight or activation input merely because the op sequence and
    // element counts happen to match.
    auto is_elided_node = [&](const ggml_tensor * tensor) {
        for (int i = 0; i < matched_count - 1; ++i) {
            if (tensor == cgraph->nodes[node_idx + i]) {
                return true;
            }
        }
        return false;
    };
    if (is_elided_node(x) || is_elided_node(norm_weight) || is_elided_node(norm_bias) || is_elided_node(k) ||
        is_elided_node(r) || is_elided_node(r_k) || is_elided_node(v) || (gate != nullptr && is_elided_node(gate))) {
        return 0;
    }

    if (x == nullptr || k == nullptr || r == nullptr || x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 ||
        norm_weight->type != GGML_TYPE_F32 || norm_bias->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
        r->type != GGML_TYPE_F32 || r_k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        (gate != nullptr && gate->type != GGML_TYPE_F32) || dst->type != GGML_TYPE_F32) {
        return 0;
    }

    const int64_t head_size = x->ne[0];
    const int64_t H         = x->ne[1];
    const int64_t C         = head_size * H;
    const int64_t n_tokens  = ggml_nelements(x) / C;

    auto has_shape = [](const ggml_tensor * tensor, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
        return tensor->ne[0] == ne0 && tensor->ne[1] == ne1 && tensor->ne[2] == ne2 && tensor->ne[3] == ne3;
    };

    if ((head_size != 64 && head_size != 128) || !ggml_are_same_shape(x, norm) || !ggml_are_same_shape(x, mul_kr) ||
        !ggml_are_same_shape(x, k) || !ggml_are_same_shape(x, r) || !ggml_are_same_shape(x, v) ||
        !has_shape(x, head_size, H, n_tokens, 1) || !has_shape(reshape_norm, C, n_tokens, 1, 1) ||
        !has_shape(mul_norm, C, n_tokens, 1, 1) || !has_shape(add_norm, C, n_tokens, 1, 1) ||
        !has_shape(norm_weight, C, 1, 1, 1) || !has_shape(norm_bias, C, 1, 1, 1) ||
        !has_shape(reshape_r_k, head_size, H, 1, 1) || !has_shape(r_k, C, 1, 1, 1) ||
        !has_shape(mul_krrk, head_size, H, n_tokens, 1) || !has_shape(sum_rk, 1, H, n_tokens, 1) ||
        !has_shape(mul_v, head_size, H, n_tokens, 1) || !has_shape(reshape_v, C, n_tokens, 1, 1) ||
        !has_shape(add_out, C, n_tokens, 1, 1) || !has_shape(dst, C, n_tokens, 1, 1) ||
        (gate != nullptr && !has_shape(gate, C, n_tokens, 1, 1))) {
        return 0;
    }

    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(norm_weight) || !ggml_is_contiguous(norm_bias) ||
        !ggml_is_contiguous(k) || !ggml_is_contiguous(r) || !ggml_is_contiguous(r_k) || !ggml_is_contiguous(v) ||
        (gate != nullptr && !ggml_is_contiguous(gate)) || !ggml_is_contiguous(dst)) {
        return 0;
    }

    fusion.norm        = norm;
    fusion.norm_weight = norm_weight;
    fusion.norm_bias   = norm_bias;
    fusion.k           = k;
    fusion.r           = r;
    fusion.r_k         = r_k;
    fusion.v           = v;
    fusion.gate        = gate;
    fusion.dst         = dst;
    return matched_count - 1;
}

// The group selection of grouped routing (DeepSeek-V3, see build_moe_ffn) between the bias ADD and the expert ARGSORT
static const ggml_op ggml_cuda_topk_moe_group_ops[] = {
    GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_ARGSORT,  GGML_OP_VIEW,     GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
    GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW,     GGML_OP_GET_ROWS, GGML_OP_FILL,     GGML_OP_SET_ROWS, GGML_OP_RESHAPE,
};
static constexpr int ggml_cuda_topk_moe_n_group_ops = (int) (sizeof(ggml_cuda_topk_moe_group_ops) / sizeof(ggml_op));

// Matches the group selection at node k (after the bias ADD) and sets args.n_groups, n_group_used
static bool ggml_cuda_topk_moe_match_groups(ggml_tensor ** nodes, const int n_nodes, const int k, ggml_cuda_topk_moe_args & args) {
    static const bool disabled = getenv("GGML_CUDA_NO_TOPK_GROUPS") != nullptr;
    if (disabled || k < 1 || k + ggml_cuda_topk_moe_n_group_ops > n_nodes) {
        return false;
    }
    for (int j = 0; j < ggml_cuda_topk_moe_n_group_ops; j++) {
        if (nodes[k + j]->op != ggml_cuda_topk_moe_group_ops[j]) {
            return false;
        }
    }
    const ggml_tensor * add      = nodes[k - 1];
    const ggml_tensor * groups   = nodes[k];       // [G, n_groups, n_tokens]
    const ggml_tensor * groups4  = nodes[k + 1];   // [1, G, n_groups, n_tokens]
    const ggml_tensor * sort2    = nodes[k + 2];
    const ggml_tensor * top2     = nodes[k + 3];
    const ggml_tensor * top2_val = nodes[k + 4];
    const ggml_tensor * score    = nodes[k + 7];   // [n_groups, n_tokens]
    const ggml_tensor * sort_g   = nodes[k + 8];
    const ggml_tensor * top_g    = nodes[k + 9];   // [n_group_used, n_tokens]
    const ggml_tensor * kept     = nodes[k + 10];
    const ggml_tensor * fill     = nodes[k + 11];
    const ggml_tensor * masked   = nodes[k + 12];
    const ggml_tensor * masked2  = nodes[k + 13];  // [n_expert, n_tokens]

    const bool chain = groups->src[0] == add && groups4->src[0] == groups && sort2->src[0] == groups &&
        top2->src[0] == sort2 && top2_val->src[0] == groups4 && top2_val->src[1] == top2 &&
        nodes[k + 5]->src[0] == top2_val && nodes[k + 6]->src[0] == nodes[k + 5] && score->src[0] == nodes[k + 6] &&
        sort_g->src[0] == score && top_g->src[0] == sort_g && kept->src[0] == groups && kept->src[1] == top_g &&
        fill->src[0] == groups && masked->src[0] == kept && masked->src[1] == top_g && masked->src[2] == fill &&
        masked2->src[0] == masked;
    if (!chain || ggml_get_op_params_i32(sort2, 0) != GGML_SORT_ORDER_DESC ||
            ggml_get_op_params_i32(sort_g, 0) != GGML_SORT_ORDER_DESC || ggml_get_op_params_f32(fill, 0) != -INFINITY ||
            top2->ne[0] != 2 || top2->view_offs != 0 || top_g->view_offs != 0 || top_g->type != GGML_TYPE_I32 ||
            masked2->ne[0] != add->ne[0] || groups->ne[0] * groups->ne[1] != add->ne[0] ||
            !ggml_cuda_topk_moe_groups_supported(add->ne[0], groups->ne[1], top_g->ne[0])) {
        return false;
    }
    args.n_groups     = groups->ne[1];
    args.n_group_used = top_g->ne[0];
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.n_groups        = 1;
    args.n_group_used    = 1;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
            // ADD -> group selection -> RESHAPE
            if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_RESHAPE) {
                if (!ggml_cuda_topk_moe_match_groups(nodes, n_nodes, node_idx, args)) {
                    return false;
                }
                node_idx += ggml_cuda_topk_moe_n_group_ops;
            }
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        // the kept groups must hold the used experts
        if (args.n_groups > 1 &&
                nodes[node_idx]->ne[0] * args.n_groups > (int64_t) args.n_group_used * nodes[node_idx - 1]->ne[0]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE, or SCALE(sum, 1, eps) for the CLAMP
        args.norm = true;
        for (int k = 0; k < 3; k++) {
            const ggml_tensor * n = nodes[node_idx];
            const bool ok = n->src[0] == nodes[node_idx - 1] && (k == 0 ? n->op == GGML_OP_RESHAPE : k == 1 ? n->op == GGML_OP_SUM_ROWS :
                n->op == GGML_OP_CLAMP || (n->op == GGML_OP_SCALE && ggml_get_op_params_f32(n, 0) == 1.0f));
            if (!ok) {
                args.norm = false;
                return true;
            }
            args.norm_bias = n->op == GGML_OP_SCALE;
            node_idx++;
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// A source a fused node's output can never lie over: memory the graph does not allocate (a weight, a cache). A source of
//   op NONE in a compute buffer is not one: it is the scheduler's copy of an input from another backend, which ggml-alloc
//   frees after its last reader when the scheduler keeps one copy (llama's graph slots under -sm layer, the host -> meta
//   inputs under -sm tensor). If that reader is a node of the chain before its output, the output may take its place.
//   GGML_CUDA_NO_FUSION_INPUT_CHECK=1 skips every source of op NONE, as before.
static bool ggml_cuda_fusion_src_is_fixed(const ggml_tensor * src) {
    static const bool skip_inputs = getenv("GGML_CUDA_NO_FUSION_INPUT_CHECK") != nullptr;
    return src->op == GGML_OP_NONE && (skip_inputs || src->buffer == nullptr ||
        ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
}

// returns whether the write (out) nodes overwrite the read nodes in operation; src_may_alias is an input the fused op
//   has finished reading before it writes
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false,
                                                 const ggml_tensor * src_may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || ggml_cuda_fusion_src_is_fixed(src) || src == logits_may_alias || src == src_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes, more than ggml_can_fuse_subgraph() takes from k = 16 on, so the match passes its
// own node list to ggml_can_fuse_subgraph_ext(). k is bounded by the kernel's shared arrays.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 32;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    std::vector<int> idxs(node_count);
    for (int i = 0; i < node_count; ++i) {
        idxs[i] = node_idx + i;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

// an elementwise kernel writes element i right after it read element i, so its output may share an input's memory
//   only element for element: same address and strides, or no overlap at all
static bool ggml_cuda_elementwise_out_ok(const ggml_tensor * dst, const ggml_tensor * src) {
    return !ggml_cuda_tensors_overlap(dst, src) || (dst->data == src->data && ggml_are_same_stride(dst, src));
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, false,
                                                        ggml_cuda_glu_activations_may_alias(ffn_up));
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, false,
                                                        ggml_cuda_glu_activations_may_alias(ffn_up));
        }
    }

    std::initializer_list<enum ggml_op> get_rows_mean_norm_rope_ops = { GGML_OP_GET_ROWS_MEAN, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE };

    if (is_equal(get_rows_mean_norm_rope_ops, ops)) {
        if (ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 5 }) &&
            ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}}) &&
            ggml_cuda_should_fuse_get_rows_mean_norm_rope(cgraph->nodes[node_idx], cgraph->nodes[node_idx + 2],
                cgraph->nodes[node_idx + 3], cgraph->nodes[node_idx + 5])) {
            int out_nodes[] = { node_idx + 5 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // DeepSeek V4: the kv norm reshaped into one head before its rope, and the q heads normed without a weight
    std::initializer_list<enum ggml_op> rms_norm_mul_reshape_rope_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_rope_ops             = { GGML_OP_RMS_NORM, GGML_OP_ROPE };

    if (is_equal(rms_norm_mul_reshape_rope_ops, ops)) {
        if (ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 }) &&
            ggml_check_edges(cgraph, node_idx, {{2, 0, 1}, {3, 0, 2}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(cgraph->nodes[node_idx], cgraph->nodes[node_idx + 1],
                cgraph->nodes[node_idx + 3], cgraph->nodes[node_idx + 2])) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (is_equal(rms_norm_rope_ops, ops)) {
        if (ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 1 }) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(cgraph->nodes[node_idx], nullptr, cgraph->nodes[node_idx + 1])) {
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rms_norm_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_set_rows_ops, ops)) {
        if (ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 }) &&
            ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}}) &&
            ggml_cuda_should_fuse_rms_norm_set_rows(cgraph->nodes[node_idx], cgraph->nodes[node_idx + 1], cgraph->nodes[node_idx + 2])) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if (type != GGML_TYPE_F32 || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE &&
            ops.begin()[2] == GGML_OP_MUL) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];
        const ggml_tensor * mul      = cgraph->nodes[node_idx+2];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        if (scale->type != GGML_TYPE_F32 || ggml_get_op_params_f32(scale, 1) != 0.0f) {
            return false;
        }
        if (mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }
        // as for rms_norm + mul: the weight broadcasts over the norm, not the norm over it, and rows are contiguous
        if (scale == mul->src[1] && !ggml_are_same_shape(mul->src[0], scale)) {
            return false;
        }
        return ggml_is_contiguous_rows(mul->src[0]) && ggml_is_contiguous_rows(mul->src[1]);
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        if (!ggml_cuda_elementwise_out_ok(mul, unary->src[0]) || !ggml_cuda_elementwise_out_ok(mul, other)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0]) || !ggml_cuda_elementwise_out_ok(sqr, unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        // the kernel indexes the input as one flat array
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_cuda_elementwise_out_ok(scale2, scale->src[0])) {
            return false;
        }

        return true;
    }

    return false;
}

typedef void (*ggml_cuda_mul_mat_vec_t)(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

// The GEMV that ggml_cuda_mul_mat would run each of the alpha and beta projections of a gated delta net layer on,
//   if it can also run both at once: then the fused result is the one of each alone.
static ggml_cuda_mul_mat_vec_t ggml_cuda_gdn_gate_mul_mat_vec(const ggml_tensor * mm_a, const ggml_tensor * mm_b) {
    if (mm_a->ne[1] == 1) {
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_a) && ggml_cuda_should_fuse_mul_mat_vec_f(mm_b)) {
            return ggml_cuda_mul_mat_vec_f;
        }
        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_a) && ggml_cuda_should_fuse_mul_mat_vec_q(mm_b)) {
            return ggml_cuda_mul_mat_vec_q;
        }
        return nullptr;
    }

    const ggml_tensor * w   = mm_a->src[0];
    const ggml_tensor * y   = mm_a->src[1];
    const int64_t      ntok = mm_a->ne[1];
    const int          cc   = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int     warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (y->type != GGML_TYPE_F32 || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            ggml_get_op_params_i32(mm_a, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return nullptr;
    }
    // Several tokens only on mul_mat_vec_f: mul_mat_vec_q with a gate unrolls twice the dot products per column, its
    //   K loop of a few iterations then waits on instruction fetch, and two plain launches win (q8_0 and q4_K with 8
    //   rows at ubatch 4: 1.4-1.8% faster per ubatch unfused).
    if (ggml_cuda_should_use_mmvf(w, y->type, cc, warp_size, ntok, /*mul_mat_id =*/ false) && ggml_cuda_mmvf_fuses_tokens(w, y, mm_b->src[0])) {
        return ggml_cuda_mul_mat_vec_f;
    }
    return nullptr;
}

// MUL_MAT(alpha) RESHAPE ADD(dt) SOFTPLUS MUL(a) RESHAPE MUL_MAT(beta) RESHAPE SIGMOID
static bool ggml_cuda_gdn_gate_match(const ggml_cgraph * cgraph, int i) {
    if (i + 8 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * mm_a = n[0];
    const ggml_tensor * mm_b = n[6];
    if (mm_a->op != GGML_OP_MUL_MAT || n[1]->op != GGML_OP_RESHAPE || n[2]->op != GGML_OP_ADD ||
            n[3]->op != GGML_OP_UNARY || ggml_get_unary_op(n[3]) != GGML_UNARY_OP_SOFTPLUS || n[4]->op != GGML_OP_MUL ||
            n[5]->op != GGML_OP_RESHAPE || mm_b->op != GGML_OP_MUL_MAT || n[7]->op != GGML_OP_RESHAPE ||
            n[8]->op != GGML_OP_UNARY || ggml_get_unary_op(n[8]) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    if (n[1]->src[0] != mm_a || (n[2]->src[0] != n[1] && n[2]->src[1] != n[1]) || n[3]->src[0] != n[2] ||
            (n[4]->src[0] != n[3] && n[4]->src[1] != n[3]) || n[5]->src[0] != n[4] ||
            mm_b->src[1] != mm_a->src[1] || n[7]->src[0] != mm_b || n[8]->src[0] != n[7]) {
        return false;
    }
    // one matrix of tokens, the same weights layout, default precision so that both sum like the GEMV of each alone
    const ggml_tensor * wa = mm_a->src[0];
    const ggml_tensor * wb = mm_b->src[0];
    const int64_t nrows = mm_a->ne[0];
    if (ggml_cuda_mm_is_ext(mm_b) || mm_a->ne[2] != 1 || mm_a->ne[3] != 1 || !ggml_are_same_shape(mm_a, mm_b) || wa->type != wb->type ||
            !ggml_are_same_shape(wa, wb) || !ggml_are_same_stride(wa, wb) ||
            ggml_prec(mm_a->op_params[0]) != GGML_PREC_UNDEFINED || ggml_prec(mm_b->op_params[0]) != GGML_PREC_UNDEFINED) {
        return false;
    }
    // dt and a one per row, the gate and beta laid out like the GEMV results
    const ggml_tensor * dt = n[2]->src[0] == n[1] ? n[2]->src[1] : n[2]->src[0];
    const ggml_tensor * a  = n[4]->src[0] == n[3] ? n[4]->src[1] : n[4]->src[0];
    for (const ggml_tensor * t : { dt, a, n[4], n[8] }) {
        const bool per_row = t == dt || t == a;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != (per_row ? nrows : ggml_nelements(mm_a)) ||
                (per_row && t->ne[0] != nrows)) {
            return false;
        }
    }
    if (!ggml_are_same_shape(n[2], n[1]) || !ggml_are_same_shape(n[4], n[1])) {
        return false;
    }
    // every block reads all of x, and ggml-alloc may give beta the memory of x once the beta GEMV is allocated
    const ggml_tensor * x = mm_a->src[1];
    for (const ggml_tensor * out : { n[4], n[8] }) {
        for (const ggml_tensor * in : { x, dt, a }) {
            if (ggml_cuda_tensors_overlap(out, in)) {
                return false;
            }
        }
    }
    const int outputs[2] = { i + 5, i + 8 };
    const enum ggml_op ops[9] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY };
    return ggml_can_fuse_subgraph(cgraph, i, 9, ops, outputs, 2);
}

// try and fuse nodes and return the number of nodes to skip
static ggml_cuda_mul_mat_vec_t ggml_cuda_should_fuse_gdn_gate(const ggml_cgraph * cgraph, int i) {
    return ggml_cuda_gdn_gate_match(cgraph, i) ? ggml_cuda_gdn_gate_mul_mat_vec(cgraph->nodes[i], cgraph->nodes[i + 6]) : nullptr;
}

// The Walsh-Hadamard rotation of a quantized K/V cache (llama_mul_mat_hadamard: RESHAPE, MUL_MAT with the Hadamard
//   hint, RESHAPE) is one launch of its own four times per layer. It goes into the row kernel of what produces the
//   rotated rows, together with the SET_ROWS that stores them when that follows:
//     [RMS_NORM [MUL] [RESHAPE]] [ROPE] RESHAPE MUL_MAT(H) [RESHAPE VIEW SET_ROWS]
//     MUL_MAT(H) RESHAPE VIEW SET_ROWS (any other producer, e.g. the V projection)
//   and the rotation of the attention output into the q8_1 quantization of the MUL_MAT that reads it:
//     MUL_MAT(H) RESHAPE MUL_MAT, when that runs on mul_mat_vec_q.
// The transform is done as fwht_cuda does it and the rest by the same arithmetic, so the result is bitwise the same.
// Returns the number of nodes to skip, 0 when nothing was fused.
static int ggml_cuda_try_fuse_attn_rot(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    const auto node_at = [&](const int k) -> ggml_tensor * {
        return k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    };
    const auto is_rot = [](const ggml_tensor * t) {
        return t != nullptr && t->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD;
    };

    ggml_tensor * rms_norm     = nullptr;
    ggml_tensor * mul          = nullptr;
    ggml_tensor * reshape_norm = nullptr;
    ggml_tensor * rope         = nullptr;
    ggml_tensor * prev         = nullptr;

    int k = i;
    if (node_at(k)->op == GGML_OP_RMS_NORM) {
        rms_norm = prev = node_at(k++);
        ggml_tensor * t = node_at(k);
        if (t != nullptr && t->op == GGML_OP_MUL && (t->src[0] == prev || t->src[1] == prev)) {
            mul = prev = node_at(k++);
        }
        // the DeepSeek V4 kv norm, reshaped into one head before its rope
        t = node_at(k);
        ggml_tensor * t1 = node_at(k + 1);
        if (t != nullptr && t1 != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] == prev && t1->op == GGML_OP_ROPE && t1->src[0] == t) {
            reshape_norm = prev = node_at(k++);
        }
    }
    if (node_at(k) != nullptr && node_at(k)->op == GGML_OP_ROPE && (prev == nullptr || node_at(k)->src[0] == prev)) {
        rope = prev = node_at(k++);
    }

    ggml_tensor * rot = nullptr;
    if (prev != nullptr) {
        ggml_tensor * reshape = node_at(k);
        ggml_tensor * mm      = node_at(k + 1);
        if (reshape == nullptr || reshape->op != GGML_OP_RESHAPE || reshape->src[0] != prev || !is_rot(mm) || mm->src[1] != reshape) {
            return 0;
        }
        rot = mm;
        k += 2;
    } else {
        if (!is_rot(node_at(k))) {
            return 0;
        }
        rot = node_at(k++);
    }

    // what ggml_cuda_op_fwht does: n from 64 to 512 values of contiguous f32
    const ggml_tensor * rot_in = rot->src[1];
    const int64_t n_rot = rot_in->ne[0];
    if (ggml_cuda_mm_is_ext(rot) ||
            rot_in->type != GGML_TYPE_F32 || rot->type != GGML_TYPE_F32 || !ggml_is_contiguous(rot_in) || !ggml_is_contiguous(rot) ||
            !ggml_are_same_shape(rot, rot_in) || n_rot < 64 || n_rot > 512 || (n_rot & (n_rot - 1)) != 0) {
        return 0;
    }

    ggml_tensor * set_rows = nullptr;
    ggml_tensor * rows_out = nullptr;
    ggml_tensor * view     = nullptr;
    {
        ggml_tensor * reshape = node_at(k);
        ggml_tensor * v       = node_at(k + 1);
        ggml_tensor * sr      = node_at(k + 2);
        if (reshape != nullptr && v != nullptr && sr != nullptr && reshape->op == GGML_OP_RESHAPE && reshape->src[0] == rot &&
                v->op == GGML_OP_VIEW && v->src[0] == reshape && sr->op == GGML_OP_SET_ROWS && sr->src[0] == v) {
            rows_out = reshape;
            view     = v;
            set_rows = sr;
            k += 3;
        }
    }

    if (prev == nullptr && set_rows == nullptr) {
        // the attention output: MUL_MAT(H) RESHAPE... MUL_MAT
        ggml_op ops[8] = { GGML_OP_MUL_MAT };
        int n_ops = 1;
        const ggml_tensor * y = rot;
        while (n_ops < 7 && node_at(i + n_ops) != nullptr && node_at(i + n_ops)->op == GGML_OP_RESHAPE && node_at(i + n_ops)->src[0] == y) {
            y = node_at(i + n_ops);
            ops[n_ops++] = GGML_OP_RESHAPE;
        }
        ggml_tensor * mm = node_at(i + n_ops);
        if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || ggml_cuda_mm_is_ext(mm) || mm->src[1] != y || is_rot(mm)) {
            return 0;
        }
        ops[n_ops++] = GGML_OP_MUL_MAT;

        const ggml_tensor * w = mm->src[0];
        if (!ggml_is_quantized(w->type) || n_rot > CUDA_QUANTIZE_BLOCK_SIZE || y->ne[0] % n_rot != 0 || !ggml_is_contiguous(y) ||
                ggml_cuda_mul_mat_choose(*cuda_ctx, w, y, mm) != GGML_CUDA_MUL_MAT_PATH_MMVQ) {
            return 0;
        }
        int out_nodes[] = { i + n_ops - 1 };
        if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
            return 0;
        }
        // the unrotated input with the shape of the MUL_MAT's
        ggml_tensor src1 = *y;
        src1.data = rot_in->data;
        ggml_cuda_mul_mat_vec_q_rot(*cuda_ctx, w, &src1, mm, (int) n_rot);
        return n_ops - 1;
    }

    // the rows the kernel works on: those of the rope, else of the norm, else of the rotated result
    const ggml_tensor * rows = rope ? rope : mul ? mul : rms_norm ? rms_norm : rows_out;
    if (rows == nullptr || rows->ne[0] % n_rot != 0 || rows->ne[0] > 8192 ||
            rows->ne[2] > UINT16_MAX || rows->ne[3] > UINT16_MAX) {
        return 0;
    }
    if (rope != nullptr && rms_norm != nullptr) {
        if (!ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope, reshape_norm)) {
            return 0;
        }
    } else if (rope != nullptr) {
        if (!ggml_cuda_rope_fusable_rows(rope) || !ggml_is_contiguous_rows(rope->src[0])) {
            return 0;
        }
    } else if (rms_norm != nullptr) {
        if (reshape_norm != nullptr || !ggml_cuda_rms_norm_mul_fusable_rows(rms_norm, mul)) {
            return 0;
        }
    }

    if (set_rows != nullptr) {
        // one cache row per token, the rows of all heads of a token side by side in it
        const ggml_tensor * idx = set_rows->src[1];
        if (!ggml_are_same_shape(rows_out, rows) || rows->ne[3] != 1 || !ggml_is_contiguous(view) ||
                view->ne[0] != rows->ne[0]*rows->ne[1] || view->ne[1] != rows->ne[2] || view->ne[2] != 1 || view->ne[3] != 1 ||
                !ggml_cuda_rms_norm_mul_rope_fused_dst_supported(set_rows->type) || set_rows->ne[0] != view->ne[0] ||
                set_rows->ne[2] != 1 || set_rows->ne[3] != 1 || set_rows->nb[0] != ggml_type_size(set_rows->type) ||
                (ggml_is_quantized(set_rows->type) && rows->ne[0] % ggml_blck_size(set_rows->type) != 0) ||
                idx->type != GGML_TYPE_I64 || idx->ne[0] != view->ne[1] || ggml_nrows(idx) != 1) {
            return 0;
        }
    }

    ggml_op ops[16];
    const int n_ops = k - i;
    GGML_ASSERT(n_ops <= 16);
    for (int j = 0; j < n_ops; ++j) {
        ops[j] = cgraph->nodes[i + j]->op;
    }
    int out_nodes[] = { k - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1)) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
        // the rotated rows may take exactly the memory of the rows they are made from, as they often do: each block
        //   reads its whole row before it writes the same row of the result. Any other overlap is not allowed.
        const ggml_tensor * x   = rms_norm ? rms_norm->src[0] : rope ? rope->src[0] : rot_in;
        const ggml_tensor * dst = cgraph->nodes[k - 1];
        if (set_rows != nullptr || dst->data != x->data || !ggml_is_contiguous(x) || ggml_nbytes(x) != ggml_nbytes(dst)) {
            return 0;
        }
        const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b) &&
                   b0 < a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        };
        for (int j = i; j < k; ++j) {
            for (const ggml_tensor * src : cgraph->nodes[j]->src) {
                if (src == nullptr || ggml_cuda_fusion_src_is_fixed(src) || src->data == x->data) {
                    continue;
                }
                bool intermediate = false;
                for (int jj = i; jj < j; ++jj) {
                    intermediate = intermediate || cgraph->nodes[jj] == src;
                }
                if (!intermediate && overlap(dst, src)) {
                    return 0;
                }
            }
        }
    }

    ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, rms_norm, mul, rope, set_rows, rot, rows);
    return n_ops - 1;
}

// The nodes of a fused topk_moe starting at node i, as ggml_cuda_try_fuse runs it: false if they do not match
struct ggml_cuda_topk_moe_plan {
    int                      n_ops = 0;
    int                      out_nodes[2] = { -1, -1 }; // nodes which can't be elided: ids, weights
    const ggml_tensor *      logits  = nullptr;
    ggml_tensor *            weights = nullptr;
    ggml_tensor *            ids     = nullptr;
    const ggml_tensor *      bias    = nullptr;
    const ggml_tensor *      clamp   = nullptr;
    const ggml_tensor *      scale   = nullptr;
    ggml_cuda_topk_moe_args  args;
};

static bool ggml_cuda_topk_moe_plan_at(const ggml_cgraph * cgraph, const int i, ggml_cuda_topk_moe_plan & p) {
    const ggml_tensor * node = cgraph->nodes[i];
    p = {};
    if (!ggml_cuda_topk_moe_fusion(cgraph, i, p.args)) {
        return false;
    }
    const ggml_cuda_topk_moe_args & args = p.args;
    std::vector<ggml_op> ops;
    ops.reserve(13 + ggml_cuda_topk_moe_n_group_ops);  // max ops; avoids gcc -Wstringop-overflow false positive
    p.logits = node->src[0];

    if (!args.delayed_softmax) {
        if (args.sigmoid) {
            ops.insert(ops.end(), { GGML_OP_UNARY });
        } else if (args.sqrt_softplus) {
            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
        } else {
            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
        }
        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

        if (args.prob_bias) {
            p.bias = cgraph->nodes[i_probs + 2]->src[1];
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD });
            if (args.n_groups > 1) {
                ops.insert(ops.end(), std::begin(ggml_cuda_topk_moe_group_ops), std::end(ggml_cuda_topk_moe_group_ops));
            }
            ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
            p.out_nodes[0] = i + (int) ops.size() - 2;
        } else {
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
            p.out_nodes[0] = i_probs + 3;
        }
        p.ids = cgraph->nodes[p.out_nodes[0]];

        if (args.norm) {
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                    GGML_OP_RESHAPE });
            p.clamp = cgraph->nodes[i + ops.size() - 3];
        }
        if (args.scale) {
            ops.insert(ops.end(), { GGML_OP_SCALE });
            p.scale = cgraph->nodes[i + ops.size() - 1];
        }

        p.weights      = cgraph->nodes[i + ops.size() - 1];
        p.out_nodes[1] = i + ops.size() - 1;
        p.n_ops        = (int) ops.size();

        return ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), p.out_nodes, 2) &&
            ggml_cuda_should_use_topk_moe(node, p.logits, p.weights, p.ids);
    }
    if (!args.norm && !args.prob_bias) {
        //special case gpt-oss, no norm, no bias.
        ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
        p.weights                   = cgraph->nodes[i + 5];
        p.ids                       = cgraph->nodes[i + 1];
        const ggml_tensor * softmax = cgraph->nodes[i + 4];

        p.out_nodes[0] = i + 1;
        p.out_nodes[1] = i + 5;
        p.n_ops        = (int) ops.size();
        return ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), p.out_nodes, 2) &&
            ggml_cuda_should_use_topk_moe(softmax, p.logits, p.weights, p.ids);
    }
    return false;
}

// LongCat's identity experts after a topk_moe (build_moe_route): GET_ROWS of the picks from a table of the expert they
//   run, its RESHAPE, GET_ROWS from a table of weight factors, MUL by the weights, RESHAPE and SUM_ROWS, run by the
//   topk_moe launch (topk_moe_tail): five launches less per MoE layer. GGML_CUDA_NO_TOPK_TAIL=1 turns it off. Returns
//   the tail's nodes, 0 if it does not match.
static int ggml_cuda_topk_moe_tail_match(const ggml_cgraph * cgraph, const int i, const struct ggml_cuda_topk_moe_plan & p,
        topk_moe_tail & tail) {
    static const bool disabled = getenv("GGML_CUDA_NO_TOPK_TAIL") != nullptr;
    const int k = i + p.n_ops;
    if (disabled || k + 5 >= cgraph->n_nodes || p.args.delayed_softmax) {
        return 0;
    }
    ggml_tensor ** n = cgraph->nodes + k;
    const ggml_tensor * ids = p.ids;
    const int64_t n_exp  = ids->src[0] != nullptr ? ids->src[0]->ne[0] : 0;
    const int64_t n_used = p.weights->ne[1];
    const int64_t n_rows = p.weights->ne[2];
    const ggml_tensor * lut_i = n[0]->src[0];
    const ggml_tensor * lut_w = n[2]->src[0];
    const ggml_tensor * mul   = n[3];
    if (n[0]->op != GGML_OP_GET_ROWS || n[0]->src[1] != ids || n[0]->type != GGML_TYPE_I32 || lut_i->type != GGML_TYPE_I32 ||
            n[1]->op != GGML_OP_RESHAPE || n[1]->src[0] != n[0] ||
            n[2]->op != GGML_OP_GET_ROWS || n[2]->src[1] != ids || n[2]->type != GGML_TYPE_F32 || lut_w->type != GGML_TYPE_F32 ||
            mul->op != GGML_OP_MUL || !((mul->src[0] == p.weights && mul->src[1] == n[2]) || (mul->src[1] == p.weights && mul->src[0] == n[2])) ||
            !ggml_are_same_shape(mul, p.weights) ||
            n[4]->op != GGML_OP_RESHAPE || n[4]->src[0] != mul || n[5]->op != GGML_OP_SUM_ROWS || n[5]->src[0] != n[4] ||
            n[5]->type != GGML_TYPE_F32 || ggml_nelements(n[5]) != n_rows) {
        return 0;
    }
    for (const ggml_tensor * lut : { lut_i, lut_w }) {
        if (lut->ne[0] != 1 || lut->ne[1] != n_exp || lut->ne[2] != n_rows || lut->ne[3] != 1 || lut->nb[1] != ggml_type_size(lut->type)) {
            return 0;
        }
    }
    if (!ggml_is_contiguous(n[0]) || ggml_nelements(n[0]) != n_used*n_rows || !ggml_is_contiguous(n[5]) || !ggml_is_contiguous(p.weights)) {
        return 0;
    }
    // one fusion with the topk_moe: its ids (the GET_ROWS' index) go nowhere else now, its weights may
    std::vector<ggml_op> ops;
    for (int j = i; j < k + 6; j++) {
        ops.push_back(cgraph->nodes[j]->op);
    }
    const int outs[3] = { p.out_nodes[1], k + 1, k + 5 };
    if (ops.size() >= 32 || !ggml_can_fuse_subgraph(cgraph, i, (int) ops.size(), ops.data(), outs, 3)) {
        return 0;
    }
    // the tail's outputs are written after the picks: not over what the kernel reads or writes before. Over the logits
    //   only in one block, whose rows read all of them before the barrier (ggml-alloc gives a tail the freed logits)
    for (const ggml_tensor * out : { (const ggml_tensor *) n[0], (const ggml_tensor *) n[5] }) {
        if ((ggml_cuda_tensors_overlap(out, p.logits) && n_rows > TOPK_MOE_ROWS_PER_BLOCK) || ggml_cuda_tensors_overlap(out, p.weights) ||
                ggml_cuda_tensors_overlap(out, ids->src[0]) || ggml_cuda_tensors_overlap(out, lut_i) ||
                ggml_cuda_tensors_overlap(out, lut_w) || (p.bias != nullptr && ggml_cuda_tensors_overlap(out, p.bias))) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(n[0], n[5])) {
        return 0;
    }
    tail.lut_ids    = (const int32_t *) lut_i->data;
    tail.lut_ids_s  = lut_i->nb[2] / sizeof(int32_t);
    tail.ids_mapped = (int32_t *) n[0]->data;
    tail.lut_w      = (const float *) lut_w->data;
    tail.lut_w_s    = lut_w->nb[2] / sizeof(float);
    tail.w_sum      = (float *) n[5]->data;
    return 6;
}

// The outputs of the fused topk_moe may lie over the logits: ggml-alloc puts them there once nothing else reads the
// logits when no alloc dep keeps them (none does under the meta backend). Up to TOPK_MOE_ROWS_PER_BLOCK rows
// one block reads all logits before it writes; with more, the other blocks would read logits already overwritten, so
// they read a copy (a prefill batch otherwise took the unfused argsort path, ~0.1 ms per layer at 2048 tokens).
static bool ggml_cuda_topk_moe_launch(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
        const int n_ops, const int * out_nodes, const ggml_tensor * logits, ggml_tensor * weights, ggml_tensor * ids,
        const ggml_tensor * clamp, const ggml_tensor * scale, const ggml_tensor * bias, const ggml_cuda_topk_moe_args & args,
        const topk_moe_tail * tail = nullptr) {
    if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 2, /*is_topk_moe=*/true)) {
        ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args, tail);
        return true;
    }
    if (tail != nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(logits) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 2, /*is_topk_moe=*/true, logits)) {
        return false;
    }
    ggml_cuda_pool_alloc<char> logits_copy(cuda_ctx->pool(), ggml_nbytes(logits));
    CUDA_CHECK(cudaMemcpyAsync(logits_copy.get(), logits->data, ggml_nbytes(logits), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
    ggml_tensor logits_c = *logits;
    logits_c.data = logits_copy.get();
    ggml_cuda_op_topk_moe(*cuda_ctx, &logits_c, weights, ids, clamp, scale, bias, args);
    return true;
}

// The topk_moe that reads the router logits of the one-token f32 MUL_MAT at node i in the last block of the router's
//   mmvf launch (which ends at node last), one launch less per MoE layer: no bias or groups. Its outputs may lie over
//   the logits, which that block's warp reads first, but not over the launch's inputs or its sibling's output, and no
//   node in between may touch them. Returns whether it folded; ggml_cuda_try_fuse then skips the topk_moe.
// With a sibling on Volta, a block of the launch that waits for the logits runs it instead, see mul_mat_vec_f_router.
static int ggml_cuda_try_defer_glu(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i, const bool dry_run);
static bool ggml_cuda_topk_moe_fold(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
                                   const ggml_tensor * sib_dst, const int last, ggml_cuda_mm_fusion_args_host & fusion) {
    static const bool disabled = getenv("GGML_CUDA_NO_TOPK_FOLD") != nullptr;
    static const bool no_wait  = getenv("GGML_CUDA_NO_ROUTER_WAIT") != nullptr;
    const ggml_tensor * node = cgraph->nodes[i];
    // the gating op that reads the logits; qwen35moe has its shared expert's projections between
    int k = last + 1;
    for (; k < cgraph->n_nodes && k <= last + 16; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if ((n->op == GGML_OP_SOFT_MAX || n->op == GGML_OP_UNARY || n->op == GGML_OP_ARGSORT) && n->src[0] == node) {
            break;
        }
    }
    ggml_cuda_topk_moe_plan p;
    if (disabled || k >= cgraph->n_nodes || k > last + 16 || !ggml_cuda_topk_moe_plan_at(cgraph, k, p)) {
        return false;
    }
    const int64_t n_expert = node->ne[0];
    if (p.logits != node || p.bias != nullptr || p.args.n_groups > 1 || ggml_nrows(node) != 1 || !ggml_is_contiguous(node) ||
            (n_expert != 128 && n_expert != 256 && n_expert != 512) || p.ids->nb[1] != n_expert*sizeof(int32_t) ||
            !ggml_is_contiguous(p.weights) || p.weights->ne[1] > n_expert || ggml_cuda_tensors_overlap(p.weights, p.ids)) {
        return false;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) p.weights, (const ggml_tensor *) p.ids }) {
        if (ggml_cuda_tensors_overlap(t, node->src[0]) || ggml_cuda_tensors_overlap(t, node->src[1]) ||
                (sib_dst != nullptr && ggml_cuda_tensors_overlap(t, sib_dst))) {
            return false;
        }
    }
    // the outputs are written before the nodes in between run: none of them may read or write them, or the logits. A GLU
    //   deferred to the experts' launch (a shared expert, ggml_cuda_try_defer_glu) neither writes its gate and up nor reads
    //   them, and ggml-alloc may well have put the outputs where they would go; its own output is written after them
    const ggml_tensor * held[3] = { node, p.weights, p.ids };
    int deferred = -1;
    for (int j = last + 1; j < k; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (deferred < 0 && n->op == GGML_OP_MUL_MAT && ggml_cuda_try_defer_glu(cuda_ctx, cgraph, j, /*dry_run =*/ true) != 0) {
            deferred = j;
        }
        if (deferred >= 0 && j <= deferred + 1) {
            continue;
        }
        for (const ggml_tensor * t : held) {
            if (ggml_cuda_tensors_overlap(n, t)) {
                return false;
            }
            for (int s = 0; s < GGML_MAX_SRC && (deferred < 0 || j != deferred + 2); s++) {
                if (n->src[s] != nullptr && ggml_cuda_tensors_overlap(n->src[s], t)) {
                    return false;
                }
            }
        }
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, k, p.n_ops, p.out_nodes, 2, /*is_topk_moe=*/true) &&
            !ggml_cuda_check_fusion_memory_ranges(cgraph, k, p.n_ops, p.out_nodes, 2, /*is_topk_moe=*/true, node)) {
        return false;
    }
    fusion.topk_weights         = (float *) p.weights->data;
    fusion.topk_ids             = (int32_t *) p.ids->data;
    fusion.topk_ticket          = cuda_ctx->block_flags_get() + 2;
    fusion.topk_n_expert        = (int) n_expert;
    fusion.topk_n_used          = (int) p.weights->ne[1];
    fusion.topk_clamp           = -INFINITY;
    fusion.topk_norm_bias       = 0.0f;
    if (p.clamp) {
        ggml_cuda_topk_moe_norm_values(p.clamp, fusion.topk_clamp, fusion.topk_norm_bias);
    }
    fusion.topk_scale           = p.scale ? ggml_get_op_params_f32(p.scale, 0) : 1.0f;
    fusion.topk_sigmoid         = p.args.sigmoid;
    fusion.topk_sqrt_softplus   = p.args.sqrt_softplus;
    fusion.topk_with_norm       = p.clamp != nullptr;
    fusion.topk_delayed_softmax = p.args.delayed_softmax;
    // on Volta a block of the launch waits for the tagged logits instead of a ticket (mul_mat_vec_f_router); measured on Volta only
    const int  cc    = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool volta = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
    if (!no_wait && volta && node->src[0]->ne[0] % 512 == 0 && sib_dst != nullptr) {
        fusion.topk_slots = (unsigned long long *) (cuda_ctx->block_flags_get() + GGML_CUDA_TOPK_SLOTS);
    }
    cuda_ctx->topk_folded_node  = cgraph->nodes[k];
    cuda_ctx->topk_folded_skip  = p.n_ops - 1;
    cuda_ctx->topk_folded_defer = deferred >= 0 ? cgraph->nodes[deferred + 2] : nullptr;
    return true;
}

// Name t (the node at i_out) for its kernel to write the q8_1 copy of, see q8_1_emit_alloc, if the first MMVQ
//   matmul that reads t, or a view of all of it, comes before any node writes t again
// flat: the kernel writes the q8_1 copy in the order of t's elements, so the matmul may read t as rows of any length that
//   needs no q8_1 padding (qwen4exp's hc down projection reads the 4 normed streams of a token as one row, a gated delta
//   net's output projection the heads of a token). padded: it writes t's rows at the padded stride, zeros after them, so
//   the matmul may read them as they are when they need padding (a split shared expert's 160 columns at several tokens).
static void ggml_cuda_q8_1_request(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i_out,
        const bool flat = false, const bool padded = false, const int n_ahead = 64) {
    const ggml_tensor * t = cgraph->nodes[i_out];
    cuda_ctx->q8_1_emit    = nullptr;
    cuda_ctx->q8_1_emit_as = nullptr;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    for (int j = i_out + 1; j < cgraph->n_nodes && j <= i_out + n_ahead; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        const ggml_tensor * y = n->src[1];
        if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) && y != nullptr &&
                (y == t || (y->view_src == t && y->view_offs == 0))) {
            const bool mmvq = n->op == GGML_OP_MUL_MAT ?
                ggml_cuda_mul_mat_choose(*cuda_ctx, n->src[0], y, n) == GGML_CUDA_MUL_MAT_PATH_MMVQ && !ggml_cuda_op_mul_mat_use_fwht(n) :
                ggml_is_quantized(n->src[0]->type) && n->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(n->src[0]->type, cc);
            if (mmvq && n->op == GGML_OP_MUL_MAT && ggml_cuda_mul_mat_vec_q_ring(n->src[0], y)) {
                return; // it reads the f32 values
            }
            if (mmvq) {
                // all of t as one row, or its rows as the tokens of a batch when a row needs no q8_1 padding (an MMVQ
                //   batch reads its rows at the padded stride)
                const bool one_row = ggml_nelements(y) == y->ne[0] && y->ne[0] == ggml_nelements(t);
                const bool rows    = (y->ne[0] == t->ne[0] || flat) && ggml_nelements(y) == ggml_nelements(t) &&
                    (y->ne[0] % MATRIX_ROW_PADDING == 0 || (padded && y->ne[0] == t->ne[0]));
                if (ggml_is_contiguous(y) && (one_row || rows)) {
                    cuda_ctx->q8_1_emit    = t;
                    cuda_ctx->q8_1_emit_as = y;
                }
                return;
            }
            // another kernel reads t, e.g. the f32 router of a MoE before its experts
            continue;
        }
        if (n->data == t->data && !ggml_cuda_is_view_or_noop(n)) {
            return;
        }
    }
}

// a one-token q8_0 matvec writes the q8_1 copy of its output for the matvec that reads it next, see
//   ggml_cuda_mmvq_q8_args. GGML_CUDA_NO_MMVQ_Q8_1=1 turns it off.
static bool ggml_cuda_mmvq_q8_1_enabled() {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_Q8_1") != nullptr;
    return !disabled;
}

// A row clipped to an L2 norm of at most t (Inkling 2): [MUL(x, s)], SQR, SUM_ROWS, SQRT, SCALE, FILL(t), DIV, CLAMP, MUL
//   in one launch (ggml_cuda_op_l2_clip) instead of eight or nine (ggml_cuda_l2_clip_match). GGML_CUDA_NO_L2_CLIP_FUSION=1
//   turns it off. The chain from i; returns its node count, 0 if none
static int ggml_cuda_l2_clip_chain(const ggml_cgraph * cgraph, const int i, ggml_cuda_l2_clip_match & m) {
    static const bool disabled = getenv("GGML_CUDA_NO_L2_CLIP_FUSION") != nullptr;
    const bool scaled = cgraph->nodes[i]->op == GGML_OP_MUL;
    const int  o      = scaled ? 1 : 0; // index of the SQR from i
    const int  n      = o + 8;
    if (disabled || i + n > cgraph->n_nodes) {
        return 0;
    }
    const bool ok = scaled ?
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_FILL,
            GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL }, { i + n - 1 }) :
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_FILL,
            GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL }, { i + n - 1 });
    if (!ok) {
        return 0;
    }
    ggml_tensor * const * nd = cgraph->nodes + i;
    const ggml_tensor * y    = scaled ? nd[0] : nd[0]->src[0];
    const ggml_tensor * x    = scaled ? nd[0]->src[0] : y;
    const ggml_tensor * sv   = scaled ? nd[0]->src[1] : nullptr;
    const ggml_tensor * sqr  = nd[o + 0];
    const ggml_tensor * sum  = nd[o + 1];
    const ggml_tensor * sq   = nd[o + 2];
    const ggml_tensor * sc   = nd[o + 3];
    const ggml_tensor * fill = nd[o + 4];
    const ggml_tensor * div  = nd[o + 5];
    const ggml_tensor * clp  = nd[o + 6];
    ggml_tensor       * out  = nd[o + 7];
    if (sqr->src[0] != y || sum->src[0] != sqr || sq->src[0] != sum || sc->src[0] != sq || fill->src[0] != sc ||
            div->src[0] != fill || div->src[1] != sc || clp->src[0] != div || out->src[0] != y || out->src[1] != clp) {
        return 0;
    }
    for (const ggml_tensor * t : { x, y, sqr, sum, sq, sc, fill, div, clp, (const ggml_tensor *) out }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (x->nb[0] != sizeof(float) || x->ne[0] > 1024 || !ggml_is_contiguous(out) || !ggml_are_same_shape(x, out) ||
            sum->ne[0] != 1 || !ggml_are_same_shape(sum, clp)) {
        return 0;
    }
    if (scaled && (sv->type != GGML_TYPE_F32 || !ggml_is_contiguous(sv) || sv->ne[0] != x->ne[0] ||
            (sv->ne[1] != 1 && sv->ne[1] != x->ne[1]) || sv->ne[2] != 1 || sv->ne[3] != 1)) {
        return 0;
    }
    const int out_nodes[] = { i + n - 1 };
    if (!ggml_cuda_check_fusion_memory_ranges(const_cast<ggml_cgraph *>(cgraph), i, n, out_nodes, 1)) {
        return 0;
    }
    m.x     = x;
    m.sv    = sv;
    m.out   = out;
    m.scale = ggml_get_op_params_f32(sc, 0);
    m.bias  = ggml_get_op_params_f32(sc, 1);
    m.t     = ggml_get_op_params_f32(fill, 0);
    m.lo    = ggml_get_op_params_f32(clp, 0);
    m.hi    = ggml_get_op_params_f32(clp, 1);
    return n;
}

// the chain from i as a row set, with the MUL by a scalar per index of dim 2 after it ([1, 1, ne2, 1], Inkling 2's
//   log-position scale of Q and R) if one follows; returns the index of the set's output, -1 if none
static int ggml_cuda_l2_clip_set_at(const ggml_cgraph * cgraph, const int i, ggml_cuda_l2_clip_set & set) {
    ggml_cuda_l2_clip_match m;
    const int n = ggml_cuda_l2_clip_chain(cgraph, i, m);
    if (n == 0) {
        return -1;
    }
    set.x     = m.x;
    set.s     = m.sv;
    set.dst   = m.out;
    set.scale = m.scale;
    set.bias  = m.bias;
    set.t     = m.t;
    set.lo    = m.lo;
    set.hi    = m.hi;
    int end = i + n - 1;
    if (end + 1 < cgraph->n_nodes) {
        ggml_tensor * mul = cgraph->nodes[end + 1];
        const ggml_tensor * tau = mul->op != GGML_OP_MUL ? nullptr : mul->src[0] == m.out ? mul->src[1] : mul->src[1] == m.out ? mul->src[0] : nullptr;
        if (tau != nullptr && tau != m.out && tau->type == GGML_TYPE_F32 && ggml_is_contiguous(tau) && tau->ne[0] == 1 &&
                tau->ne[1] == 1 && tau->ne[2] == m.out->ne[2] && tau->ne[3] == 1 && m.out->ne[3] == 1 &&
                mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, m.out) &&
                ggml_cuda_graph_use_count(cgraph, m.out) == 1 && !(m.out->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !ggml_cuda_tensors_overlap(mul, tau) && (!ggml_cuda_tensors_overlap(mul, m.x) ||
                    (mul->data == m.x->data && ggml_is_contiguous(m.x))) && (m.sv == nullptr || !ggml_cuda_tensors_overlap(mul, m.sv))) {
            set.tau = tau;
            set.dst = mul;
            end++;
        }
    }
    return end;
}

// one launch for the row sets of two chains in a row (Inkling 2's clips of Q and R), views between them skipped, when
//   neither's output sits on what the other reads. GGML_CUDA_NO_L2_CLIP_PAIR=1 keeps them apart.
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool no_pair = getenv("GGML_CUDA_NO_L2_CLIP_PAIR") != nullptr;
    ggml_cuda_l2_clip_set a;
    const int end_a = ggml_cuda_l2_clip_set_at(cgraph, i, a);
    if (end_a < 0) {
        return 0;
    }
    ggml_cuda_l2_clip_set b;
    int end_b = -1;
    int j = end_a + 1;
    while (j < cgraph->n_nodes && j <= end_a + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    if (!no_pair && j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_MUL || cgraph->nodes[j]->op == GGML_OP_SQR)) {
        end_b = ggml_cuda_l2_clip_set_at(cgraph, j, b);
        const auto reads = [](const ggml_cuda_l2_clip_set & s, const ggml_tensor * t) {
            return ggml_cuda_tensors_overlap(t, s.x) || (s.s && ggml_cuda_tensors_overlap(t, s.s)) ||
                (s.tau && ggml_cuda_tensors_overlap(t, s.tau)) || ggml_cuda_tensors_overlap(t, s.dst);
        };
        if (end_b >= 0 && (reads(a, b.dst) || reads(b, a.dst))) {
            end_b = -1;
        }
    }
    if (end_b < 0) {
        b = {};
    }
    ggml_cuda_op_l2_clip_sets(*cuda_ctx, a, b);
    return (end_b >= 0 ? end_b : end_a) - i;
}

// A CONT of a transposed view that only a MUL_MAT with rows of a few values reads (the weighted sum of a depth mix):
//   the small-k kernel reads the view in place, coalesced along the rows, instead of a copy. GGML_CUDA_NO_SMALL_K_CONT=1 off.
static int ggml_cuda_try_fuse_cont_small_k(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_SMALL_K_CONT") != nullptr;
    const int out_nodes[] = { i + 1 };
    if (disabled || !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_CONT, GGML_OP_MUL_MAT }, { i + 1 })) {
        return 0;
    }
    const ggml_tensor * cont = cgraph->nodes[i];
    ggml_tensor       * mm   = cgraph->nodes[i + 1];
    const ggml_tensor * view = cont->src[0];
    if (mm->src[0] != cont || mm->src[1] == cont || view == nullptr || view->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(view, cont) || ggml_cuda_op_mul_mat_use_fwht(mm) || ggml_cuda_mm_is_ext(mm) ||
            ggml_cuda_mul_mat_choose(*cuda_ctx, cont, mm->src[1], mm) != GGML_CUDA_MUL_MAT_PATH_SHORT_ROWS) {
        return 0;
    }
    ggml_tensor x = *cont;
    x.data = view->data;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        x.nb[d] = view->nb[d];
    }
    // ggml-alloc may have put mm over the view: the CONT was its last reader. The kernel would then overwrite rows of x that
    //   other blocks have not read yet. When the states come from another device (-sm layer) the view is the scheduler's
    //   copy of it, of op NONE (see ggml_cuda_fusion_src_is_fixed): checked here too, whatever the range check skips. Same
    //   for y.
    if (ggml_cuda_tensors_overlap(mm, view) || ggml_cuda_tensors_overlap(mm, mm->src[1]) ||
            !ggml_cuda_should_use_mul_mat_short_rows(&x, mm->src[1], mm) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
        return 0;
    }
    ggml_cuda_mul_mat_short_rows(*cuda_ctx, &x, mm->src[1], mm);
    return 1;
}

// A CONCAT of two vectors along dim 0 that only a one-token f32 MUL_MAT reads (the down projection of an Inkling 2 loop
//   gate, [rms_norm(cur); rms_norm(message)]): the matvec reads the two halves in place (ggml_cuda_mul_mat_vec_f_concat).
//   GGML_CUDA_NO_CONCAT_MATVEC=1 turns it off.
static int ggml_cuda_try_fuse_concat_mul_mat_vec(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_CONCAT_MATVEC") != nullptr;
    const ggml_tensor * cat = cgraph->nodes[i];
    if (disabled || i + 1 >= cgraph->n_nodes || ggml_get_op_params_i32(cat, 0) != 0 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_graph_use_count(cgraph, cat) != 1 || !ggml_is_contiguous(cat)) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || ggml_cuda_mm_is_ext(mm) || mm->src[1] != cat || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_cuda_should_use_mul_mat_vec_f_concat(mm->src[0], cat->src[0], cat->src[1], mm) ||
            ggml_cuda_tensors_overlap(mm, cat->src[0]) || ggml_cuda_tensors_overlap(mm, cat->src[1]) ||
            (cuda_ctx->ar_fold.next == mm)) {
        return 0;
    }
    ggml_cuda_mul_mat_vec_f_concat(*cuda_ctx, mm->src[0], cat->src[0], cat->src[1], mm);
    return 1;
}

// The weightless RMS norm of the first half of such a CONCAT, read only there (an Inkling 2 loop gate's rms_norm(cur)): the
//   matvec norms cur itself (ggml_cuda_mul_mat_vec_f_concat with norm_a), the norm and the CONCAT do not run.
//   GGML_CUDA_NO_NORM_CONCAT_MATVEC=1 turns it off.
static int ggml_cuda_try_fuse_norm_concat_mul_mat_vec(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_NORM_CONCAT_MATVEC") != nullptr || getenv("GGML_CUDA_NO_CONCAT_MATVEC") != nullptr;
    const ggml_tensor * nrm = cgraph->nodes[i];
    if (disabled || nrm->op != GGML_OP_RMS_NORM || nrm->type != GGML_TYPE_F32 || (nrm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_graph_use_count(cgraph, nrm) != 1) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j <= i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * cat = cgraph->nodes[j];
    ggml_tensor       * mm  = cgraph->nodes[j + 1];
    const ggml_tensor * src = nrm->src[0];
    if (cat->op != GGML_OP_CONCAT || cat->src[0] != nrm || ggml_get_op_params_i32(cat, 0) != 0 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_graph_use_count(cgraph, cat) != 1 || !ggml_is_contiguous(cat) ||
            mm->op != GGML_OP_MUL_MAT || ggml_cuda_mm_is_ext(mm) || mm->src[1] != cat || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            src->type != GGML_TYPE_F32 || !ggml_are_same_shape(src, nrm) ||
            !ggml_cuda_should_use_mul_mat_vec_f_concat(mm->src[0], src, cat->src[1], mm) ||
            ggml_cuda_tensors_overlap(mm, src) || ggml_cuda_tensors_overlap(mm, cat->src[1]) || cuda_ctx->ar_fold.next == mm) {
        return 0;
    }
    ggml_cuda_mul_mat_vec_f_concat(*cuda_ctx, mm->src[0], src, cat->src[1], mm, true, ggml_get_op_params_f32(nrm, 0));
    return j + 1 - i;
}

// The SITU activation of Inkling 2's experts (build_moe_ffn): SCALE, TANH, SCALE of the gate, the SIGMOID of the gate and
//   its MUL, then SCALE, TANH, SCALE of the up view and the MUL of the two, in one launch (ggml_cuda_op_situ) instead of
//   eight. GGML_CUDA_NO_SITU_FUSION=1 turns it off.
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_SITU_FUSION") != nullptr;
    if (disabled || i + 9 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * const * nd = cgraph->nodes + i;
    auto unary = [](const ggml_tensor * t, ggml_unary_op op) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op; };
    const ggml_tensor * g  = nd[0]->src[0];
    const ggml_tensor * s1 = nd[0];
    const ggml_tensor * t1 = nd[1];
    const ggml_tensor * s2 = nd[2];
    const ggml_tensor * sg = nd[3];
    const ggml_tensor * m1 = nd[4];
    const int o = nd[5]->op == GGML_OP_VIEW ? 6 : 5; // the up view, if it comes here
    if (i + o + 3 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * s3  = nd[o + 0];
    const ggml_tensor * t2  = nd[o + 1];
    const ggml_tensor * s4  = nd[o + 2];
    ggml_tensor       * out = nd[o + 3];
    const ggml_tensor * u   = s3->src[0];
    if (!unary(t1, GGML_UNARY_OP_TANH) || t1->src[0] != s1 || s2->op != GGML_OP_SCALE || s2->src[0] != t1 ||
            !unary(sg, GGML_UNARY_OP_SIGMOID) || sg->src[0] != g || m1->op != GGML_OP_MUL ||
            !((m1->src[0] == s2 && m1->src[1] == sg) || (m1->src[0] == sg && m1->src[1] == s2)) ||
            s3->op != GGML_OP_SCALE || !unary(t2, GGML_UNARY_OP_TANH) || t2->src[0] != s3 || s4->op != GGML_OP_SCALE ||
            s4->src[0] != t2 || out->op != GGML_OP_MUL || out->src[0] != m1 || out->src[1] != s4 ||
            !(out->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return 0;
    }
    for (const ggml_tensor * t : { s1, t1, s2, sg, m1, s3, t2, s4 }) {
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_graph_use_count(cgraph, t) != 1 ||
                t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    const int out_nodes[] = { i + o + 3 };
    if (!ggml_cuda_should_fuse_situ(g, u, out) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, o + 4, out_nodes, 1)) {
        return 0;
    }
    const float sb[8] = {
        ggml_get_op_params_f32(s1, 0), ggml_get_op_params_f32(s1, 1), ggml_get_op_params_f32(s2, 0), ggml_get_op_params_f32(s2, 1),
        ggml_get_op_params_f32(s3, 0), ggml_get_op_params_f32(s3, 1), ggml_get_op_params_f32(s4, 0), ggml_get_op_params_f32(s4, 1),
    };
    // the q8_1 copy for the expert down matvec (its rows padded, GGML_CUDA_NO_SITU_Q8_1=1 turns it off)
    static const bool no_q8 = getenv("GGML_CUDA_NO_SITU_Q8_1") != nullptr;
    if (!no_q8) {
        ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + o + 3, /*flat =*/ false, /*padded =*/ true);
    }
    ggml_cuda_op_situ(*cuda_ctx, g, u, out, sb);
    return o + 3;
}

// The depth mix of Inkling 2 (llama_model_inkling2::graph::mix): RMS_NORM(cur), CONCAT(normed blocks, it), the scores
//   MUL_MAT (one token: states by queries; a batch: queries by states, RESHAPE, then RESHAPE or PERMUTE + CONT), SOFT_MAX,
//   TRANSPOSE, CONT and the weighted sum MUL_MAT in one launch (ggml_cuda_op_depth_mix). GGML_CUDA_NO_DEPTH_MIX_FUSION=1 off.
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_DEPTH_MIX_FUSION") != nullptr;
    if (disabled) {
        return 0;
    }
    auto at = [&](int k) -> ggml_tensor * { return k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr; };

    const ggml_tensor * norm = cgraph->nodes[i];
    const ggml_tensor * cat  = at(i + 1);
    if (cat == nullptr || cat->op != GGML_OP_CONCAT || cat->src[1] != norm || ggml_get_op_params_i32(cat, 0) != 1 ||
            norm->type != GGML_TYPE_F32 || cat->type != GGML_TYPE_F32) {
        return 0;
    }
    int j = i + 2;
    const ggml_tensor * states = cat;
    if (at(j) && at(j)->op == GGML_OP_RESHAPE && at(j)->src[0] == cat) {
        states = at(j++);
    }
    const ggml_tensor * mm = at(j++);
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || ggml_cuda_mm_is_ext(mm)) {
        return 0;
    }
    const ggml_tensor * query;
    const ggml_tensor * scores = mm;
    if (states == cat && mm->src[0] == cat) {
        query = mm->src[1];
    } else if (states != cat && mm->src[1] == states) {
        query = mm->src[0];
        const ggml_tensor * rs = at(j++);
        if (rs == nullptr || rs->op != GGML_OP_RESHAPE || rs->src[0] != mm) {
            return 0;
        }
        const ggml_tensor * n2 = at(j++);
        if (n2 && n2->op == GGML_OP_RESHAPE && n2->src[0] == rs) {
            scores = n2;
        } else if (n2 && n2->op == GGML_OP_PERMUTE && n2->src[0] == rs && n2->op_params[0] == 1 && n2->op_params[1] == 0 &&
                n2->op_params[2] == 2 && n2->op_params[3] == 3 && at(j) && at(j)->op == GGML_OP_CONT && at(j)->src[0] == n2) {
            scores = at(j++);
        } else {
            return 0;
        }
    } else {
        return 0;
    }
    const ggml_tensor * sm   = at(j++);
    const ggml_tensor * tr   = at(j++);
    const ggml_tensor * cont = at(j++);
    ggml_tensor       * out  = at(j);
    if (sm == nullptr || tr == nullptr || cont == nullptr || out == nullptr || query->op != GGML_OP_NONE ||
            sm->op != GGML_OP_SOFT_MAX || sm->src[0] != scores || sm->src[1] != nullptr || sm->src[2] != nullptr ||
            ggml_get_op_params_f32(sm, 1) != 0.0f || tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cat ||
            cont->op != GGML_OP_CONT || cont->src[0] != tr || out->op != GGML_OP_MUL_MAT || out->src[0] != cont || out->src[1] != sm ||
            !(out->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_cuda_mm_is_ext(out)) {
        return 0;
    }
    // the views between carry no compute flag in a split graph: the uses are checked here
    const int n = j - i + 1;
    for (int k = i; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        const bool view = t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
        if ((!view && !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) || (t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_cuda_graph_use_count(cgraph, t) != (t == cat ? 2 : 1)) {
            return 0;
        }
    }
    const ggml_tensor * x   = cat->src[0];
    const ggml_tensor * src = norm->src[0];
    const int out_nodes[] = { j };
    if (!ggml_cuda_should_fuse_depth_mix(x, src, query, out) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, 1)) {
        return 0;
    }
    ggml_cuda_op_depth_mix(*cuda_ctx, x, src, query, out, ggml_get_op_params_f32(norm, 0), ggml_get_op_params_f32(sm, 0));
    return n - 1;
}

static int  ggml_cuda_next_op(const ggml_cgraph * cgraph, int j);
static bool ggml_cuda_is_inner(const ggml_cgraph * cgraph, const ggml_tensor * t);

// MUL_MAT, MUL_MAT and the ADD of the two at one token, their inputs apart (the output of a latent MoE and its shared expert):
//   one launch (ggml_cuda_mul_mat_vec_q_sum2). GGML_CUDA_NO_MMVQ_SUM=1 turns it off.
static bool ggml_cuda_try_fuse_mmvq_sum2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_SUM") != nullptr;
    if (disabled || cgraph->nodes[i]->op != GGML_OP_MUL_MAT || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD }, { i + 2 })) {
        return false;
    }
    const ggml_tensor * a   = cgraph->nodes[i];
    const ggml_tensor * b   = cgraph->nodes[i + 1];
    ggml_tensor *       add = cgraph->nodes[i + 2];
    if (!((add->src[0] == a && add->src[1] == b) || (add->src[0] == b && add->src[1] == a)) || !ggml_are_same_shape(a, b) ||
            ggml_nrows(add) != 1 || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)) {
        return false;
    }
    if (!ggml_cuda_is_inner(cgraph, a) || !ggml_cuda_is_inner(cgraph, b)) {
        return false; // b reads a
    }
    for (const ggml_tensor * t : { a, b }) {
        if (ggml_cuda_mm_is_ext(t) || !ggml_cuda_mmvq_group_type(t->src[0]->type) || ggml_cuda_expert_cache_is(t->src[0]) ||
                ggml_cuda_op_mul_mat_use_fwht(t) ||
                ggml_cuda_mul_mat_choose(*cuda_ctx, t->src[0], t->src[1], t) != GGML_CUDA_MUL_MAT_PATH_MMVQ) {
            return false;
        }
    }
    return ggml_cuda_mul_mat_vec_q_sum2(*cuda_ctx, a, b, add);
}

// whether the logits t (node j) feed a topk_moe that can run in the launch of their matmul, see ggml_cuda_topk_moe_fold
static bool ggml_cuda_router_selects(const ggml_cgraph * cgraph, const ggml_tensor * t, const int j) {
    for (int k = j + 1; k < cgraph->n_nodes && k <= j + 17; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if ((n->op == GGML_OP_SOFT_MAX || n->op == GGML_OP_UNARY || n->op == GGML_OP_ARGSORT) && n->src[0] == t) {
            ggml_cuda_topk_moe_plan p;
            return ggml_cuda_topk_moe_plan_at(cgraph, k, p) && p.bias == nullptr && p.args.n_groups <= 1;
        }
    }
    return false;
}

// whether the block that selects the experts of a launch with the router of p takes it
static bool ggml_cuda_topk_moe_plan_in_launch(const ggml_cuda_topk_moe_plan & p) {
    const ggml_tensor * t = p.logits;
    const int64_t n_expert = t->ne[0];
    return ggml_cuda_topk_moe_rank_applies(p.args, n_expert, p.weights->ne[1]) && ggml_nrows(t) == 1 && p.ids->nb[1] == n_expert*sizeof(int32_t) &&
        ggml_is_contiguous(p.weights) && ggml_nelements(p.weights) == p.weights->ne[1] &&
        (p.bias == nullptr || (p.bias->type == GGML_TYPE_F32 && ggml_nelements(p.bias) == n_expert && ggml_is_contiguous(p.bias)));
}

static void ggml_cuda_topk_moe_plan_args(const ggml_cuda_topk_moe_plan & p, const int router, ggml_cuda_mmvq_group_topk & topk) {
    topk.router    = router;
    topk.weights   = (float *) p.weights->data;
    topk.ids       = (int32_t *) p.ids->data;
    topk.bias      = p.bias != nullptr ? (const float *) p.bias->data : nullptr;
    topk.n_used    = p.weights->ne[1];
    topk.clamp     = -INFINITY;
    topk.norm_bias = 0.0f;
    if (p.clamp != nullptr) {
        ggml_cuda_topk_moe_norm_values(p.clamp, topk.clamp, topk.norm_bias);
    }
    topk.scale     = p.scale != nullptr ? ggml_get_op_params_f32(p.scale, 0) : 1.0f;
    topk.sigmoid   = p.args.sigmoid;
    topk.with_norm = p.clamp != nullptr;
}

// The topk_moe of the logits t of a group launch whose last node is last, right after it: a block of the launch runs it. Its
//   outputs may lie over the logits if nothing else reads those (they are not written then), but not over what the launch reads
//   or writes. GGML_CUDA_NO_MMVQ_GROUP_TOPK=1 turns it off.
static bool ggml_cuda_mmvq_group_topk_match(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int last,
        ggml_tensor * const * dsts, const int n, const int router, const ggml_tensor * glu, ggml_cuda_mmvq_group_topk & topk) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_GROUP_TOPK") != nullptr;
    const ggml_tensor * t = dsts[router];
    const int k = ggml_cuda_next_op(cgraph, last + 1);
    ggml_cuda_topk_moe_plan p;
    topk_moe_tail tail;
    if (disabled || k >= cgraph->n_nodes || cgraph->nodes[k]->src[0] != t || !ggml_cuda_topk_moe_plan_at(cgraph, k, p) || p.logits != t ||
            ggml_cuda_topk_moe_tail_match(cgraph, k, p, tail) > 0) {
        return false;
    }
    if (!ggml_cuda_topk_moe_plan_in_launch(p) || ggml_cuda_tensors_overlap(p.weights, p.ids)) {
        return false;
    }
    topk.keep_logits = !ggml_cuda_is_inner(cgraph, t);
    for (const ggml_tensor * o : { (const ggml_tensor *) p.weights, (const ggml_tensor *) p.ids }) {
        bool overlap = ggml_cuda_tensors_overlap(o, t->src[1]) || (glu != nullptr && ggml_cuda_tensors_overlap(o, glu)) ||
            (p.bias != nullptr && ggml_cuda_tensors_overlap(o, p.bias));
        for (int j = 0; j < (glu != nullptr ? n - 2 : n); ++j) {
            overlap = overlap || ((j != router || topk.keep_logits) && ggml_cuda_tensors_overlap(o, dsts[j]));
        }
        if (overlap) {
            return false;
        }
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, k, p.n_ops, p.out_nodes, 2, /*is_topk_moe=*/true) &&
            !ggml_cuda_check_fusion_memory_ranges(cgraph, k, p.n_ops, p.out_nodes, 2, /*is_topk_moe=*/true, t)) {
        return false;
    }
    ggml_cuda_topk_moe_plan_args(p, router, topk);
    cuda_ctx->topk_folded_node  = cgraph->nodes[k];
    cuda_ctx->topk_folded_skip  = p.n_ops - 1;
    cuda_ctx->topk_folded_defer = nullptr;
    return true;
}

// A latent MoE at one token from the first of its four products of the same input (the router, the input of the experts, the gate
//   and up of a shared expert) to the sum of the routed and the shared expert's output, all of it in one launch
//   (ggml_cuda_mmvq_chain). Nothing else may read what is in between: only the sum is written. The nodes after i it covers, or 0.
//   GGML_CUDA_NO_MMVQ_CHAIN=1 turns it off.
static int ggml_cuda_try_fuse_moe_chain(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_CHAIN") != nullptr;
    const ggml_tensor * y = cgraph->nodes[i]->src[1];
    if (disabled || cgraph->nodes[i]->op != GGML_OP_MUL_MAT || y->type != GGML_TYPE_F32 || ggml_nrows(y) != 1 ||
            !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    int j = i;
    const auto next = [&](const ggml_op op) -> ggml_tensor * {
        j = ggml_cuda_next_op(cgraph, j + 1);
        return j < cgraph->n_nodes && cgraph->nodes[j]->op == op ? cgraph->nodes[j] : nullptr;
    };
    const auto product = [&](const ggml_tensor * t) {
        return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && !ggml_cuda_mm_is_ext(t) && !ggml_cuda_expert_cache_is(t->src[0]) &&
            ggml_get_src_scale(t, 0) == nullptr;
    };
    // a one-row product on the path of the kernel whose sums the launch makes
    const auto row = [&](const ggml_tensor * t, const ggml_cuda_mul_mat_path path) {
        return product(t) && ggml_nrows(t->src[1]) == 1 && !ggml_cuda_op_mul_mat_use_fwht(t) &&
            ggml_cuda_mul_mat_choose(*cuda_ctx, t->src[0], t->src[1], t) == path;
    };
    // src holds the values of t: itself or a view of all of it
    const auto reads = [](const ggml_tensor * src, const ggml_tensor * t) {
        return src != nullptr && src->type == t->type && src->data == t->data && ggml_nelements(src) == ggml_nelements(t) && ggml_is_contiguous(src);
    };

    ggml_cuda_mm_moe_chain m;
    const ggml_tensor * rest[3];
    int n_rest = 0;
    for (int k = 0; k < 4; ++k) {
        const ggml_tensor * t = k == 0 ? cgraph->nodes[i] : next(GGML_OP_MUL_MAT);
        if (t == nullptr || t->src[1]->data != y->data || !ggml_are_same_shape(t->src[1], y)) {
            return 0;
        }
        if (t->src[0]->type == GGML_TYPE_F32 && m.router == nullptr) {
            m.router = t;
        } else if (n_rest < 3) {
            rest[n_rest++] = t;
        } else {
            return 0;
        }
    }
    const ggml_tensor * glu = next(GGML_OP_GLU);
    if (m.router == nullptr || glu == nullptr || glu->src[1] == nullptr || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(glu, 1) != 0 || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || ggml_nrows(glu) != 1) {
        return 0;
    }
    for (const ggml_tensor * t : rest) {
        (t == glu->src[0] ? m.shexp_gate : t == glu->src[1] ? m.shexp_up : m.latent) = t;
    }
    if (m.latent == nullptr || m.shexp_gate == nullptr || m.shexp_up == nullptr || !row(m.router, GGML_CUDA_MUL_MAT_PATH_MMVF) ||
            ggml_cuda_mmvf_f32_block_size(y->ne[0]) != 256 || !row(m.latent, GGML_CUDA_MUL_MAT_PATH_MMVQ) ||
            !row(m.shexp_gate, GGML_CUDA_MUL_MAT_PATH_MMVQ) || !row(m.shexp_up, GGML_CUDA_MUL_MAT_PATH_MMVQ)) {
        return 0;
    }

    ggml_cuda_topk_moe_plan p;
    topk_moe_tail tail;
    j = ggml_cuda_next_op(cgraph, j + 1);
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->src[0] != m.router || !ggml_cuda_topk_moe_plan_at(cgraph, j, p) || p.logits != m.router ||
            !ggml_cuda_topk_moe_plan_in_launch(p) || ggml_cuda_topk_moe_tail_match(cgraph, j, p, tail) > 0) {
        return 0;
    }
    j += p.n_ops - 1;

    const ggml_tensor * e0 = next(GGML_OP_MUL_MAT_ID);
    const ggml_tensor * e1 = next(GGML_OP_MUL_MAT_ID);
    m.glu  = next(GGML_OP_GLU);
    m.down = next(GGML_OP_MUL_MAT_ID);
    if (m.glu == nullptr || !product(e0) || !product(e1) || !product(m.down) || m.glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(m.glu) ||
            !((m.glu->src[0] == e0 && m.glu->src[1] == e1) || (m.glu->src[0] == e1 && m.glu->src[1] == e0)) ||
            (ggml_get_glu_op(m.glu) != GGML_GLU_OP_SWIGLU && ggml_get_glu_op(m.glu) != GGML_GLU_OP_SWIGLU_CLAMP) ||
            ggml_get_op_params_i32(m.glu, 1) != 0) {
        return 0;
    }
    m.gate = m.glu->src[0];
    m.up   = m.glu->src[1];
    const int64_t n_used = p.weights->ne[1];
    for (const ggml_tensor * t : { m.gate, m.up, m.down }) {
        const ggml_tensor * ids = t->src[2];
        if (ids->data != p.ids->data || ids->ne[0] != n_used || ggml_nrows(ids) != 1 || t->src[0]->ne[2] != m.router->ne[0] || t->src[0]->ne[3] != 1 ||
                !(t == m.down ? t->src[1]->data == m.glu->data && ggml_are_same_shape(t->src[1], m.glu) : reads(t->src[1], m.latent))) {
            return 0;
        }
    }
    if (m.gate->src[0]->type != m.up->src[0]->type || !ggml_are_same_shape(m.gate->src[0], m.up->src[0]) ||
            m.down->src[0]->ne[0] != m.gate->src[0]->ne[1]) {
        return 0;
    }

    ggml_cuda_moe_weighted_reduction_match sum;
    if (next(GGML_OP_MUL) == nullptr || !ggml_cuda_match_moe_weighted_reduction(cgraph, j, sum) || sum.experts != m.down ||
            sum.expert_scale != nullptr || !reads(sum.weights, p.weights)) {
        return 0;
    }
    j += sum.node_count - 1;

    const ggml_tensor * o0 = next(GGML_OP_MUL_MAT);
    const ggml_tensor * o1 = next(GGML_OP_MUL_MAT);
    m.add = next(GGML_OP_ADD);
    if (o0 == nullptr || o1 == nullptr || m.add == nullptr || !row(o0, GGML_CUDA_MUL_MAT_PATH_MMVQ) || !row(o1, GGML_CUDA_MUL_MAT_PATH_MMVQ)) {
        return 0;
    }
    m.out_moe   = reads(o0->src[1], sum.dst) ? o0 : o1;
    m.out_shexp = m.out_moe == o0 ? o1 : o0;
    if (!reads(m.out_moe->src[1], sum.dst) || !reads(m.out_shexp->src[1], glu) || !ggml_are_same_shape(o0, o1) ||
            !((m.add->src[0] == o0 && m.add->src[1] == o1) || (m.add->src[0] == o1 && m.add->src[1] == o0)) ||
            m.add->type != GGML_TYPE_F32 || !ggml_is_contiguous(m.add) || !ggml_are_same_shape(m.add, o0)) {
        return 0;
    }

    std::vector<int>     nodes;
    std::vector<ggml_op> ops;
    for (int k = i; k <= j; ++k) {
        nodes.push_back(k);
        ops.push_back(cgraph->nodes[k]->op);
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes.data(), (int) nodes.size(), ops.data(), &j, 1)) {
        return 0;
    }
    ggml_cuda_mmvq_group_topk topk;
    ggml_cuda_topk_moe_plan_args(p, 3, topk);
    topk.ids         = nullptr;
    topk.weights     = nullptr;
    topk.keep_logits = false;
    return ggml_cuda_mul_mat_vec_q_moe_chain(*cuda_ctx, m, topk) ? j - i : 0;
}

// One-token MUL_MATs of the same input next to each other, of 2 or more types that one launch takes together
//   (ggml_cuda_mul_mat_vec_q_group); those of one type run as sibling rows. An F32 one can be among them (a MoE router whose
//   selection does not run in its own launch, GGML_CUDA_NO_MMVQ_GROUP_F32=1 leaves it out), and the SWIGLU of the last two
//   goes along (GGML_CUDA_NO_MMVQ_GROUP_GLU=1: not). The nodes after i it covers, or 0. GGML_CUDA_NO_MMVQ_GROUP=1 turns it off.
static int ggml_cuda_try_fuse_mmvq_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_GROUP") != nullptr;
    static const bool no_f32   = getenv("GGML_CUDA_NO_MMVQ_GROUP_F32") != nullptr;
    static const bool no_glu   = getenv("GGML_CUDA_NO_MMVQ_GROUP_GLU") != nullptr;
    ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * y = node->src[1];
    const auto type_ok = [&](const ggml_type type) {
        return ggml_cuda_mmvq_group_type(type) || (type == GGML_TYPE_F32 && !no_f32);
    };
    if (disabled || node->op != GGML_OP_MUL_MAT || !type_ok(node->src[0]->type) || y->type != GGML_TYPE_F32 ||
            ggml_nrows(y) != 1 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * dsts[GGML_CUDA_MMVQ_GROUP_MAX];
    int  at[GGML_CUDA_MMVQ_GROUP_MAX];
    int  n     = 0;
    int  last  = i;
    int  i_glu = -1;
    bool mixed = false;
    for (int j = i; j < cgraph->n_nodes && n < GGML_CUDA_MMVQ_GROUP_MAX && i_glu < 0; j = ggml_cuda_next_op(cgraph, j + 1)) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_MUL_MAT || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_cuda_mm_is_ext(t) || t->src[1]->data != y->data ||
                !ggml_are_same_shape(t->src[1], y) || !type_ok(t->src[0]->type) || !ggml_is_contiguous(t) ||
                t == cuda_ctx->ar_fold.next || ggml_cuda_expert_cache_is(t->src[0]) || ggml_cuda_op_mul_mat_use_fwht(t) ||
                ggml_get_src_scale(t, 0) != nullptr || ggml_cuda_tensors_overlap(t, y)) {
            break;
        }
        const bool f32 = t->src[0]->type == GGML_TYPE_F32;
        if (ggml_cuda_mul_mat_choose(*cuda_ctx, t->src[0], t->src[1], t) != (f32 ? GGML_CUDA_MUL_MAT_PATH_MMVF : GGML_CUDA_MUL_MAT_PATH_MMVQ) ||
                (f32 && (ggml_cuda_mmvf_f32_block_size(y->ne[0]) != 256 || ggml_cuda_router_selects(cgraph, t, j)))) {
            break;
        }
        bool overlap = false;
        for (int k = 0; k < n; ++k) {
            overlap = overlap || ggml_cuda_tensors_overlap(t, dsts[k]);
        }
        if (overlap) {
            break;
        }
        // a product that the node after it reads may fuse with that one
        const int     next = ggml_cuda_next_op(cgraph, j + 1);
        ggml_tensor * nn   = next < cgraph->n_nodes ? cgraph->nodes[next] : nullptr;
        bool          read = false;
        for (int s = 0; nn != nullptr && s < GGML_MAX_SRC; ++s) {
            read = read || (nn->src[s] != nullptr && ggml_cuda_tensors_overlap(nn->src[s], t));
        }
        if (read) {
            // the gate and up of a SWIGLU, whose result may lie over the two, as they are not written then
            const ggml_tensor * p = n > 1 ? dsts[n - 1] : nullptr;
            bool glu = !no_glu && p != nullptr && nn->op == GGML_OP_GLU && ggml_get_glu_op(nn) == GGML_GLU_OP_SWIGLU &&
                ((nn->src[0] == p && nn->src[1] == t) || (nn->src[0] == t && nn->src[1] == p)) && nn->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(nn) && ggml_nrows(nn) == 1 && ggml_are_same_shape(t, p) && nn->ne[0] == t->ne[0] &&
                nn->ne[0] % QK8_1 == 0 && nn->ne[0] <= QK8_1*GGML_CUDA_Q8_1_GROUP_COUNT/4 && ggml_get_op_params_i32(nn, 1) == 0 &&
                !f32 && p->src[0]->type != GGML_TYPE_F32 &&
                ggml_cuda_is_inner(cgraph, t) && ggml_cuda_is_inner(cgraph, p) && !ggml_cuda_tensors_overlap(nn, y);
            for (int k = 0; k + 1 < n; ++k) {
                glu = glu && !ggml_cuda_tensors_overlap(nn, dsts[k]);
            }
            if (!glu) {
                break;
            }
            i_glu = next;
        }
        mixed   = mixed || t->src[0]->type != node->src[0]->type;
        last    = i_glu >= 0 ? i_glu : j;
        at[n]   = j;
        dsts[n] = t;
        n++;
    }
    if (n < 2 || !mixed || !ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, dsts, n, nullptr, 0, nullptr, true)) {
        return 0;
    }
    ggml_cuda_mmvq_group_wait waits[GGML_CUDA_MMVQ_GROUP_WAITS];
    int n_waits = 0;
    // the q8_1 copy of node k for the matmul that reads it next
    const auto q8_1_copy = [&](const int k, ggml_cuda_mmvq_group_wait & w) {
        const ggml_tensor * t = cgraph->nodes[k];
        w.n_padded = ggml_nelements(t);
        if (!ggml_cuda_mmvq_q8_1_enabled() || w.n_padded > QK8_1*GGML_CUDA_Q8_1_GROUP_COUNT/4 || w.n_padded % QK8_1 != 0) {
            return false;
        }
        ggml_cuda_q8_1_request(cuda_ctx, cgraph, k);
        if (cuda_ctx->q8_1_emit != t) {
            return false;
        }
        int64_t ne_padded = 0;
        const int64_t nrows = ggml_nrows(cuda_ctx->q8_1_emit_as);
        w.q8 = (block_q8_1 *) cuda_ctx->q8_1_emit_alloc(t, ne_padded, nrows);
        if (w.q8 != nullptr) {
            w.n_padded = nrows*ne_padded;
        }
        return w.q8 != nullptr;
    };
    if (i_glu >= 0) {
        ggml_tensor * glu = cgraph->nodes[i_glu];
        ggml_cuda_mmvq_group_wait & w = waits[n_waits++];
        w.a   = glu->src[0] == dsts[n - 1] ? n - 1 : n - 2;
        w.b   = 2*n - 3 - w.a;
        w.dst = (float *) glu->data;
        q8_1_copy(i_glu, w);
    }
    for (int k = 0; k < (i_glu >= 0 ? n - 2 : n); ++k) {
        if (dsts[k]->src[0]->type != GGML_TYPE_F32 && q8_1_copy(at[k], waits[n_waits])) {
            waits[n_waits++].a = k;
            break;
        }
    }
    ggml_cuda_mmvq_group_topk topk;
    for (int k = 0; k < n && topk.router < 0; ++k) {
        if (dsts[k]->src[0]->type == GGML_TYPE_F32) {
            ggml_cuda_mmvq_group_topk_match(cuda_ctx, cgraph, last, dsts, n, k, i_glu >= 0 ? cgraph->nodes[i_glu] : nullptr, topk);
        }
    }
    ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, dsts, n, waits, n_waits, topk.router >= 0 ? &topk : nullptr, false);
    return last - i;
}

// MLA's V up-projection at one token (see below) with the sigmoid gate after it, if there is one, and the output projection that
//   reads it: one launch, which writes only the output (ggml_cuda_mmvq_value_out). The nodes after i it covers, or 0.
//   GGML_CUDA_NO_MMVQ_VALUE_OUT=1 turns it off.
static int ggml_cuda_try_fuse_value_out(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_VALUE_OUT") != nullptr;
    const ggml_tensor * mm = cgraph->nodes[i];
    if (disabled || mm->op != GGML_OP_MUL_MAT || i + 3 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_PERMUTE ||
            cgraph->nodes[i + 2]->op != GGML_OP_CONT || mm->ne[1] != 1 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * perm = cgraph->nodes[i + 1];
    const ggml_tensor * cont = cgraph->nodes[i + 2];
    // u holds the values of t: itself or a RESHAPE of it
    const auto reads = [](const ggml_tensor * u, const ggml_tensor * t) {
        return u == t || (u->op == GGML_OP_RESHAPE && u->src[0] == t);
    };
    int j = ggml_cuda_next_op(cgraph, i + 3);
    const ggml_tensor * u = cont;
    const ggml_tensor * g = nullptr;
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[j]) == GGML_UNARY_OP_SIGMOID) {
        const ggml_tensor * sig = cgraph->nodes[j];
        j = ggml_cuda_next_op(cgraph, j + 1);
        const ggml_tensor * mul = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        if (mul == nullptr || mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul->src[0], mul->src[1]) ||
                !((reads(mul->src[0], cont) && mul->src[1] == sig) || (reads(mul->src[1], cont) && mul->src[0] == sig))) {
            return 0;
        }
        g = sig->src[0];
        u = mul;
        j = ggml_cuda_next_op(cgraph, j + 1);
    }
    ggml_tensor * out = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    if (out == nullptr || out->op != GGML_OP_MUL_MAT || !reads(out->src[1], u) || ggml_nrows(out->src[1]) != 1 || perm->src[0] != mm ||
            cont->src[0] != perm || mm->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(mm) || !ggml_is_contiguous(perm) || !ggml_is_contiguous(cont) || !ggml_is_contiguous(u) || !ggml_is_contiguous(out)) {
        return 0;
    }
    for (const ggml_tensor * t : { mm, (const ggml_tensor *) out }) {
        if (ggml_cuda_mm_is_ext(t) || ggml_cuda_expert_cache_is(t->src[0]) || ggml_get_src_scale(t, 0) != nullptr || ggml_cuda_op_mul_mat_use_fwht(t) ||
                ggml_cuda_mul_mat_choose(*cuda_ctx, t->src[0], t->src[1], t) != GGML_CUDA_MUL_MAT_PATH_MMVQ) {
            return 0;
        }
    }
    std::vector<ggml_op> ops;
    for (int k = i; k <= j; ++k) {
        ops.push_back(cgraph->nodes[k]->op);
    }
    if (ops.size() >= 32 || !ggml_can_fuse_subgraph(cgraph, i, (int) ops.size(), ops.data(), &j, 1)) {
        return 0;
    }
    for (int k = i; g != nullptr && k <= j; ++k) {
        if (g == cgraph->nodes[k] || g->view_src == cgraph->nodes[k]) {
            return 0; // the gate is computed before
        }
    }
    return ggml_cuda_mul_mat_vec_q_value_out(*cuda_ctx, mm, g, out) ? j - i : 0;
}

// MLA's V up-projection at one token (v_mla in build_attn_mha) is a matvec per head, permuted and made contiguous for the
//   output projection. With one token the permutation keeps the memory order and the CONT is a plain copy: the matvec
//   writes its output to the CONT's buffer, with the q8_1 copy for the output projection.
static int ggml_cuda_try_fuse_mmvq_cont(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    if (!ggml_cuda_mmvq_q8_1_enabled() || i + 2 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_PERMUTE ||
            cgraph->nodes[i + 2]->op != GGML_OP_CONT) {
        return 0;
    }
    // the gate of the output (Hy4.1), sigmoid(g) of a g computed before: MUL(CONT or its RESHAPE, UNARY)
    static const bool no_gate = getenv("GGML_CUDA_NO_MMVQ_ROW_GATE") != nullptr;
    const ggml_tensor * g = nullptr;
    int i_out = i + 2;
    for (const int o : { 0, 1 }) {
        const int j = i + 3 + o; // the UNARY
        if (no_gate || j + 1 >= cgraph->n_nodes || !(o == 0 ?
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { j + 1 }) :
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_UNARY,
                    GGML_OP_MUL }, { j + 1 }))) {
            continue;
        }
        const ggml_tensor * u   = cgraph->nodes[j];
        const ggml_tensor * mul = cgraph->nodes[j + 1];
        const ggml_tensor * x   = cgraph->nodes[j - 1];
        const ggml_tensor * gu  = u->src[0];
        if (ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID && ((mul->src[0] == x && mul->src[1] == u) || (mul->src[1] == x && mul->src[0] == u)) &&
                ggml_are_same_shape(x, u) && ggml_nrows(x) == 1 && gu->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(gu) && ggml_is_contiguous(mul) && !ggml_cuda_tensors_overlap(gu, mul) &&
                std::none_of(cgraph->nodes + i, cgraph->nodes + j, [&](const ggml_tensor * t) { return gu == t || gu->view_src == t; })) {
            g     = gu;
            i_out = j + 1;
        }
    }
    const int out_nodes[] = { i_out };
    if (g == nullptr && !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT }, { i + 2 })) {
        return 0;
    }
    const ggml_tensor * mm   = cgraph->nodes[i];
    const ggml_tensor * perm = cgraph->nodes[i + 1];
    const ggml_tensor * cont = cgraph->nodes[i + 2];
    if (perm->src[0] != mm || cont->src[0] != perm || mm->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 ||
            mm->ne[1] != 1 || !ggml_is_contiguous(mm) || !ggml_is_contiguous(perm) || !ggml_is_contiguous(cont) ||
            ggml_cuda_op_mul_mat_use_fwht(mm) ||
            ggml_cuda_mul_mat_choose(*cuda_ctx, mm->src[0], mm->src[1], mm) != GGML_CUDA_MUL_MAT_PATH_MMVQ) {
        return 0;
    }
    // the CONT may take the memory of the attention output that the matvec reads, which then reads only its q8_1 copy
    const ggml_tensor * may_alias = ggml_cuda_mul_mat_vec_q_reads_f32_src1(mm->src[0], mm) ? nullptr : mm->src[1];
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 1, false, may_alias)) {
        return 0;
    }
    ggml_tensor dst = *mm;
    dst.data = cgraph->nodes[i_out]->data;
    ggml_cuda_q8_1_request(cuda_ctx, cgraph, i_out);
    if (cuda_ctx->q8_1_emit == cgraph->nodes[i_out]) {
        cuda_ctx->q8_1_emit = &dst;
    }
    if (g != nullptr) {
        bool gated = false;
        ggml_cuda_mm_fusion_args_host fusion{};
        fusion.row_gate  = g;
        fusion.row_gated = &gated;
        ggml_cuda_mul_mat_vec_q(*cuda_ctx, mm->src[0], mm->src[1], nullptr, &dst, &fusion);
        if (!gated) {
            ggml_cuda_op_sigmoid_gate(*cuda_ctx, (const float *) g->data, (float *) dst.data, ggml_nelements(&dst), nullptr);
        }
    } else {
        ggml_cuda_mul_mat_vec_q(*cuda_ctx, mm->src[0], mm->src[1], nullptr, &dst);
    }
    if (cuda_ctx->q8_1_emit == &dst) {
        cuda_ctx->q8_1_emit    = nullptr;
        cuda_ctx->q8_1_emit_as = nullptr;
    }
    return i_out - i;
}

// The gate and up MUL_MAT_IDs of a GLU whose weights are pools of cached experts of the same layout: each pool holds the
//   used experts in its own slots, so the fused launch reads the gate through its own remapped ids (gate_ids)
static bool ggml_cuda_expert_cache_glu_pair(const ggml_tensor * up, const ggml_tensor * gate) {
    static const bool disabled = getenv("GGML_CUDA_NO_EXPERT_CACHE_GLU") != nullptr;
    return !disabled && up->op == GGML_OP_MUL_MAT_ID && gate->op == GGML_OP_MUL_MAT_ID &&
        up->src[1] == gate->src[1] && up->src[2] == gate->src[2] &&
        ggml_cuda_expert_cache_is(up->src[0]) && ggml_cuda_expert_cache_is(gate->src[0]) &&
        up->src[0]->type == gate->src[0]->type && ggml_are_same_shape(up->src[0], gate->src[0]) &&
        ggml_are_same_stride(up->src[0], gate->src[0]) && ggml_cuda_should_fuse_mul_mat_vec_q(up, true, true);
}

// The gate and up MUL_MAT_IDs of glu in one launch at 2-8 tokens of 2-byte float experts, which reads their input while it
//   writes glu; sib_up / sib_gate: the weights of a deferred GLU or null
static bool ggml_cuda_can_fuse_moe_glu_rows(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * sib_up, const ggml_tensor * sib_gate) {
    return glu->type == GGML_TYPE_F32 && glu->ne[3] == 1 && ggml_cuda_mul_mat_vec_f_moe_glu_rows_supported(up, gate, sib_up, sib_gate) &&
        !ggml_cuda_mm_is_ext(up) && !ggml_cuda_mm_is_ext(gate) && !ggml_cuda_expert_cache_is(up->src[0]) &&
        !ggml_cuda_expert_cache_is(gate->src[0]) && !ggml_cuda_tensors_overlap(glu, up->src[1]) && !ggml_cuda_tensors_overlap(glu, up->src[2]);
}

// A gate/up GLU (MUL_MAT, MUL_MAT, GLU) with a MUL_MAT_ID gate/up GLU of the same input and matrices of the same shape
//   after it, e.g. the shared expert of Qwen3.5-MoE built before its routed experts: deferred to that launch, which runs
//   it as one more channel beside the used experts (one launch less per layer, two at the 2-8 tokens of a draft's verify
//   batch, which GGML_CUDA_NO_DEFER_GLU_MT=1 turns off). Nothing in between may read its output or write its input or
//   output. Returns the nodes to skip; dry_run only tells.
static int ggml_cuda_try_defer_glu(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i, const bool dry_run) {
    static const bool disabled = getenv("GGML_CUDA_NO_DEFER_GLU") != nullptr;
    if (disabled || cuda_ctx->glu_deferred.glu != nullptr ||
            !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
        return 0;
    }
    const auto glu_pair = [&](int k, const ggml_tensor *& up, const ggml_tensor *& gate) {
        const ggml_tensor * glu = cgraph->nodes[k + 2];
        gate = glu->src[0];
        up   = glu->src[1];
        return ((gate == cgraph->nodes[k] && up == cgraph->nodes[k + 1]) || (gate == cgraph->nodes[k + 1] && up == cgraph->nodes[k])) &&
            gate->src[1] == up->src[1] && gate->src[2] == up->src[2];
    };
    const ggml_tensor * up;
    const ggml_tensor * gate;
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (!glu_pair(i, up, gate) || ggml_cuda_mm_is_ext(up) || ggml_cuda_mm_is_ext(gate)) {
        return 0;
    }
    const ggml_tensor * x = up->src[1];
    // through mul_mat_vec_q, or for 2-byte float weights mul_mat_vec_f, which reads x itself in the launch that writes glu
    static const bool no_mmvf = getenv("GGML_CUDA_NO_DEFER_GLU_MMVF") != nullptr;
    const bool mmvf = !ggml_is_quantized(up->src[0]->type);
    static const bool no_mt = getenv("GGML_CUDA_NO_DEFER_GLU_MT") != nullptr;
    const int64_t n_tokens = ggml_nrows(x);
    const bool    mt       = n_tokens > 1 && n_tokens <= 8 && !no_mt && x->ne[1] == n_tokens && ggml_is_contiguous(x) &&
        !ggml_cuda_tensors_overlap(glu, x);
    if (x->type != GGML_TYPE_F32 || (n_tokens != 1 && !mt) || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            !(mmvf ? !no_mmvf && (mt || ggml_cuda_should_fuse_mul_mat_vec_f(up)) && !ggml_cuda_tensors_overlap(glu, x) :
                     mt || ggml_cuda_should_fuse_mul_mat_vec_q(up, true))) {
        return 0;
    }

    for (int j = i + 3; j + 2 < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_MUL_MAT_ID && ggml_cuda_can_fuse(cgraph, j, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, {})) {
            const ggml_tensor * up2;
            const ggml_tensor * gate2;
            const ggml_tensor * glu2 = cgraph->nodes[j + 2];
            if (!glu_pair(j, up2, gate2) || ggml_cuda_mm_is_ext(up2) || ggml_cuda_mm_is_ext(gate2)) {
                return 0;
            }
            const ggml_tensor * x2  = up2->src[1];
            const ggml_tensor * ids = up2->src[2];
            bool ok = x2->data == x->data && x2->type == GGML_TYPE_F32 && ggml_nelements(x2) == ggml_nelements(x) &&
                x2->ne[1] == 1 && glu2->ne[2] == n_tokens && glu2->ne[0] == glu->ne[0] &&
                (!mt || (x2->ne[2] == n_tokens && ggml_is_contiguous(x2) && glu->ne[0] % 2 == 0 && !ggml_cuda_expert_cache_is(up2->src[0]) &&
                    !ggml_cuda_expert_cache_is(gate2->src[0]) && (mmvf || ggml_cuda_mul_mat_vec_q_moe_glu_sibling(up2->src[0]->type)))) &&
                memcmp(glu2->op_params, glu->op_params, sizeof(glu->op_params)) == 0 &&
                !ggml_cuda_tensors_overlap(glu, glu2) && !ggml_cuda_tensors_overlap(glu, ids) &&
                (mmvf && mt ? ggml_cuda_can_fuse_moe_glu_rows(up2, gate2, glu2, up->src[0], gate->src[0]) :
                 mmvf ? ggml_cuda_should_fuse_mul_mat_vec_f(up2) &&
                        ggml_cuda_mul_mat_vec_f_moe_glu_sibling(up2->src[0], gate2->src[0], x2, ids, up->src[0], gate->src[0]) :
                        ggml_cuda_should_fuse_mul_mat_vec_q(up2, true) || ggml_cuda_expert_cache_glu_pair(up2, gate2));
            for (int k = 0; ok && k < 2; k++) {
                const ggml_tensor * w  = (k == 0 ? up : gate)->src[0];
                const ggml_tensor * w2 = (k == 0 ? up2 : gate2)->src[0];
                ok = mmvf ? w->type == w2->type && w->ne[0] == w2->ne[0] && w->ne[1] == w2->ne[1] && w->nb[1] == w2->nb[1] :
                    ggml_cuda_mul_mat_vec_q_glu_sibling(w2, w);
            }
            if (!ok) {
                return 0;
            }
            if (!dry_run) {
                cuda_ctx->glu_deferred = { up, gate, glu, j };
            }
            return 2;
        }
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(n, glu) || ggml_cuda_tensors_overlap(n, x)) {
            return 0;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (n->src[k] != nullptr && ggml_cuda_tensors_overlap(n->src[k], glu)) {
                return 0;
            }
        }
    }
    return 0;
}

// In a session, a MoE sum dst of one token that ends the subgraph (no compute node from k_next on) is the input of the
//   all-reduce right after it, which can compute it (ggml_backend_cuda_session_allreduce): the sum is not written, one
//   launch less per layer. n_tokens > 1: only a launch that pushes its lines can (ggml_cuda_try_fuse_moe_down_shexp)
static bool ggml_cuda_moe_sum_to_allreduce(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int k_next,
        const ggml_cuda_moe_weighted_reduction_match & match, const ggml_tensor * dst, const int64_t n_tokens = 1) {
    static const bool no_red_ar = getenv("GGML_CUDA_NO_REDUCE_AR") != nullptr;
    bool last = cuda_ctx->session_mode != ggml_backend_cuda_context::SESSION_OFF && !no_red_ar &&
        ggml_is_contiguous(match.weights) && ggml_nelements(match.weights) == match.experts->ne[1]*n_tokens &&
        ggml_is_contiguous(match.experts) && dst->ne[0] % 4 == 0;
    for (int k = k_next; last && k < cgraph->n_nodes; k++) {
        last = ggml_cuda_is_view_or_noop(cgraph->nodes[k]) || (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
    }
    return last;
}

// At one token: the MUL_MAT_ID of the routed experts' down projection, their weighted sum, and a shared expert's down
//   projection added to the sum, gated by sigmoid(g) (Qwen3.5-MoE builds them in this order) or not (glm5-next, whose
//   shared expert's GLU runs before the routed experts): the shared expert runs in the experts' launch as one more
//   channel and the sum adds it, two launches instead of three. The tokens of a draft's verify batch take the gated form
//   with the all-reduce of the sum folded in and nothing else: one launch that writes only the lines of the all-reduce,
//   instead of six (the q8_1 copy, the experts, their sum, the shared expert, its gate and the push;
//   GGML_CUDA_NO_AR_FOLD_MOE_MT=1 turns it off). Returns the nodes to skip.
static int ggml_cuda_try_fuse_moe_down_shexp(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled    = getenv("GGML_CUDA_NO_SHEXP_MERGE") != nullptr;
    static const bool disabled_mt = getenv("GGML_CUDA_NO_AR_FOLD_MOE_MT") != nullptr;
    ggml_tensor * down = cgraph->nodes[i];
    const int64_t n_tokens = down->ne[2];
    if (disabled || down->type != GGML_TYPE_F32 || down->ne[3] != 1 || i + 1 >= cgraph->n_nodes ||
            (n_tokens != 1 && (disabled_mt || n_tokens > MMVQ_SHORT_AR_MAX_TOKENS || cuda_ctx->ar_fold.next == nullptr))) {
        return 0;
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match) || match.experts != down || match.expert_scale != nullptr) {
        return 0;
    }
    const int t = i + 1 + match.node_count;
    if (t + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * mm = cgraph->nodes[t];
    if (mm->op != GGML_OP_MUL_MAT || ggml_cuda_mm_is_ext(mm)) {
        return 0;
    }
    // the gated tail MUL_MAT -> SIGMOID(g) -> MUL -> ADD, or MUL_MAT -> ADD
    const bool gated = t + 3 < cgraph->n_nodes && cgraph->nodes[t + 1]->op == GGML_OP_UNARY;
    const ggml_tensor * g   = nullptr;
    const ggml_tensor * sum = mm; // what the ADD adds to the weighted sum
    if (gated) {
        const ggml_tensor * sig = cgraph->nodes[t + 1];
        const ggml_tensor * mul = cgraph->nodes[t + 2];
        if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL ||
                !((mul->src[0] == mm && mul->src[1] == sig) || (mul->src[0] == sig && mul->src[1] == mm))) {
            return 0;
        }
        g   = sig->src[0];
        sum = mul;
        if (g->type != GGML_TYPE_F32 || ggml_nelements(g) != n_tokens || !ggml_is_contiguous(g)) {
            return 0;
        }
    }
    const int     add_idx = t + (gated ? 3 : 1);
    ggml_tensor * add     = cgraph->nodes[add_idx];
    // the gated shared expert runs in the short q8_0 kernel, which quantizes its input itself; the plain mmvq kernel
    //   reads the ungated one's q8_1 row after those of the experts; 2-byte float experts run in mul_mat_vec_f
    const int  cc       = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool use_mmvf = n_tokens > 1 ? gated && ggml_cuda_mul_mat_vec_f_ar_moe_rows_supported(down, mm->src[0], mm->src[1]) :
        ggml_cuda_mul_mat_id_use_mmvf(down->src[0], down->src[1]->type, 1, cc) &&
        ggml_cuda_mul_mat_vec_f_moe_sibling(down->src[0], down->src[1], down->src[2], mm->src[0], mm->src[1]);
    if (add->op != GGML_OP_ADD ||
            !((add->src[0] == match.dst && add->src[1] == sum) || (add->src[0] == sum && add->src[1] == match.dst)) ||
            add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
            !ggml_are_same_shape(add, match.dst) || !ggml_are_same_shape(mm, match.dst) ||
            !(use_mmvf ||
              (gated ? ggml_cuda_mul_mat_vec_q_short_sibling(down->src[0], down->src[1], down->src[2], mm->src[0], mm->src[1]) :
                       ggml_cuda_mul_mat_vec_q_moe_sibling(down->src[0], down->src[1], down->src[2], mm->src[0], mm->src[1])))) {
        return 0;
    }

    // one fusion: nothing past it reads the sum or the shared expert's partial results
    std::vector<ggml_op> ops;
    for (int k = i; k <= add_idx; k++) {
        ops.push_back(cgraph->nodes[k]->op);
    }
    const int out = add_idx;
    if (ops.size() >= 32 || !ggml_can_fuse_subgraph(cgraph, i, (int) ops.size(), ops.data(), &out, 1)) {
        return 0;
    }

    const bool last = ggml_cuda_moe_sum_to_allreduce(cuda_ctx, cgraph, add_idx + 1, match, add, n_tokens);

    // the all-reduce of the sum folded into the launch (ggml_cuda_ar_fold_moe_args, gated only): the sum is not
    //   written anywhere; q8_0 experts in mul_mat_vec_q_short_ar_moe, 2-byte float ones in mul_mat_vec_f (ar_moe)
    static const bool no_moe_fold = getenv("GGML_CUDA_NO_AR_FOLD_MOE") != nullptr;
    const bool fold = last && gated && !no_moe_fold && cuda_ctx->ar_fold.next == add && ggml_are_same_shape(match.experts, down) &&
        match.experts->data == down->data && match.experts->ne[1] <= MMVQ_SHORT_AR_MAX_EXPERTS;

    if (n_tokens > 1) {
        if (!fold || ggml_cuda_expert_cache_is(down->src[0])) {
            return 0;
        }
        if (use_mmvf) {
            ggml_cuda_mul_mat_vec_f_ar_moe_rows(*cuda_ctx, down, mm->src[0], mm->src[1], match.weights, g);
            return add_idx - i;
        }
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.sib        = mm->src[0];
        fusion_data.sib_y      = mm->src[1];
        fusion_data.sib_out    = (float *) mm->data; // not written
        fusion_data.ar_weights = match.weights;
        fusion_data.ar_gate    = g;
        ggml_cuda_mul_mat_vec_q(*cuda_ctx, down->src[0], down->src[1], down->src[2], down, &fusion_data);
        GGML_ASSERT(cuda_ctx->ar_fold.pushed);
        return add_idx - i;
    }

    // as for the weighted sum alone (see ggml_cuda_try_fuse), with the add as dst; every block reads the gate, and the
    //   shared expert's input is read in the launch that writes the experts
    if ((g != nullptr && ggml_cuda_tensors_overlap(add, g)) || ggml_cuda_tensors_overlap(down, mm->src[1])) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(add, down)) {
        const int64_t off = (const char *) add->data - (const char *) down->data;
        if (off < 0 || off % (int64_t) down->nb[1] != 0 || off / (int64_t) down->nb[1] >= down->ne[1]) {
            return 0;
        }
    }

    // a pool of cached experts is read through its remapped ids
    const ggml_tensor * ids = down->src[2];
    ggml_tensor ids_remap;
    if (ggml_cuda_expert_cache_is(down->src[0])) {
        ggml_cuda_expert_cache_remap(*cuda_ctx, down->src[0], ids, &ids_remap);
        ids = &ids_remap;
    }

    auto shexp = std::make_unique<ggml_cuda_pool_alloc<float>>(cuda_ctx->pool(), ggml_nelements(mm));
    ggml_cuda_mm_fusion_args_host fusion_data{};
    fusion_data.sib     = mm->src[0];
    fusion_data.sib_y   = mm->src[1];
    fusion_data.sib_out = shexp->get();
    if (fold) {
        fusion_data.ar_weights = match.weights;
        fusion_data.ar_gate    = g;
    }
    if (use_mmvf) {
        ggml_cuda_mul_mat_vec_f(*cuda_ctx, down->src[0], down->src[1], ids, down, &fusion_data);
    } else {
        ggml_cuda_mul_mat_vec_q(*cuda_ctx, down->src[0], down->src[1], ids, down, &fusion_data);
    }
    if (fold && cuda_ctx->ar_fold.pushed) {
        return add_idx - i;
    }

    if (last) {
        ggml_backend_cuda_context::session_reduction_t & red = cuda_ctx->session_red;
        GGML_ASSERT(red.dst == nullptr);
        red.experts = match.experts;
        red.weights = match.weights;
        red.add_g   = g;
        red.dst     = add;
        red.add_x   = std::move(shexp);
        return add_idx - i;
    }
    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, nullptr, match.weights, add, false, shexp->get(), g);
    return add_idx - i;
}

// glm5-next's k-pool compression (build_kpool_select), from the GET_ROWS at i of the new pools' key | gate rows:
//   pooled = SUM_ROWS(SOFT_MAX(CONT(PERMUTE(gate + ape))) * CONT(PERMUTE(key))), SET_ROWS into the pooled slots of the
//   same cache. Eight launches in one (ggml_cuda_kpool_pool), with the values of the ops apart. Returns the nodes to skip.
static int ggml_cuda_try_fuse_kpool_pool(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_KPOOL_FUSION") != nullptr;
    const ggml_tensor * gr = cgraph->nodes[i];
    if (disabled || gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * kg      = gr->src[0];
    const ggml_tensor * members = gr->src[1];
    if ((kg->type != GGML_TYPE_F16 && kg->type != GGML_TYPE_F32) || kg->nb[0] != ggml_type_size(kg->type) || ggml_nrows(kg) != kg->ne[1] ||
            members->type != GGML_TYPE_I32 || !ggml_is_contiguous(members) || ggml_nrows(gr) != gr->ne[1] || gr->ne[0] % 2 != 0) {
        return 0;
    }
    const int64_t n_embd = gr->ne[0] / 2;

    // the SET_ROWS that ends the chain, and its sources back to gr
    int s = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 32; j++) {
        if (cgraph->nodes[j]->op == GGML_OP_SET_ROWS) {
            s = j;
            break;
        }
    }
    if (s < 0) {
        return 0;
    }
    const ggml_tensor * set = cgraph->nodes[s];
    const ggml_tensor * rep = set->src[1];
    const ggml_tensor * dst = set->src[2];
    const auto through = [](const ggml_tensor * t, ggml_op op) { return t != nullptr && t->op == op ? t->src[0] : nullptr; };
    const ggml_tensor * sr  = through(set->src[0], GGML_OP_RESHAPE);
    const ggml_tensor * mul = sr != nullptr && sr->op == GGML_OP_SUM_ROWS ? sr->src[0] : nullptr;
    if (mul == nullptr || mul->op != GGML_OP_MUL || rep->type != GGML_TYPE_I64 || !ggml_is_contiguous(rep) ||
            dst->type != kg->type || dst->nb[1] != kg->nb[1] || dst->ne[0] != n_embd) {
        return 0;
    }
    const ggml_tensor * sm   = through(mul->src[0], GGML_OP_RESHAPE);
    const ggml_tensor * pkc  = mul->src[1];
    const ggml_tensor * lc   = sm != nullptr && sm->op == GGML_OP_SOFT_MAX ? through(sm->src[0], GGML_OP_RESHAPE) : nullptr;
    const ggml_tensor * addp = through(lc, GGML_OP_CONT);
    const ggml_tensor * add  = through(addp, GGML_OP_PERMUTE);
    const ggml_tensor * pkp  = through(pkc, GGML_OP_CONT);
    const ggml_tensor * pk   = through(pkp, GGML_OP_PERMUTE);
    if (add == nullptr || add->op != GGML_OP_ADD || pk == nullptr || pk->op != GGML_OP_VIEW || sm->src[1] != nullptr || sm->src[2] != nullptr) {
        return 0;
    }
    float sm_scale, sm_max_bias;
    memcpy(&sm_scale,    (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&sm_max_bias, (const float *) sm->op_params + 1, sizeof(float));
    const ggml_tensor * pg  = add->src[0];
    const ggml_tensor * ape = add->src[1];
    const ggml_tensor * rows = pk->src[0];
    const int64_t kpool = add->ne[1];
    const int64_t n_new = add->ne[2];
    const size_t  ts    = sizeof(float);
    // gr reshaped to [2*n_embd, kpool, n_new], key the first half of a row and gate the second
    if (sm_scale != 1.0f || sm_max_bias != 0.0f || rows->op != GGML_OP_RESHAPE || rows->src[0] != gr ||
            pg->op != GGML_OP_VIEW || pg->src[0] != rows || pg->view_offs != n_embd*ts || pk->view_offs != 0 ||
            !ggml_are_same_shape(pg, pk) || !ggml_are_same_stride(pg, pk) || pg->ne[0] != n_embd || pg->nb[1] != 2*n_embd*ts ||
            ape->type != GGML_TYPE_F32 || !ggml_is_contiguous(ape) || ape->ne[0] != n_embd || ape->ne[1] != kpool || ggml_nrows(ape) != kpool ||
            kpool > WARP_SIZE || ggml_nelements(members) != kpool*n_new || ggml_nelements(rep) != n_new ||
            sr->ne[0] != 1 || ggml_nelements(sr) != n_embd*n_new || sm->ne[0] != kpool) {
        return 0;
    }
    // both permutes swap the first two axes
    for (const ggml_tensor * p : { addp, pkp }) {
        const int32_t * axes = (const int32_t *) p->op_params;
        if (axes[0] != 1 || axes[1] != 0 || axes[2] != 2 || axes[3] != 3) {
            return 0;
        }
    }
    // kg and dst are views of one cache, its key | gate and its pooled slot
    const ggml_tensor * cache = kg->view_src;
    if (cache == nullptr || dst->view_src != cache || dst->view_offs != kg->view_offs + 2*n_embd*ggml_type_size(kg->type)) {
        return 0;
    }
    // the compute nodes from gr to the SET_ROWS are this chain, and only the chain reads its intermediate results
    const ggml_tensor * chain[] = { gr, add, lc, sm, pkc, mul, sr, set };
    int n_compute = 0;
    for (int j = i; j <= s; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (std::find(std::begin(chain), std::end(chain), n) == std::end(chain)) {
            return 0;
        }
        n_compute++;
    }
    if (n_compute != 8) {
        return 0;
    }
    const ggml_tensor * inner[] = { gr, rows, add, addp, lc, sm, sm->src[0], mul->src[0], pkp, pkc, pk, pg, mul, sr, set->src[0] };
    for (const ggml_tensor * t : inner) {
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
    }
    const ggml_tensor * once[] = { gr, add, lc, sm, pkc, mul, sr };
    for (const ggml_tensor * t : once) {
        if (ggml_cuda_graph_use_count(cgraph, t) != 1) {
            return 0;
        }
    }
    if (ggml_cuda_graph_use_count(cgraph, rows) != 2) {
        return 0;
    }

    ggml_cuda_kpool_pool(*cuda_ctx, kg, members, ape, rep, dst, (int) kpool);
    return s - i;
}

// The pooled keys of an indexer that builds them from its whole cache (hy_v4_flash, build_pool_select), from the GET_ROWS
//   at i of the members' key | gate rows: SUM_ROWS(SOFT_MAX(CONT(PERMUTE(gate + ape))) * CONT(PERMUTE(key))), then
//   optionally RMS_NORM * weight, then optionally the CONCAT of the front columns and the multi-section ROPE of the rest,
//   its interleaved pairs copied to two halves first. SOFT_MAX and SUM_ROWS launch a block per row, and a row has only the
//   members of a pool: 2.9 of 3.5 ms a layer at 7k pools. GGML_CUDA_NO_KPOOL_FUSION=1 runs the ops apart.
// Rotated keys whose only reader is the LIGHTNING_INDEXER of one token right after them are scored in the same launch and not stored
//   (ggml_cuda_op_kpool_scores), GGML_CUDA_NO_KPOOL_SCORES=1 turns that off.
struct ggml_cuda_kpool_keys_match {
    const ggml_tensor * cache    = nullptr;
    const ggml_tensor * members  = nullptr;
    const ggml_tensor * ape      = nullptr;
    const ggml_tensor * rms_norm = nullptr;
    const ggml_tensor * weight   = nullptr;
    const ggml_tensor * rope     = nullptr;
    const ggml_tensor * key_rows = nullptr; // the SET_ROWS of the key of one pool to those of the others, before the scores of all
    const ggml_tensor * score    = nullptr;
    int                 last     = -1; // the node that the launch writes
};

static bool ggml_cuda_match_kpool_keys(const ggml_cgraph * cgraph, const int i, ggml_cuda_kpool_keys_match & m) {
    static const bool disabled = getenv("GGML_CUDA_NO_KPOOL_FUSION") != nullptr;
    const ggml_tensor * gr = cgraph->nodes[i];
    if (disabled || gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * cache   = gr->src[0];
    const ggml_tensor * members = gr->src[1];
    if ((cache->type != GGML_TYPE_F16 && cache->type != GGML_TYPE_F32) || cache->nb[0] != ggml_type_size(cache->type) ||
            ggml_nrows(cache) != cache->ne[1] || members->type != GGML_TYPE_I32 || !ggml_is_contiguous(members) ||
            ggml_nrows(gr) != gr->ne[1] || gr->ne[0] % 2 != 0) {
        return false;
    }
    const int64_t n_embd = gr->ne[0] / 2;

    // the nodes from i on that depend on gr, the views of other tensors between them left out
    constexpr int max_nodes = 40;
    int          idxs[max_nodes];
    enum ggml_op ops[max_nodes];
    int          n = 0;
    const auto inner = [&](const ggml_tensor * t) {
        for (int k = 0; k < n; k++) {
            if (cgraph->nodes[idxs[k]] == t) {
                return true;
            }
        }
        return false;
    };
    int n_sum  = 0; // the nodes of the list up to each stage
    int n_norm = 0;
    int n_rope = 0;
    const ggml_tensor * sum  = nullptr;
    const ggml_tensor * norm = nullptr;
    const ggml_tensor * mul  = nullptr;
    const ggml_tensor * rope = nullptr;
    const ggml_tensor * cat  = nullptr;
    for (int j = i; j < cgraph->n_nodes && n < max_nodes && cat == nullptr; j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        bool dep = j == i;
        for (int k = 0; k < GGML_MAX_SRC && !dep; k++) {
            dep = t->src[k] != nullptr && inner(t->src[k]);
        }
        if (!dep) {
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            break;
        }
        idxs[n]  = j;
        ops[n++] = t->op;
        if (sum == nullptr) {
            if (t->op == GGML_OP_SUM_ROWS) {
                sum   = t;
                n_sum = n;
            }
        } else if (t->op == GGML_OP_RMS_NORM && norm == nullptr) {
            norm = t;
        } else if (t->op == GGML_OP_MUL && norm != nullptr && mul == nullptr) {
            mul    = t;
            n_norm = n;
        } else if (t->op == GGML_OP_ROPE && mul != nullptr && rope == nullptr) {
            rope = t;
        } else if (t->op == GGML_OP_CONCAT && rope != nullptr) {
            cat    = t;
            n_rope = n;
        } else if (t->op != GGML_OP_CONT && !ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    if (sum == nullptr) {
        return false;
    }

    const auto through = [](const ggml_tensor * t, ggml_op op) { return t != nullptr && t->op == op ? t->src[0] : nullptr; };
    const auto swaps01 = [](const ggml_tensor * t) {
        const int32_t * axes = (const int32_t *) t->op_params;
        return axes[0] == 1 && axes[1] == 0 && axes[2] == 2 && axes[3] == 3;
    };

    // the pooling, back from the sum to gr
    const ggml_tensor * prod = through(sum, GGML_OP_SUM_ROWS);
    if (prod == nullptr || prod->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * sm   = through(prod->src[0], GGML_OP_RESHAPE);
    const ggml_tensor * lc   = sm != nullptr && sm->op == GGML_OP_SOFT_MAX ? through(sm->src[0], GGML_OP_RESHAPE) : nullptr;
    const ggml_tensor * addp = through(lc, GGML_OP_CONT);
    const ggml_tensor * add  = through(addp, GGML_OP_PERMUTE);
    const ggml_tensor * keyp = through(prod->src[1], GGML_OP_CONT);
    const ggml_tensor * key  = through(keyp, GGML_OP_PERMUTE);
    if (add == nullptr || add->op != GGML_OP_ADD || key == nullptr || key->op != GGML_OP_VIEW || sm->src[1] != nullptr ||
            sm->src[2] != nullptr || !swaps01(addp) || !swaps01(keyp) ||
            ggml_get_op_params_f32(sm, 0) != 1.0f || ggml_get_op_params_f32(sm, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * gate = add->src[0];
    const ggml_tensor * ape  = add->src[1];
    const ggml_tensor * rows = key->src[0];
    const int64_t kpool  = add->ne[1];
    const int64_t n_pool = add->ne[2];
    const size_t  ts     = sizeof(float);
    if (rows->op != GGML_OP_RESHAPE || rows->src[0] != gr || gate->op != GGML_OP_VIEW || gate->src[0] != rows ||
            gate->view_offs != key->view_offs + n_embd*ts || !ggml_are_same_shape(gate, key) || !ggml_are_same_stride(gate, key) ||
            gate->ne[0] != n_embd || gate->nb[1] != 2*n_embd*ts || gate->nb[2] != kpool*gate->nb[1] || ape->type != GGML_TYPE_F32 || !ggml_is_contiguous(ape) ||
            ape->ne[0] != n_embd || ape->ne[1] != kpool || ggml_nrows(ape) != kpool || ggml_nelements(members) != kpool*n_pool ||
            sum->ne[0] != 1 || ggml_nelements(sum) != n_embd*n_pool || sm->ne[0] != kpool || n_pool > INT32_MAX/kpool ||
            !ggml_is_contiguous(sum) || !ggml_cuda_kpool_keys_supported(n_embd, kpool)) {
        return false;
    }

    const auto fusable = [&](const int count) {
        const int out = idxs[count - 1];
        return ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, &out, 1);
    };

    bool norm_ok = false;
    if (mul != nullptr) {
        const ggml_tensor * x = norm->src[0];
        const ggml_tensor * w = mul->src[1];
        norm_ok = x->op == GGML_OP_RESHAPE && x->src[0] == sum && x->ne[0] == n_embd && x->ne[1] == n_pool && mul->src[0] == norm &&
            w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == n_embd && mul->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(mul);
    }
    bool rope_ok = false;
    if (norm_ok && cat != nullptr) {
        // back = ROPE(RESHAPE(CONT(PERMUTE(RESHAPE(CONT(VIEW)))))), front = CONT(VIEW), both views of the normed keys
        const ggml_tensor * halves = through(through(rope, GGML_OP_ROPE), GGML_OP_RESHAPE);
        const ggml_tensor * perm   = through(halves, GGML_OP_CONT);
        const ggml_tensor * pairs  = through(perm, GGML_OP_PERMUTE);
        const ggml_tensor * back   = through(through(pairs, GGML_OP_RESHAPE), GGML_OP_CONT);
        const ggml_tensor * front  = through(cat->src[0], GGML_OP_CONT);
        const int64_t n_rot = rope->ne[0];
        const int     mode  = ggml_get_op_params_i32(rope, 2);
        const bool    mrope = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE;
        const auto view_ok = [&](const ggml_tensor * v, const int64_t ne0, const size_t offs) {
            return v != nullptr && v->op == GGML_OP_VIEW && v->view_offs == mul->view_offs + offs && v->ne[0] == ne0 && v->ne[1] == 1 &&
                v->ne[2] == n_pool && v->ne[3] == 1 && v->nb[0] == ts && v->nb[2] == n_embd*ts &&
                through(v->src[0], GGML_OP_RESHAPE) == mul;
        };
        rope_ok = back != nullptr && swaps01(perm) && pairs->ne[0] == 2 && pairs->ne[1] == n_rot/2 && n_rot % 2 == 0 && n_rot < n_embd &&
            (n_embd - n_rot) % 2 == 0 && view_ok(front, n_embd - n_rot, 0) && view_ok(back, n_rot, (n_embd - n_rot)*ts) &&
            (mrope || mode == GGML_ROPE_TYPE_NEOX) && ggml_get_op_params_i32(rope, 1) == n_rot &&
            ggml_get_op_params_i32(rope, 15) == 0 && rope->src[2] == nullptr && rope->type == GGML_TYPE_F32 && rope->ne[2] == n_pool &&
            rope->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(rope->src[1]) && rope->src[1]->ne[0] == (mrope ? 4 : 1)*n_pool &&
            cat->src[1] == rope && ggml_get_op_params_i32(cat, 0) == 0 && ggml_is_contiguous(cat);
    }

    m = {};
    m.cache   = cache;
    m.members = members;
    m.ape     = ape;
    if (rope_ok && fusable(n_rope)) {
        m.rope = rope;
        m.last = idxs[n_rope - 1];

        static const bool no_scores = getenv("GGML_CUDA_NO_KPOOL_SCORES") != nullptr;
        const int j = ggml_cuda_next_op(cgraph, m.last + 1);
        if (!no_scores && n_rope < max_nodes && j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_LIGHTNING_INDEXER) {
            const ggml_tensor * score = cgraph->nodes[j];
            idxs[n_rope] = j;
            ops[n_rope]  = score->op;
            if (score->src[1] == cat && ggml_cuda_kpool_scores_supported(score, n_embd, n_pool) && fusable(n_rope + 1)) {
                m.score = score;
                m.last  = j;
            }
        }
        const int l = ggml_cuda_next_op(cgraph, j + 1);
        if (!no_scores && n_pool == 1 && l < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_SET_ROWS &&
                cgraph->nodes[l]->op == GGML_OP_LIGHTNING_INDEXER) {
            const ggml_tensor * set   = cgraph->nodes[j];
            const ggml_tensor * score = cgraph->nodes[l];
            const ggml_tensor * key   = set->src[0];
            const ggml_tensor * keys  = score->src[1];
            if (key->op == GGML_OP_RESHAPE && key->src[0] == cat && ggml_cuda_is_inner(cgraph, cat) && ggml_cuda_is_inner(cgraph, key) &&
                    set->type == GGML_TYPE_F32 && set->ne[0] == n_embd && ggml_nrows(set) == set->ne[1] && set->nb[1] == n_embd*ts &&
                    set->src[1]->type == GGML_TYPE_I32 && ggml_nelements(set->src[1]) == 1 &&
                    keys->op == GGML_OP_VIEW && keys->src[0] == set && keys->data == set->data && keys->nb[2] == n_embd*ts &&
                    keys->ne[2] <= set->ne[1] && ggml_cuda_kpool_scores_supported(score, n_embd, keys->ne[2])) {
                m.key_rows = set;
                m.score    = score;
                m.last     = l;
            }
        }
    } else if (norm_ok && fusable(n_norm)) {
        m.last = idxs[n_norm - 1];
    } else if (fusable(n_sum)) {
        m.last = idxs[n_sum - 1];
        return true;
    } else {
        return false;
    }
    m.rms_norm = norm;
    m.weight   = mul->src[1];
    return true;
}

static const ggml_tensor * ggml_cuda_mla_unview(const ggml_tensor * t);

// The nodes from i on, but for views, are those of ops (at run), and only they and the views of them read what the last one does not write
static bool ggml_cuda_match_run(const ggml_cgraph * cgraph, const int i, const std::initializer_list<ggml_op> ops_run, std::vector<int> & run) {
    run.clear();
    int j = i;
    for (const ggml_op op : ops_run) {
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != op) {
            return false;
        }
        run.push_back(j);
        j = ggml_cuda_next_op(cgraph, j + 1);
    }
    std::vector<int>     idxs;
    std::vector<ggml_op> ops;
    const auto inner = [&](const ggml_tensor * t) {
        return std::any_of(idxs.begin(), idxs.end(), [&](const int k) { return cgraph->nodes[k] == t; });
    };
    for (int k = i; k <= run.back(); ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(node) && !inner(node->src[0])) {
            continue; // of another tensor
        }
        idxs.push_back(k);
        ops.push_back(node->op);
    }
    return idxs.size() < 32 && ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), (int) idxs.size(), ops.data(), &run.back(), 1);
}

// The cells of the picked pools of an indexer (hy_v4_flash, one token): TOP_K, GET_ROWS of the I32 rows of its picks and the CONCAT of
//   them with one more row, in the launch of the top-k. The CONCAT, or -1. GGML_CUDA_NO_TOPK_LIST=1 turns it off.
static int ggml_cuda_match_top_k_list(const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_TOPK_LIST") != nullptr;
    const ggml_tensor * top = cgraph->nodes[i];
    std::vector<int> run;
    if (disabled || top->op != GGML_OP_TOP_K || top->type != GGML_TYPE_I32 || ggml_nrows(top) != 1 || !ggml_is_contiguous(top->src[0]) ||
            top->src[0]->type != GGML_TYPE_F32 || !ggml_cuda_match_run(cgraph, i, { GGML_OP_TOP_K, GGML_OP_GET_ROWS, GGML_OP_CONCAT }, run)) {
        return -1;
    }
    const ggml_tensor * rows = cgraph->nodes[run[1]];
    const ggml_tensor * cat  = cgraph->nodes[run[2]];
    const ggml_tensor * list = rows->src[0];
    const ggml_tensor * tail = cat->src[1];
    const bool ok = rows->src[1] == top && rows->type == GGML_TYPE_I32 && list->type == GGML_TYPE_I32 && ggml_is_contiguous(list) &&
        ggml_nrows(list) == list->ne[1] && list->ne[1] == top->src[0]->ne[0] && ggml_cuda_mla_unview(cat->src[0]) == rows &&
        ggml_get_op_params_i32(cat, 0) == 0 && cat->type == GGML_TYPE_I32 && ggml_nrows(cat) == 1 && ggml_is_contiguous(cat) &&
        cat->src[0]->ne[0] == ggml_nelements(rows) && ggml_is_contiguous(tail) && tail->type == GGML_TYPE_I32;
    return ok ? run[2] : -1;
}

static int ggml_cuda_try_fuse_top_k_list(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const int last = cuda_ctx->stream_context().concurrent_events.empty() ? ggml_cuda_match_top_k_list(cgraph, i) : -1;
    if (last < 0) {
        return 0;
    }
    ggml_tensor * cat = cgraph->nodes[last];
    const ggml_tensor * list = cgraph->nodes[ggml_cuda_next_op(cgraph, i + 1)]->src[0];
    // the scores are all read before the first pick is stored
    if (ggml_cuda_tensors_overlap(cat, list) || ggml_cuda_tensors_overlap(cat, cat->src[1])) {
        return 0;
    }
    return ggml_cuda_op_top_k_list(*cuda_ctx, cgraph->nodes[i], list, cat->src[1], cat) ? last - i : 0;
}

// Rows of an MLA cache that only the attention of one token right after them reads: the attention reads them in the cache. The
//   FLASH_ATTN_EXT, or -1. GGML_CUDA_NO_FATTN_MLA_ROWS=1 turns it off.
static int ggml_cuda_match_fattn_rows(const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_FATTN_MLA_ROWS") != nullptr;
    const ggml_tensor * gr = cgraph->nodes[i];
    std::vector<int> run;
    if (disabled || gr->op != GGML_OP_GET_ROWS || gr->type != gr->src[0]->type || (gr->type != GGML_TYPE_F16 && gr->type != GGML_TYPE_Q8_0) ||
            ggml_nrows(gr->src[0]) != gr->src[0]->ne[1] || gr->src[1]->type != GGML_TYPE_I32 || ggml_nrows(gr->src[1]) != 1 ||
            !ggml_is_contiguous(gr->src[1]) || !ggml_cuda_match_run(cgraph, i, { GGML_OP_GET_ROWS, GGML_OP_FLASH_ATTN_EXT }, run)) {
        return -1;
    }
    const ggml_tensor * fa = cgraph->nodes[run[1]];
    for (const ggml_tensor * kv : { fa->src[1], fa->src[2] }) {
        if (kv->view_src != gr || kv->view_offs != 0) {
            return -1;
        }
    }
    return fa->src[0]->ne[1] == 1 ? run[1] : -1;
}

static int ggml_cuda_try_fuse_fattn_rows(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const int last = cuda_ctx->stream_context().concurrent_events.empty() ? ggml_cuda_match_fattn_rows(cgraph, i) : -1;
    if (last < 0 || ggml_cuda_tensors_overlap(cgraph->nodes[last], cgraph->nodes[i]->src[1])) {
        return 0;
    }
    return ggml_cuda_flash_attn_ext_mla_rows(*cuda_ctx, cgraph->nodes[last], cgraph->nodes[i]) ? last - i : 0;
}

// The gate and the delta of an engram (hy_v4_flash, build_engram) from the bias of its keys and value to the sum with the streams:
//   27 nodes in one launch (ggml_cuda_op_engram). The last node, or -1. GGML_CUDA_NO_ENGRAM_FUSION=1 turns it off.
static int ggml_cuda_match_engram(const ggml_cgraph * cgraph, const int i, ggml_cuda_engram_args & a) {
    static const bool disabled = getenv("GGML_CUDA_NO_ENGRAM_FUSION") != nullptr;
    enum { KV, VAL, VAL_N, SIGNAL, SIGNAL_R, X_N, KEY, KEY_N, XK, XKW, DOT, DOT_S, ABS, CLAMP, SQRT, NEG, STEP, SIGN, MS, GATE, GATE_R, OFF, DELTA, ANY_S,
        ANY, DELTA_M, STREAMS, N };
    std::vector<int> run;
    if (disabled || cgraph->nodes[i]->op != GGML_OP_ADD || i + N > cgraph->n_nodes ||
            !ggml_cuda_match_run(cgraph, i, { GGML_OP_ADD, GGML_OP_CONT, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_REPEAT, GGML_OP_RMS_NORM, GGML_OP_CONT,
                GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_CLAMP, GGML_OP_SQRT, GGML_OP_UNARY,
                GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_REPEAT, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_SUM_ROWS, GGML_OP_UNARY,
                GGML_OP_MUL, GGML_OP_ADD }, run)) {
        return -1;
    }
    const ggml_tensor * n[N];
    for (int k = 0; k < N; ++k) {
        n[k] = cgraph->nodes[run[k]];
        if (n[k]->type != GGML_TYPE_F32) {
            return -1;
        }
    }
    const auto unary = [&](const int k, const ggml_unary_op op, const int src) { return ggml_get_unary_op(n[k]) == op && n[k]->src[0] == n[src]; };
    const auto part  = [&](const int k, const int64_t row, const int64_t n_rows) { // a CONT of rows of the biased kv
        const ggml_tensor * v = n[k]->src[0];
        return v->view_src == n[KV] && v->view_offs == row*n[KV]->nb[1] && v->ne[0] == n[KV]->ne[0] && v->ne[1] == n_rows && v->ne[2] == n[KV]->ne[2] &&
            v->nb[1] == n[KV]->nb[1] && v->nb[2] == n[KV]->nb[2];
    };
    const ggml_tensor * x  = n[X_N]->src[0];
    const int64_t       hc = x->ne[1];
    const bool ok = part(VAL, hc, 1) && part(KEY, 0, hc) && n[VAL_N]->src[0] == n[VAL] && n[SIGNAL]->src[0] == n[VAL_N] && n[SIGNAL_R]->src[0] == n[SIGNAL] &&
        n[KEY_N]->src[0] == n[KEY] && n[XK]->src[0] == n[X_N] && n[XK]->src[1] == n[KEY_N] && n[XKW]->src[0] == n[XK] && n[DOT]->src[0] == n[XKW] &&
        n[DOT_S]->src[0] == n[DOT] && unary(ABS, GGML_UNARY_OP_ABS, DOT_S) && n[CLAMP]->src[0] == n[ABS] && n[SQRT]->src[0] == n[CLAMP] &&
        unary(NEG, GGML_UNARY_OP_NEG, DOT_S) && unary(STEP, GGML_UNARY_OP_STEP, NEG) && n[SIGN]->src[0] == n[STEP] && n[MS]->src[0] == n[SQRT] &&
        n[MS]->src[1] == n[SIGN] && unary(GATE, GGML_UNARY_OP_SIGMOID, MS) && n[GATE_R]->src[0] == n[GATE] && n[OFF]->src[0] == n[GATE_R] &&
        n[DELTA]->src[0] == n[SIGNAL_R] && n[DELTA]->src[1] == n[OFF] && unary(ANY, GGML_UNARY_OP_STEP, ANY_S) && n[DELTA_M]->src[0] == n[DELTA] &&
        ggml_cuda_mla_unview(n[DELTA_M]->src[1]) == n[ANY] && n[DELTA_M]->src[1]->ne[2] == x->ne[2] && n[STREAMS]->src[0] == x && n[STREAMS]->src[1] == n[DELTA_M];
    if (!ok) {
        return -1;
    }
    a.kv         = n[KV]->src[0];
    a.kv_b       = n[KV]->src[1];
    a.x          = x;
    a.gate_w     = n[XKW]->src[1];
    a.gamma      = n[SIGNAL]->src[1];
    a.hc_scale   = n[OFF]->src[1];
    a.valid      = n[ANY_S]->src[0];
    a.eps_x      = ggml_get_op_params_f32(n[X_N],   0);
    a.eps_key    = ggml_get_op_params_f32(n[KEY_N], 0);
    a.eps_value  = ggml_get_op_params_f32(n[VAL_N], 0);
    a.dot_scale  = ggml_get_op_params_f32(n[DOT_S], 0);
    a.dot_bias   = ggml_get_op_params_f32(n[DOT_S], 1);
    a.clamp_min  = ggml_get_op_params_f32(n[CLAMP], 0);
    a.clamp_max  = ggml_get_op_params_f32(n[CLAMP], 1);
    a.sign_scale = ggml_get_op_params_f32(n[SIGN],  0);
    a.sign_bias  = ggml_get_op_params_f32(n[SIGN],  1);
    return ggml_cuda_op_engram_supported(a, n[STREAMS]) ? run[STREAMS] : -1;
}

static int ggml_cuda_try_fuse_engram(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_cuda_engram_args a;
    const int last = cuda_ctx->stream_context().concurrent_events.empty() ? ggml_cuda_match_engram(cgraph, i, a) : -1;
    if (last < 0) {
        return 0;
    }
    // a block reads its own stream of x before it writes it, and the value with all others
    ggml_tensor * out = cgraph->nodes[last];
    if (!ggml_cuda_same_or_disjoint(out, a.x) || ggml_cuda_tensors_overlap(out, a.kv) || ggml_cuda_tensors_overlap(out, a.valid)) {
        return 0;
    }
    ggml_cuda_op_engram(*cuda_ctx, a, out);
    return last - i;
}

static int ggml_cuda_try_fuse_kpool_keys(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_cuda_kpool_keys_match m;
    if (!cuda_ctx->stream_context().concurrent_events.empty() || !ggml_cuda_match_kpool_keys(cgraph, i, m)) {
        return 0;
    }
    // every block reads its members and positions, see the alloc deps for them
    ggml_tensor * dst = cgraph->nodes[m.last];
    if (ggml_cuda_tensors_overlap(dst, m.members) || (m.rope != nullptr && ggml_cuda_tensors_overlap(dst, m.rope->src[1]))) {
        return 0;
    }
    if (m.key_rows != nullptr && ggml_cuda_tensors_overlap(dst, m.key_rows->src[1])) {
        return 0;
    }
    if (m.score != nullptr) {
        ggml_cuda_op_kpool_scores(*cuda_ctx, m.key_rows, m.cache, m.members, m.ape, m.rms_norm, m.weight, m.rope, dst);
        return m.last - i;
    }
    ggml_cuda_op_kpool_keys(*cuda_ctx, m.cache, m.members, m.ape, m.rms_norm, m.weight, m.rope, dst);
    return m.last - i;
}

// the reduction left by ggml_cuda_try_fuse_moe_down_shexp on its own
static void ggml_cuda_session_reduction_flush(ggml_backend_cuda_context * cuda_ctx) {
    ggml_backend_cuda_context::session_reduction_t & red = cuda_ctx->session_red;
    if (red.dst == nullptr) {
        return;
    }
    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, red.experts, nullptr, red.weights, red.dst, false,
        red.add_x ? red.add_x->get() : nullptr, red.add_g);
    red = {};
}

// the deferred GLU on its own, as ggml_cuda_try_fuse would have run it
static void ggml_cuda_flush_deferred_glu(ggml_backend_cuda_context * cuda_ctx) {
    ggml_backend_cuda_context::deferred_glu & d = cuda_ctx->glu_deferred;
    if (d.glu == nullptr) {
        return;
    }
    ggml_cuda_mm_fusion_args_host fusion_data{};
    fusion_data.gate      = d.gate->src[0];
    fusion_data.glu_op    = ggml_get_glu_op(d.glu);
    fusion_data.glu_limit = ggml_get_op_params_f32(d.glu, 3);
    // the fused launch takes one column: a launch per token
    ggml_tensor * x   = d.up->src[1];
    ggml_tensor   x1  = *x;
    ggml_tensor   dst = *d.glu;
    x1.view_src = x->view_src ? x->view_src : x;
    x1.ne[1] = dst.ne[1] = 1;
    for (int64_t t = 0; t < x->ne[1]; t++) {
        x1.data  = (char *) x->data     + t*x->nb[1];
        dst.data = (char *) d.glu->data + t*d.glu->nb[1];
        if (ggml_is_quantized(d.up->src[0]->type)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, d.up->src[0], &x1, nullptr, &dst, &fusion_data);
        } else {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, d.up->src[0], &x1, nullptr, &dst, &fusion_data);
        }
    }
    d = {};
}

// GGML_CUDA_EXPERT_CPU: the CPU split of a one-token MoE layer whose gate, up and down pools are gathered as one group
//   (mm: their MUL_MAT_IDs, the first is node i), see expert-cpu.cuh. The CPU computes the GLU between them and the
//   routing weights the down outputs are multiplied by, so both must be what it knows; the publishing device adds the
//   CPU's weighted sum to the input of the all-reduce that ends the subgraph (ggml_cuda_expert_cpu_merge_pending), or to
//   the sum of the experts where something else than an ADD reads that sum: a latent MoE.

// the sum t of the experts, computed by node j, reaches the last compute node of the subgraph through ADDs only; the nodes
//   that do not read it (a shared expert) may come before or after it
static bool ggml_cuda_expert_cpu_sum_ends_graph(const ggml_cgraph * cgraph, const int j, const ggml_tensor * t) {
    std::vector<const ggml_tensor *> chain = { t }; // the sum, its views and what they were added to
    const ggml_tensor * last = t;                   // the last compute node
    for (int k = j + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * node = cgraph->nodes[k];
        const bool view = ggml_cuda_is_view_or_noop(node);
        if (!view && !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        last = view ? last : node;
        bool reads = false;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            reads = reads || (node->src[s] != nullptr && std::find(chain.begin(), chain.end(), node->src[s]) != chain.end());
        }
        if (!reads) {
            continue;
        }
        if ((!view && node->op != GGML_OP_ADD) || ggml_nelements(node) != ggml_nelements(t)) {
            return false;
        }
        chain.push_back(node);
    }
    return std::find(chain.begin(), chain.end(), last) != chain.end();
}

static bool ggml_cuda_expert_cpu_try_args(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
        const ggml_tensor * const * mm, const int n, ggml_cuda_expert_cpu_args & args) {
    args = {};
    const ggml_tensor * ids = mm[0]->src[2];
    if (!ggml_cuda_expert_cpu_enabled() || n != 3 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    // gate and up read the layer input, down the GLU of their outputs
    const ggml_tensor * x     = mm[0]->src[1];
    const ggml_tensor * gu[2] = { nullptr, nullptr };
    const ggml_tensor * down  = nullptr;
    int n_gu = 0;
    for (int k = 0; k < 3; k++) {
        if (mm[k]->src[1] == x && n_gu < 2) {
            gu[n_gu++] = mm[k];
        } else {
            down = mm[k];
        }
    }
    if (n_gu != 2 || down == nullptr) {
        return false;
    }
    const ggml_tensor * glu = down->src[1];
    if (glu->op != GGML_OP_GLU || glu->src[1] == nullptr || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const int glu_op = (int) ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_SWIGLU_CLAMP && glu_op != GGML_GLU_OP_SWIGLU_OAI) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!((gate == gu[0] && up == gu[1]) || (gate == gu[1] && up == gu[0]))) {
        return false;
    }
    const float alpha = glu_op == GGML_GLU_OP_SWIGLU_OAI ? ggml_get_op_params_f32(glu, 2) : 1.0f;
    const float limit = glu_op != GGML_GLU_OP_SWIGLU     ? ggml_get_op_params_f32(glu, 3) : 0.0f;

    // the routing weights: the MUL of the down outputs right after them, computed before node i
    int j_down = -1;
    for (int j = i; j < cgraph->n_nodes && j <= i + 64; j++) {
        if (cgraph->nodes[j] == down) {
            j_down = j;
            break;
        }
    }
    const ggml_tensor * w = nullptr;
    int j_mul = -1;
    for (int j = j_down + 1; j_down >= 0 && j < cgraph->n_nodes && j <= j_down + 8; j++) {
        const ggml_tensor * m = cgraph->nodes[j];
        if (m->op == GGML_OP_MUL && m->src[0] == down) {
            w     = m->src[1];
            j_mul = j;
            break;
        }
    }
    if (w == nullptr || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != ids->ne[0]) {
        return false;
    }
    for (int j = i; j < cgraph->n_nodes; j++) {
        if (cgraph->nodes[j] == w || (w->view_src != nullptr && cgraph->nodes[j] == w->view_src)) {
            return false;
        }
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nrows(x) != 1 || (uintptr_t) x->data % 16 != 0) {
        return false;
    }

    const int group = ggml_cuda_expert_cpu_group(gate->src[0], up->src[0], down->src[0], glu_op, alpha, limit, x->ne[0]);
    if (group < 0) {
        return false;
    }
    ggml_cuda_expert_cpu_args_get(cuda_ctx->device, group, (const float *) x->data, (const float *) w->data, (int) x->ne[0], args);
    if (!args.on) {
        return false;
    }
    if (args.mbox != nullptr) {
        cuda_ctx->expert_cpu_merge  = true;
        cuda_ctx->expert_cpu_n_embd = (int) x->ne[0];
        cuda_ctx->expert_cpu_sum    = nullptr;
        ggml_cuda_moe_weighted_reduction_match sum;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, j_mul, sum) && sum.expert_scale == nullptr) {
            const int j_sum = j_mul + sum.node_count - 1;
            if (!ggml_cuda_expert_cpu_sum_ends_graph(cgraph, j_sum, sum.dst)) {
                cuda_ctx->expert_cpu_sum    = sum.dst;
                cuda_ctx->expert_cpu_sum_at = j_sum;
            }
        }
    }
    return true;
}

static void ggml_cuda_expert_cpu_report(const ggml_tensor * dst) {
    static bool reported = false;
    if (!reported) {
        reported = true;
        GGML_LOG_INFO("%s: the CPU experts are added to %s (%s)\n", __func__, dst->name, ggml_op_desc(dst));
    }
}

// The CPU's sum added in the launch of the weighted sum of a latent MoE (match, computed by the nodes up to j), if it goes there
static bool ggml_cuda_expert_cpu_try_sum_merge(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_moe_weighted_reduction_match & match,
        const int j) {
    if (!cuda_ctx->expert_cpu_merge || cuda_ctx->expert_cpu_sum == nullptr || match.dst != cuda_ctx->expert_cpu_sum ||
            j != cuda_ctx->expert_cpu_sum_at || match.expert_scale != nullptr || ggml_cuda_tensors_overlap(match.dst, match.weights)) {
        return false;
    }
    const int64_t n_embd = match.dst->ne[0];
    GGML_ASSERT(n_embd == cuda_ctx->expert_cpu_n_embd && ggml_nrows(match.dst) == 1 && match.experts->ne[0] == n_embd);
    ggml_cuda_expert_cpu_report(match.dst);
    int64_t n_padded = n_embd;
    void * q8_1 = n_embd % QK8_1 != 0 ? nullptr : cuda_ctx->q8_1_emit_alloc(match.dst, n_padded);
    ggml_cuda_expert_cpu_sum_merge(cuda_ctx->stream(), (const float *) match.experts->data, (const float *) match.weights->data,
        (float *) match.dst->data, (int) n_embd, (int) match.experts->ne[1], q8_1, n_padded);
    cuda_ctx->expert_cpu_merge = false;
    return true;
}

// The same in a launch of its own, before the first node after the sum: whatever launch computed it
static void ggml_cuda_expert_cpu_merge_sum_pending(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * sum = cuda_ctx->expert_cpu_sum;
    for (int k = cuda_ctx->expert_cpu_sum_at + 1; k < i; k++) {
        GGML_ASSERT(ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && "a launch took the sum of the experts and its reader");
    }
    GGML_ASSERT(sum->type == GGML_TYPE_F32 && ggml_is_contiguous(sum) && sum->ne[0] == cuda_ctx->expert_cpu_n_embd && ggml_nrows(sum) == 1);
    cuda_ctx->expert_cpu_merge = false;
    ggml_cuda_expert_cpu_report(sum);
    ggml_cuda_expert_cpu_merge(cuda_ctx->stream(), (float *) sum->data, cuda_ctx->expert_cpu_n_embd);
    cuda_ctx->q8_1_input_invalidate(sum);
    cuda_ctx->cublas_input_invalidate(sum);
}

// The CPU's sum (see ggml_cuda_expert_cpu_try_args) added to the input of the all-reduce that ends the subgraph: its last
//   compute node. A MoE sum left for that all-reduce to compute is computed first.
static void ggml_cuda_expert_cpu_merge_pending(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
    if (!cuda_ctx->expert_cpu_merge) {
        return;
    }
    GGML_ASSERT(cuda_ctx->expert_cpu_sum == nullptr && "the sum of the experts was not computed");
    cuda_ctx->expert_cpu_merge = false;
    ggml_tensor * dst = nullptr;
    for (int k = cgraph->n_nodes - 1; k >= 0 && dst == nullptr; k--) {
        ggml_tensor * node = cgraph->nodes[k];
        if (!ggml_cuda_is_view_or_noop(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            dst = node;
        }
    }
    GGML_ASSERT(dst != nullptr && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        dst->ne[0] == cuda_ctx->expert_cpu_n_embd && ggml_nrows(dst) == 1);
    ggml_cuda_expert_cpu_report(dst);
    if (cuda_ctx->session_red.dst != nullptr && cuda_ctx->session_red.dst->data == dst->data) {
        ggml_cuda_session_reduction_flush(cuda_ctx);
    }
    GGML_ASSERT(!(cuda_ctx->ar_fold.pushed && cuda_ctx->ar_fold.next == dst) && "an all-reduce fold already sent the lines");
    static const bool no_merge = getenv("GGML_CUDA_EXPERT_CPU_NO_MERGE") != nullptr; // debug: drop the CPU experts
    if (!no_merge) {
        ggml_cuda_expert_cpu_merge(cuda_ctx->stream(), (float *) dst->data, cuda_ctx->expert_cpu_n_embd);
    }
}

// The expert-cache pools of the MUL_MAT_IDs after node i that read the same ids (the up and down experts of the layer
//   whose gate is i) are gathered with i's in one plan and one copy launch, two launches instead of six. Nothing between
//   may write the ids; a pool's own MUL_MAT_ID is the only reader of its slots, so moving its copy ahead is safe.
static void ggml_cuda_try_gather_expert_group(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_EXPERT_GROUP_GATHER") != nullptr;
    const ggml_tensor * node = cgraph->nodes[i];
    // not with weight scales: the gathered experts can go to the CPU, which reads none
    if (disabled || node->op != GGML_OP_MUL_MAT_ID || !ggml_cuda_expert_cache_is(node->src[0]) || ggml_cuda_mm_is_ext(node)) {
        return;
    }
    const ggml_tensor * ids = node->src[2];
    for (const auto & a : cuda_ctx->expert_cache_ahead) {
        if (a.pool == node->src[0] && a.ids == ids) {
            return; // gathered with an earlier one
        }
    }
    const ggml_tensor * pools[3] = { node->src[0], nullptr, nullptr };
    const ggml_tensor * mm[3]    = { node, nullptr, nullptr };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 64 && n < 3; j++) {
        const ggml_tensor * m = cgraph->nodes[j];
        if (m->op == GGML_OP_MUL_MAT_ID && m->src[2] == ids && ggml_cuda_expert_cache_is(m->src[0]) && !ggml_cuda_mm_is_ext(m) &&
                m->src[0] != pools[0] && m->src[0] != pools[1]) {
            mm[n]      = m;
            pools[n++] = m->src[0];
            continue;
        }
        if (!ggml_cuda_is_view_or_noop(m) && ggml_cuda_tensors_overlap(m, ids)) {
            break;
        }
    }
    if (n < 2) {
        return;
    }
    ggml_cuda_expert_cpu_args cpu;
    const bool use_cpu = ggml_cuda_expert_cpu_try_args(cuda_ctx, cgraph, i, mm, n, cpu);
    ggml_tensor remap[3];
    ggml_cuda_expert_cache_gather_group(*cuda_ctx, pools, n, ids, remap, use_cpu ? &cpu : nullptr);
    for (int k = 0; k < n; k++) {
        cuda_ctx->expert_cache_ahead.push_back({ pools[k], ids, remap[k] });
    }
}

// The scores of the qwen4exp QSA indexer as its unfused branch builds them (llama_model_qwen4exp::graph, every batch
//   size): RELU of the heads' block scores, their sum over the heads (CONT of head 0, ADD of each next), ADD of the
//   block bias, CONT of the transpose, GET_ROWS of each cell's block, CONT of the transpose back, CPY of the f16 KQ mask
//   to f32 and ADD of it. Eleven launches per layer at four heads, here two (see ggml_cuda_qsa_cell_scores). Returns
//   the nodes to skip.
static int ggml_cuda_try_fuse_qsa_cell_scores(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_QSA_SCORES") != nullptr;
    const ggml_tensor * relu = cgraph->nodes[i];
    if (disabled || relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU ||
            relu->type != GGML_TYPE_F32 || relu->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(relu) ||
            relu->src[0]->nb[0] != sizeof(float) || !ggml_are_same_shape(relu, relu->src[0])) {
        return 0;
    }
    const ggml_tensor * x = relu->src[0];
    const int64_t n_blocks = relu->ne[0];
    const int64_t n_h      = relu->ne[1];
    const int64_t n_tps    = relu->ne[2];
    const int64_t n_stream = relu->ne[3];

    // the compute nodes after i, past views; any other node in between ends the match
    int j = i;
    auto next = [&]() -> ggml_tensor * {
        for (j++; j < cgraph->n_nodes && j < i + 31; j++) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                return cgraph->nodes[j];
            }
        }
        return nullptr;
    };
    // head h of the rectified scores, [n_blocks, n_tps, n_stream]
    auto is_head = [&](const ggml_tensor * v, const int64_t h) {
        return v->op == GGML_OP_VIEW && v->src[0] == relu && v->view_offs == (size_t) h*relu->nb[1] &&
            v->ne[0] == n_blocks && v->ne[1] == n_tps && v->ne[2] == n_stream && v->ne[3] == 1 &&
            v->nb[1] == relu->nb[2] && v->nb[2] == relu->nb[3];
    };
    // t is CONT(PERMUTE(a, 1, 0, 2, 3))
    auto is_transpose = [&](const ggml_tensor * t, const ggml_tensor * a) {
        const ggml_tensor * p = t->src[0];
        return t->op == GGML_OP_CONT && p->op == GGML_OP_PERMUTE && p->src[0] == a &&
            p->ne[0] == a->ne[1] && p->ne[1] == a->ne[0] && p->ne[2] == a->ne[2] && p->ne[3] == a->ne[3] &&
            p->nb[0] == a->nb[1] && p->nb[1] == a->nb[0] && p->nb[2] == a->nb[2] && p->nb[3] == a->nb[3];
    };

    ggml_tensor * n = next();
    if (n == nullptr || n->op != GGML_OP_CONT || !is_head(n->src[0], 0)) {
        return 0;
    }
    const ggml_tensor * sum = n;
    for (int64_t h = 1; h < n_h; h++) {
        n = next();
        if (n == nullptr || n->op != GGML_OP_ADD || n->src[0] != sum || !is_head(n->src[1], h)) {
            return 0;
        }
        sum = n;
    }
    n = next();
    if (n == nullptr || n->op != GGML_OP_ADD || n->src[0] != sum) {
        return 0;
    }
    const ggml_tensor * bias = n->src[1];
    if (bias->type != GGML_TYPE_F32 || !ggml_are_same_shape(bias, n) || bias->nb[0] != sizeof(float)) {
        return 0;
    }
    sum = n;
    n = next();
    if (n == nullptr || !is_transpose(n, sum)) {
        return 0;
    }
    const ggml_tensor * tr = n;
    n = next();
    if (n == nullptr || n->op != GGML_OP_GET_ROWS || n->src[0] != tr) {
        return 0;
    }
    const ggml_tensor * cell_blk = n->src[1];
    if (cell_blk->type != GGML_TYPE_I32 || cell_blk->ne[1] != n_stream || cell_blk->ne[2] != 1 ||
            cell_blk->nb[0] != sizeof(int32_t)) {
        return 0;
    }
    const int64_t n_kv = cell_blk->ne[0];
    const ggml_tensor * rows = n;
    n = next();
    if (n == nullptr || !is_transpose(n, rows)) {
        return 0;
    }
    const ggml_tensor * expanded = n;
    n = next();
    if (n == nullptr || n->op != GGML_OP_CPY) {
        return 0;
    }
    const ggml_tensor * cast   = n;
    const int           i_cast = j;
    ggml_tensor * dst = next();
    if (dst == nullptr || dst->op != GGML_OP_ADD || dst->src[0] != expanded || dst->type != GGML_TYPE_F32 ||
            dst->ne[0] != n_kv || dst->ne[1] != n_tps || dst->ne[2] != n_stream || dst->nb[0] != sizeof(float)) {
        return 0;
    }
    // the mask is the f32 copy made here of an f16 mask [n_kv, n_tps, 1, n_stream], read through reshapes
    const ggml_tensor * m = dst->src[1];
    while (m != cast && (m->op == GGML_OP_RESHAPE || (m->op == GGML_OP_VIEW && m->view_offs == 0))) {
        m = m->src[0];
    }
    const ggml_tensor * mask = cast->src[0];
    if (m != cast || cast->type != GGML_TYPE_F32 || !ggml_are_same_shape(cast, mask) || mask->type != GGML_TYPE_F16 ||
            mask->nb[0] != ggml_type_size(mask->type) || mask->ne[0] != n_kv || mask->ne[1] != n_tps || mask->ne[2] != 1 ||
            mask->ne[3] != n_stream) {
        return 0;
    }

    const int count = j - i + 1;
    if (count >= 32) {
        return 0;
    }
    ggml_op ops[32];
    for (int k = 0; k < count; k++) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    // the cast is its own src[1] (ggml_cast), which its use count may include: checked here, not by the subgraph
    const int outputs[2] = { i_cast, j };
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, outputs, 2)) {
        return 0;
    }
    int cast_uses = 0;
    for (int k = i_cast + 1; k <= j; k++) {
        for (int l = 0; l < GGML_MAX_SRC; l++) {
            cast_uses += cgraph->nodes[k]->src[l] == cast;
        }
    }
    const int cast_count = ggml_node_get_use_count(cgraph, i_cast);
    if ((cast->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (cast_count != cast_uses && !(cast->src[1] == cast && cast_count == cast_uses + 1))) {
        return 0;
    }
    // the inputs other than the scores are graph inputs; the scores may lie under dst, they are read in a first pass
    for (const ggml_tensor * t : { bias, cell_blk, mask }) {
        if (ggml_cuda_tensors_overlap(dst, t)) {
            return 0;
        }
    }

    ggml_cuda_qsa_cell_scores(*cuda_ctx, x, bias, cell_blk, mask, mask->nb[3], dst);
    return count - 1;
}

// The attention mask of the qwen4exp QSA top-k (build_attn_qsa): FILL of a KQ-mask-shaped tensor, SET_ROWS of the picked
//   cells through a view of it as rows of one, ADD of the KQ mask through a view back: one launch instead of three (see
//   ggml_cuda_qsa_topk_mask). Returns the nodes to skip.
static int ggml_cuda_try_fuse_qsa_topk_mask(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_QSA_MASK") != nullptr;
    const ggml_tensor * fill = cgraph->nodes[i];
    if (disabled || fill->op != GGML_OP_FILL || (fill->type != GGML_TYPE_F16 && fill->type != GGML_TYPE_F32) ||
            !ggml_is_contiguous(fill) || fill->ne[2] != 1) {
        return 0;
    }
    int j = i;
    auto next = [&]() -> ggml_tensor * {
        for (j++; j < cgraph->n_nodes && j < i + 8; j++) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                return cgraph->nodes[j];
            }
        }
        return nullptr;
    };
    const ggml_tensor * sr = next();
    if (sr == nullptr || sr->op != GGML_OP_SET_ROWS) {
        return 0;
    }
    // the fill as rows of one: [1, n_kv, n_tps, n_stream]
    const ggml_tensor * rows = sr->src[2];
    if (rows->op != GGML_OP_VIEW || rows->src[0] != fill || rows->view_offs != 0 || rows->ne[0] != 1 ||
            rows->ne[1] != fill->ne[0] || rows->ne[2] != fill->ne[1] || rows->ne[3] != fill->ne[3] ||
            rows->nb[1] != fill->nb[0] || rows->nb[2] != fill->nb[1] || rows->nb[3] != fill->nb[3]) {
        return 0;
    }
    const ggml_tensor * vals = sr->src[0];
    const ggml_tensor * idx  = sr->src[1];
    if ((vals->type != GGML_TYPE_F32 && vals->type != GGML_TYPE_F16) || idx->type != GGML_TYPE_I32 ||
            idx->nb[0] != sizeof(int32_t) || idx->ne[1] != fill->ne[1] || idx->ne[2] != fill->ne[3] || idx->ne[3] != 1) {
        return 0;
    }
    ggml_tensor * dst = next();
    if (dst == nullptr || dst->op != GGML_OP_ADD || dst->type != fill->type || !ggml_are_same_shape(dst, fill) ||
            !ggml_is_contiguous(dst)) {
        return 0;
    }
    // the rows viewed back as the fill: [n_kv, n_tps, 1, n_stream]
    const ggml_tensor * back = dst->src[0];
    const ggml_tensor * kq   = dst->src[1];
    if (back->op != GGML_OP_VIEW || back->src[0] != sr || back->view_offs != 0 || !ggml_are_same_shape(back, fill) ||
            back->nb[1] != fill->nb[1] || back->nb[3] != fill->nb[3] || kq->type != fill->type ||
            !ggml_are_same_shape(kq, fill) || kq->nb[0] != ggml_type_size(kq->type)) {
        return 0;
    }

    const int count = j - i + 1;
    ggml_op ops[8];
    for (int k = 0; k < count; k++) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, &j, 1)) {
        return 0;
    }
    // a block reads its cells' kq before it writes them, so dst may sit exactly on kq; idx and vals are copied first
    //   when dst covers them
    if (!(dst->data == kq->data ? ggml_are_same_stride(dst, kq) : !ggml_cuda_tensors_overlap(dst, kq)) ||
            (ggml_cuda_tensors_overlap(dst, idx) && !ggml_is_contiguous(idx)) ||
            (ggml_cuda_tensors_overlap(dst, vals) && !ggml_is_contiguous(vals))) {
        return 0;
    }

    float value;
    memcpy(&value, fill->op_params, sizeof(float));
    ggml_cuda_qsa_topk_mask(*cuda_ctx, value, vals, idx, kq, dst);
    return count - 1;
}

// The first node after `from` (up to `to`) that reads t, or -1.
static int ggml_cuda_find_user(const ggml_cgraph * cgraph, const ggml_tensor * t, const int from, const int to) {
    for (int j = from + 1; j < cgraph->n_nodes && j <= to; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (n->src[k] == t) {
                return j;
            }
        }
    }
    return -1;
}

// One half of a DeepSeek-V4 compressor from its CONCAT(state, cur) at i_c1 to the CONT of the window transpose, see
//   llama_model_deepseek4::graph::build_compressed_kv_from_state (rows -> GET_ROWS -> RESHAPE -> CONT(PERMUTE)) and
//   build_overlap_compressed_kv_from_state (an extra row first: VIEW of row 0 -> SCALE -> RESHAPE -> CONCAT; then the
//   first half of the first n_read rows and the second half of the next n_read, each VIEW -> CONT -> RESHAPE, CONCAT,
//   CONT(PERMUTE)). Appends the chain's nodes to idxs.
struct ggml_cuda_dsv4_half_match {
    ggml_cuda_dsv4_compress_half h;
    const ggml_tensor * t = nullptr;
    int     i_c1 = -1; // the nodes that read the inputs
    int     i_g  = -1;
    bool    overlap = false;
    int64_t hd = 0;
    int64_t r  = 0;
    int64_t nb = 0;
};

static bool ggml_cuda_dsv4_parse_half(const ggml_cgraph * cgraph, const int i_c1, const int to, ggml_cuda_dsv4_half_match & m,
        std::vector<int> & idxs) {
    const ggml_tensor * c1 = cgraph->nodes[i_c1];
    if (c1->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c1, 0) != 1 || c1->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * state = c1->src[0];
    const ggml_tensor * cur   = c1->src[1];
    const int64_t W = c1->ne[0];
    for (const ggml_tensor * t : { state, cur, c1 }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[0] != W || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    m = {};
    m.h.state = state;
    m.h.cur   = cur;
    m.i_c1    = i_c1;
    idxs.push_back(i_c1);

    const ggml_tensor * source = c1;
    int j = ggml_cuda_find_user(cgraph, c1, i_c1, to);
    if (j < 0) {
        return false;
    }
    if (cgraph->nodes[j]->op == GGML_OP_VIEW) {
        // the extra row: SCALE of row 0, appended
        const ggml_tensor * v0 = cgraph->nodes[j];
        if (v0->view_offs != 0 || ggml_nelements(v0) != W) {
            return false;
        }
        idxs.push_back(j);
        const int js = ggml_cuda_find_user(cgraph, v0, j, to);
        if (js < 0 || cgraph->nodes[js]->op != GGML_OP_SCALE || cgraph->nodes[js]->type != GGML_TYPE_F32) {
            return false;
        }
        const ggml_tensor * z = cgraph->nodes[js];
        idxs.push_back(js);
        const int jr = ggml_cuda_find_user(cgraph, z, js, to);
        if (jr < 0 || cgraph->nodes[jr]->op != GGML_OP_RESHAPE) {
            return false;
        }
        const ggml_tensor * zr = cgraph->nodes[jr];
        idxs.push_back(jr);
        const int jc = ggml_cuda_find_user(cgraph, zr, jr, to);
        if (jc < 0) {
            return false;
        }
        const ggml_tensor * c2 = cgraph->nodes[jc];
        if (c2->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c2, 0) != 1 || c2->src[0] != c1 || c2->src[1] != zr ||
                c2->ne[1] != c1->ne[1] + 1) {
            return false;
        }
        idxs.push_back(jc);
        m.h.extra = z;
        m.overlap = true;
        source = c2;
        j = jc;
    } else {
        j = i_c1; // the GET_ROWS is the first user
    }
    const int jg = ggml_cuda_find_user(cgraph, source, j, to);
    if (jg < 0) {
        return false;
    }
    const ggml_tensor * g = cgraph->nodes[jg];
    if (g->op != GGML_OP_GET_ROWS || g->src[0] != source || g->type != GGML_TYPE_F32 || g->src[1]->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(g->src[1]) || ggml_nelements(g->src[1]) != g->ne[1] || g->ne[2] != 1) {
        return false;
    }
    m.h.idx = g->src[1];
    m.i_g   = jg;
    idxs.push_back(jg);

    // the window [n, hd, nb] before its transpose
    const ggml_tensor * window = nullptr;
    int jw = jg;
    if (m.overlap) {
        if (W % 2 != 0 || g->ne[1] % 2 != 0) {
            return false;
        }
        m.hd = W/2;
        const int64_t n_read = g->ne[1]/2;
        const ggml_tensor * half_r[2] = { nullptr, nullptr };
        int jv = jg;
        for (int k = 0; k < 2; k++) {
            jv = ggml_cuda_find_user(cgraph, g, jv, to);
            if (jv < 0) {
                return false;
            }
            const ggml_tensor * v = cgraph->nodes[jv];
            const size_t offs = k == 0 ? 0 : (size_t) n_read*g->nb[1] + m.hd*sizeof(float);
            if (v->op != GGML_OP_VIEW || v->view_offs != offs || v->ne[0] != m.hd || v->ne[1] != n_read ||
                    v->nb[1] != g->nb[1]) {
                return false;
            }
            idxs.push_back(jv);
            const int jcont = ggml_cuda_find_user(cgraph, v, jv, to);
            if (jcont < 0 || cgraph->nodes[jcont]->op != GGML_OP_CONT) {
                return false;
            }
            idxs.push_back(jcont);
            const int jre = ggml_cuda_find_user(cgraph, cgraph->nodes[jcont], jcont, to);
            if (jre < 0 || cgraph->nodes[jre]->op != GGML_OP_RESHAPE || cgraph->nodes[jre]->ne[0] != m.hd) {
                return false;
            }
            idxs.push_back(jre);
            half_r[k] = cgraph->nodes[jre];
            jw = std::max(jw, jre);
        }
        const int jc3 = ggml_cuda_find_user(cgraph, half_r[0], jw, to);
        if (jc3 < 0) {
            return false;
        }
        const ggml_tensor * c3 = cgraph->nodes[jc3];
        if (c3->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c3, 0) != 1 || c3->src[0] != half_r[0] ||
                c3->src[1] != half_r[1] || !ggml_are_same_shape(half_r[0], half_r[1])) {
            return false;
        }
        m.r  = half_r[0]->ne[1];
        m.nb = half_r[0]->ne[2];
        if (m.r*m.nb != n_read) {
            return false;
        }
        idxs.push_back(jc3);
        window = c3;
        jw = jc3;
    } else {
        const int jre = ggml_cuda_find_user(cgraph, g, jg, to);
        if (jre < 0 || cgraph->nodes[jre]->op != GGML_OP_RESHAPE || cgraph->nodes[jre]->ne[0] != W) {
            return false;
        }
        window = cgraph->nodes[jre];
        m.hd = W;
        m.r  = window->ne[1];
        m.nb = window->ne[2];
        if (m.r*m.nb != g->ne[1]) {
            return false;
        }
        idxs.push_back(jre);
        jw = jre;
    }
    const int jp = ggml_cuda_find_user(cgraph, window, jw, to);
    if (jp < 0) {
        return false;
    }
    const ggml_tensor * perm = cgraph->nodes[jp];
    if (perm->op != GGML_OP_PERMUTE || perm->ne[0] != window->ne[1] || perm->ne[1] != window->ne[0] ||
            perm->nb[0] != window->nb[1] || perm->nb[1] != window->nb[0]) {
        return false;
    }
    idxs.push_back(jp);
    const int jt = ggml_cuda_find_user(cgraph, perm, jp, to);
    if (jt < 0 || cgraph->nodes[jt]->op != GGML_OP_CONT) {
        return false;
    }
    m.t = cgraph->nodes[jt];
    idxs.push_back(jt);
    return true;
}

// The DeepSeek-V4 compressor: the values' half (from the CONCAT at i), the scores' half, SOFT_MAX of the scores, MUL of
//   the values by them, SUM_ROWS. 19 launches for an overlap compressor (8 without), here one at the SUM_ROWS: the
//   chain's nodes before it are skipped and the nodes in between that it does not own (the scores' matmul and position
//   bias) run where they are.
static bool ggml_cuda_dsv4_compress_match(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
        ggml_cuda_dsv4_compress_fold & f) {
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    const int to = std::min(cgraph->n_nodes - 1, i + 96);
    std::vector<int> idxs;
    ggml_cuda_dsv4_half_match kv;
    if (!ggml_cuda_dsv4_parse_half(cgraph, i, to, kv, idxs)) {
        return false;
    }
    const int jm = ggml_cuda_find_user(cgraph, kv.t, idxs.back(), to);
    if (jm < 0) {
        return false;
    }
    const ggml_tensor * mul = cgraph->nodes[jm];
    if (mul->op != GGML_OP_MUL || mul->src[0] != kv.t || mul->src[1]->op != GGML_OP_SOFT_MAX ||
            !ggml_are_same_shape(mul, kv.t)) {
        return false;
    }
    const ggml_tensor * sm = mul->src[1];
    float sm_scale;
    float max_bias;
    memcpy(&sm_scale, (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) sm->op_params + 1, sizeof(float));
    if (sm->src[1] != nullptr || sm->src[2] != nullptr || max_bias != 0.0f || !ggml_are_same_shape(sm, kv.t)) {
        return false;
    }
    // the scores' half: from the CONCAT its window transpose comes from
    int i_sm = -1;
    int i_c1 = -1;
    for (int j = i + 1; j < jm; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == sm) {
            i_sm = j;
        }
        if (i_c1 < 0 && n->op == GGML_OP_CONCAT && std::find(idxs.begin(), idxs.end(), j) == idxs.end()) {
            i_c1 = j;
        }
    }
    if (i_sm < 0 || i_c1 < 0) {
        return false;
    }
    ggml_cuda_dsv4_half_match sc;
    if (!ggml_cuda_dsv4_parse_half(cgraph, i_c1, to, sc, idxs) || sc.t != sm->src[0] || sc.overlap != kv.overlap ||
            sc.hd != kv.hd || sc.r != kv.r || sc.nb != kv.nb) {
        return false;
    }
    const int js = ggml_cuda_find_user(cgraph, mul, jm, to);
    if (js < 0) {
        return false;
    }
    const ggml_tensor * sr = cgraph->nodes[js];
    if (sr->op != GGML_OP_SUM_ROWS || sr->src[0] != mul || sr->type != GGML_TYPE_F32 || !ggml_is_contiguous(sr) ||
            ggml_nelements(sr) != kv.hd*kv.nb) {
        return false;
    }
    const int64_t n = kv.overlap ? 2*kv.r : kv.r;
    const int     nsm = ggml_cuda_info().devices[cuda_ctx->device].nsm;
    // SUM_ROWS reduces a row of more than one warp in another order when its rows do not fill the GPU twice
    if (n > GGML_CUDA_DSV4_COMPRESS_MAX || kv.nb > 65535 || (n > WARP_SIZE && kv.hd*kv.nb/nsm < 2)) {
        return false;
    }
    idxs.push_back(i_sm);
    idxs.push_back(jm);
    idxs.push_back(js);
    std::sort(idxs.begin(), idxs.end());
    if (std::adjacent_find(idxs.begin(), idxs.end()) != idxs.end()) {
        return false;
    }
    std::vector<ggml_op> ops(idxs.size());
    for (size_t k = 0; k < idxs.size(); k++) {
        ops[k] = cgraph->nodes[idxs[k]]->op;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), (int) idxs.size(), ops.data(), &js, 1)) {
        return false;
    }
    // the inputs are read at the SUM_ROWS: ggml-alloc keeps each alive up to the chain node that reads it, nothing after
    //   that may write it (its memory may be reused once the chain is done with it), nor may the output cover it
    const ggml_tensor * inputs[6]  = { kv.h.state, kv.h.cur, kv.h.idx, sc.h.state, sc.h.cur, sc.h.idx };
    const int           readers[6] = { kv.i_c1,    kv.i_c1,  kv.i_g,   sc.i_c1,    sc.i_c1,  sc.i_g   };
    for (int k = 0; k < 6; k++) {
        for (int j = readers[k] + 1; j < js; j++) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (std::binary_search(idxs.begin(), idxs.end(), j) || ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            if (ggml_cuda_tensors_overlap(n, inputs[k])) {
                return false;
            }
        }
        if (ggml_cuda_tensors_overlap(sr, inputs[k])) {
            return false;
        }
    }

    f.target   = js;
    f.skip.assign(idxs.begin(), idxs.end() - 1);
    f.kv       = kv.h;
    f.score    = sc.h;
    f.overlap  = kv.overlap;
    f.hd       = kv.hd;
    f.r        = kv.r;
    f.nb       = kv.nb;
    f.sm_scale = sm_scale;
    return true;
}

// Node i of a folded compressor: true when it is handled here (skipped, or the compressor launched at its SUM_ROWS).
static bool ggml_cuda_dsv4_compress_fold_step(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_DSV4_COMPRESS") != nullptr ||
        (getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION")));
    if (disabled) {
        return false;
    }
    ggml_cuda_dsv4_compress_fold & f = cuda_ctx->dsv4_fold;
    if (f.target < 0) {
        if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !ggml_cuda_dsv4_compress_match(cuda_ctx, cgraph, i, f)) {
            f = {};
            return false;
        }
        return true; // i is the chain's first node
    }
    // a fusion of the nodes in between must not have run past it
    GGML_ASSERT(i <= f.target);
    if (i == f.target) {
        ggml_cuda_dsv4_compress(*cuda_ctx, f, cgraph->nodes[i]);
        f = {};
        return true;
    }
    return std::binary_search(f.skip.begin(), f.skip.end(), i);
}

// A FLASH_ATTN_EXT whose output only the CONT, SIGMOID and MUL after it read, sigmoid(gate) * attn (the attention output
//   gate of qwen35, see ggml_cuda_should_fuse_cont_unary_mul): with a split KV the combine applies the gate and writes the
//   MUL output, so the attention output is not written; else the gate kernel runs after the attention.
static int ggml_cuda_try_fuse_fattn_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_FATTN_GATE") != nullptr;
    ggml_tensor * fa = cgraph->nodes[i];
    if (disabled || fa->op != GGML_OP_FLASH_ATTN_EXT || fa->type != GGML_TYPE_F32 || (fa->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(fa) || ggml_cuda_graph_use_count(cgraph, fa) != 1) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    if (j + 2 >= cgraph->n_nodes) {
        return 0;
    }
    // Inkling 2: the gate is a contiguous product, no CONT: sigmoid(gate) * attn in the UNARY and MUL after the attention,
    //   the gate read as rows of one head as the CONT's source would be
    {
        ggml_tensor * unary = cgraph->nodes[j];
        ggml_tensor * mul   = cgraph->nodes[j + 1];
        const ggml_tensor * gate = unary->src[0];
        const ggml_tensor * attn = mul->op != GGML_OP_MUL ? nullptr : mul->src[1] == unary ? mul->src[0] : mul->src[0] == unary ? mul->src[1] : nullptr;
        if (unary->op == GGML_OP_UNARY && ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID && attn != nullptr &&
                ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_UNARY, GGML_OP_MUL }, { j + 1 }) &&
                gate->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) && ggml_nelements(gate) == ggml_nelements(fa) &&
                (attn->op == GGML_OP_RESHAPE || attn->op == GGML_OP_VIEW) && attn->view_src == fa && attn->view_offs == 0 &&
                !(attn->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_cuda_graph_use_count(cgraph, attn) == 1 &&
                mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, attn) &&
                ggml_cuda_same_or_disjoint(mul, gate) && ggml_cuda_same_or_disjoint(mul, attn)) {
            // the gate as [head dim, heads x tokens], and a CONT of it for the combine and the gate kernel to read; each thread
            //   reads the gate and the attention at the element it writes, so the output may sit on either
            ggml_tensor gate_rows = *gate;
            gate_rows.ne[0] = fa->ne[0];
            gate_rows.ne[1] = ggml_nelements(gate) / fa->ne[0];
            gate_rows.ne[2] = gate_rows.ne[3] = 1;
            gate_rows.nb[1] = gate_rows.ne[0]*sizeof(float);
            gate_rows.nb[2] = gate_rows.nb[3] = gate_rows.ne[1]*gate_rows.nb[1];
            ggml_tensor cont_rows = gate_rows;
            cont_rows.op     = GGML_OP_CONT;
            cont_rows.src[0] = &gate_rows;

            static const bool no_gate_q8_1 = getenv("GGML_CUDA_NO_GATE_Q8_1") != nullptr;
            if (!no_gate_q8_1) {
                ggml_cuda_q8_1_request(cuda_ctx, cgraph, j + 1);
            }
            cuda_ctx->fattn_gate = { &cont_rows, mul, false };
            ggml_cuda_flash_attn_ext(*cuda_ctx, fa);
            const bool done = cuda_ctx->fattn_gate.done;
            cuda_ctx->fattn_gate = {};
            if (!done) {
                ggml_cuda_op_cont_unary_mul(*cuda_ctx, &cont_rows, unary, mul);
            }
            return j + 1 - i;
        }
    }
    ggml_tensor * cont  = cgraph->nodes[j];
    ggml_tensor * unary = cgraph->nodes[j + 1];
    ggml_tensor * mul   = cgraph->nodes[j + 2];
    if (!ggml_cuda_should_fuse_cont_unary_mul(cont, unary, mul) || ggml_get_unary_op(unary) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    const int outputs[1] = { j + 2 };
    const enum ggml_op ops[3] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const ggml_tensor * attn = mul->src[0] == unary ? mul->src[1] : mul->src[0];
    // the gate rows are those of the attention output: one per head and token
    if (!ggml_can_fuse_subgraph(cgraph, j, 3, ops, outputs, 1) || cont->src[0]->ne[0] != fa->ne[0] ||
            (attn->op != GGML_OP_RESHAPE && attn->op != GGML_OP_VIEW) || attn->view_src != fa || attn->view_offs != 0 ||
            (attn->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_graph_use_count(cgraph, attn) != 1) {
        return 0;
    }

    static const bool no_gate_q8_1 = getenv("GGML_CUDA_NO_GATE_Q8_1") != nullptr;
    if (!no_gate_q8_1) {
        ggml_cuda_q8_1_request(cuda_ctx, cgraph, j + 2);
    }
    cuda_ctx->fattn_gate = { cont, mul, false };
    ggml_cuda_flash_attn_ext(*cuda_ctx, fa);
    const bool done = cuda_ctx->fattn_gate.done;
    cuda_ctx->fattn_gate = {};
    if (!done) {
        ggml_cuda_op_cont_unary_mul(*cuda_ctx, cont, unary, mul);
    }
    return j + 2 - i;
}

// DeepSeek V4 before a block: the MUL -> [VIEW] -> ADD -> SIGMOID -> SCALE chain at i of the stream weights that the
//   DSV4_HC_PRE after it mixes the streams with, as ggml_cuda_op_dsv4_hc_pre_coef fuses them: the number of nodes from i to
//   that DSV4_HC_PRE (the ADD at n - 3, the SCALE at n - 1), or 0
static int ggml_cuda_match_hc_pre_coef(const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL) {
        return 0;
    }
    for (const bool with_view : { true, false }) {
        const int n_ops = with_view ? 5 : 4;
        const int i_pre = i + n_ops;
        const bool ops_match = with_view ?
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE,
                GGML_OP_DSV4_HC_PRE }, { i_pre }) :
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE,
                GGML_OP_DSV4_HC_PRE }, { i_pre });
        if (!ops_match) {
            continue;
        }
        const ggml_tensor * add   = cgraph->nodes[i + n_ops - 3];
        const ggml_tensor * sig   = cgraph->nodes[i + n_ops - 2];
        const ggml_tensor * scale = cgraph->nodes[i + n_ops - 1];
        const ggml_tensor * pre   = cgraph->nodes[i_pre];
        const ggml_tensor * mixes = node->src[0];
        const ggml_tensor * m     = node->src[1];
        const ggml_tensor * a     = add->src[1];
        const ggml_tensor * x     = pre->src[0];
        const int64_t hc = x->ne[1];
        const bool ok = add->src[0] == node && a != node && sig->src[0] == add && scale->src[0] == sig &&
            (!with_view || a == cgraph->nodes[i + 1]) && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            pre->src[1] == scale && ggml_get_op_params_i32(pre, 1) == 0 &&
            mixes->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
            mixes->ne[0] == hc && mixes->nb[0] == sizeof(float) && ggml_nrows(mixes) == mixes->ne[1] &&
            ggml_is_contiguous(m) && ggml_nrows(m) == 1 && hc % m->ne[0] == 0 &&
            ggml_is_contiguous(a) && ggml_nrows(a) == 1 && hc % a->ne[0] == 0 &&
            ggml_are_same_shape(node, mixes) && ggml_are_same_shape(add, node) && ggml_are_same_shape(scale, node) &&
            hc <= 4 && x->type == GGML_TYPE_F32 && x->ne[2] <= 8 && scale->ne[1] == x->ne[2] && pre->type == GGML_TYPE_F32 &&
            !ggml_cuda_tensors_overlap(pre, x) && !ggml_cuda_tensors_overlap(pre, mixes) &&
            !ggml_cuda_tensors_overlap(pre, m) && !ggml_cuda_tensors_overlap(pre, a);
        if (ok) {
            return n_ops;
        }
    }
    return 0;
}

// the next node at or after j that runs
static int ggml_cuda_next_op(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    return j;
}

// t has one reader and is no output: a launch may leave it out
static bool ggml_cuda_is_inner(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    return ggml_cuda_graph_use_count(cgraph, t) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
}

// A hyper-connection combine and the norm + mixes matvec of the next block that reads its streams as one row (GLM-5.3,
//   DeepSeek-V4, and without comb hy_v4_flash), one token: one launch that also writes the combine's dst. fold: the nodes that make its post
//   weights and comb, computed in the launch too (see ggml_cuda_should_fold_dsv4_hc_post). The nodes after i the launch
//   covers, or 0.
// an all-reduce whose lines the launch polls: of the tensor t, args nullptr: nothing runs, only the nodes are counted
struct ggml_cuda_hc_post_ar {
    const ggml_tensor *            t    = nullptr;
    const ggml_cuda_ar_fold_args * args = nullptr;
};

static int ggml_cuda_try_fuse_hc_post(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i,
        const ggml_cuda_hc_post_fold * fold, const ggml_cuda_hc_post_ar * ar = nullptr) {
    ggml_tensor * node = cgraph->nodes[i];
    // an engram of the streams (hy_v4_flash) goes along with all of the launch or not at all: i_s is what the norm reads.
    //   GGML_CUDA_NO_HC_POST_ENGRAM=1 turns it off.
    static const bool no_engram = getenv("GGML_CUDA_NO_HC_POST_ENGRAM") != nullptr;
    ggml_cuda_engram_args engram = {};
    int i_s = i;
    if (node->op == GGML_OP_DSV4_HC_POST && fold != nullptr && !no_engram && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(cgraph, i) == 2) {
        const int i_e  = ggml_cuda_next_op(cgraph, i + 1);
        const int last = i_e < cgraph->n_nodes ? ggml_cuda_match_engram(cgraph, i_e, engram) : -1;
        if (last >= 0 && engram.x == node) {
            i_s = last;
        }
    }
    if (node->op == GGML_OP_DSV4_HC_POST && i_s + 3 < cgraph->n_nodes) {
        ggml_tensor * streams = cgraph->nodes[i_s];
        ggml_tensor * flat    = cgraph->nodes[i_s + 1];
        ggml_tensor * norm    = cgraph->nodes[i_s + 2];
        ggml_tensor * mm      = cgraph->nodes[i_s + 3];
        if (ggml_cuda_is_view_or_noop(flat) && flat->src[0] == streams && norm->src[0] == flat &&
                ggml_node_get_use_count(cgraph, i_s + 2) == 1 && (norm->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (norm->flags & GGML_TENSOR_FLAG_COMPUTE) && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !ggml_cuda_mm_is_ext(mm) && ggml_cuda_should_fuse_dsv4_hc_post_rms_norm_mul_mat(node, norm, mm, streams)) {
            // and the stream weights, mix, norm and weight of the next block's input that read the mixes, in the last
            //   block of the launch: the views of the mixes and of the weights between
            int i_mul = i_s + 4;
            while (i_mul < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i_mul])) {
                i_mul++;
            }
            static const bool no_hc_pre_coef = getenv("GGML_CUDA_NO_HC_PRE_COEF") != nullptr;
            const int n_coef = i_mul < cgraph->n_nodes && !no_hc_pre_coef ? ggml_cuda_match_hc_pre_coef(cgraph, i_mul) : 0;
            const int i_pre  = i_mul + n_coef;
            if (n_coef > 0 && i_pre + 2 < cgraph->n_nodes) {
                ggml_tensor * mul_w = cgraph->nodes[i_mul];
                ggml_tensor * add_w = cgraph->nodes[i_pre - 3];
                ggml_tensor * scl_w = cgraph->nodes[i_pre - 1];
                ggml_tensor * pre   = cgraph->nodes[i_pre];
                ggml_tensor * norm2 = cgraph->nodes[i_pre + 1];
                ggml_tensor * mul2  = cgraph->nodes[i_pre + 2];
                const int  pre_uses = ggml_node_get_use_count(cgraph, i_pre);
                const bool pre_out  = pre_uses > 1 || (pre->flags & GGML_TENSOR_FLAG_OUTPUT);
                if ((norm2->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        (norm2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i_pre + 1) == 1 &&
                        pre_uses >= 1 && ggml_cuda_should_fuse_dsv4_hc_post_pre(streams, mm, mul_w, add_w, scl_w, pre, norm2, mul2, pre_out)) {
                    if (ar != nullptr) {
                        const ggml_tensor * x = ggml_cuda_dsv4_hc_post_ar_input(node, fold);
                        if (x == nullptr || x->data != ar->t->data || ggml_nelements(x) != ggml_nelements(ar->t)) {
                            return 0;
                        }
                    }
                    if (i_s != i && !ggml_cuda_op_dsv4_hc_post_engram_pre(*cuda_ctx, node, engram, streams, norm, mm, mul_w, add_w, scl_w, pre, pre_out,
                            norm2, mul2, fold, nullptr, true)) {
                        return 0;
                    }
                    if (i_s != i && (ar == nullptr || ar->args != nullptr)) {
                        ggml_cuda_q8_1_request(cuda_ctx, cgraph, i_pre + 2);
                        ggml_cuda_op_dsv4_hc_post_engram_pre(*cuda_ctx, node, engram, streams, norm, mm, mul_w, add_w, scl_w, pre, pre_out,
                            norm2, mul2, fold, ar != nullptr ? ar->args : nullptr, false);
                    } else if (ar == nullptr || ar->args != nullptr) {
                        ggml_cuda_q8_1_request(cuda_ctx, cgraph, i_pre + 2);
                        ggml_cuda_op_dsv4_hc_post_pre(*cuda_ctx, node, norm, mm, mul_w, add_w, scl_w, pre, pre_out, norm2, mul2, fold,
                            ar != nullptr ? ar->args : nullptr);
                    }
                    return i_pre + 2 - i;
                }
            }
            if (ar != nullptr || i_s != i) {
                return 0;
            }
            ggml_cuda_op_dsv4_hc_post_rms_norm_mul_mat(*cuda_ctx, node, norm, mm, fold);
            return 3;
        }
    }
    return 0;
}

// The MUL -> ADD -> SIGMOID -> SCALE at i of the post weights of the DSV4_HC_POST after it (the add's bias view between
//   the mul and the add, or not), as ggml_cuda_op_mul_add_sigmoid_scale fuses them: the number of nodes, or 0
static int ggml_cuda_match_mul_add_sigmoid_scale(const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL) {
        return 0;
    }
    for (const bool with_view : { true, false }) {
        const int n_ops = with_view ? 5 : 4;
        const bool ops_match = with_view ?
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE }, { i + 4 }) :
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE }, { i + 3 });
        if (!ops_match) {
            continue;
        }
        const ggml_tensor * add   = cgraph->nodes[i + n_ops - 3];
        const ggml_tensor * sig   = cgraph->nodes[i + n_ops - 2];
        const ggml_tensor * scale = cgraph->nodes[i + n_ops - 1];
        const ggml_tensor * x = node->src[0];
        const ggml_tensor * m = node->src[1];
        const ggml_tensor * a = add->src[1];
        const bool ok = add->src[0] == node && a != node && sig->src[0] == add && scale->src[0] == sig &&
            (!with_view || a == cgraph->nodes[i + 1]) &&
            ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            x->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && sig->type == GGML_TYPE_F32 &&
            scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
            ggml_are_same_shape(x, node) && ggml_are_same_shape(node, add) && ggml_are_same_shape(add, scale) &&
            x->nb[0] == sizeof(float) && ggml_nrows(x) == x->ne[1] &&
            ggml_is_contiguous(m) && ggml_nrows(m) == 1 && x->ne[0] % m->ne[0] == 0 &&
            ggml_is_contiguous(a) && ggml_nrows(a) == 1 && x->ne[0] % a->ne[0] == 0;
        if (ok) {
            return n_ops;
        }
    }
    return 0;
}

// The post weights (MUL..SCALE at i, then the DSV4_HC_COMB or, without one, a second SCALE) of a combine that
//   ggml_cuda_try_fuse_hc_post takes, computed in its launch: they are read by nothing else. norm, norm_mul: the RMS_NORM
//   and MUL before them that make the input of a combine without comb, or null. The nodes after i the launch covers, or 0.
static int ggml_cuda_try_fuse_hc_post_fold(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i,
        const ggml_tensor * norm, const ggml_tensor * norm_mul, const ggml_cuda_hc_post_ar * ar = nullptr) {
    const int n_ms = ggml_cuda_match_mul_add_sigmoid_scale(cgraph, i);
    if (n_ms == 0) {
        return 0;
    }
    const auto inner = [&](const int j) {
        return (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && ggml_cuda_is_inner(cgraph, cgraph->nodes[j]);
    };
    const int i_scale = i + n_ms - 1;
    const int j = ggml_cuda_next_op(cgraph, i_scale + 1);
    if (j >= cgraph->n_nodes || !inner(i_scale)) {
        return 0;
    }
    ggml_cuda_hc_post_fold fold;
    fold.mul      = cgraph->nodes[i];
    fold.add      = cgraph->nodes[i + n_ms - 3];
    fold.scale    = cgraph->nodes[i_scale];
    fold.norm     = norm;
    fold.norm_mul = norm_mul;
    int k = j;
    if (cgraph->nodes[j]->op == GGML_OP_DSV4_HC_COMB) {
        fold.comb = cgraph->nodes[j];
    } else if (cgraph->nodes[j]->op == GGML_OP_SCALE && cgraph->nodes[j]->src[0] == fold.scale) {
        fold.scale2 = cgraph->nodes[j];
    }
    if (fold.comb != nullptr || fold.scale2 != nullptr) {
        if (!inner(j)) {
            return 0;
        }
        k = ggml_cuda_next_op(cgraph, j + 1);
    }
    if (k >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * post = cgraph->nodes[k];
    if (post->op != GGML_OP_DSV4_HC_POST || (post->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !ggml_cuda_should_fold_dsv4_hc_post(post, fold)) {
        return 0;
    }
    const int n = ggml_cuda_try_fuse_hc_post(cuda_ctx, cgraph, k, &fold, ar);
    return n > 0 ? k - i + n : 0;
}

// the same from the RMS_NORM at i whose MUL is the input of the combine
static int ggml_cuda_try_fuse_hc_post_norm_fold(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i,
        const ggml_cuda_hc_post_ar * ar = nullptr) {
    const ggml_tensor * norm = cgraph->nodes[i];
    if (norm->op != GGML_OP_RMS_NORM || ggml_nrows(norm) != 1 || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    const int           j   = ggml_cuda_next_op(cgraph, i + 2);
    if (mul->op != GGML_OP_MUL || mul->src[0] != norm || j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL) {
        return 0;
    }
    for (int k = i; k < i + 2; ++k) {
        if ((cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_cuda_is_inner(cgraph, cgraph->nodes[k])) {
            return 0;
        }
    }
    const int n = ggml_cuda_try_fuse_hc_post_fold(cuda_ctx, cgraph, j, norm, mul, ar);
    return n > 0 ? j - i + n : 0;
}

// The gated output norm of a gated delta net layer at i (RMS_NORM, MUL, SILU, MUL, which ggml_cuda_op_rms_norm_gated runs
//   as one launch) computed in the launch of the one-token f16 matmul that reads it (ssm_out): each block normalizes the
//   norm's input as it reads it, which saves the norm's launch. Only for a matmul with nothing fused after it but an
//   all-reduce (an add would fuse into it on its own). GGML_CUDA_NO_NORM_FOLD=1 runs the norm on its own. The nodes after
//   i the launch covers, or 0.
static int ggml_cuda_try_fuse_norm_gated_mm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool no_fold = getenv("GGML_CUDA_NO_NORM_FOLD") != nullptr;
    if (no_fold || !cuda_ctx->stream_context().concurrent_events.empty() ||
            ggml_get_unary_op(cgraph->nodes[i + 2]) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * rms_norm = cgraph->nodes[i];
    const ggml_tensor * mul      = cgraph->nodes[i + 1];
    const ggml_tensor * unary    = cgraph->nodes[i + 2];

    // the matmul reads the norm's output through reshapes, with nothing between them
    enum ggml_op ops[8] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const ggml_tensor * y = cgraph->nodes[i + 3];
    int j = i + 4;
    while (j < cgraph->n_nodes && j - i < 7 && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == y) {
        ops[j - i] = GGML_OP_RESHAPE;
        y = cgraph->nodes[j++];
    }
    if (j >= cgraph->n_nodes || j - i >= 8) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[j];
    ops[j - i] = GGML_OP_MUL_MAT;
    const int outputs[1] = { j };
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != y || !ggml_can_fuse_subgraph(cgraph, i, j - i + 1, ops, outputs, 1) ||
            (j + 1 < cgraph->n_nodes && ggml_can_fuse(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_ADD }))) {
        return 0;
    }

    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * z = unary->src[0];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    // the blocks read x and z all along, so the matmul's dst must not hold them
    if (!ggml_cuda_should_fuse_mul_mat_vec_f(mm) || ggml_cuda_op_mul_mat_use_fwht(mm) ||
            ggml_cuda_mul_mat_choose(*cuda_ctx, mm->src[0], mm->src[1], mm) != GGML_CUDA_MUL_MAT_PATH_MMVF ||
            !ggml_cuda_mul_mat_vec_f_norm_gated(mm->src[0], mm->src[1], mm, x, z, w) ||
            ggml_cuda_tensors_overlap(mm, x) || ggml_cuda_tensors_overlap(mm, z)) {
        return 0;
    }

    ggml_cuda_mm_fusion_args_host fusion_data{};
    fusion_data.norm_x = x;
    fusion_data.norm_z = z;
    fusion_data.norm_w = w;
    memcpy(&fusion_data.norm_eps, rms_norm->op_params, sizeof(float));
    ggml_cuda_mul_mat_vec_f(*cuda_ctx, mm->src[0], mm->src[1], nullptr, mm, &fusion_data);
    return j - i;
}

// A gate/up FFN with biases whose gate matmul runs on cuBLAS: ADD(up, b_up), MUL_MAT gate, ADD(gate, b_gate), GLU (the
//   minimax_music3 DiT). The gate matmul runs here and the two ADDs are skipped; the GLU, left to the main loop so that
//   ggml_cuda_glu_with_f16_copy still writes the f16 copy for the down matmul, adds the bias rows as it reads the matmul
//   outputs (each sum rounded as the ADD apart). Returns the nodes consumed: the two ADDs and the matmul.
//   GGML_CUDA_NO_GLU_BIAS=1 runs them apart.
static int ggml_cuda_try_fuse_glu_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_GLU_BIAS") != nullptr;
    if (disabled || i + 3 >= cgraph->n_nodes || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * add_a = cgraph->nodes[i];
    ggml_tensor * mm    = cgraph->nodes[i + 1];
    ggml_tensor * add_b = cgraph->nodes[i + 2];
    ggml_tensor * glu   = cgraph->nodes[i + 3];
    const ggml_op ops[4]     = { GGML_OP_ADD, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_GLU };
    const int     outputs[2] = { i + 1, i + 3 };
    // the ADDs feed nothing but the GLU; the q8_1 copy of a GLU of a few rows is not written by the biased kernel
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, outputs, 2) || glu->src[1] == nullptr ||
            !ggml_cuda_op_glu_f16_copy_supported(glu) || ggml_nrows(glu) <= MMVQ_MAX_BATCH_SIZE ||
            !((glu->src[0] == add_a && glu->src[1] == add_b) || (glu->src[0] == add_b && glu->src[1] == add_a))) {
        return 0;
    }
    // the input and the bias row of an ADD of one row to a whole f32 tensor of rows
    const auto split = [](const ggml_tensor * add, const ggml_tensor *& in, const float *& b) {
        for (int s : { 0, 1 }) {
            const ggml_tensor * t  = add->src[s];
            const ggml_tensor * bb = add->src[1 - s];
            if (t->type == GGML_TYPE_F32 && bb->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && ggml_are_same_shape(t, add) &&
                    ggml_is_contiguous(t) && ggml_is_contiguous(bb) && bb->ne[0] == add->ne[0] && ggml_nrows(bb) == 1 && ggml_nrows(add) > 1) {
                in = t;
                b  = (const float *) bb->data;
                return true;
            }
        }
        return false;
    };
    const ggml_tensor * in_a = nullptr;
    const ggml_tensor * in_b = nullptr;
    const float *       b_a  = nullptr;
    const float *       b_b  = nullptr;
    if (!split(add_a, in_a, b_a) || !split(add_b, in_b, b_b) || in_b != mm || in_a == mm || !ggml_is_contiguous(glu)) {
        return 0;
    }
    // the gate matmul goes where ggml_cuda_mul_mat would run it on cuBLAS (fusions of a matmul with its bias are for
    //   fewer tokens); its output must not land on the up output the GLU still reads, and the GLU writes over an input
    //   only exactly (same layout: all contiguous, same shape)
    if (ggml_cuda_mm_is_ext(mm) || ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE || ggml_cuda_op_mul_mat_use_fwht(mm) ||
            ggml_cuda_mul_mat_choose(*cuda_ctx, mm->src[0], mm->src[1], mm) != GGML_CUDA_MUL_MAT_PATH_CUBLAS ||
            ggml_cuda_tensors_overlap(mm, in_a) || !ggml_cuda_same_or_disjoint(glu, in_a) || !ggml_cuda_same_or_disjoint(glu, mm)) {
        return 0;
    }
    if (!ggml_cuda_compute_forward(*cuda_ctx, mm)) {
        GGML_ABORT("%s: the gate matmul %s failed", __func__, mm->name);
    }
    const bool a_first = glu->src[0] == add_a;
    cuda_ctx->glu_bias = { glu, a_first ? in_a : in_b, a_first ? b_a : b_b, a_first ? in_b : in_a, a_first ? b_b : b_a };
    return 2;
}

// a view or reshape that only relabels its source, followed back to the tensor it views
static const ggml_tensor * ggml_cuda_mla_unview(const ggml_tensor * t) {
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || (t->op == GGML_OP_VIEW && t->view_offs == 0 && t->src[0] != nullptr &&
            ggml_nelements(t) == ggml_nelements(t->src[0]) && ggml_is_contiguous(t) && ggml_is_contiguous(t->src[0])))) {
        t = t->src[0];
    }
    return t;
}

static bool ggml_cuda_mla_rows_disabled() {
    static const bool disabled = getenv("GGML_CUDA_NO_MLA_ROWS") != nullptr;
    return disabled;
}

// MLA, the latent cache row of each token in one launch (ggml_cuda_op_mla_kv_row): from the RMS_NORM of the latent at i,
//   the MUL by its weight, an optional SCALE, the ROPE of the rope part (hy_v4_flash: with the copies that put its
//   interleaved pairs in two halves), the CONCAT of both and its SET_ROWS into the cache, views between; five launches
//   before, seven with the copies. GGML_CUDA_NO_MLA_ROWS=1 turns it and ggml_cuda_try_fuse_mla_q off.
//   Returns the nodes to skip.
static int ggml_cuda_match_mla_kv_row(ggml_cgraph * cgraph, const int i, ggml_cuda_mla_kv_row & kv) {
    ggml_tensor * norm = cgraph->nodes[i];
    if (ggml_cuda_mla_rows_disabled() || norm->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    const ggml_tensor * mul      = nullptr;
    const ggml_tensor * scale    = nullptr;
    const ggml_tensor * rope     = nullptr;
    const ggml_tensor * concat   = nullptr;
    ggml_tensor *       set_rows = nullptr;

    constexpr int max_nodes = 20;
    int          idxs[max_nodes];
    enum ggml_op ops[max_nodes];
    int          n      = 0;
    int          n_cont = 0;
    idxs[n] = i;
    ops[n++] = GGML_OP_RMS_NORM;
    for (int k = i + 1; k < cgraph->n_nodes && n < max_nodes && set_rows == nullptr; k++) {
        ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE) {
            // a view of a node of the fusion is part of it, a view of another tensor (the rope part of the projection)
            //   is an input
            bool inner = false;
            for (int j = 0; j < n && !inner; j++) {
                inner = cgraph->nodes[idxs[j]] == t->src[0];
            }
            if (!inner) {
                continue;
            }
        } else if (mul == nullptr) {
            if (t->op != GGML_OP_MUL) {
                return 0;
            }
            mul = t;
        } else if (scale == nullptr && rope == nullptr && t->op == GGML_OP_SCALE) {
            scale = t;
        } else if (rope == nullptr) {
            if (t->op != GGML_OP_ROPE && t->op != GGML_OP_CONT) {
                return 0;
            }
            rope = t->op == GGML_OP_ROPE ? t : nullptr;
            n_cont += t->op == GGML_OP_CONT;
        } else if (concat == nullptr) {
            if (t->op != GGML_OP_CONCAT) {
                return 0;
            }
            concat = t;
        } else {
            if (t->op != GGML_OP_SET_ROWS) {
                return 0;
            }
            set_rows = t;
        }
        idxs[n] = k;
        ops[n++] = t->op;
    }
    if (set_rows == nullptr) {
        return 0;
    }

    // the copies are those of the rope part or none
    const ggml_tensor * rope_src = n_cont == 0 ? rope->src[0] : n_cont == 2 ? ggml_cuda_rope_pairs_src(rope) : nullptr;
    if (rope_src == nullptr) {
        return 0;
    }

    const ggml_tensor * a = norm->src[0];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const int64_t na = a->ne[0];
    const int64_t nt = ggml_nrows(a);
    float bias = 0.0f;
    if (scale != nullptr) {
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
    }
    const ggml_tensor * normed = scale != nullptr ? scale : mul;
    const ggml_tensor * idx    = set_rows->src[1];
    if (a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) || a->ne[1] != nt || norm->type != GGML_TYPE_F32 ||
            (mul->src[0] != norm && mul->src[1] != norm) || mul->type != GGML_TYPE_F32 ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != na ||
            (scale != nullptr && (scale->src[0] != mul || bias != 0.0f)) ||
            !ggml_cuda_mla_rope_supported(rope) || rope->ne[1] != 1 || rope->ne[2] != nt ||
            concat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(concat, 0) != 0 || concat->src[1] != rope ||
            ggml_cuda_mla_unview(concat->src[0]) != normed || concat->ne[0] != na + rope->ne[0] || concat->ne[1] != 1 ||
            concat->ne[2] != nt || ggml_cuda_mla_unview(set_rows->src[0]) != concat ||
            (set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_F32 &&
                // q8_0: the row in shared memory, whole blocks
                (set_rows->type != GGML_TYPE_Q8_0 || concat->ne[0] % QK8_0 != 0 || concat->ne[0] > 8192)) ||
            set_rows->ne[0] != concat->ne[0] ||
            set_rows->nb[0] != ggml_type_size(set_rows->type) || set_rows->nb[1] % ggml_type_size(set_rows->type) != 0 ||
            idx->type != GGML_TYPE_I64 || !ggml_is_contiguous(idx) || ggml_nelements(idx) != nt) {
        return 0;
    }
    const int out = idxs[n - 1];
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, &out, 1)) {
        return 0;
    }
    kv = { norm, mul, scale, rope, rope_src, set_rows };
    return out - i;
}

static int ggml_cuda_try_fuse_mla_kv_row(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_cuda_mla_kv_row kv;
    const int n_skip = cuda_ctx->stream_context().concurrent_events.empty() ? ggml_cuda_match_mla_kv_row(cgraph, i, kv) : 0;
    if (n_skip > 0) {
        ggml_cuda_op_mla_kv_row(*cuda_ctx, kv);
    }
    return n_skip;
}

// MLA, the query in one launch (ggml_cuda_op_mla_q): from the ROPE of the rope part at i, the CONCAT after the absorbed
//   nope part and an optional SCALE of both; two or three launches before. In hy_v4_flash from the first CONT of the rope
//   part, which puts its interleaved pairs in two halves, or from that of the nope part (its indexer): five or six.
struct ggml_cuda_mla_q_match {
    const ggml_tensor * nope     = nullptr;
    const ggml_tensor * rope     = nullptr;
    const ggml_tensor * rope_src = nullptr;
    const ggml_tensor * concat   = nullptr;
    const ggml_tensor * scale    = nullptr;
    int                 last     = -1; // the node that the launch writes
};

static bool ggml_cuda_match_mla_q(const ggml_cgraph * cgraph, const int i, ggml_cuda_mla_q_match & m) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (ggml_cuda_mla_rows_disabled() || (node->op != GGML_OP_ROPE && node->op != GGML_OP_CONT)) {
        return false;
    }
    m = {};
    constexpr int max_nodes = 14;
    int          idxs[max_nodes];
    enum ggml_op ops[max_nodes];
    int          n = 0;
    const auto inner = [&](const ggml_tensor * t) {
        for (int k = 0; k < n; k++) {
            if (cgraph->nodes[idxs[k]] == t) {
                return true;
            }
        }
        return false;
    };
    for (int k = i; k < cgraph->n_nodes && n < max_nodes && m.concat == nullptr; k++) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(t) && !inner(t->src[0])) {
            continue;
        }
        if (m.rope != nullptr) {
            if (t->op != GGML_OP_CONCAT) {
                return false;
            }
            m.concat = t;
        } else if (t->op == GGML_OP_ROPE) {
            m.rope = t;
        } else if (t->op != GGML_OP_CONT && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE) {
            return false;
        }
        idxs[n]  = k;
        ops[n++] = t->op;
    }
    const ggml_tensor * rope   = m.rope;
    const ggml_tensor * concat = m.concat;
    if (concat == nullptr || !ggml_cuda_mla_rope_supported(rope) || concat->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(concat, 0) != 0 || concat->src[1] != rope || concat->ne[3] != 1) {
        return false;
    }
    m.last = idxs[n - 1];
    if (m.last + 1 < cgraph->n_nodes && n < max_nodes) {
        const ggml_tensor * t = cgraph->nodes[m.last + 1];
        if (t->op == GGML_OP_SCALE && t->src[0] == concat && ggml_get_op_params_f32(t, 1) == 0.0f) {
            m.scale  = t;
            m.last  += 1;
            idxs[n]  = m.last;
            ops[n++] = t->op;
        }
    }
    m.nope     = concat->src[0];
    m.rope_src = rope->src[0];
    if (node->op == GGML_OP_CONT) {
        m.rope_src = ggml_cuda_rope_pairs_src(rope);
        if (m.rope_src == nullptr || !inner(rope->src[0]->src[0]->src[0]->src[0]->src[0])) {
            return false;
        }
        if (inner(m.nope)) {
            if (m.nope->op != GGML_OP_CONT) {
                return false;
            }
            m.nope = m.nope->src[0];
        }
    }
    const ggml_tensor * a   = m.nope;
    const ggml_tensor * dst = cgraph->nodes[m.last];
    return a->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && a->ne[1] == rope->ne[1] && a->ne[2] == rope->ne[2] &&
        concat->ne[0] == a->ne[0] + rope->ne[0] && ggml_is_contiguous(dst) && dst->type == GGML_TYPE_F32 &&
        ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, &m.last, 1);
}

// The launch of one token also writes the cache row whose nodes come next (GGML_CUDA_NO_MLA_Q_KV=1: a launch of its own).
//   Returns the nodes to skip.
static int ggml_cuda_try_fuse_mla_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_cuda_mla_q_match m;
    if (!cuda_ctx->stream_context().concurrent_events.empty() || !ggml_cuda_match_mla_q(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * dst = cgraph->nodes[m.last];
    if (ggml_cuda_tensors_overlap(dst, m.nope) || ggml_cuda_tensors_overlap(dst, m.rope_src) ||
            ggml_cuda_tensors_overlap(dst, m.rope->src[1])) {
        return 0;
    }

    static const bool no_kv = getenv("GGML_CUDA_NO_MLA_Q_KV") != nullptr;
    ggml_cuda_mla_kv_row kv;
    const int next = ggml_cuda_next_op(cgraph, m.last + 1);
    int n_kv = 0;
    if (!no_kv && dst->ne[2] == 1 && next < cgraph->n_nodes) {
        n_kv = ggml_cuda_match_mla_kv_row(cgraph, next, kv);
        // the row reads nothing the query writes, and the other way round
        if (n_kv > 0 && (ggml_nrows(kv.norm->src[0]) != 1 ||
                    ((ggml_get_op_params_i32(kv.rope, 2) ^ ggml_get_op_params_i32(m.rope, 2)) & GGML_ROPE_TYPE_MROPE) != 0 ||
                    ggml_cuda_tensors_overlap(dst, kv.norm->src[0]) || ggml_cuda_tensors_overlap(dst, kv.rope_src) ||
                    ggml_cuda_tensors_overlap(dst, kv.mul->src[0] == kv.norm ? kv.mul->src[1] : kv.mul->src[0]) ||
                    ggml_cuda_tensors_overlap(dst, kv.rope->src[1]) || ggml_cuda_tensors_overlap(dst, kv.set_rows->src[1]) ||
                    ggml_cuda_tensors_overlap(dst, kv.set_rows) || ggml_cuda_tensors_overlap(kv.set_rows, m.nope) ||
                    ggml_cuda_tensors_overlap(kv.set_rows, m.rope_src))) {
            n_kv = 0;
        }
    }
    ggml_cuda_op_mla_q(*cuda_ctx, m.nope, m.rope, m.rope_src, m.concat, m.scale, n_kv > 0 ? &kv : nullptr);
    return n_kv > 0 ? next + n_kv - i : m.last - i;
}

// The start of an attention of MLA at one token in one launch (ggml_cuda_mmvq_mla_front): from the first of the matmuls that read the
//   same input at i, those of the query and the latent cache row and maybe of a gate, over the norm and the heads of the query to
//   the nodes of ggml_cuda_match_mla_q and ggml_cuda_match_mla_kv_row. The nodes after i it covers, or 0.
//   GGML_CUDA_NO_MMVQ_MLA_FRONT=1 turns it off.
static int ggml_cuda_try_fuse_mla_front(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_MLA_FRONT") != nullptr;
    const ggml_tensor * node = cgraph->nodes[i];
    if (disabled || node->op != GGML_OP_MUL_MAT || !ggml_cuda_mmvq_group_type(node->src[0]->type) || node->src[1]->type != GGML_TYPE_F32 ||
            ggml_nrows(node->src[1]) != 1 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const auto at = [&](const int j) -> ggml_tensor * { return j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr; };
    const auto is = [](const ggml_tensor * t, const ggml_op op) { return t != nullptr && t->op == op && t->type == GGML_TYPE_F32; };
    // t is a view of the values of root from value offs on
    const auto view_of = [](const ggml_tensor * t, const ggml_tensor * root, const int64_t offs) {
        return t->view_src == root && t->view_offs == offs*sizeof(float) && t->nb[0] == sizeof(float);
    };
    const ggml_tensor * y = node->src[1];
    const ggml_tensor * down[3] = { nullptr };
    int i_down[3];
    int n = 0;
    int j = i;
    for (; n < 3 && is(at(j), GGML_OP_MUL_MAT) && at(j)->src[1] == y; j = ggml_cuda_next_op(cgraph, j + 1)) {
        i_down[n] = j;
        down[n++] = at(j);
    }
    const ggml_tensor * norm = at(j);
    if (n < 2 || !is(norm, GGML_OP_RMS_NORM)) {
        return 0;
    }
    const int i_mul = ggml_cuda_next_op(cgraph, j + 1);
    const ggml_tensor * mul = at(i_mul);
    const int i_up = ggml_cuda_next_op(cgraph, i_mul + 1);
    const ggml_tensor * up = at(i_up);
    const int i_keys = ggml_cuda_next_op(cgraph, i_up + 1);
    const ggml_tensor * keys = at(i_keys);
    if (!is(mul, GGML_OP_MUL) || !is(up, GGML_OP_MUL_MAT) || !is(keys, GGML_OP_MUL_MAT) || (mul->src[0] != norm && mul->src[1] != norm) ||
            up->src[1] != mul || keys->src[1]->type != GGML_TYPE_F32) {
        return 0;
    }
    ggml_cuda_mla_q_match q;
    const int i_q = ggml_cuda_next_op(cgraph, i_keys + 1);
    if (at(i_q) == nullptr || !ggml_cuda_match_mla_q(cgraph, i_q, q)) {
        return 0;
    }
    const int i_kv = ggml_cuda_next_op(cgraph, q.last + 1);
    ggml_cuda_mla_kv_row kv;
    const int n_kv = at(i_kv) != nullptr ? ggml_cuda_match_mla_kv_row(cgraph, i_kv, kv) : 0;
    if (n_kv == 0) {
        return 0;
    }
    int i_query = -1, i_cache = -1, i_gate = -1;
    for (int k = 0; k < n; ++k) {
        if (down[k] == norm->src[0]) {
            i_query = k;
        } else if (down[k] == kv.rope_src->view_src) {
            i_cache = k;
        } else {
            i_gate = k;
        }
    }
    if (i_query < 0 || i_cache < 0 || (n == 3) != (i_gate >= 0)) {
        return 0;
    }
    const auto weight = [](const ggml_tensor * m, const ggml_tensor * normed) { return m->src[0] == normed ? m->src[1] : m->src[0]; };
    const ggml_tensor * cache_down = down[i_cache];
    const ggml_tensor * q_weight   = weight(mul, norm);
    const ggml_tensor * c_weight   = weight(kv.mul, kv.norm);
    const ggml_tensor * latent     = kv.norm->src[0];
    const ggml_tensor * nope       = keys->src[1];
    const ggml_tensor * query      = cgraph->nodes[q.last];
    const int64_t n_head = keys->ne[2];
    const int64_t n_dim  = nope->ne[0] + q.rope->ne[0];
    if (q_weight->type != GGML_TYPE_F32 || !ggml_is_contiguous(q_weight) || ggml_nelements(q_weight) != ggml_nelements(mul) || ggml_nrows(latent) != 1 ||
            !(latent == cache_down || view_of(latent, cache_down, 0)) || !view_of(kv.rope_src, cache_down, latent->ne[0]) ||
            nope->ne[1] != 1 || nope->ne[2] != n_head || nope->ne[3] != 1 || !view_of(nope, up, 0) || nope->nb[2] != n_dim*sizeof(float) ||
            keys->src[0]->ne[2] != n_head || keys->src[0]->ne[3] != 1 || ggml_nelements(up) != n_head*n_dim ||
            q.nope->view_src != keys || q.nope->view_offs != 0 || q.nope->ne[0] != keys->ne[0] || q.nope->ne[1] != n_head || q.nope->ne[2] != 1 ||
            q.nope->nb[1] != keys->nb[2] || !view_of(q.rope_src, up, nope->ne[0]) || q.rope_src->ne[1] != n_head || q.rope_src->nb[1] != n_dim*sizeof(float)) {
        return 0;
    }
    for (const ggml_tensor * t : { down[0], down[1], n == 3 ? down[2] : down[1], up, keys }) {
        if (!ggml_is_contiguous(t) || !ggml_cuda_mmvq_group_type(t->src[0]->type) || ggml_cuda_mm_is_ext(t) || ggml_cuda_expert_cache_is(t->src[0]) ||
                ggml_get_src_scale(t, 0) != nullptr || ggml_cuda_op_mul_mat_use_fwht(t) || t == cuda_ctx->ar_fold.next ||
                // the padding of a weight in a compute buffer is not clear, see ggml_cuda_mul_mat_vec_q
                ggml_backend_buffer_get_usage(t->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                ggml_cuda_mul_mat_choose(*cuda_ctx, t->src[0], t->src[1], t) != GGML_CUDA_MUL_MAT_PATH_MMVQ) {
            return 0;
        }
    }

    // only the gate, the query, the cache row and, for other readers, the normed query are written
    const int  last      = i_kv + n_kv;
    const bool keep_norm = !ggml_cuda_is_inner(cgraph, mul);
    std::vector<int> outs = { q.last, last };
    if (i_gate >= 0) {
        outs.push_back(i_down[i_gate]);
    }
    if (keep_norm) {
        outs.push_back(i_mul);
    }
    std::vector<int>     idxs;
    std::vector<ggml_op> ops;
    for (int k = i; k <= last; ++k) {
        idxs.push_back(k);
        ops.push_back(cgraph->nodes[k]->op);
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), (int) idxs.size(), ops.data(), outs.data(), (int) outs.size())) {
        return 0;
    }
    const ggml_tensor * ins[] = { q_weight, c_weight, q.rope->src[1], kv.rope->src[1], kv.set_rows->src[1], q.rope->src[2], kv.rope->src[2] };
    for (size_t a = 0; a < outs.size(); ++a) {
        const ggml_tensor * t = cgraph->nodes[outs[a]];
        for (const ggml_tensor * s : ins) {
            if (s != nullptr && ggml_cuda_tensors_overlap(t, s)) {
                return 0;
            }
        }
        for (size_t b = 0; b < a; ++b) {
            if (ggml_cuda_tensors_overlap(t, cgraph->nodes[outs[b]])) {
                return 0;
            }
        }
    }

    const auto mat = [](const ggml_tensor * t, float * dst) {
        return ggml_cuda_mmvq_group_mat { t->src[0]->data, dst, t->src[0]->ne[1], t->src[0]->nb[1], t->src[0]->type };
    };
    ggml_cuda_mmvq_mla_front_args f;
    f.ncols      = y->ne[0];
    f.query_down = mat(down[i_query], nullptr);
    f.cache_down = mat(cache_down, nullptr);
    if (i_gate >= 0) {
        f.gate = mat(down[i_gate], (float *) down[i_gate]->data);
    }
    f.n_q      = ggml_nelements(mul);
    f.q_weight = (const float *) q_weight->data;
    f.q_eps    = ggml_get_op_params_f32(norm, 0);
    f.q_dst    = keep_norm ? (float *) mul->data : nullptr;
    f.query_up = mat(up, nullptr);
    f.keys     = mat(keys, nullptr);
    f.keys_stride_head = keys->src[0]->nb[2];
    f.n_head       = n_head;
    f.n_head_dim   = n_dim;
    f.n_nope       = nope->ne[0];
    f.q_rope       = q.rope;
    f.q_pairs      = q.rope_src != q.rope->src[0];
    f.query        = (float *) query->data;
    f.query_stride = query->nb[1]/sizeof(float);
    f.has_scale    = q.scale != nullptr;
    f.scale        = q.scale != nullptr ? ggml_get_op_params_f32(q.scale, 0) : 1.0f;
    f.n_c          = latent->ne[0];
    f.c_weight     = (const float *) c_weight->data;
    f.c_eps        = ggml_get_op_params_f32(kv.norm, 0);
    f.c_has_scale  = kv.scale != nullptr;
    f.c_scale      = kv.scale != nullptr ? ggml_get_op_params_f32(kv.scale, 0) : 1.0f;
    f.c_rope       = kv.rope;
    f.c_pairs      = kv.rope_src != kv.rope->src[0];
    f.cache        = kv.set_rows->data;
    f.cache_type   = kv.set_rows->type;
    f.cache_idx    = (const int64_t *) kv.set_rows->src[1]->data;
    f.cache_stride = kv.set_rows->nb[1];
    // the launch writes no padding after the normed query
    if (keep_norm && f.n_q % MATRIX_ROW_PADDING == 0 && ggml_cuda_mmvq_mla_front_ok(f)) {
        ggml_cuda_q8_1_request(cuda_ctx, cgraph, i_mul);
    }
    return ggml_cuda_mul_mat_vec_q_mla_front(*cuda_ctx, f, y, keep_norm ? mul : nullptr) ? last - i : 0;
}

// The rows of a pooled indexer at one token in one launch (ggml_cuda_mmvq_index_rows): from the MUL_MAT of its query at i, over the nodes
//   of ggml_cuda_match_mla_q, the weights of the heads (MUL_MAT, SCALE) and the key (MUL_MAT, RMS_NORM, MUL) to the SET_ROWS of the two
//   MUL_MATs of the key. The nodes after i it covers, or 0. A graph that does not select yet has only the key: it is at i then.
//   GGML_CUDA_NO_MMVQ_INDEX_ROWS=1 turns it off.
static int ggml_cuda_try_fuse_index_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_INDEX_ROWS") != nullptr;
    const ggml_tensor * up = cgraph->nodes[i];
    if (disabled || up->op != GGML_OP_MUL_MAT || !ggml_cuda_mmvq_group_type(up->src[0]->type) || up->src[1]->type != GGML_TYPE_F32 ||
            ggml_nrows(up->src[1]) != 1 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const auto at = [&](const int j) -> ggml_tensor * { return j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr; };
    ggml_cuda_mla_q_match q;
    const int  i_q      = ggml_cuda_next_op(cgraph, i + 1);
    const bool key_only = at(i_q) != nullptr && at(i_q)->op == GGML_OP_RMS_NORM;
    if (!key_only && (at(i_q) == nullptr || !ggml_cuda_match_mla_q(cgraph, i_q, q) || q.scale != nullptr)) {
        return 0;
    }
    enum { W, W_SCALE, KEY, NORM, MUL, ROW0, ROW1, ROW, CACHE, N };
    static const ggml_op ops_next[N] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
        GGML_OP_CONCAT, GGML_OP_SET_ROWS };
    int           idx[N] = {};
    ggml_tensor * t[N]   = {};
    if (key_only) {
        idx[KEY] = i;
        t[KEY]   = cgraph->nodes[i];
    }
    for (int k = key_only ? NORM : W, j = key_only ? i : q.last; k < N; ++k) {
        j = ggml_cuda_next_op(cgraph, j + 1);
        t[k] = at(j);
        if (t[k] == nullptr || t[k]->op != ops_next[k] || (k != CACHE && t[k]->type != GGML_TYPE_F32)) {
            return 0;
        }
        idx[k] = j;
    }
    const ggml_tensor * y        = t[KEY]->src[1];
    const ggml_tensor * k_weight = t[MUL]->src[0] == t[NORM] ? t[MUL]->src[1] : t[MUL]->src[0];
    const ggml_tensor * query    = key_only ? nullptr : cgraph->nodes[q.last];
    const ggml_tensor * rows     = t[CACHE]->src[1];
    const int64_t n_k   = ggml_nelements(t[KEY]);
    const int64_t n_dim = key_only ? 0 : query->ne[0];
    if (!key_only && (t[W]->src[0]->type != GGML_TYPE_F32 || t[W]->src[1] != y || !ggml_is_contiguous(t[W]) || !ggml_is_contiguous(t[W_SCALE]) ||
            t[W_SCALE]->src[0] != t[W] || query->ne[2] != 1 || ggml_nelements(query) != ggml_nelements(up))) {
        return 0;
    }
    if (y->type != GGML_TYPE_F32 || ggml_nrows(y) != 1 || t[NORM]->src[0] != t[KEY] || (t[MUL]->src[0] != t[NORM] && t[MUL]->src[1] != t[NORM]) ||
            k_weight->type != GGML_TYPE_F32 || !ggml_is_contiguous(k_weight) || ggml_nelements(k_weight) != n_k || ggml_nelements(t[MUL]) != n_k ||
            t[ROW0]->src[1] != t[MUL] || t[ROW1]->src[1] != t[MUL] || t[ROW]->src[0] != t[ROW0] || t[ROW]->src[1] != t[ROW1] ||
            ggml_get_op_params_i32(t[ROW], 0) != 0 || t[ROW]->ne[0] != 2*n_k || ggml_cuda_mla_unview(t[CACHE]->src[0]) != t[ROW] ||
            t[CACHE]->ne[0] != 2*n_k || t[CACHE]->nb[0] != ggml_type_size(t[CACHE]->type) || t[CACHE]->nb[1] % ggml_type_size(t[CACHE]->type) != 0 ||
            rows->type != GGML_TYPE_I64 || ggml_nelements(rows) != 1) {
        return 0;
    }
    // the heads of the query are its rows in order, first the part that is not rotated
    for (const ggml_tensor * v : { q.nope, q.rope_src }) {
        if (key_only) {
            break;
        }
        if (v->view_src != up || v->view_offs != (v == q.nope ? 0 : q.nope->ne[0]*sizeof(float)) || v->ne[1] != query->ne[1] ||
                v->nb[0] != sizeof(float) || v->nb[1] != n_dim*sizeof(float)) {
            return 0;
        }
    }
    for (const ggml_tensor * m : { up, (const ggml_tensor *) t[KEY], (const ggml_tensor *) t[ROW0], (const ggml_tensor *) t[ROW1], (const ggml_tensor *) t[W] }) {
        if (m == nullptr) {
            continue;
        }
        const bool f32 = m == t[W];
        if (!ggml_is_contiguous(m) || ggml_cuda_mm_is_ext(m) || ggml_cuda_expert_cache_is(m->src[0]) || ggml_get_src_scale(m, 0) != nullptr ||
                ggml_cuda_op_mul_mat_use_fwht(m) || m == cuda_ctx->ar_fold.next ||
                // the padding of a weight in a compute buffer is not clear, see ggml_cuda_mul_mat_vec_q
                ggml_backend_buffer_get_usage(m->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                ggml_cuda_mul_mat_choose(*cuda_ctx, m->src[0], m->src[1], m) != (f32 ? GGML_CUDA_MUL_MAT_PATH_MMVF : GGML_CUDA_MUL_MAT_PATH_MMVQ) ||
                (f32 && ggml_cuda_mmvf_f32_block_size(y->ne[0]) != 256)) {
            return 0;
        }
    }

    const int last    = idx[CACHE];
    const int outs[3] = { last, key_only ? -1 : q.last, idx[W_SCALE] };
    const int n_outs  = key_only ? 1 : 3;
    std::vector<int>     idxs;
    std::vector<ggml_op> ops;
    for (int k = i; k <= last; ++k) {
        idxs.push_back(k);
        ops.push_back(cgraph->nodes[k]->op);
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), (int) idxs.size(), ops.data(), outs, n_outs)) {
        return 0;
    }
    const ggml_tensor * ins[] = { y, k_weight, key_only ? nullptr : q.rope->src[1], key_only ? nullptr : q.rope->src[2], rows };
    for (int a = 0; a < n_outs; ++a) {
        for (const ggml_tensor * s : ins) {
            if (s != nullptr && ggml_cuda_tensors_overlap(cgraph->nodes[outs[a]], s)) {
                return 0;
            }
        }
        for (int b = 0; b < a; ++b) {
            if (ggml_cuda_tensors_overlap(cgraph->nodes[outs[a]], cgraph->nodes[outs[b]])) {
                return 0;
            }
        }
    }

    const auto mat = [](const ggml_tensor * m, float * dst) {
        return ggml_cuda_mmvq_group_mat { m->src[0]->data, dst, m->src[0]->ne[1], m->src[0]->nb[1], m->src[0]->type };
    };
    ggml_cuda_mmvq_index_args f;
    f.ncols        = y->ne[0];
    f.key          = mat(t[KEY],  nullptr);
    f.row[0]       = mat(t[ROW0], nullptr);
    f.row[1]       = mat(t[ROW1], nullptr);
    f.n_k          = n_k;
    f.k_weight     = (const float *) k_weight->data;
    f.k_eps        = ggml_get_op_params_f32(t[NORM], 0);
    f.cache        = t[CACHE]->data;
    f.cache_type   = t[CACHE]->type;
    f.cache_idx    = (const int64_t *) rows->data;
    f.cache_stride = t[CACHE]->nb[1];
    if (key_only) {
        return ggml_cuda_mul_mat_vec_q_index_rows(*cuda_ctx, f, y, nullptr) ? last - i : 0;
    }
    f.n_q          = up->src[1]->ne[0];
    f.query_up     = mat(up, nullptr);
    f.n_head_dim   = n_dim;
    f.n_nope       = q.nope->ne[0];
    f.rope         = q.rope;
    f.pairs        = q.rope_src != q.rope->src[0];
    f.query        = (float *) query->data;
    f.query_stride = query->nb[1]/sizeof(float);
    f.weights      = mat(t[W], (float *) t[W_SCALE]->data);
    f.w_scale      = ggml_get_op_params_f32(t[W_SCALE], 0);
    f.w_bias       = ggml_get_op_params_f32(t[W_SCALE], 1);
    return ggml_cuda_mul_mat_vec_q_index_rows(*cuda_ctx, f, y, up->src[1]) ? last - i : 0;
}

// a MUL_MAT_ID with one weight scale per expert (gemma4 down) whose only reader is the weighted reduction: the reduction
//   reads the scale at the expert ids instead of a pass over the expert rows (rounded the same: scale, then weight)
static int ggml_cuda_try_fuse_mm_id_scale_reduction(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT_ID || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * scale = ggml_get_src_scale(mm, 0);
    const ggml_tensor * ids   = mm->src[2];
    if (scale == nullptr || ggml_get_src_scale(mm, 1) != nullptr || scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm->src[0]->ne[2] ||
            mm->type != GGML_TYPE_F32 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_graph_use_count(cgraph, mm) != 1) {
        return 0;
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match) || match.experts != mm || match.expert_scale != nullptr) {
        return 0;
    }
    const int64_t n_tokens = mm->ne[2] * mm->ne[3];
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[0] != mm->ne[1] || ggml_nrows(ids) != n_tokens) {
        return 0;
    }
    const bool over_w = ggml_cuda_tensors_overlap(match.dst, match.weights);
    if (n_tokens > 1 && (ggml_cuda_tensors_overlap(match.dst, ids) || ggml_cuda_tensors_overlap(match.dst, scale))) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(match.dst, mm)) {
        const int64_t off = (const char *) match.dst->data - (const char *) mm->data;
        if (n_tokens != 1 || off < 0 || off % (int64_t) mm->nb[1] != 0 || off / (int64_t) mm->nb[1] >= mm->ne[1]) {
            return 0;
        }
    }
    // a scale the matmul applied itself is not applied again
    const bool scale_folded = ggml_cuda_mul_mat_id(*cuda_ctx, mm);
    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, mm, scale_folded ? nullptr : scale, match.weights, match.dst,
        over_w && n_tokens > 1, nullptr, nullptr, scale_folded ? nullptr : ids);
    return match.node_count;
}

// gate + glu + up with an optional bias on both lanes, the weight scales passed on to the kernel
static int ggml_cuda_try_fuse_mm_ext(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    const auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.gate       = gate_n->src[0];
            fusion_data.x_bias     = up_bias_tensor;
            fusion_data.gate_bias  = gate_bias_tensor;
            fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
            fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
            fusion_data.glu_op     = ggml_get_glu_op(glu);
            fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n, /*ext_ok =*/ true)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                return 4;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, /*with_gate =*/ true, /*cache_ok =*/ false, /*ext_ok =*/ true)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                return 4;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.gate       = gate->src[0];
            fusion_data.x_scale    = ggml_get_src_scale(up, 0);
            fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
            fusion_data.glu_op     = ggml_get_glu_op(glu);
            fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate, /*ext_ok =*/ true)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                return 2;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, /*with_gate =*/ true, /*cache_ok =*/ false, /*ext_ok =*/ true)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                return 2;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);
                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                return 2;
            }
        }
    }

    return ggml_cuda_try_fuse_mm_id_scale_reduction(cuda_ctx, cgraph, i);
}

// every reader of the node t_idx, directly or through views, is one of the nodes (t_idx, last]: a view there, a or b; and
//   none of them is a graph output. A launch that elides t_idx and its views (stores none of them) may then run
static bool ggml_cuda_only_read_by(const ggml_cgraph * cgraph, const int t_idx, const int last, const ggml_tensor * a,
        const ggml_tensor * b) {
    std::array<int, 8> todo;
    int n_todo = 0;
    todo[n_todo++] = t_idx;
    while (n_todo > 0) {
        const int ti = todo[--n_todo];
        const ggml_tensor * t = cgraph->nodes[ti];
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int readers = 0;
        for (int k = ti + 1; k <= last; ++k) {
            const ggml_tensor * node = cgraph->nodes[k];
            int reads = 0;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                reads += node->src[s] == t;
            }
            if (reads == 0) {
                continue;
            }
            readers += reads;
            if (node == a || node == b) {
                continue;
            }
            if (!ggml_cuda_is_view_or_noop(node) || n_todo == (int) todo.size()) {
                return false;
            }
            todo[n_todo++] = k;
        }
        if (readers != ggml_node_get_use_count(cgraph, ti)) {
            return false;
        }
    }
    return true;
}

// t without the reshapes over it, nullptr if anything else reads one of them
static const ggml_tensor * ggml_cuda_skip_reshapes(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE) {
        if (!ggml_cuda_is_inner(cgraph, t)) {
            return nullptr;
        }
        t = t->src[0];
    }
    return t;
}

// The steps of a delta net input inside a tensor x: one view of x with the steps along dim, or a chain of CONCATs along dim
//   of one view per step (-sm tensor), evenly spaced. The CONCATs go into nodes
struct ggml_cuda_gdn_steps {
    const ggml_tensor * view = nullptr; // the first step
    int64_t             n    = 0;
    size_t              nb   = 0;       // bytes between the steps
};
static bool ggml_cuda_gdn_steps_match(const ggml_cgraph * cgraph, const ggml_tensor * t, const int dim, ggml_cuda_gdn_steps & s,
        std::vector<const ggml_tensor *> & nodes) {
    std::vector<const ggml_tensor *> views;
    while (t->op == GGML_OP_CONCAT) {
        if (ggml_get_op_params_i32(t, 0) != dim || t->type != GGML_TYPE_F32 || !ggml_cuda_is_inner(cgraph, t)) {
            return false;
        }
        nodes.push_back(t);
        views.push_back(t->src[1]);
        t = t->src[0];
    }
    views.push_back(t);
    std::reverse(views.begin(), views.end());
    s.view = views[0];
    s.n    = views.size() == 1 ? t->ne[dim] : (int64_t) views.size();
    s.nb   = views.size() == 1 ? t->nb[dim] : (size_t) ((const char *) views[1]->data - (const char *) views[0]->data);
    for (size_t i = 0; i < views.size(); ++i) {
        const ggml_tensor * v = views[i];
        if (v->type != GGML_TYPE_F32 || v->nb[0] != sizeof(float) || (views.size() > 1 && v->ne[dim] != 1) ||
                (views.size() > 1 && (v->op != GGML_OP_VIEW || v->view_src != views[0]->view_src)) ||
                !ggml_are_same_shape(v, views[0]) || !ggml_are_same_stride(v, views[0]) ||
                (const char *) v->data != (const char *) views[0]->data + i*s.nb) {
            return false;
        }
    }
    return s.nb % sizeof(float) == 0;
}

// The inputs of a gated delta net with several steps per token (NemoChonk), made of one convolution output and two products
//   by a dozen small ops (l2 norms, pads, the concatenated steps of -sm tensor, the gates), in one launch from the first of
//   them on. Its nodes follow each other in the graph. GGML_CUDA_NO_GDN_INPUTS_FUSION=1 turns it off.
static int ggml_cuda_try_fuse_gdn_inputs(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_GDN_INPUTS_FUSION") != nullptr;
    if (disabled || i + 2 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_SCALE || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int i_pad = ggml_cuda_next_op(cgraph, i + 2);
    if (i_pad >= cgraph->n_nodes || cgraph->nodes[i_pad]->op != GGML_OP_PAD) {
        return 0;
    }
    int i_gdn = i_pad + 1;
    while (i_gdn < cgraph->n_nodes && i_gdn < i + 64 && cgraph->nodes[i_gdn]->op != GGML_OP_GATED_DELTA_NET) {
        i_gdn++;
    }
    if (i_gdn >= cgraph->n_nodes || cgraph->nodes[i_gdn]->op != GGML_OP_GATED_DELTA_NET) {
        return 0;
    }
    const ggml_tensor * gdn = cgraph->nodes[i_gdn];

    // the five results, tensors that the net or others read through reshapes and views
    const ggml_tensor * out[5];
    for (int s = 0; s < 5; ++s) {
        out[s] = gdn->src[s];
        while (out[s]->op == GGML_OP_RESHAPE) {
            out[s] = out[s]->src[0];
        }
        if (out[s]->type != GGML_TYPE_F32 || !ggml_is_contiguous(out[s])) {
            return 0;
        }
    }
    std::vector<const ggml_tensor *> nodes(out, out + 5);
    const auto pad_is = [](const ggml_tensor * t, const int at, const int64_t n) {
        for (int p = 0; p < 9; ++p) {
            if (ggml_get_op_params_i32(t, p) != (p == at ? n : 0)) {
                return false;
            }
        }
        return t->op == GGML_OP_PAD;
    };
    const auto l2_norm = [&](const ggml_tensor * sc, float & eps, float & scale) -> const ggml_tensor * {
        if (sc->op != GGML_OP_SCALE || ggml_get_op_params_f32(sc, 1) != 0.0f || sc->src[0]->op != GGML_OP_RMS_NORM ||
                !ggml_cuda_is_inner(cgraph, sc->src[0])) {
            return nullptr;
        }
        nodes.push_back(sc->src[0]);
        eps   = ggml_get_op_params_f32(sc->src[0], 0);
        scale = ggml_get_op_params_f32(sc, 0);
        return sc->src[0]->src[0];
    };

    ggml_cuda_gdn_inputs_args a = {};
    ggml_cuda_gdn_steps q, k, v, b;

    const ggml_tensor * kx = l2_norm(out[1], a.k_eps, a.k_scale);
    if (kx == nullptr || !ggml_cuda_gdn_steps_match(cgraph, kx, 2, k, nodes)) {
        return 0;
    }
    const int64_t d = out[1]->ne[0];
    const int64_t h = out[1]->ne[1];
    const int64_t r = out[1]->ne[2];
    const int64_t T = out[1]->ne[3];
    if (r < 2 || k.n != r || d % WARP_SIZE != 0 || d > 256 || T > UINT16_MAX || h*r > INT_MAX) {
        return 0;
    }

    const ggml_tensor * qs = out[0]->src[0];
    const ggml_tensor * qx = pad_is(out[0], 4, r - 1) && ggml_cuda_is_inner(cgraph, qs) ? l2_norm(qs, a.q_eps, a.q_scale) : nullptr;
    if (qx == nullptr || !ggml_cuda_gdn_steps_match(cgraph, qx, 2, q, nodes) || q.n != 1) {
        return 0;
    }
    nodes.push_back(qs);

    const int64_t d_v = d - ggml_get_op_params_i32(out[2], 1);
    if (d_v < 1 || !pad_is(out[2], 1, d - d_v) || !ggml_cuda_gdn_steps_match(cgraph, out[2]->src[0], 2, v, nodes) || v.n != r) {
        return 0;
    }

    const ggml_tensor * g = pad_is(out[3], 3, r - 1) ? ggml_cuda_skip_reshapes(cgraph, out[3]->src[0]) : nullptr;
    if (g != nullptr && g->op == GGML_OP_CLAMP && ggml_cuda_is_inner(cgraph, g)) {
        a.g_clamp = true;
        a.g_min   = ggml_get_op_params_f32(g, 0);
        a.g_max   = ggml_get_op_params_f32(g, 1);
        nodes.push_back(g);
        g = g->src[0];
    }
    if (g == nullptr || g->op != GGML_OP_MUL || !ggml_cuda_is_inner(cgraph, g)) {
        return 0;
    }
    const ggml_tensor * sp = g->src[0];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0]->op != GGML_OP_ADD ||
            !ggml_cuda_is_inner(cgraph, sp) || !ggml_cuda_is_inner(cgraph, sp->src[0])) {
        return 0;
    }
    const ggml_tensor * add   = sp->src[0];
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * av    = g->src[1];
    nodes.insert(nodes.end(), { g, sp, add });

    const ggml_tensor * bs = out[4]->op == GGML_OP_UNARY && ggml_get_unary_op(out[4]) == GGML_UNARY_OP_SIGMOID ? out[4]->src[0] : nullptr;
    if (bs == nullptr) {
        return 0;
    }
    size_t b_token = 0;
    if (bs->op == GGML_OP_CONCAT) {
        if (!ggml_cuda_gdn_steps_match(cgraph, bs, 1, b, nodes) || b.n != r || b.view->ne[0] != h || b.view->ne[2] != T || b.view->ne[3] != 1) {
            return 0;
        }
        b_token = b.view->nb[2];
    } else if (bs->type == GGML_TYPE_F32 && ggml_is_contiguous(bs)) {
        b.view  = bs;
        b.nb    = h*sizeof(float);
        b_token = r*b.nb;
    } else {
        return 0;
    }

    const int64_t n = h*r*T;
    const auto row_ok = [&](const ggml_tensor * t) { // rows of d or d_v values, heads next to each other
        return t->nb[0] == sizeof(float) && t->nb[1] == t->ne[0]*sizeof(float) && t->ne[1] == h && t->ne[3] == T;
    };
    const auto vec_ok = [&](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == h; };
    if (!row_ok(q.view) || !row_ok(k.view) || !row_ok(v.view) || q.view->ne[0] != d || k.view->ne[0] != d || v.view->ne[0] != d_v ||
            q.view->nb[3] % sizeof(float) != 0 || q.view->nb[3] != k.view->nb[3] || q.view->nb[3] != v.view->nb[3] ||
            ggml_nelements(out[0]) != d*n || ggml_nelements(out[1]) != d*n || ggml_nelements(out[2]) != d*n ||
            ggml_nelements(out[3]) != n || ggml_nelements(out[4]) != n || !vec_ok(dt) || !vec_ok(av) ||
            alpha->type != GGML_TYPE_F32 || alpha->ne[0] != h || alpha->ne[1] != T || ggml_nelements(alpha) != h*T ||
            alpha->nb[0] != sizeof(float) || alpha->nb[1] % sizeof(float) != 0 || b_token % sizeof(float) != 0) {
        return 0;
    }

    // exactly these nodes run from i on
    int last = i;
    for (size_t left = nodes.size(), j = i; left > 0; ++j) {
        if ((int) j >= i_gdn) {
            return 0;
        }
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (std::count(nodes.begin(), nodes.end(), t) != 1 || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
        left--;
        last = (int) j;
    }

    // the outputs are written while the inputs are read; beta element by element on its own input
    const ggml_tensor * in[7] = { q.view, k.view, v.view, alpha, b.view, dt, av };
    for (int o = 0; o < 5; ++o) {
        for (const ggml_tensor * t : in) {
            const ggml_tensor * x = t->view_src != nullptr ? t->view_src : t;
            if (ggml_cuda_tensors_overlap(out[o], x) && !(o == 4 && t == bs && bs->data == out[o]->data)) {
                return 0;
            }
        }
        for (int p = 0; p < o; ++p) {
            if (ggml_cuda_tensors_overlap(out[o], out[p])) {
                return 0;
            }
        }
    }

    a.q           = (const float *) q.view->data;
    a.k           = (const float *) k.view->data;
    a.v           = (const float *) v.view->data;
    a.alpha       = (const float *) alpha->data;
    a.dt          = (const float *) dt->data;
    a.a           = (const float *) av->data;
    a.b           = (const float *) b.view->data;
    a.q_out       = (float *) out[0]->data;
    a.k_out       = (float *) out[1]->data;
    a.v_out       = (float *) out[2]->data;
    a.g_out       = (float *) out[3]->data;
    a.beta_out    = (float *) out[4]->data;
    a.x_token     = q.view->nb[3] / sizeof(float);
    a.k_step      = k.nb / sizeof(float);
    a.v_step      = v.nb / sizeof(float);
    a.alpha_token = alpha->nb[1] / sizeof(float);
    a.b_step      = b.nb / sizeof(float);
    a.b_token     = b_token / sizeof(float);
    a.d           = (int) d;
    a.d_v         = (int) d_v;
    a.n_head      = (int) h;
    a.n_step      = (int) r;
    ggml_cuda_op_gdn_inputs(*cuda_ctx, a, T);
    return last - i;
}

// The output of the same net (NemoChonk): the CONT of its last step, a SILU gate, the norm of each head and the MUL by the
//   norm's weight, with the q8_1 copy for the output projection. GGML_CUDA_NO_GDN_OUTPUT_FUSION=1 turns it off.
static int ggml_cuda_try_fuse_gdn_output(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_GDN_OUTPUT_FUSION") != nullptr;
    const ggml_tensor * cont = cgraph->nodes[i];
    const ggml_tensor * x    = cont->src[0];
    if (disabled || x->op != GGML_OP_VIEW || cont->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    int j[4];
    for (int o = 0, at = i + 1; o < 4; ++o) {
        j[o] = ggml_cuda_next_op(cgraph, at);
        if (j[o] >= cgraph->n_nodes || !(cgraph->nodes[j[o]]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
        at = j[o] + 1;
    }
    const ggml_tensor * silu = cgraph->nodes[j[0]];
    const ggml_tensor * gate = cgraph->nodes[j[1]];
    const ggml_tensor * norm = cgraph->nodes[j[2]];
    const ggml_tensor * mul  = cgraph->nodes[j[3]];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || gate->op != GGML_OP_MUL || gate->src[0] != cont ||
            gate->src[1] != silu || norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * z = silu->src[0];
    const ggml_tensor * w = mul->src[1];
    if (ggml_cuda_skip_reshapes(cgraph, norm->src[0]) != gate || ggml_cuda_skip_reshapes(cgraph, mul->src[0]) != norm ||
            !ggml_cuda_is_inner(cgraph, cont) || !ggml_cuda_is_inner(cgraph, silu) || !ggml_cuda_is_inner(cgraph, gate) ||
            !ggml_cuda_is_inner(cgraph, norm)) {
        return 0;
    }
    const int64_t n  = x->ne[0];
    const int64_t h  = x->ne[1];
    const int64_t T  = x->ne[2]*x->ne[3];
    const int64_t nh = n*h;
    if (n % WARP_SIZE != 0 || n > 256 || T > UINT16_MAX || (x->ne[2] != 1 && x->ne[3] != 1) || x->nb[0] != sizeof(float) ||
            x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0 || x->nb[3] % sizeof(float) != 0 ||
            cont->ne[0] != nh || cont->ne[1] != T || norm->ne[0] != n || mul->ne[0] != nh || mul->ne[1] != T ||
            ggml_nelements(mul) != nh*T || mul->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            z->type != GGML_TYPE_F32 || !ggml_is_contiguous(z) || !ggml_are_same_shape(z, cont) || w->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w) || ggml_nelements(w) != nh || w->ne[0] != nh) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mul, x) || ggml_cuda_tensors_overlap(mul, w) || !ggml_cuda_same_or_disjoint(mul, z)) {
        return 0;
    }

    ggml_cuda_gdn_output_args a = {};
    ggml_cuda_q8_1_request(cuda_ctx, cgraph, j[3], /*flat =*/ false, /*padded =*/ true);
    a.x       = (const float *) x->data;
    a.z       = (const float *) z->data;
    a.w       = (const float *) w->data;
    a.dst     = (float *) mul->data;
    a.q8_dst  = (block_q8_1 *) cuda_ctx->q8_1_emit_alloc(mul, a.q8_row, T);
    a.x_head  = x->nb[1] / sizeof(float);
    a.x_token = (x->ne[2] != 1 ? x->nb[2] : x->nb[3]) / sizeof(float);
    a.eps     = ggml_get_op_params_f32(norm, 0);
    a.n       = (int) n;
    a.n_head  = (int) h;
    ggml_cuda_op_gdn_output(*cuda_ctx, a, T);
    return j[3] - i;
}

// A write into the hyper-connection streams (NemoChonk), [ADD of two updates,] the product of the write weights and the
//   ADD onto the mixed streams, with what reads the new streams right after it: the product with the next mix, if it comes
//   first, and one or two reads with their norm. One launch instead of 5 to 10, see ggml_cuda_stream_mix_args.
//   GGML_CUDA_NO_STREAM_MIX_FUSION=1 turns it off.
static int ggml_cuda_try_fuse_stream_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_STREAM_MIX_FUSION") != nullptr;
    if (disabled || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const auto at = [&](const int j) -> ggml_tensor * {
        return j < cgraph->n_nodes && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) ? cgraph->nodes[j] : nullptr;
    };
    // a product with a few f32 (or f16) weights
    const auto is_mm = [&](const ggml_tensor * t, const bool f16_ok) {
        return t != nullptr && t->op == GGML_OP_MUL_MAT && !ggml_cuda_mm_is_ext(t) && ggml_cuda_should_use_mm_small_k(t->src[0], t->src[1], t) &&
            (t->src[0]->type == GGML_TYPE_F32 || (f16_ok && t->src[0]->type == GGML_TYPE_F16)) && ggml_is_contiguous(t->src[0]) &&
            ggml_is_contiguous(t);
    };
    int j = i;
    const ggml_tensor * sum = nullptr;
    if (cgraph->nodes[i]->op == GGML_OP_ADD) {
        sum = cgraph->nodes[i];
        j   = ggml_cuda_next_op(cgraph, i + 1);
    }
    const ggml_tensor * wu = at(j);
    if (!is_mm(wu, false) || wu->src[0]->ne[0] != 1 || !ggml_cuda_is_inner(cgraph, wu)) {
        return 0;
    }
    const int64_t s = wu->src[0]->ne[1];
    const ggml_tensor * u = ggml_cuda_skip_reshapes(cgraph, wu->src[1]);
    j = ggml_cuda_next_op(cgraph, j + 1);
    const ggml_tensor * x = at(j);
    if (u == nullptr || x == nullptr || x->op != GGML_OP_ADD || x->src[1] != wu || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
        return 0;
    }
    const ggml_tensor * mixed = x->src[0];
    const ggml_tensor * u2    = nullptr;
    if (sum != nullptr) {
        if (u != sum || !ggml_cuda_is_inner(cgraph, sum) || !ggml_are_same_shape(sum->src[0], sum->src[1])) {
            return 0;
        }
        u  = sum->src[0];
        u2 = sum->src[1];
    }
    const int64_t n  = u->ne[0];
    const int64_t T  = u->ne[1];
    const int64_t nT = n*T;
    if (!ggml_cuda_stream_mix_supported(n, s, T) || ggml_nelements(u) != nT || x->ne[0] != s || x->ne[1] != nT || ggml_nelements(x) != s*nT) {
        return 0;
    }
    for (const ggml_tensor * t : { u, u2, mixed }) {
        if (t != nullptr && (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))) {
            return 0;
        }
    }
    if (!ggml_are_same_shape(mixed, x)) {
        return 0;
    }

    ggml_cuda_stream_mix_args a;
    int last   = j;
    int n_read = 0;
    const ggml_tensor * next = nullptr;
    j = ggml_cuda_next_op(cgraph, j + 1);
    const ggml_tensor * mm = at(j);
    if (is_mm(mm, true) && mm->src[1] == x && mm->src[0]->ne[1] == s && mm->src[0]->ne[0] == s) {
        next = mm;
        last = j;
        j    = ggml_cuda_next_op(cgraph, j + 1);
    }
    const ggml_tensor * rd[GGML_CUDA_STREAM_MIX_MAX_READS];
    const ggml_tensor * rw[GGML_CUDA_STREAM_MIX_MAX_READS];
    int                 rj[GGML_CUDA_STREAM_MIX_MAX_READS];
    while (n_read < GGML_CUDA_STREAM_MIX_MAX_READS) {
        const ggml_tensor * m = at(j);
        if (!is_mm(m, false) || m->src[1] != x || m->src[0]->ne[1] != 1 || m->src[0]->ne[0] != s || !ggml_cuda_is_inner(cgraph, m)) {
            break;
        }
        const int j_norm = ggml_cuda_next_op(cgraph, j + 1);
        const int j_mul  = ggml_cuda_next_op(cgraph, j_norm + 1);
        const ggml_tensor * norm = at(j_norm);
        const ggml_tensor * mul  = at(j_mul);
        if (norm == nullptr || mul == nullptr || norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != norm ||
                !ggml_cuda_is_inner(cgraph, norm) || ggml_cuda_skip_reshapes(cgraph, norm->src[0]) != m || norm->ne[0] != n ||
                norm->ne[1] != T || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, norm) ||
                mul->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul->src[1]) != n || mul->src[1]->ne[0] != n ||
                !ggml_is_contiguous(mul->src[1])) {
            break;
        }
        a.r[n_read]    = (const float *) m->src[0]->data;
        a.norm[n_read] = (const float *) mul->src[1]->data;
        a.read[n_read] = (float *) mul->data;
        a.eps[n_read]  = ggml_get_op_params_f32(norm, 0);
        rd[n_read]     = mul;
        rw[n_read]     = mul->src[1];
        rj[n_read]     = j_mul;
        n_read++;
        last = j_mul;
        j    = ggml_cuda_next_op(cgraph, j_mul + 1);
    }
    if (n_read == 0) {
        return 0;
    }
    // the new streams are stored only if something else reads them
    const bool store = (x->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_graph_use_count(cgraph, x) != n_read + (next != nullptr);

    // a block reads the rows of its token before it writes them: an output may lie on an input with rows of the same length
    const ggml_tensor * wide[3] = { store ? x : nullptr, next, nullptr };
    const auto fits = [&](const ggml_tensor * out, const bool out_wide) {
        for (const ggml_tensor * t : { u, u2 }) {
            if (t != nullptr && ggml_cuda_tensors_overlap(out, t) && (out_wide || out->data != t->data)) {
                return false;
            }
        }
        if (ggml_cuda_tensors_overlap(out, mixed) && (!out_wide || out->data != mixed->data)) {
            return false;
        }
        const ggml_tensor * weights[4] = { wu->src[0], next != nullptr ? next->src[0] : nullptr, rw[0], n_read > 1 ? rw[1] : nullptr };
        for (const ggml_tensor * t : weights) {
            if (t != nullptr && ggml_cuda_tensors_overlap(out, t)) {
                return false;
            }
        }
        return true;
    };
    for (const ggml_tensor * t : wide) {
        if (t != nullptr && !fits(t, true)) {
            return 0;
        }
    }
    for (int r = 0; r < n_read; ++r) {
        if (!fits(rd[r], false) || (wide[0] != nullptr && ggml_cuda_tensors_overlap(rd[r], wide[0])) ||
                (wide[1] != nullptr && ggml_cuda_tensors_overlap(rd[r], wide[1])) || (r > 0 && ggml_cuda_tensors_overlap(rd[r], rd[0]))) {
            return 0;
        }
    }
    if (wide[0] != nullptr && wide[1] != nullptr && ggml_cuda_tensors_overlap(wide[0], wide[1])) {
        return 0;
    }

    for (int r = 0; r < n_read && n % MATRIX_ROW_PADDING == 0; ++r) {
        int64_t ne_padded = 0;
        ggml_cuda_q8_1_request(cuda_ctx, cgraph, rj[r], false, false, /*n_ahead =*/ 256);
        a.q8[r] = (block_q8_1 *) cuda_ctx->q8_1_emit_alloc(rd[r], ne_padded, T);
    }
    a.mixed      = (const float *) mixed->data;
    a.w          = (const float *) wu->src[0]->data;
    a.u          = (const float *) u->data;
    a.u2         = u2 != nullptr ? (const float *) u2->data : nullptr;
    a.x          = store ? (float *) x->data : nullptr;
    a.mix        = next != nullptr ? next->src[0]->data : nullptr;
    a.mix_f16    = next != nullptr && next->src[0]->type == GGML_TYPE_F16;
    a.mix_stride = (int) s;
    a.next       = next != nullptr ? (float *) next->data : nullptr;
    a.n          = (int) n;
    a.n_reads    = n_read;
    ggml_cuda_op_stream_mix(*cuda_ctx, a, (int) s, T);
    return last - i;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_try_gather_expert_group(cuda_ctx, cgraph, i);

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // only the gate/up/GLU kernels read the scales or a BF16 src1 of a matmul, the fusions below refuse one they would take
    if (ggml_cuda_mm_is_ext(node)) {
        return ggml_cuda_try_fuse_mm_ext(cuda_ctx, cgraph, i);
    }

    // the GLU after ggml_cuda_try_fuse_glu_bias runs as is in the main loop, with the bias rows
    if (node == cuda_ctx->glu_bias.glu) {
        return 0;
    }
    if (node->op == GGML_OP_ADD) {
        const int n_skip = ggml_cuda_try_fuse_glu_bias(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // a build_conv_state that the qkv projection ran (ggml_cuda_gdn_conv_fold), or a topk_moe that the router's launch
    //   ran (ggml_cuda_topk_moe_fold)
    if (node == cuda_ctx->conv_folded_concat) {
        cuda_ctx->conv_folded_concat = nullptr;
        return cuda_ctx->conv_folded_skip;
    }
    if (node == cuda_ctx->topk_folded_node) {
        // the fold let the gate/up of this GLU lie over its outputs: they must not have run
        GGML_ASSERT(cuda_ctx->topk_folded_defer == nullptr || cuda_ctx->glu_deferred.glu == cuda_ctx->topk_folded_defer);
        cuda_ctx->topk_folded_node  = nullptr;
        cuda_ctx->topk_folded_defer = nullptr;
        return cuda_ctx->topk_folded_skip;
    }

    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL_MAT) {
        const int n_skip = ggml_cuda_try_fuse_stream_mix(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        int n_skip = ggml_cuda_try_fuse_mla_kv_row(cuda_ctx, cgraph, i);
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_hc_post_norm_fold(cuda_ctx, cgraph, i);
        }
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_gdn_inputs(cuda_ctx, cgraph, i);
        }
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        }
        if (n_skip > 0) {
            return n_skip;
        }
    }
    if (node->op == GGML_OP_MUL_MAT) {
        int n_skip = ggml_cuda_try_fuse_mla_front(cuda_ctx, cgraph, i);
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_index_rows(cuda_ctx, cgraph, i);
        }
        if (n_skip > 0) {
            return n_skip;
        }
    }
    if (node->op == GGML_OP_ROPE || node->op == GGML_OP_CONT) {
        const int n_skip = ggml_cuda_try_fuse_mla_q(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_UNARY) {
        const int n_skip = ggml_cuda_try_fuse_qsa_cell_scores(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_FILL) {
        const int n_skip = ggml_cuda_try_fuse_qsa_topk_mask(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_MUL || node->op == GGML_OP_SQR) {
        const int n_skip = ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_SCALE) {
        const int n_skip = ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        const int n_skip = ggml_cuda_try_fuse_concat_mul_mat_vec(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }
    if (node->op == GGML_OP_RMS_NORM) {
        const int n_skip = ggml_cuda_try_fuse_norm_concat_mul_mat_vec(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_CONT) {
        int n_skip = ggml_cuda_try_fuse_cont_small_k(cuda_ctx, cgraph, i);
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_gdn_output(cuda_ctx, cgraph, i);
        }
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        const int n_skip = ggml_cuda_try_fuse_fattn_gate(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // gathered rows added to a matrix (DeepSeek-V4's compressor position bias) or set into a state (its persisted rows)
    static const bool no_get_rows_fusion = getenv("GGML_CUDA_NO_GET_ROWS_FUSION") != nullptr;
    if (node->op == GGML_OP_GET_ROWS && !no_get_rows_fusion && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(cgraph, i) == 1) {
        // the gathered rows' dot products with a few columns, a mask added, the max over runs of rows (the MiniMax-M3 MSA
        //   indexer at decode): GET_ROWS, MUL_MAT, ADD and POOL_2D, the nodes between them views
        {
            int j = i;
            auto next = [&]() -> ggml_tensor * {
                for (j++; j < cgraph->n_nodes && j <= i + 8; j++) {
                    if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                        return cgraph->nodes[j];
                    }
                }
                return nullptr;
            };
            ggml_tensor * mm   = next();
            const int     i_mm = j;
            ggml_tensor * add  = mm  != nullptr && mm->op  == GGML_OP_MUL_MAT && !ggml_cuda_mm_is_ext(mm) ? next() : nullptr;
            const int     i_add = j;
            ggml_tensor * pool = add != nullptr && add->op == GGML_OP_ADD     ? next() : nullptr;
            if (pool != nullptr && pool->op == GGML_OP_POOL_2D &&
                    ggml_node_get_use_count(cgraph, i_mm) == 1 && ggml_node_get_use_count(cgraph, i_add) == 1 &&
                    ((mm->flags | add->flags) & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_cuda_should_fuse_get_rows_dot_max(node, mm, add, pool)) {
                ggml_cuda_op_get_rows_dot_max(*cuda_ctx, node, mm, add, pool);
                return j - i;
            }
        }
        if (ggml_can_fuse(cgraph, i, { GGML_OP_GET_ROWS, GGML_OP_ADD }) &&
                ggml_cuda_should_fuse_get_rows_add(node, cgraph->nodes[i + 1])) {
            ggml_cuda_op_get_rows_add(*cuda_ctx, node, cgraph->nodes[i + 1]);
            return 1;
        }
        int j = i + 1;
        while (j < cgraph->n_nodes && j <= i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        if (j < cgraph->n_nodes && j <= i + 4 && cgraph->nodes[j]->op == GGML_OP_SET_ROWS &&
                ggml_cuda_should_fuse_get_rows_set_rows(node, cgraph->nodes[j])) {
            // a second pair with the same indices right after it (the kv and score rows a DeepSeek-V4 compressor
            //   persists) goes into the same launch
            int i1 = j + 1;
            while (i1 < cgraph->n_nodes && i1 <= j + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[i1])) {
                i1++;
            }
            if (i1 < cgraph->n_nodes && i1 <= j + 4 && cgraph->nodes[i1]->op == GGML_OP_GET_ROWS &&
                    (cgraph->nodes[i1]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i1) == 1) {
                int j1 = i1 + 1;
                while (j1 < cgraph->n_nodes && j1 <= i1 + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j1])) {
                    j1++;
                }
                if (j1 < cgraph->n_nodes && j1 <= i1 + 4 && cgraph->nodes[j1]->op == GGML_OP_SET_ROWS &&
                        ggml_cuda_should_fuse_get_rows_set_rows(cgraph->nodes[i1], cgraph->nodes[j1]) &&
                        ggml_cuda_can_pair_get_rows_set_rows(node, cgraph->nodes[j], cgraph->nodes[i1], cgraph->nodes[j1])) {
                    ggml_cuda_op_get_rows_set_rows(*cuda_ctx, node, cgraph->nodes[j], cgraph->nodes[i1], cgraph->nodes[j1]);
                    return j1 - i;
                }
            }
            ggml_cuda_op_get_rows_set_rows(*cuda_ctx, node, cgraph->nodes[j]);
            return j - i;
        }
    }

    if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_ROPE || node->op == GGML_OP_MUL_MAT) {
        const int n_skip = ggml_cuda_try_fuse_attn_rot(cuda_ctx, cgraph, i);
        if (n_skip != 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        int n_skip = ggml_cuda_try_defer_glu(cuda_ctx, cgraph, i, /*dry_run =*/ false);
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_value_out(cuda_ctx, cgraph, i);
        }
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_mmvq_cont(cuda_ctx, cgraph, i);
        }
        if (n_skip != 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID) {
        const int n_skip = ggml_cuda_try_fuse_moe_down_shexp(cuda_ctx, cgraph, i);
        if (n_skip != 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_ADD) {
        const int n_skip = ggml_cuda_try_fuse_engram(cuda_ctx, cgraph, i);
        if (n_skip != 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_TOP_K) {
        const int n_skip = ggml_cuda_try_fuse_top_k_list(cuda_ctx, cgraph, i);
        if (n_skip != 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        int n_skip = ggml_cuda_try_fuse_kpool_pool(cuda_ctx, cgraph, i);
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_kpool_keys(cuda_ctx, cgraph, i);
        }
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_fattn_rows(cuda_ctx, cgraph, i);
        }
        if (n_skip != 0) {
            return n_skip;
        }
    }

    // A run of scalar f32 copies of one shape and stride, with only views between them, in one launch: a
    //   recurrent layer keeps its conv window once per rollback slot, 6 copies of 30 KiB per layer at 6 tokens
    //   (288 launches of ~2.8 us per MTP verify on Qwen3.8-27B). The copies must not touch each other's data.
    if (node->op == GGML_OP_CPY && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_cpy_is_scalar_f32(node->src[0], node->src[1])) {
        const ggml_tensor * s0 = node->src[0];
        const ggml_tensor * s1 = node->src[1];
        const auto extent = [](const ggml_tensor * t) {
            size_t e = ggml_element_size(t);
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                e += (t->ne[d] - 1)*t->nb[d];
            }
            return e;
        };
        const auto overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            return a0 < b0 + extent(b) && b0 < a0 + extent(a);
        };
        const ggml_tensor * srcs[GGML_CUDA_CPY_BATCH_MAX] = { s0 };
        ggml_tensor       * dsts[GGML_CUDA_CPY_BATCH_MAX] = { node->src[1] };
        int n    = 1;
        int last = i;
        for (int j = i + 1; j < cgraph->n_nodes && n < GGML_CUDA_CPY_BATCH_MAX; j++) {
            ggml_tensor * nj = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            if (nj->op != GGML_OP_CPY) {
                break;
            }
            const ggml_tensor * t0 = nj->src[0];
            ggml_tensor       * t1 = nj->src[1];
            bool ok = t0->type == s0->type && t1->type == s1->type;
            for (int d = 0; ok && d < GGML_MAX_DIMS; d++) {
                ok = t0->ne[d] == s0->ne[d] && t0->nb[d] == s0->nb[d] && t1->ne[d] == s1->ne[d] && t1->nb[d] == s1->nb[d];
            }
            // no copy may read or write what another one of the run writes
            for (int k = 0; ok && k < n; k++) {
                ok = !overlap(t1, dsts[k]) && !overlap(t1, srcs[k]) && !overlap(t0, dsts[k]);
            }
            if (!ok) {
                break;
            }
            srcs[n] = t0;
            dsts[n] = t1;
            n++;
            last = j;
        }
        if (n > 1) {
            ggml_cuda_cpy_scalar_f32_batch(*cuda_ctx, srcs, dsts, n);
            return last - i;
        }
    }

    // build_lora_mm_id's per-expert scale (gemma4): the scale vector REPEATed over the tokens and GET_ROWS by the expert
    //   ids right before the weighted reduction, which reads the table through the ids instead (two launches less)
    if (node->op == GGML_OP_REPEAT && i + 2 < cgraph->n_nodes) {
        int i_gr = i + 1; // views may come between (the ids)
        while (i_gr + 1 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i_gr])) {
            i_gr++;
        }
        const ggml_tensor * table = node->src[0];
        const ggml_tensor * gr    = cgraph->nodes[i_gr];
        ggml_cuda_moe_weighted_reduction_match match;
        if (i_gr + 1 < cgraph->n_nodes &&
                gr->op == GGML_OP_GET_ROWS && gr->src[0] == node && table->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(table) && table->ne[0] == 1 && ggml_nelements(table) == table->ne[1] &&
                node->ne[0] == 1 && node->ne[1] == table->ne[1] && node->ne[3] == 1 &&
                ggml_cuda_graph_use_count(cgraph, node) == 1 && ggml_cuda_graph_use_count(cgraph, gr) == 1 &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(gr->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_cuda_match_moe_weighted_reduction(cgraph, i_gr + 1, match) && match.expert_scale == gr) {
            const ggml_tensor * ids      = gr->src[1];
            const int64_t       n_tokens = match.experts->ne[2] * match.experts->ne[3];
            const bool over_w   = ggml_cuda_tensors_overlap(match.dst, match.weights);
            const bool over_ids = ggml_cuda_tensors_overlap(match.dst, ids);
            // a table copied from the host (host-resident experts) sits in the compute buffer, so dst can land on it too
            const bool over_tab = ggml_cuda_tensors_overlap(match.dst, table);
            bool       safe     = ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
                ids->ne[0] == match.experts->ne[1] && ggml_nrows(ids) == n_tokens && (!over_ids || n_tokens == 1) &&
                (!over_tab || n_tokens == 1);
            if (safe && ggml_cuda_tensors_overlap(match.dst, match.experts)) {
                const int64_t off = (const char *) match.dst->data - (const char *) match.experts->data;
                safe = n_tokens == 1 && off >= 0 && off % (int64_t) match.experts->nb[1] == 0 &&
                    off / (int64_t) match.experts->nb[1] < match.experts->ne[1];
            }
            if (safe) {
                ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, table, match.weights, match.dst,
                    over_w && n_tokens > 1, nullptr, nullptr, ids);
                return i_gr - i + match.node_count;
            }
        }
    }

    // the shared expert after the routed gate/up/GLU (graph_optimize moves it there, so never under -sm tensor), run as
    //   one more channel of the routed launch
    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_mmvq_shared_expert_supported(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1], true)) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            // The kernel reads only the experts, the expert scales and the router weights. Under -sm tensor the alloc deps
            //   that keep the weights are made only with GGML_CUDA_ALLOC_DEPS=all, so ggml-alloc can put dst over the weights,
            //   which the elided MUL read last: a block reads its token's
            //   weights before it writes, and with several tokens the kernel reads a copy. Over the experts, dst can
            //   only sit on the rows of a lone token, which the threads read before they write the same columns.
            const int64_t n_tokens  = match.experts->ne[2] * match.experts->ne[3];
            const bool    over_w    = ggml_cuda_tensors_overlap(match.dst, match.weights) ||
                (match.expert_scale != nullptr && ggml_cuda_tensors_overlap(match.dst, match.expert_scale));
            bool          safe      = true;
            if (ggml_cuda_tensors_overlap(match.dst, match.experts)) {
                const int64_t off = (const char *) match.dst->data - (const char *) match.experts->data;
                safe = n_tokens == 1 && off >= 0 && off % (int64_t) match.experts->nb[1] == 0 &&
                    off / (int64_t) match.experts->nb[1] < match.experts->ne[1];
            }
            // a sum that ends the session subgraph goes to the all-reduce after it, as in ggml_cuda_try_fuse_moe_down_shexp
            //   without the shared expert; all of its blocks read the weights, so dst may not sit on them
            if (safe && n_tokens == 1 && match.expert_scale == nullptr && !over_w && cuda_ctx->session_red.dst == nullptr &&
                    ggml_cuda_moe_sum_to_allreduce(cuda_ctx, cgraph, i + match.node_count, match, match.dst)) {
                ggml_backend_cuda_context::session_reduction_t & red = cuda_ctx->session_red;
                red.experts = match.experts;
                red.weights = match.weights;
                red.dst     = match.dst;
                return match.node_count - 1;
            }
            if (safe) {
                static const bool no_q8 = getenv("GGML_CUDA_NO_MOE_SUM_Q8_1") != nullptr;
                if (n_tokens == 1 && !no_q8 && match.dst == cgraph->nodes[i + match.node_count - 1]) {
                    ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + match.node_count - 1);
                }
                if (ggml_cuda_expert_cpu_try_sum_merge(cuda_ctx, match, i + match.node_count - 1)) {
                    return match.node_count - 1;
                }
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst, over_w && n_tokens > 1);
                return match.node_count - 1;
            }
        }

        // DeepSeek V4 before a block: the stream weights (the chain below) computed inside the DSV4_HC_PRE that mixes the
        //   streams with them, see ggml_cuda_op_dsv4_hc_pre_coef. Every column recomputes them, so only small batches
        //   (a prefill ubatch was 0.3% slower).
        static const bool no_hc_pre_coef = getenv("GGML_CUDA_NO_HC_PRE_COEF") != nullptr;
        const int n_coef = no_hc_pre_coef ? 0 : ggml_cuda_match_hc_pre_coef(cgraph, i);
        if (n_coef > 0) {
            const int i_pre = i + n_coef;
            ggml_tensor * add   = cgraph->nodes[i_pre - 3];
            ggml_tensor * scale = cgraph->nodes[i_pre - 1];
            ggml_tensor * pre   = cgraph->nodes[i_pre];
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i_pre);
            ggml_cuda_op_dsv4_hc_pre_coef(*cuda_ctx, node, add, scale, pre);
            return i_pre - i;
        }

        // the post weights and comb of a combine computed in its fused launch
        {
            const int n = ggml_cuda_try_fuse_hc_post_fold(cuda_ctx, cgraph, i, nullptr, nullptr);
            if (n > 0) {
                return n;
            }
        }

        // DeepSeek V4 hyper-connection coefficients: 172 of these four-kernel chains per token. The add's
        //   bias is a view of a weight, and that view sits between the mul and the add in node order.
        for (const bool with_view : { true, false }) {
            const int n_ops = with_view ? 5 : 4;
            const bool ops_match = with_view ?
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE }, { i + 4 }) :
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE }, { i + 3 });
            if (!ops_match) {
                continue;
            }
            ggml_tensor * add   = cgraph->nodes[i + n_ops - 3];
            ggml_tensor * sig   = cgraph->nodes[i + n_ops - 2];
            ggml_tensor * scale = cgraph->nodes[i + n_ops - 1];
            const ggml_tensor * x = node->src[0];
            const ggml_tensor * m = node->src[1];
            const ggml_tensor * a = add->src[1];
            const bool ok = add->src[0] == node && a != node && sig->src[0] == add && scale->src[0] == sig &&
                (!with_view || a == cgraph->nodes[i + 1]) &&
                ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                x->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && sig->type == GGML_TYPE_F32 &&
                scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_are_same_shape(x, node) && ggml_are_same_shape(node, add) && ggml_are_same_shape(add, scale) &&
                x->nb[0] == sizeof(float) && ggml_nrows(x) == x->ne[1] &&
                ggml_is_contiguous(m) && ggml_nrows(m) == 1 && x->ne[0] % m->ne[0] == 0 &&
                ggml_is_contiguous(a) && ggml_nrows(a) == 1 && x->ne[0] % a->ne[0] == 0;
            const int out_nodes[] = { i + n_ops - 1 };
            if (ok && ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                ggml_cuda_op_mul_add_sigmoid_scale(*cuda_ctx, node, add, scale);
                return n_ops - 1;
            }
        }
    }

    if (node->op == GGML_OP_NORM) {
        ggml_cuda_rwkv7_output_fusion fusion;
        const int nodes_to_skip = ggml_cuda_try_rwkv7_output_fusion(cgraph, i, fusion);
        const int out_nodes[]   = { i + nodes_to_skip };
        if (nodes_to_skip > 0 &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, nodes_to_skip + 1, out_nodes, 1)) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused RWKV7 output preparation for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_rwkv7_output_fused(
                *cuda_ctx,
                fusion.norm,
                fusion.norm_weight,
                fusion.norm_bias,
                fusion.k,
                fusion.r,
                fusion.r_k,
                fusion.v,
                fusion.gate,
                fusion.dst);
            return nodes_to_skip;
        }

        // a layer norm with weight and bias (the glm5-next indexer key): three launches in one
        static const bool no_norm_mul_add = getenv("GGML_CUDA_NO_NORM_MUL_ADD") != nullptr;
        if (!no_norm_mul_add && i + 2 < cgraph->n_nodes &&
                ggml_cuda_should_fuse_norm_mul_add(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            const enum ggml_op ops[3] = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
            const int outputs[1] = { i + 2 };
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
                ggml_cuda_op_norm_mul_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
                return 2;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_gated_delta_net_l2 l2;
            const bool fuse_l2 = ggml_cuda_gdn_l2_fusion(cgraph, i, l2);
            // the GET_ROWS of the start state and of the pending rows were not run, see ggml_cuda_gdn_gather_is_folded
            ggml_cuda_gated_delta_net_gather gather;
            const int n_gather = ggml_cuda_gdn_gather_fusion(cuda_ctx, cgraph, i, nodes_to_skip, gather);
            if (n_gather < 0) {
                gather = {};
            }
            const bool pend = ggml_cuda_gdn_pend_fusion(cuda_ctx, cgraph, i, gather);
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy, fuse_l2 ? &l2 : nullptr,
                                                     n_gather >= 0 || pend ? &gather : nullptr);
            nodes_to_skip += n_gather >= 0 ? n_gather : 0;
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_plan p;
        if (ggml_cuda_topk_moe_plan_at(cgraph, i, p)) {
            topk_moe_tail tail;
            const int n_tail = ggml_cuda_topk_moe_tail_match(cgraph, i, p, tail);
            if (n_tail > 0 && ggml_cuda_topk_moe_launch(cuda_ctx, cgraph, i, p.n_ops, p.out_nodes, p.logits, p.weights, p.ids,
                    p.clamp, p.scale, p.bias, p.args, &tail)) {
                return p.n_ops + n_tail - 1;
            }
            if (ggml_cuda_topk_moe_launch(cuda_ctx, cgraph, i, p.n_ops, p.out_nodes, p.logits, p.weights, p.ids, p.clamp,
                    p.scale, p.bias, p.args)) {
                return p.n_ops - 1;
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // The kernel iterates over every element of x (and add, its shape); a / inv_b hold one factor per index of
        // at most one dim of x ([1, C] for x [T, C], [F] for x [F, T, C, N]).
        int n_dims_a = 0;
        bool bcast_ok = true;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            n_dims_a += a->ne[d] != 1;
            bcast_ok = bcast_ok && (a->ne[d] == 1 || a->ne[d] == x->ne[d]);
        }
        const bool dim_ok   = ggml_are_same_shape(add, x) && ggml_nelements(x) <= INT_MAX;
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && bcast_ok && n_dims_a <= 1;

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {}) && !ggml_cuda_mm_is_ext(cgraph->nodes[i + 2])) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, true)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {}) && !ggml_cuda_mm_is_ext(cgraph->nodes[i + 1])) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (op == GGML_OP_MUL_MAT_ID && ggml_cuda_can_fuse_moe_glu_rows(up, gate, glu, nullptr, nullptr)) {
                // with the GLU deferred to this launch, see ggml_cuda_try_defer_glu
                ggml_backend_cuda_context::deferred_glu & d = cuda_ctx->glu_deferred;
                const bool sib = d.target == i && d.glu != nullptr;
                ggml_cuda_mul_mat_vec_f_moe_glu_rows(*cuda_ctx, up, gate, glu, sib ? d.up->src[0] : nullptr, sib ? d.gate->src[0] : nullptr,
                    sib ? d.glu : nullptr);
                if (sib) {
                    d = {};
                }
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                // the GLU deferred to this launch, see ggml_cuda_try_defer_glu
                ggml_backend_cuda_context::deferred_glu & d = cuda_ctx->glu_deferred;
                if (op == GGML_OP_MUL_MAT_ID && d.target == i) {
                    fusion_data.sib      = d.up->src[0];
                    fusion_data.sib_gate = d.gate->src[0];
                    fusion_data.sib_dst  = d.glu;
                    d = {};
                }

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            const bool cache_pair = op == GGML_OP_MUL_MAT_ID && ggml_cuda_expert_cache_glu_pair(up, gate);
            if (cache_pair || ggml_cuda_should_fuse_mul_mat_vec_q(up, true)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                // the GLU deferred to this launch, see ggml_cuda_try_defer_glu
                ggml_backend_cuda_context::deferred_glu & d = cuda_ctx->glu_deferred;
                if (op == GGML_OP_MUL_MAT_ID && d.target == i) {
                    fusion_data.sib      = d.up->src[0];
                    fusion_data.sib_gate = d.gate->src[0];
                    fusion_data.sib_dst  = d.glu;
                    d = {};
                }

                // pools of cached experts, each read through its own remapped ids
                ggml_tensor remap[2];
                if (cache_pair) {
                    ggml_cuda_expert_cache_remap(*cuda_ctx, src0, ids, &remap[0]);
                    ggml_cuda_expert_cache_remap(*cuda_ctx, gate->src[0], ids, &remap[1]);
                    fusion_data.gate_ids = &remap[1];
                    ids = &remap[0];
                }

                // the q8_1 copy of a dense GLU for its down projection, see ggml_cuda_mmvq_q8_args
                if (op == GGML_OP_MUL_MAT && ggml_cuda_mmvq_q8_1_enabled()) {
                    ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 2);
                }

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_f_glu(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_f_glu(*cuda_ctx, src0, src1, &fusion_data, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat, then times the sigmoid of one value, plus another tensor, at one token: Qwen3.5-MoE adds its gated shared
    //   expert to the routed experts like this. Each thread reads the row of the added tensor it then writes.
    if (node->op == GGML_OP_MUL_MAT) {
        constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const int out_nodes[] = { i + 3 };
        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops, out_nodes, 1) &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID) {
            const ggml_tensor * sig = cgraph->nodes[i + 1];
            const ggml_tensor * mul = cgraph->nodes[i + 2];
            ggml_tensor *       add = cgraph->nodes[i + 3];
            const ggml_tensor * g   = sig->src[0];
            const ggml_tensor * acc = add->src[0] == mul ? add->src[1] : add->src[0];
            if (((mul->src[0] == node && mul->src[1] == sig) || (mul->src[0] == sig && mul->src[1] == node)) &&
                    (add->src[0] == mul || add->src[1] == mul) &&
                    g->type == GGML_TYPE_F32 && ggml_nelements(g) == 1 &&
                    acc->type == GGML_TYPE_F32 && ggml_is_contiguous(acc) && ggml_are_same_shape(acc, node) &&
                    ggml_is_contiguous(add) && ggml_cuda_should_fuse_mul_mat_vec_q(node) && !ggml_cuda_op_mul_mat_use_fwht(node) &&
                    !ggml_cuda_tensors_overlap(add, g) && ggml_cuda_same_or_disjoint(add, acc)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.x_bias    = acc;
                fusion_data.x_sigmoid = g;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1], nullptr, add, &fusion_data);
                return 3;
            }
        }
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        // the fused kernels read an F32 bias from memory, so the bias cannot be the matmul result
        if (bias_tensor->type != GGML_TYPE_F32 || bias_node->type != GGML_TYPE_F32 || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // A MUL_MAT of one f32 row right after another f32 MUL_MAT of the same input and width runs as one more row
    //   of the first one's mmvf launch, at 1-4 tokens: Qwen3.5-MoE expands its shared expert gate right after its
    //   router (one 1-block launch per layer, ~3 us at one token, 5 us at the 4 of a verify step). With no node between
    //   the two, the second one's dst holds nothing live when it is written early. GGML_CUDA_NO_SIBLING_ROW=1 runs them
    //   apart.
    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && cuda_ctx->stream_context().concurrent_events.empty()) {
        static const bool no_sibling_row = getenv("GGML_CUDA_NO_SIBLING_ROW") != nullptr;
        ggml_tensor * sib = cgraph->nodes[i + 1];
        if (!no_sibling_row && sib->op == GGML_OP_MUL_MAT && !ggml_cuda_mm_is_ext(sib) && sib->src[1] == node->src[1] &&
                node->src[0]->type == GGML_TYPE_F32 && sib->src[0]->type == GGML_TYPE_F32 &&
                sib->src[0]->ne[0] == node->src[0]->ne[0] && ggml_nrows(sib->src[0]) == 1 &&
                ggml_is_contiguous(sib->src[0]) && node->ne[1] <= 4 && ggml_nrows(node) == node->ne[1] &&
                ggml_is_contiguous(node) && ggml_is_contiguous(sib) && ggml_nelements(sib) == node->ne[1] &&
                !ggml_cuda_op_mul_mat_use_fwht(node) && !ggml_cuda_op_mul_mat_use_fwht(sib) &&
                (node->ne[1] == 1 ? ggml_cuda_should_fuse_mul_mat_vec_f(node) :
                    !ggml_cuda_expert_cache_is(node->src[0]) &&
                    ggml_cuda_mul_mat_choose(*cuda_ctx, node->src[0], node->src[1], node) == GGML_CUDA_MUL_MAT_PATH_MMVF) &&
                ggml_cuda_mul_mat_choose(*cuda_ctx, sib->src[0], sib->src[1], sib) == GGML_CUDA_MUL_MAT_PATH_MMVF &&
                !ggml_cuda_tensors_overlap(sib, node) && !ggml_cuda_tensors_overlap(sib, node->src[1])) {
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.sib     = sib->src[0];
            fusion_data.sib_dst = sib;
            // and the expert selection of the router logits after them
            ggml_cuda_topk_moe_fold(cuda_ctx, cgraph, i, sib, i + 1, fusion_data);
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, node->src[0], node->src[1], nullptr, node, &fusion_data);
            return 1;
        }
    }

    // A one-token MUL_MAT and the next one or two MUL_MATs of the same input, type and K with only views between them
    //   (the qkv and z projections of a Qwen3.5 gated delta net layer, the Q, K and V projections of an attention layer):
    //   one mmvq or mmvf launch, the siblings' rows after the first's. Nothing runs between them, so a sibling's dst
    //   holds nothing live when it is written early.
    const auto sibling_kernel = [&](const ggml_tensor * t) -> int { // 1: mmvq, 2: mmvf, 0: neither
        if (ggml_cuda_should_fuse_mul_mat_vec_q(t)) {
            return ggml_cuda_op_mul_mat_use_fwht(t) ? 0 : 1;
        }
        if (ggml_cuda_should_fuse_mul_mat_vec_f(t) && cuda_ctx->stream_context().concurrent_events.empty() &&
                ggml_cuda_mul_mat_choose(*cuda_ctx, t->src[0], t->src[1], t) == GGML_CUDA_MUL_MAT_PATH_MMVF) {
            return 2;
        }
        return 0;
    };
    // 3: mmvf of 2-6 tokens with the 16-byte loads and rows in blocks of 4 (the verify batch of a draft)
    const auto sibling_kernel_mt = [&](const ggml_tensor * t) -> int {
        const ggml_tensor * w = t->src[0];
        const ggml_tensor * y = t->src[1];
        const bool ok = (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && ggml_nrows(w) == w->ne[1] &&
            w->ne[1] % 4 == 0 && w->ne[0] % 8 == 0 && w->nb[1] % 16 == 0 && (uintptr_t) w->data % 16 == 0 &&
            y->ne[1] >= 2 && y->ne[1] <= 6 && ggml_nrows(y) == y->ne[1] && y->nb[1] % 16 == 0 &&
            (uintptr_t) y->data % 16 == 0 && !ggml_cuda_expert_cache_is(w) &&
            cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_mul_mat_choose(*cuda_ctx, w, y, t) == GGML_CUDA_MUL_MAT_PATH_MMVF;
        return ok ? 3 : 0;
    };
    // 4: mmvq of 2-8 tokens (the verify batch of a draft: qwen4exp's hyper-connection down projection and its 4-row inject,
    //   the qkv and gate projections of a gated delta net layer, the Q, K and V projections of gemma's 6-token verify), rows
    //   in pairs. GGML_CUDA_SIBLING_ROWS_MMVQ_MT4=1 keeps it to 4 tokens.
    static const int mmvq_mt_max_cols = getenv("GGML_CUDA_SIBLING_ROWS_MMVQ_MT4") != nullptr ? 4 : 8;
    const auto sibling_kernel_mmvq_mt = [&](const ggml_tensor * t) -> int {
        const ggml_tensor * w = t->src[0];
        const ggml_tensor * y = t->src[1];
        const bool bad_padding_clear = ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(w) != ggml_backend_buffer_get_alloc_size(w->buffer, w) && w->view_src;
        const bool ok = ggml_is_quantized(w->type) && !bad_padding_clear && ggml_nrows(w) == w->ne[1] && w->ne[1] % 2 == 0 &&
            y->ne[1] >= 2 && y->ne[1] <= mmvq_mt_max_cols && ggml_nrows(y) == y->ne[1] && !ggml_cuda_expert_cache_is(w) &&
            !ggml_cuda_op_mul_mat_use_fwht(t) && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_mul_mat_choose(*cuda_ctx, w, y, t) == GGML_CUDA_MUL_MAT_PATH_MMVQ;
        return ok ? 4 : 0;
    };
    static const bool no_sibling_rows_mt   = getenv("GGML_CUDA_NO_SIBLING_ROWS_MT") != nullptr;
    static const bool no_sibling_rows_mmvq = getenv("GGML_CUDA_NO_SIBLING_ROWS_MMVQ_MT") != nullptr;
    const auto sibling_kernel_any_mt = [&](const ggml_tensor * t) -> int {
        if (no_sibling_rows_mt) {
            return 0;
        }
        const int k = sibling_kernel_mt(t);
        return k != 0 || no_sibling_rows_mmvq ? k : sibling_kernel_mmvq_mt(t);
    };
    {
        const int n = ggml_cuda_try_fuse_moe_chain(cuda_ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    if (ggml_cuda_try_fuse_mmvq_sum2(cuda_ctx, cgraph, i)) {
        return 2;
    }
    {
        const int n = ggml_cuda_try_fuse_mmvq_group(cuda_ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    const int node_sibling_kernel = node->op == GGML_OP_MUL_MAT && node->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(node) ?
        (ggml_nrows(node->src[1]) == 1 ? sibling_kernel(node) : sibling_kernel_any_mt(node)) : 0;
    if (node_sibling_kernel != 0) {
        static const bool no_sibling_rows  = getenv("GGML_CUDA_NO_SIBLING_ROWS") != nullptr;
        static const bool no_sibling_rows3 = getenv("GGML_CUDA_NO_SIBLING_ROWS3") != nullptr;
        static const bool no_sibling_rows4 = getenv("GGML_CUDA_NO_SIBLING_ROWS4") != nullptr;
        const auto next_node = [&](int n) {
            n++;
            while (n < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[n])) {
                n++;
            }
            return n;
        };
        const auto reads = [](const ggml_tensor * n, const ggml_tensor * t) {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (n->src[s] != nullptr && ggml_cuda_tensors_overlap(n->src[s], t)) {
                    return true;
                }
            }
            return false;
        };
        // Inkling 2's loop gate: the gain product (node), the forget product next and the tanh gate of their rows after it
        //   (llama_model_inkling2::graph::control), one launch (ggml_cuda_mul_mat_vec_f_gate_rows); each product read only
        //   by the gate. GGML_CUDA_NO_LOOP_GATE_ROWS=1 turns it off.
        static const bool no_gate_rows = getenv("GGML_CUDA_NO_LOOP_GATE_ROWS") != nullptr;
        if (node_sibling_kernel == 2 && !no_gate_rows) {
            const int j  = next_node(i);
            const int g0 = j < cgraph->n_nodes ? next_node(j) : cgraph->n_nodes;
            ggml_tensor * fm = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
            if (fm != nullptr && g0 + 5 < cgraph->n_nodes && fm->op == GGML_OP_MUL_MAT && !ggml_cuda_mm_is_ext(fm) && fm->src[1] == node->src[1] &&
                    cgraph->nodes[g0]->op == GGML_OP_UNARY && cgraph->nodes[g0]->src[0] == fm &&
                    ggml_can_fuse_subgraph(cgraph, g0, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { g0 + 5 }) &&
                    ggml_cuda_should_fuse_tanh_gate(cgraph->nodes[g0], cgraph->nodes[g0 + 1], cgraph->nodes[g0 + 2], cgraph->nodes[g0 + 3],
                        cgraph->nodes[g0 + 4], cgraph->nodes[g0 + 5]) &&
                    cgraph->nodes[g0 + 3]->src[0] == node && ggml_cuda_graph_use_count(cgraph, node) == 1 &&
                    ggml_cuda_graph_use_count(cgraph, fm) == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(fm->flags & GGML_TENSOR_FLAG_OUTPUT) && (fm->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    ggml_nrows(cgraph->nodes[g0 + 5]) == 1 &&
                    ggml_cuda_mul_mat_vec_f_gate_rows_supported(*cuda_ctx, node->src[0], fm->src[0], node->src[1], node, fm)) {
                ggml_tensor * out = cgraph->nodes[g0 + 5];
                const ggml_tensor * c = cgraph->nodes[g0 + 2]->src[0];
                const ggml_tensor * m = cgraph->nodes[g0 + 4]->src[1];
                // element-wise in the rows: out may take the memory of c or m in their layout, not overlap the rest
                bool mem_ok = !ggml_cuda_tensors_overlap(out, node->src[1]) && !ggml_cuda_tensors_overlap(out, node->src[0]) &&
                    !ggml_cuda_tensors_overlap(out, fm->src[0]);
                for (const ggml_tensor * in : { c, m }) {
                    const bool same = in->data == out->data && ggml_is_contiguous(in) && ggml_are_same_shape(in, out);
                    mem_ok = mem_ok && (same || !ggml_cuda_tensors_overlap(in, out));
                }
                if (mem_ok) {
                    ggml_cuda_mul_mat_vec_f_gate_rows(*cuda_ctx, node->src[0], fm->src[0], node->src[1], c, m, out);
                    return g0 + 5 - i;
                }
            }
        }
        // A gated delta net layer at 2-8 tokens (the verify batch of a draft), alpha at i: alpha's and beta's rows after those of
        //   the qkv and z projections next (as at one token, see ggml_cuda_gdn_gate_match), then the gate and the sigmoid of
        //   beta in one launch: two instead of five. GGML_CUDA_NO_GDN_GATE_ROWS_MT=1 runs them apart.
        static const bool no_gdn_gate_mt = getenv("GGML_CUDA_NO_GDN_GATE_ROWS_MT") != nullptr;
        if (node_sibling_kernel == 4 && !no_sibling_rows && !no_sibling_rows3 && !no_gdn_gate_mt && ggml_cuda_gdn_gate_match(cgraph, i)) {
            const int j = next_node(i + 8);
            const int k = j < cgraph->n_nodes ? next_node(j) : j;
            ggml_tensor * n[4] = { j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr, k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr,
                node, cgraph->nodes[i + 6] };
            bool ok = n[0] != nullptr && n[1] != nullptr;
            for (int a = 0; ok && a < 4; a++) {
                const ggml_tensor * w = n[a]->src[0];
                ok = n[a]->op == GGML_OP_MUL_MAT && !ggml_cuda_mm_is_ext(n[a]) && (n[a]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    n[a]->src[1]->data == node->src[1]->data && ggml_are_same_shape(n[a]->src[1], node->src[1]) &&
                    ggml_are_same_stride(n[a]->src[1], node->src[1]) && w->type == node->src[0]->type &&
                    w->ne[0] == node->src[0]->ne[0] && w->nb[1] == node->src[0]->nb[1] && ggml_is_contiguous(n[a]) &&
                    sibling_kernel_any_mt(n[a]) == 4;
            }
            // alpha and beta go where the gate and the sigmoid do, which the second launch makes of them in place
            ggml_tensor * mul_a = cgraph->nodes[i + 4];
            ggml_tensor * sig   = cgraph->nodes[i + 8];
            const ggml_tensor * outs[4] = { n[0], n[1], mul_a, sig };
            for (int a = 0; ok && a < 4; a++) {
                ok = !ggml_cuda_tensors_overlap(outs[a], node->src[1]);
                for (int b = a + 1; ok && b < 4; b++) {
                    ok = !ggml_cuda_tensors_overlap(outs[a], outs[b]);
                }
            }
            if (ok) {
                ggml_tensor alpha = *n[2];
                ggml_tensor beta  = *n[3];
                alpha.data = mul_a->data;
                beta.data  = sig->data;
                // the elementwise ops on those copies
                ggml_tensor alpha_r = *cgraph->nodes[i + 1];
                ggml_tensor beta_r  = *cgraph->nodes[i + 7];
                ggml_tensor add_c   = *cgraph->nodes[i + 2];
                ggml_tensor sig_c   = *sig;
                alpha_r.data = alpha.data;
                beta_r.data  = beta.data;
                add_c.src[add_c.src[0] == cgraph->nodes[i + 1] ? 0 : 1] = &alpha_r;
                sig_c.src[0] = &beta_r;
                ggml_tensor unary_c = *cgraph->nodes[i + 3];
                ggml_tensor mul_c   = *mul_a;
                unary_c.src[0] = &add_c;
                mul_c.src[mul_c.src[0] == cgraph->nodes[i + 3] ? 0 : 1] = &unary_c;
                if (ggml_cuda_should_fuse_add_softplus_mul_sigmoid(&add_c, &unary_c, &mul_c, &sig_c)) {
                    ggml_cuda_mm_fusion_args_host fusion_data{};
                    fusion_data.sib      = n[1]->src[0];
                    fusion_data.sib_dst  = n[1];
                    fusion_data.sib2     = alpha.src[0];
                    fusion_data.sib2_dst = &alpha;
                    fusion_data.sib3     = beta.src[0];
                    fusion_data.sib3_dst = &beta;
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, n[0]->src[0], n[0]->src[1], nullptr, n[0], &fusion_data);
                    ggml_cuda_op_add_softplus_mul_sigmoid(*cuda_ctx, &add_c, &unary_c, &mul_c, &sig_c);
                    return k - i;
                }
            }
        }
        // mmvf takes a third sibling
        const int max_sibs = no_sibling_rows3 ? 1 : (node_sibling_kernel == 2 || node_sibling_kernel == 3) && !no_sibling_rows4 ? 3 : 2;
        ggml_tensor * sibs[3] = { nullptr, nullptr, nullptr };
        int n_sibs = 0;
        int last   = i;
        while (!no_sibling_rows && n_sibs < max_sibs) {
            const int j = next_node(last);
            const int k = next_node(j);
            ggml_tensor * sib = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
            // the node after it must not read it: it may fuse with it (not past one token for mmvq, which fuses no gate
            //   or epilogue there: a shared expert's gate and up before their GLU)
            if (sib == nullptr || sib->op != GGML_OP_MUL_MAT || ggml_cuda_mm_is_ext(sib) || !(sib->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                    sib->src[1]->data != node->src[1]->data || !ggml_are_same_shape(sib->src[1], node->src[1]) ||
                    !ggml_are_same_stride(sib->src[1], node->src[1]) || sib->src[0]->type != node->src[0]->type ||
                    sib->src[0]->ne[0] != node->src[0]->ne[0] || sib->src[0]->nb[1] != node->src[0]->nb[1] ||
                    ggml_nrows(sib->src[0]) != sib->src[0]->ne[1] || !ggml_is_contiguous(sib) ||
                    (node_sibling_kernel >= 3 ? sibling_kernel_any_mt(sib) : sibling_kernel(sib)) != node_sibling_kernel ||
                    ggml_cuda_tensors_overlap(sib, node) || ggml_cuda_tensors_overlap(sib, node->src[1]) ||
                    (n_sibs > 0 && ggml_cuda_tensors_overlap(sib, sibs[0])) ||
                    (n_sibs > 1 && ggml_cuda_tensors_overlap(sib, sibs[1])) ||
                    (node_sibling_kernel != 4 && k < cgraph->n_nodes && reads(cgraph->nodes[k], sib))) {
                break;
            }
            sibs[n_sibs++] = sib;
            last = j;
        }
        if (n_sibs > 0) {
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.sib     = sibs[0]->src[0];
            fusion_data.sib_dst = sibs[0];
            if (n_sibs > 1) {
                fusion_data.sib2     = sibs[1]->src[0];
                fusion_data.sib2_dst = sibs[1];
            }
            if (n_sibs > 2) {
                fusion_data.sib3     = sibs[2]->src[0];
                fusion_data.sib3_dst = sibs[2];
            }
            if (node_sibling_kernel == 1 || node_sibling_kernel == 4) {
                // the CONCATs along the rows of all these products right after them, read by nothing else ([q|k|v] ahead of a
                //   convolution): the launch writes the products there. GGML_CUDA_NO_SIBLING_CONCAT=1 turns it off
                static const bool no_sibling_cat = getenv("GGML_CUDA_NO_SIBLING_CONCAT") != nullptr;
                ggml_tensor * cat = no_sibling_cat ? nullptr : node;
                int j = last;
                for (int s = 0; s < n_sibs && cat != nullptr; s++) {
                    j = next_node(j);
                    ggml_tensor * c = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
                    const bool ok = c != nullptr && c->op == GGML_OP_CONCAT && ggml_get_op_params_i32(c, 0) == 0 && c->src[0] == cat &&
                        c->src[1] == sibs[s] && (c->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(c) &&
                        ggml_cuda_is_inner(cgraph, cat) && ggml_cuda_is_inner(cgraph, sibs[s]);
                    cat = ok ? c : nullptr;
                }
                if (cat != nullptr && !ggml_cuda_tensors_overlap(cat, node->src[1])) {
                    fusion_data.cat = cat;
                    last            = j;
                }
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1], nullptr, node, &fusion_data);
            } else {
                fusion_data.sib_rows = true;
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, node->src[0], node->src[1], nullptr, node, &fusion_data);
            }
            return last - i;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_GET_ROWS_MEAN, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_get_rows_mean_norm_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[i + 3], cgraph->nodes[i + 5]);
        return 5;
    }

    // a hyper-connection combine and the norm + mixes matvec of the next block, see ggml_cuda_try_fuse_hc_post
    if (node->op == GGML_OP_DSV4_HC_POST) {
        const int n = ggml_cuda_try_fuse_hc_post(cuda_ctx, cgraph, i, nullptr);
        if (n > 0) {
            return n;
        }
    }

    // DeepSeek-V4's hyper-connection mixes: a weightless norm of one long row and a few f32 rows of w over it
    //   (not ggml_can_fuse: it wants the nodes of the same shape)
    if (node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes && ggml_node_get_use_count(cgraph, i) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (cgraph->nodes[i + 1]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_mm_is_ext(cgraph->nodes[i + 1]) && ggml_cuda_should_fuse_rms_norm_mul_mat(node, cgraph->nodes[i + 1])) {
        ggml_cuda_op_rms_norm_mul_mat(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // the norms (and ropes) of the Q, K and V of one or more tokens, two or three of the fusions below with only views
    //   between them, or after the first the plain SET_ROWS of a V into its cache: one launch
    if (node->op == GGML_OP_RMS_NORM) {
        static const bool no_norm_rope_multi = getenv("GGML_CUDA_NO_NORM_ROPE_MULTI") != nullptr;
        // the fusion at j as { rms_norm, mul, rope, set_rows } and its last node, else -1
        const auto match = [&](const int j, ggml_tensor ** t) -> int {
            ggml_tensor ** n = cgraph->nodes;
            if (ggml_cuda_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
                t[0] = n[j]; t[1] = n[j + 1]; t[2] = n[j + 2]; t[3] = n[j + 4];
                return j + 4;
            }
            if (ggml_cuda_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
                t[0] = n[j]; t[1] = n[j + 1]; t[2] = n[j + 2]; t[3] = nullptr;
                return j + 2;
            }
            if (ggml_cuda_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE }, {})) {
                t[0] = n[j]; t[1] = n[j + 1]; t[2] = n[j + 3]; t[3] = nullptr;
                return j + 3;
            }
            if (ggml_cuda_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_ROPE }, {})) {
                t[0] = n[j]; t[1] = nullptr; t[2] = n[j + 1]; t[3] = nullptr;
                return j + 1;
            }
            if (ggml_cuda_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
                t[0] = n[j]; t[1] = nullptr; t[2] = nullptr; t[3] = n[j + 2];
                return j + 2;
            }
            return -1;
        };
        ggml_tensor * segs[3][4];
        int n_segs = 0;
        int last   = -1;
        for (int j = i; !no_norm_rope_multi && n_segs < 3 && j < cgraph->n_nodes; ) {
            ggml_tensor * n = cgraph->nodes[j];
            int end = -1;
            if (n->op == GGML_OP_RMS_NORM) {
                end = match(j, segs[n_segs]);
            } else if (n_segs > 0 && n->op == GGML_OP_SET_ROWS && (n->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    n->src[0]->type == GGML_TYPE_F32 && ggml_nrows(n->src[0]) == n->src[0]->ne[1]) {
                segs[n_segs][0] = nullptr;
                segs[n_segs][1] = nullptr;
                segs[n_segs][2] = nullptr;
                segs[n_segs][3] = n;
                end = j;
            }
            if (end < 0) {
                break;
            }
            last = end;
            n_segs++;
            j = end + 1;
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                j++;
            }
        }
        // all run at once: no output may sit on the input or the output of another
        const auto out = [&](const int s) {
            return segs[s][3] ? segs[s][3] : segs[s][2] ? segs[s][2] : segs[s][1] ? segs[s][1] : segs[s][0];
        };
        const auto in = [&](const int s) {
            return segs[s][0] ? segs[s][0]->src[0] : segs[s][3]->src[0];
        };
        bool apart = true;
        for (int s = 0; s < n_segs; ++s) {
            for (int t = 0; t < n_segs; ++t) {
                if (s != t && (ggml_cuda_tensors_overlap(out(s), in(t)) || ggml_cuda_tensors_overlap(out(s), out(t)))) {
                    apart = false;
                }
            }
        }
        if (n_segs >= 2 && apart && ggml_cuda_op_rms_norm_mul_rope_multi(*cuda_ctx, segs, n_segs)) {
            return last - i;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 3], nullptr);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, nullptr, cgraph->nodes[i + 1], nullptr);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, nullptr, nullptr, cgraph->nodes[i + 2]);
        return 2;
    }

    // gemma4's MoE block ends in the post-norms of the dense MLP and of the experts, summed, before the sandwich norms
    //   below: the sum is made in the same launch
    if (node->op == GGML_OP_RMS_NORM && i + 9 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 4]->op == GGML_OP_ADD && cgraph->nodes[i + 5]->op == GGML_OP_RMS_NORM) {
        const int  j         = i + 5;
        const bool has_scale = cgraph->nodes[j + 3]->op == GGML_OP_MUL;
        const int  n_ops     = 5 + (has_scale ? 6 : 5);
        if (i + n_ops <= cgraph->n_nodes &&
                ggml_cuda_should_fuse_rms_norm_add_rms_norm(cgraph->nodes[j], cgraph->nodes[j + 1], cgraph->nodes[j + 2],
                    has_scale ? cgraph->nodes[j + 3] : nullptr, cgraph->nodes[i + n_ops - 2], cgraph->nodes[i + n_ops - 1]) &&
                ggml_cuda_should_fuse_rms_norm_pair_add(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3],
                    cgraph->nodes[i + 4], cgraph->nodes[j], cgraph->nodes[i + n_ops - 3], cgraph->nodes[i + n_ops - 1])) {
            const int outputs[2] = { i + n_ops - 3, i + n_ops - 1 };
            const enum ggml_op ops_scale[11] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD,
                GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const enum ggml_op ops[10]       = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD,
                GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, has_scale ? ops_scale : ops, outputs, 2)) {
                ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + n_ops - 1);
                ggml_cuda_op_rms_norm_add_rms_norm(*cuda_ctx, cgraph->nodes[j], cgraph->nodes[j + 1], cgraph->nodes[j + 2],
                    has_scale ? cgraph->nodes[j + 3] : nullptr, cgraph->nodes[i + n_ops - 2], cgraph->nodes[i + n_ops - 1],
                    node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
                return n_ops - 1;
            }
        }
    }

    // the attention post-norm of a gemma4 MoE layer, its residual add and the router input, rms_norm(y) * s * w: the
    //   router norm in the launch of the post-norm, one launch less per layer and token
    if (node->op == GGML_OP_RMS_NORM && i + 5 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 4]->op == GGML_OP_SCALE &&
            ggml_cuda_should_fuse_rms_norm_add_rms_norm(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr,
                cgraph->nodes[i + 3], cgraph->nodes[i + 5], cgraph->nodes[i + 4])) {
        const int outputs[2] = { i + 2, i + 5 };
        const enum ggml_op ops[6] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 2)) {
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 5);
            ggml_cuda_op_rms_norm_add_rms_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr,
                cgraph->nodes[i + 3], cgraph->nodes[i + 5], nullptr, nullptr, nullptr, nullptr, cgraph->nodes[i + 4]);
            return 5;
        }
    }

    // the sandwich norms of gemma: a block's post-norm, the residual add (and the layer output scale) and the next block's
    //   pre-norm of the same row, two or three launches per block
    if (node->op == GGML_OP_RMS_NORM && i + 4 < cgraph->n_nodes) {
        const bool has_scale = cgraph->nodes[i + 3]->op == GGML_OP_MUL;
        const int  n_ops     = has_scale ? 6 : 5;
        if (i + n_ops <= cgraph->n_nodes &&
                ggml_cuda_should_fuse_rms_norm_add_rms_norm(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2],
                    has_scale ? cgraph->nodes[i + 3] : nullptr, cgraph->nodes[i + n_ops - 2], cgraph->nodes[i + n_ops - 1])) {
            const int outputs[2] = { i + n_ops - 3, i + n_ops - 1 };
            const enum ggml_op ops_scale[6] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const enum ggml_op ops[5]       = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, has_scale ? ops_scale : ops, outputs, 2)) {
                ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + n_ops - 1);
                ggml_cuda_op_rms_norm_add_rms_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2],
                    has_scale ? cgraph->nodes[i + 3] : nullptr, cgraph->nodes[i + n_ops - 2], cgraph->nodes[i + n_ops - 1]);
                return n_ops - 1;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // The alpha and beta projections of a gated delta net layer read the same input, have a few dozen rows and are
    //   followed by elementwise ops of their own: two GEMV and two elementwise launches per layer, in one.
    //   The GEMV sums x and gate exactly as it sums x alone.
    ggml_cuda_mul_mat_vec_t gdn_gate_mul_mat_vec = node->op == GGML_OP_MUL_MAT ? ggml_cuda_should_fuse_gdn_gate(cgraph, i) : nullptr;

    // ... and the qkv and z projections right after them, of the same input (qwen35 builds them in this order): one mmvq
    //   launch, the qkv rows, z's after them, then alpha's with beta and the gate epilogue. Each row sums as in its own
    //   launch. GGML_CUDA_NO_SIBLING_ROWS=1 runs them apart. The same on mmvf for 2-byte float rows
    //   (ggml_cuda_mul_mat_vec_f_gdn_qkv, GGML_CUDA_NO_GDN_QKV_MMVF=1 runs them apart).
    static const bool no_sibling_rows = getenv("GGML_CUDA_NO_SIBLING_ROWS") != nullptr;
    static const bool no_gdn_qkv_mmvf = getenv("GGML_CUDA_NO_GDN_QKV_MMVF") != nullptr;
    const bool gdn_qkv_mmvf = gdn_gate_mul_mat_vec == ggml_cuda_mul_mat_vec_f && !no_gdn_qkv_mmvf;
    if ((gdn_gate_mul_mat_vec == ggml_cuda_mul_mat_vec_q || gdn_qkv_mmvf) && !no_sibling_rows) {
        int j = i + 9;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        int k = j + 1;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        int l = k + 1;
        while (l < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[l])) {
            l++;
        }
        ggml_tensor * qkv = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        ggml_tensor * z   = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
        ggml_tensor * mul_a = cgraph->nodes[i + 4];
        ggml_tensor * beta  = cgraph->nodes[i + 8];
        const ggml_tensor * x = node->src[1];
        const auto reads = [](const ggml_tensor * n, const ggml_tensor * t) {
            for (int q = 0; q < GGML_MAX_SRC; q++) {
                if (n->src[q] != nullptr && ggml_cuda_tensors_overlap(n->src[q], t)) {
                    return true;
                }
            }
            return false;
        };
        const auto same_rows = [&](const ggml_tensor * w) {
            return w->type == node->src[0]->type && w->ne[0] == node->src[0]->ne[0] && w->nb[1] == node->src[0]->nb[1] &&
                ggml_nrows(w) == w->ne[1];
        };
        // mmvf: where each would run on its own, and summed in the precision of alpha and beta
        const auto mmvf_alone = [&](const ggml_tensor * t) {
            return ggml_cuda_should_fuse_mul_mat_vec_f(t) && cuda_ctx->stream_context().concurrent_events.empty() &&
                ggml_cuda_mul_mat_choose(*cuda_ctx, t->src[0], t->src[1], t) == GGML_CUDA_MUL_MAT_PATH_MMVF &&
                ggml_prec(t->op_params[0]) == GGML_PREC_UNDEFINED;
        };
        bool ok = qkv != nullptr && z != nullptr && qkv->op == GGML_OP_MUL_MAT && z->op == GGML_OP_MUL_MAT &&
            (qkv->flags & GGML_TENSOR_FLAG_COMPUTE) && (z->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            qkv->src[1]->data == x->data && z->src[1]->data == x->data &&
            ggml_are_same_shape(qkv->src[1], x) && ggml_are_same_stride(qkv->src[1], x) &&
            ggml_are_same_shape(z->src[1], x) && ggml_are_same_stride(z->src[1], x) && ggml_nrows(x) == 1 &&
            same_rows(qkv->src[0]) && same_rows(z->src[0]) && same_rows(cgraph->nodes[i + 6]->src[0]) &&
            ggml_is_contiguous(qkv) && ggml_is_contiguous(z) &&
            (gdn_qkv_mmvf ? mmvf_alone(qkv) && mmvf_alone(z) &&
                ggml_cuda_mul_mat_vec_f_gdn_qkv(qkv->src[0], x, z->src[0], node->src[0], cgraph->nodes[i + 6]->src[0]) :
                ggml_cuda_should_fuse_mul_mat_vec_q(qkv) && ggml_cuda_should_fuse_mul_mat_vec_q(z)) &&
            !ggml_cuda_op_mul_mat_use_fwht(qkv) && !ggml_cuda_op_mul_mat_use_fwht(z) &&
            (l >= cgraph->n_nodes || !reads(cgraph->nodes[l], z));
        const ggml_tensor * outs[4] = { qkv, z, mul_a, beta };
        for (int a = 0; ok && a < 4; a++) {
            ok = !ggml_cuda_tensors_overlap(outs[a], x);
            for (int b = a + 1; ok && b < 4; b++) {
                ok = !ggml_cuda_tensors_overlap(outs[a], outs[b]);
            }
        }
        if (ok) {
            ggml_tensor * add = cgraph->nodes[i + 2];
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.sib      = z->src[0];
            fusion_data.sib_dst  = z;
            fusion_data.gdn_x    = node->src[0];
            fusion_data.gdn_dst  = mul_a;
            fusion_data.gate     = cgraph->nodes[i + 6]->src[0];
            fusion_data.gdn_dt   = add->src[0] == cgraph->nodes[i + 1] ? add->src[1] : add->src[0];
            fusion_data.gdn_a    = mul_a->src[0] == cgraph->nodes[i + 3] ? mul_a->src[1] : mul_a->src[0];
            fusion_data.gdn_beta = beta;
            // and the convolution of qkv in the epilogue of its rows
            ggml_cuda_ssm_conv_state_fusion cf;
            const ggml_tensor * launch_tensors[5] = { x, qkv, z, mul_a, beta };
            const int concat_idx = ggml_cuda_gdn_conv_fold(cuda_ctx, cgraph, k, qkv, launch_tensors, 5, cf);
            if (concat_idx >= 0) {
                fusion_data.conv_states     = (const float *) ((const char *) cf.states->data + cf.state_offs);
                fusion_data.conv_ids        = (const int32_t *) cf.ids->data;
                fusion_data.conv_row_stride = (int64_t) (cf.states->nb[1] / sizeof(float));
                fusion_data.conv_w          = (const float *) cf.ssm_conv->src[1]->data;
                fusion_data.conv_w_stride   = (int64_t) (cf.ssm_conv->src[1]->nb[1] / sizeof(float));
                fusion_data.conv_dst        = (float *) cf.silu->data;
                fusion_data.conv_slot[0]    = cf.slots.dst[0];
                fusion_data.conv_slot[1]    = cf.slots.dst[1];
                cuda_ctx->q8_1_input_invalidate(cf.silu);
                cuda_ctx->cublas_input_invalidate(cf.silu);
                cuda_ctx->conv_folded_concat = cgraph->nodes[concat_idx];
                cuda_ctx->conv_folded_skip   = cf.last_cpy - concat_idx;
            }
            if (gdn_qkv_mmvf) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, qkv->src[0], qkv->src[1], nullptr, qkv, &fusion_data);
            } else {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, qkv->src[0], qkv->src[1], nullptr, qkv, &fusion_data);
            }
            return k - i;
        }
    }

    if (gdn_gate_mul_mat_vec) {
        ggml_tensor * mul_a = cgraph->nodes[i + 4];
        ggml_tensor * add   = cgraph->nodes[i + 2];
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.gate     = cgraph->nodes[i + 6]->src[0];
        fusion_data.gdn_dt   = add->src[0] == cgraph->nodes[i + 1] ? add->src[1] : add->src[0];
        fusion_data.gdn_a    = mul_a->src[0] == cgraph->nodes[i + 3] ? mul_a->src[1] : mul_a->src[0];
        fusion_data.gdn_beta = cgraph->nodes[i + 8];
        // the shape and precision of alpha, the memory of the gate
        ggml_tensor gate = *node;
        gate.data = mul_a->data;
        gdn_gate_mul_mat_vec(*cuda_ctx, node->src[0], node->src[1], nullptr, &gate, &fusion_data);
        return 8;
    }

    // ... with the sigmoid of beta after it and only views between, when both are views of one projection (qwen35
    //   ssm_beta_alpha): one launch. GGML_CUDA_NO_GATE_BETA_FUSION=1 runs the sigmoid apart.
    if (node->op == GGML_OP_ADD && i + 3 < cgraph->n_nodes) {
        static const bool no_gate_beta = getenv("GGML_CUDA_NO_GATE_BETA_FUSION") != nullptr;
        int j = i + 3;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        if (!no_gate_beta && j < cgraph->n_nodes &&
                ggml_cuda_should_fuse_add_softplus_mul_sigmoid(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[j])) {
            const int idxs[4]    = { i, i + 1, i + 2, j };
            const int outputs[2] = { i + 2, j };
            const enum ggml_op ops[4] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY };
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outputs, 2)) {
                ggml_cuda_op_add_softplus_mul_sigmoid(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[j]);
                return j - i;
            }
        }
    }

    // the gate of a gated delta net layer, softplus(alpha + dt) * a
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
            ggml_cuda_should_fuse_add_softplus_mul(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        const int outputs[1] = { i + 2 };
        const enum ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
            ggml_cuda_op_add_softplus_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            return 2;
        }
    }

    // the residual add ahead of a norm: two launches per layer and token, and the sum stays an output
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
            ggml_cuda_should_fuse_rms_norm_pre_add(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        const int outputs[2] = { i, i + 2 };
        const enum ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 2)) {
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 2);
            ggml_cuda_op_rms_norm_pre_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            return 2;
        }
    }

    // the same after the sigmoid-gated shared expert of a MoE layer (qwen35moe, qwen3next): its SIGMOID, MUL and the ADD
    //   onto the routed experts would be three more launches per layer, the two ADDs ahead of the norm fit neither fusion
    if (node->op == GGML_OP_UNARY && i + 5 < cgraph->n_nodes &&
            ggml_cuda_should_fuse_rms_norm_pre_add_gated(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3],
                                                         cgraph->nodes[i + 4], cgraph->nodes[i + 5])) {
        const int outputs[2] = { i + 3, i + 5 };
        const enum ggml_op ops[6] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 2)) {
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 5);
            ggml_cuda_op_rms_norm_pre_add_gated(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3],
                                                cgraph->nodes[i + 4], cgraph->nodes[i + 5]);
            return 5;
        }
    }

    // the gated output norm of a gated delta net layer, rms_norm(x) * w * op(z): the unary reads z, not the norm
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes &&
            ggml_cuda_should_fuse_rms_norm_gated(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3])) {
        // in the launch of the matmul that reads it
        const int n_mm = ggml_cuda_try_fuse_norm_gated_mm(cuda_ctx, cgraph, i);
        if (n_mm > 0) {
            return n_mm;
        }
        const int outputs[1] = { i + 3 };
        const enum ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops, outputs, 1)) {
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 3, /*flat =*/ true);
            ggml_cuda_op_rms_norm_gated(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
            return 3;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 1);
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // the router input of gemma4, rms_norm(x) * s * w: the values of the three ops apart
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[i + 1]);
        return 2;
    }

    // l2 norm built as rms_norm + a scalar scale (build_gdn_l2_norm)
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        // not run when the gated delta net that reads it applies the norm itself
        for (int j = i + 2; j < cgraph->n_nodes && j < i + 256; j++) {
            const ggml_tensor * gdn = cgraph->nodes[j];
            if (gdn->op == GGML_OP_GATED_DELTA_NET && (gdn->src[0] == cgraph->nodes[i + 1] || gdn->src[1] == cgraph->nodes[i + 1])) {
                ggml_cuda_gated_delta_net_l2 l2;
                if (ggml_cuda_gdn_l2_fusion(cgraph, j, l2)) {
                    return 1;
                }
                break;
            }
        }
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // build_conv_state_replay: the CONCAT runs the whole chain, the CONT, SSM_CONV and SILU are skipped later
    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_ssm_conv_replay_fusion fr;
        if (ggml_cuda_ssm_conv_replay_match(cuda_ctx, cgraph, i, fr)) {
            cuda_ctx->q8_1_input_invalidate(fr.silu);
            cuda_ctx->cublas_input_invalidate(fr.silu);
            ggml_cuda_op_ssm_conv_replay(*cuda_ctx, fr.args, fr.x, fr.ssm_conv, fr.silu);
            return fr.cpy_idx - i;
        }
    }

    // build_conv_state: the CONCAT runs the whole chain, the SSM_CONV and its SILU were written there
    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_ssm_conv_state_fusion f;
        if (ggml_cuda_ssm_conv_state_fusion_match(cuda_ctx, cgraph, i, f)) {
            cuda_ctx->q8_1_input_invalidate(f.silu);
            cuda_ctx->cublas_input_invalidate(f.silu);
            ggml_tensor states = *f.states; // the row from the state of this convolution
            states.data = (char *) f.states->data + f.state_offs;
            if (f.long_path) {
                ggml_cuda_op_ssm_conv_state_long(*cuda_ctx, &states, f.ids, f.x, f.ssm_conv, f.silu, f.long_slots, f.residual,
                    f.res_scale, f.res_r);
            } else {
                ggml_cuda_op_ssm_conv_state(*cuda_ctx, &states, f.ids, f.x, f.ssm_conv, f.silu, f.slots, f.gate, f.x_a, f.x_b,
                    f.residual, f.res_scale, f.res_r, f.dyn, f.epi);
                if (f.epi.mode != GGML_CUDA_SSM_CONV_EPI_NONE) {
                    ggml_tensor * eo = cgraph->nodes[f.set_rows_idx >= 0 ? f.set_rows_idx : f.silu_idx];
                    cuda_ctx->q8_1_input_invalidate(eo);
                    cuda_ctx->cublas_input_invalidate(eo);
                }
            }
            return f.last_cpy - i;
        }
    }
    if (node->op == GGML_OP_SSM_CONV) {
        int n_skip = 0;
        if (ggml_cuda_ssm_conv_state_is_folded(cuda_ctx, cgraph, i, &n_skip)) {
            return n_skip;
        }
    }

    // the fused kernel writes the SILU output while it reads the convolution input, so they may not share memory: with a
    //   node between the convolution and the SILU, ggml-alloc can give the SILU the memory of the freed concat
    const auto ssm_conv_silu_disjoint = [&](const ggml_tensor * silu) {
        return !ggml_cuda_tensors_overlap(silu, node->src[0]) && !ggml_cuda_tensors_overlap(silu, node->src[1]);
    };

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) &&
            ssm_conv_silu_disjoint(cgraph->nodes[i + 2])) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) &&
            ssm_conv_silu_disjoint(cgraph->nodes[i + 1])) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    // the same with a RESHAPE between (bailingmoe3): the SILU output is written in the shape of the convolution
    if (node->op == GGML_OP_SSM_CONV && i + 2 < cgraph->n_nodes) {
        ggml_tensor *      reshape    = cgraph->nodes[i + 1];
        ggml_tensor *      silu       = cgraph->nodes[i + 2];
        const ggml_op      ops[3]     = { GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_UNARY };
        const int          outputs[1] = { i + 2 };
        if (reshape->op == GGML_OP_RESHAPE && reshape->src[0] == node && silu->op == GGML_OP_UNARY &&
                ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && silu->src[0] == reshape && node->type == GGML_TYPE_F32 &&
                silu->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && ggml_is_contiguous(silu) &&
                ssm_conv_silu_disjoint(silu) && ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
            ggml_tensor silu_conv = *silu;
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                silu_conv.ne[d] = node->ne[d];
                silu_conv.nb[d] = node->nb[d];
            }
            ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, &silu_conv);
            return 2;
        }
    }

    // the attention output gate of qwen35: the gate is the second half of each head of the q projection, made contiguous
    //   only for its sigmoid and the mul onto the attention output
    if (node->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes &&
            ggml_cuda_should_fuse_cont_unary_mul(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        const int outputs[1] = { i + 2 };
        const enum ggml_op ops[3] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
            // one token: the q8_1 copy of the output for the output projection
            static const bool no_gate_q8_1 = getenv("GGML_CUDA_NO_GATE_Q8_1") != nullptr;
            if (!no_gate_q8_1) {
                ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 2);
            }
            ggml_cuda_op_cont_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            return 2;
        }
    }

    // the gate of a looped Inkling 2 layer input, out = c - tanh(f)*c + tanh(g)*m
    if (node->op == GGML_OP_UNARY && !ggml_cuda_fusion_disabled() &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 5 }) &&
            ggml_cuda_should_fuse_tanh_gate(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3],
                cgraph->nodes[i + 4], cgraph->nodes[i + 5])) {
        // element-wise: the output may take the memory of an input of its own layout, not overlap one otherwise
        const ggml_tensor * out = cgraph->nodes[i + 5];
        bool mem_ok = true;
        for (const ggml_tensor * in : { node->src[0], cgraph->nodes[i + 3]->src[0], cgraph->nodes[i + 2]->src[0], cgraph->nodes[i + 4]->src[1] }) {
            const bool same = in->data == out->data && ggml_is_contiguous(in) && ggml_are_same_shape(in, out);
            mem_ok = mem_ok && (same || !ggml_cuda_tensors_overlap(in, out));
        }
        if (mem_ok) {
            ggml_cuda_op_tanh_gate(*cuda_ctx, node, cgraph->nodes[i + 3], cgraph->nodes[i + 2], cgraph->nodes[i + 4], cgraph->nodes[i + 5]);
            return 5;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        // with a RELU and a SQR after it (NemoChonk's feed-forward). GGML_CUDA_NO_SOFTCAP_SQR_FUSION=1 turns it off
        static const bool no_softcap_sqr = getenv("GGML_CUDA_NO_SOFTCAP_SQR_FUSION") != nullptr;
        if (!no_softcap_sqr && node->src[0]->type == GGML_TYPE_F32 && ggml_nelements(node) <= INT_MAX && ggml_cuda_is_inner(cgraph, cgraph->nodes[i + 2]) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR }, { i + 4 }) &&
                ggml_cuda_can_fuse(cgraph, i + 3, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU }) &&
                ggml_cuda_elementwise_out_ok(cgraph->nodes[i + 4], node->src[0])) {
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 4);
            ggml_cuda_op_softcap_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
            return 4;
        }
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // the scatter weights of a hyper-connection combine (qwen4exp): 2*sigmoid(inject/hc) computed in the HC_POST that
    //   reads them, three launches less per block
    if (node->op == GGML_OP_SCALE && i + 3 < cgraph->n_nodes) {
        ggml_tensor * sig  = cgraph->nodes[i + 1];
        ggml_tensor * sc2  = cgraph->nodes[i + 2];
        ggml_tensor * post = cgraph->nodes[i + 3];
        const ggml_tensor * raw = node->src[0];
        if (sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && sig->src[0] == node &&
                sc2->op == GGML_OP_SCALE && sc2->src[0] == sig && post->op == GGML_OP_DSV4_HC_POST && post->src[2] == sc2 &&
                ggml_node_has_n_uses(cgraph, i, 1) && ggml_node_has_n_uses(cgraph, i + 1, 1) && ggml_node_has_n_uses(cgraph, i + 2, 1) &&
                (sig->flags & GGML_TENSOR_FLAG_COMPUTE) && (sc2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                (post->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                raw->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && sig->type == GGML_TYPE_F32 && sc2->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(raw) && ggml_is_contiguous(sc2) && ggml_are_same_shape(raw, sc2) &&
                !ggml_cuda_tensors_overlap(post, raw)) {
            // with the grouped norm of the next block that reads it
            static const bool no_sync = getenv("GGML_CUDA_NO_HC_POST_SYNC") != nullptr;
            const int fuse = i + 5 < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i + 4, 1) &&
                (cgraph->nodes[i + 4]->flags & GGML_TENSOR_FLAG_COMPUTE) && (cgraph->nodes[i + 5]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(cgraph->nodes[i + 4]->flags & GGML_TENSOR_FLAG_OUTPUT) ?
                ggml_cuda_should_fuse_dsv4_hc_post_rms_norm(post, cgraph->nodes[i + 4], cgraph->nodes[i + 5], raw) : 0;
            if (fuse != 0) {
                // and the down + inject projection of the next mix and its up_pre: the boundary in two launches
                const int n = cgraph->n_nodes;
                const auto next_op = [&](int k) {
                    while (k < n && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        k++;
                    }
                    return k;
                };
                const int j  = next_op(i + 6);                        // the down + inject MUL_MAT
                int       i2 = j < n ? next_op(j + 1) : n;            // the SCALE -> SILU -> up MUL_MAT of its mix rows
                // more than one token: the CONT of the strided view of its mix rows comes first, read only by the SCALE
                int c = -1;
                if (i2 < n && cgraph->nodes[i2]->op == GGML_OP_CONT && post->ne[2] > 1) {
                    c  = i2;
                    i2 = next_op(i2 + 1);
                }
                const int j2 = i2 + 3 < n ? next_op(i2 + 3) : n;      // the DSV4_HC_PRE
                bool ok = j2 < n;
                for (const int k : { j, i2, i2 + 1, i2 + 2, j2 }) {
                    ok = ok && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE);
                }
                for (int k = i2; ok && k < i2 + 3; k++) {
                    ok = ggml_node_has_n_uses(cgraph, k, 1) && !(cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT);
                }
                ok = ok && (c < 0 || (ggml_node_has_n_uses(cgraph, c, 1) && (cgraph->nodes[c]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    !(cgraph->nodes[c]->flags & GGML_TENSOR_FLAG_OUTPUT) && cgraph->nodes[i2]->src[0] == cgraph->nodes[c]));
                ok = ok && !ggml_cuda_mm_is_ext(cgraph->nodes[j]) && !ggml_cuda_mm_is_ext(cgraph->nodes[i2 + 2]) &&
                    ggml_cuda_should_fuse_dsv4_hc_boundary(post, cgraph->nodes[i + 4], cgraph->nodes[i + 5], cgraph->nodes[j], raw,
                        c < 0 ? nullptr : cgraph->nodes[c], cgraph->nodes[i2], cgraph->nodes[i2 + 1], cgraph->nodes[i2 + 2],
                        cgraph->nodes[j2]) &&
                    ggml_cuda_only_read_by(cgraph, i + 5, j2, cgraph->nodes[j], cgraph->nodes[j2]);
                if (ok) {
                    ggml_cuda_q8_1_request(cuda_ctx, cgraph, j2);
                    ggml_cuda_op_dsv4_hc_boundary(*cuda_ctx, post, node, sc2, cgraph->nodes[i + 4], cgraph->nodes[i + 5],
                        cgraph->nodes[j], cgraph->nodes[i2], cgraph->nodes[i2 + 2], cgraph->nodes[j2]);
                    return j2 - i;
                }
            }
            if (fuse == 1 || (fuse == 2 && !no_sync)) {
                ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 5, /*flat =*/ true);
                ggml_cuda_op_dsv4_hc_post_rms_norm(*cuda_ctx, post, node, sc2, cgraph->nodes[i + 4], cgraph->nodes[i + 5], fuse == 2);
                return 5;
            }
            ggml_cuda_op_dsv4_hc_post_gated(*cuda_ctx, post, node, sc2);
            return 3;
        }
    }

    // the gated shared expert of qwen35moe / qwen4exp added to the routed experts, for more than one token (one token
    //   folds it into the weighted reduction, see ggml_cuda_try_fuse_moe_down_shexp)
    if (node->op == GGML_OP_UNARY && i + 2 < cgraph->n_nodes &&
            ggml_cuda_should_fuse_sigmoid_mul_add(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        const ggml_op ops[3]     = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const int     outputs[1] = { i + 2 };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
            ggml_cuda_op_sigmoid_mul_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            return 2;
        }
    }

    // the forget gate of bailingmoe3: scale * sigmoid(gate * a), a per head; the decay gate of a KDA layer (GLM-5.3):
    //   lb * sigmoid(-(g * A)), a SCALE before the sigmoid
    if (ggml_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_SCALE }) &&
            ggml_cuda_should_fuse_mul_sigmoid_scale(node, nullptr, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        ggml_cuda_op_mul_sigmoid_scale(*cuda_ctx, node, nullptr, cgraph->nodes[i + 2]);
        return 2;
    }
    if (ggml_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }) &&
            ggml_cuda_should_fuse_mul_sigmoid_scale(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3])) {
        ggml_cuda_op_mul_sigmoid_scale(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 3]);
        return 3;
    }

    // qwen4exp, 1 to 4 tokens: SCALE -> SILU of a hyper-connection mix, its up projection and the gated DSV4_HC_PRE that
    //   reads it (past the reshape views) in one launch, two launches less per mix
    if (node->op == GGML_OP_SCALE && i + 4 < cgraph->n_nodes) {
        static const bool disabled = getenv("GGML_CUDA_NO_HC_UP_PRE") != nullptr;
        int j = i + 3;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        bool ok = !disabled && j < cgraph->n_nodes && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE);
        for (int k = i; ok && k < i + 3; k++) {
            ok = ggml_node_has_n_uses(cgraph, k, 1) && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT);
        }
        if (ok && !ggml_cuda_mm_is_ext(cgraph->nodes[i + 2]) &&
                ggml_cuda_should_fuse_dsv4_hc_up_pre(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[j])) {
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, j);
            ggml_cuda_op_dsv4_hc_up_pre(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[j]);
            return j - i;
        }
    }

    if (ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }) &&
            ggml_cuda_should_fuse_scale_unary(node, cgraph->nodes[i + 1])) {
        ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 1);
        ggml_cuda_op_scale_unary(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    return 0;
}

// a GET_ROWS of the only row of src with one id: the id is 0, so the output is src
static bool ggml_cuda_get_rows_is_identity(const ggml_cgraph * cgraph, const ggml_tensor * g) {
    return g->op == GGML_OP_GET_ROWS && g->type == GGML_TYPE_F32 && g->src[0]->type == GGML_TYPE_F32 &&
        ggml_nrows(g->src[0]) == 1 && ggml_nelements(g->src[1]) == 1 && ggml_are_same_shape(g, g->src[0]) &&
        !(g->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_cuda_graph_use_count(cgraph, g) == 1;
}

// The weights of the one-token f32 matmuls that read y, the output of the norm at node i_y, right after it (a MoE router
//   and the shared expert gate row of its launch), at most 1.5 MB of each: the folded norm prefetches them into L2 while it
//   waits for the lines. A kernel ends only once its prefetches have landed, so only what DRAM brings in the norm's own
//   time pays (harness: the first 1.5 of a router's 2 MB was best at every wait, all 2 MB lost 0.07 us/launch at no wait).
static bool ggml_cuda_ar_fold_l2_prefetch(const ggml_cgraph * cgraph, const int i_y, ggml_cuda_l2_prefetch_args & pf) {
    const ggml_tensor * y = cgraph->nodes[i_y];
    int n = 0;
    for (int j = i_y + 1; j < cgraph->n_nodes && j <= i_y + 4 && n < 2; j++) {
        const ggml_tensor * m = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(m)) {
            continue;
        }
        const ggml_tensor * w = m->src[0];
        if (m->op != GGML_OP_MUL_MAT || m->src[1] != y || ggml_nrows(y) != 1 || w->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(w) || ggml_nbytes(w) > 4*1024*1024) {
            break;
        }
        pf.ptr[n]   = (const char *) w->data;
        pf.bytes[n] = (int) std::min<size_t>(ggml_nbytes(w), 1536*1024);
        n++;
    }
    return n > 0;
}

// The all-reduce whose lines the matmul before it pushed (ggml_backend_cuda_context::ar_fold), at node i, the first
//   compute node of the next subgraph: if that is the residual add of the reduced tensor with the norm after it, they
//   run as one launch that polls the lines (3 nodes done); otherwise the receive half of the LL kernel runs first (0).
//   The last layer of a model that keeps only the output rows (inp_out_ids) gathers both inputs of the add first: at one
//   row with one output that is the identity, so the gathers do not run either (5 nodes done).
//   cgraph nullptr: the receive half.
//   t_dry: nothing runs, the result is the number of nodes a launch that polls the lines of t_dry would take there.
static int ggml_cuda_ar_fold_consume(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, ggml_tensor * t_dry = nullptr) {
    ggml_backend_cuda_context::ar_fold_t & f = cuda_ctx->ar_fold;
    if (t_dry == nullptr) {
        if (!f.recv) {
            return 0;
        }
        f.recv = false;
    }
    ggml_backend_cuda_context::ar_fold_call_t & c = f.recv_call;
    ggml_tensor * t = t_dry != nullptr ? t_dry : c.tensors[c.rank];
    if (cgraph != nullptr && i + 2 < cgraph->n_nodes) {
        ggml_tensor * add  = cgraph->nodes[i];
        ggml_tensor * norm = cgraph->nodes[i + 1];
        ggml_tensor * mul  = cgraph->nodes[i + 2];
        const int outputs[2] = { i, i + 2 };
        const enum ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (add->op == GGML_OP_ADD && norm->op == GGML_OP_RMS_NORM && mul->op == GGML_OP_MUL &&
                ggml_cuda_rms_norm_pre_add_ar_supported(add, norm, mul, t) && ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 2)) {
            if (t_dry != nullptr) {
                return 3;
            }
            // the rows of a batch at the padded stride, as rms_norm_pre_add_ar_rows_f32 writes them
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 2, false, ggml_nrows(add) > 1);
            ggml_cuda_l2_prefetch_args pf;
            if (f.l2pf) {
                ggml_cuda_ar_fold_l2_prefetch(cgraph, i + 2, pf);
            }
            ggml_cuda_op_rms_norm_pre_add_ar(*cuda_ctx, add, norm, mul, c.args, t, f.l2pf ? &pf : nullptr);
            return 3;
        }
    }
    // the sandwich norms of gemma after the reduced tensor (post-norm, residual add, layer scale, next pre-norm, see
    //   ggml_cuda_op_rms_norm_add_rms_norm) in one launch that polls the lines (5 or 6 nodes done): decode gemma-4-31B
    //   +2.7%, Muse-Glimmer +0.6%. GGML_CUDA_NO_AR_FOLD_SANDWICH=1 turns it off.
    static const bool no_sandwich = getenv("GGML_CUDA_NO_AR_FOLD_SANDWICH") != nullptr;
    if (cgraph != nullptr && !no_sandwich && i + 4 < cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
        ggml_tensor ** n = cgraph->nodes + i;
        const bool has_scale = n[3]->op == GGML_OP_MUL;
        const int  n_ops     = has_scale ? 6 : 5;
        const int  outputs[2] = { i + n_ops - 3, i + n_ops - 1 };
        const enum ggml_op ops_scale[6] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const enum ggml_op ops[5]       = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (i + n_ops <= cgraph->n_nodes &&
                ggml_cuda_rms_norm_add_rms_norm_ar_supported(n[0], n[1], n[2], has_scale ? n[3] : nullptr, n[n_ops - 2], n[n_ops - 1], t) &&
                ggml_can_fuse_subgraph(cgraph, i, n_ops, has_scale ? ops_scale : ops, outputs, 2)) {
            if (t_dry != nullptr) {
                return n_ops;
            }
            // the rows of a batch at the padded stride, as rms_norm_add_rms_norm_ar_rows_f32 writes them
            ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + n_ops - 1, false, true);
            ggml_cuda_op_rms_norm_add_rms_norm_ar(*cuda_ctx, n[0], n[1], n[2], has_scale ? n[3] : nullptr, n[n_ops - 2],
                n[n_ops - 1], c.args, t);
            return n_ops;
        }
    }
    static const bool no_gathered = getenv("GGML_CUDA_NO_AR_FOLD_GATHER") != nullptr;
    if (cgraph != nullptr && !no_gathered && i + 4 < cgraph->n_nodes) {
        ggml_tensor * add  = cgraph->nodes[i + 2];
        ggml_tensor * norm = cgraph->nodes[i + 3];
        ggml_tensor * mul  = cgraph->nodes[i + 4];
        const int outputs[2] = { i + 2, i + 4 };
        const enum ggml_op ops[5] = { GGML_OP_GET_ROWS, GGML_OP_GET_ROWS, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const bool gathered = ggml_cuda_get_rows_is_identity(cgraph, cgraph->nodes[i]) &&
            ggml_cuda_get_rows_is_identity(cgraph, cgraph->nodes[i + 1]) && add->op == GGML_OP_ADD &&
            (add->src[0] == cgraph->nodes[i] || add->src[0] == cgraph->nodes[i + 1]) &&
            (add->src[1] == cgraph->nodes[i] || add->src[1] == cgraph->nodes[i + 1]) && add->src[0] != add->src[1] &&
            norm->op == GGML_OP_RMS_NORM && mul->op == GGML_OP_MUL && ggml_can_fuse_subgraph(cgraph, i, 5, ops, outputs, 2);
        if (gathered) {
            // the same nodes reading the sources of the gathers, so that the checks see the tensors the kernel reads
            ggml_tensor add_s  = *add;
            ggml_tensor norm_s = *norm;
            ggml_tensor mul_s  = *mul;
            add_s.src[0]  = add->src[0]->src[0];
            add_s.src[1]  = add->src[1]->src[0];
            norm_s.src[0] = &add_s;
            mul_s.src[mul->src[0] == norm ? 0 : 1] = &norm_s;
            if (ggml_cuda_rms_norm_pre_add_ar_supported(&add_s, &norm_s, &mul_s, t)) {
                if (t_dry != nullptr) {
                    return 5;
                }
                ggml_cuda_q8_1_request(cuda_ctx, cgraph, i + 4);
                if (cuda_ctx->q8_1_emit == mul) {
                    cuda_ctx->q8_1_emit = &mul_s;
                }
                ggml_cuda_l2_prefetch_args pf;
                if (f.l2pf) {
                    ggml_cuda_ar_fold_l2_prefetch(cgraph, i + 4, pf);
                }
                ggml_cuda_op_rms_norm_pre_add_ar(*cuda_ctx, &add_s, &norm_s, &mul_s, c.args, t, f.l2pf ? &pf : nullptr);
                return 5;
            }
        }
    }
    // the hyper-connection boundary after the reduced tensor (see ggml_cuda_try_fuse_hc_post), from its post norm, its post
    //   weights or the combine on. GGML_CUDA_NO_AR_FOLD_HC=1 turns it off.
    static const bool no_hc = getenv("GGML_CUDA_NO_AR_FOLD_HC") != nullptr;
    if (cgraph != nullptr && !no_hc && !ggml_cuda_fusion_disabled() && ggml_nrows(t) == 1) {
        const ggml_cuda_hc_post_ar ar = { t, t_dry != nullptr ? nullptr : &c.args };
        int n = 0;
        switch (cgraph->nodes[i]->op) {
            case GGML_OP_RMS_NORM:     n = ggml_cuda_try_fuse_hc_post_norm_fold(cuda_ctx, cgraph, i, &ar);                break;
            case GGML_OP_MUL:          n = ggml_cuda_try_fuse_hc_post_fold(cuda_ctx, cgraph, i, nullptr, nullptr, &ar);   break;
            case GGML_OP_DSV4_HC_POST: n = ggml_cuda_try_fuse_hc_post(cuda_ctx, cgraph, i, nullptr, &ar);                 break;
            default:                                                                                                     break;
        }
        if (n > 0) {
            return n + 1;
        }
    }
    if (t_dry != nullptr) {
        return 0;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(c.comm_ctx);
    ggml_cuda_p2p_ar_launch_ll_recv(comm_ctx->p2p_ar, comm_ctx->backends.data(), c.tensors, c.rank);
    return 0;
}

// the first node of cgraph that ggml_cuda_graph_evaluate_and_capture launches something for, -1 if none
static int ggml_cuda_first_compute_node(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_is_view_or_noop(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return i;
        }
    }
    return -1;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    ggml_cuda_expert_cache_join(*cuda_ctx);
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (cuda_ctx->glu_deferred.glu != nullptr && i > cuda_ctx->glu_deferred.target) {
                    ggml_cuda_flush_deferred_glu(cuda_ctx);
                }
                if (cuda_ctx->expert_cpu_merge && cuda_ctx->expert_cpu_sum != nullptr && i > cuda_ctx->expert_cpu_sum_at) {
                    ggml_cuda_expert_cpu_merge_sum_pending(cuda_ctx, cgraph, i);
                }

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                ggml_cuda_internal_async_join(*cuda_ctx, node);

                cuda_ctx->q8_1_input_invalidate(node);
                cuda_ctx->cublas_input_invalidate(node);

                // an all-reduce folded into the matmul before it, see ggml_cuda_ar_fold_consume
                if (cuda_ctx->ar_fold.recv) {
                    const int n_done = ggml_cuda_ar_fold_consume(cuda_ctx, cgraph, i);
                    if (n_done > 0) {
                        for (int j = i; j < i + n_done; j++) {
                            cuda_ctx->q8_1_input_invalidate(cgraph->nodes[j]);
                            cuda_ctx->cublas_input_invalidate(cgraph->nodes[j]);
                        }
                        cuda_ctx->q8_1_commit_pending();
                        i += n_done - 1;
                        continue;
                    }
                }

                // a DeepSeek-V4 compressor launched at its row sum
                if (ggml_cuda_dsv4_compress_fold_step(cuda_ctx, cgraph, i)) {
                    continue;
                }

                // the state gather of a gated delta net or a convolution that reads the cache itself
                if (node->op == GGML_OP_GET_ROWS && (ggml_cuda_gdn_gather_is_folded(cuda_ctx, cgraph, i) ||
                                                     ggml_cuda_ssm_conv_state_is_folded(cuda_ctx, cgraph, i) ||
                                                     ggml_cuda_ssm_conv_replay_is_folded(cuda_ctx, cgraph, i))) {
                    continue;
                }
                // the CONT, SSM_CONV and SILU of a replay convolution, written at its CONCAT
                if (node->op == GGML_OP_CONT) {
                    int n_skip = 0;
                    if (ggml_cuda_ssm_conv_replay_is_folded(cuda_ctx, cgraph, i, &n_skip)) {
                        i += n_skip;
                        continue;
                    }
                }
                if (node->op == GGML_OP_MUL && ggml_cuda_ssm_conv_state_is_folded(cuda_ctx, cgraph, i)) {
                    continue;
                }
                // the KV store of an Inkling 2 K or V conv norm, run in the conv's launch
                if (node->op == GGML_OP_SET_ROWS && ggml_cuda_ssm_conv_set_rows_is_folded(cuda_ctx, cgraph, i)) {
                    continue;
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
                    for (int j = i; j <= i + nodes_to_skip; j++) {
                        cuda_ctx->q8_1_input_invalidate(cgraph->nodes[j]);
                        cuda_ctx->cublas_input_invalidate(cgraph->nodes[j]);
                    }
                    // a fusion that starts at another node must not take a matmul with scales or a BF16 src1
                    for (int j = i + 1; j <= i + nodes_to_skip && !ggml_cuda_mm_is_ext(node); j++) {
                        GGML_ASSERT(!ggml_cuda_mm_is_ext(cgraph->nodes[j]) || !(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE));
                    }
                    // a q8_1 copy the fused kernel wrote of its output, see ggml_cuda_q8_1_request
                    cuda_ctx->q8_1_commit_pending();
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                // one token: the combine of a split KV writes the q8_1 copy of the output, see launch_fattn; so does
                //   the mix of the hyper-connection streams that a block reads without a norm (qwen4exp). Several
                //   tokens, or a gate and up of different types: an f32 SWIGLU (a shared expert), rows padded
                static const bool fattn_no_q8_1 = getenv("GGML_CUDA_NO_FATTN_Q8_1") != nullptr;
                const bool glu_q8_1  = node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU &&
                    node->type == GGML_TYPE_F32 && ggml_nrows(node) <= MMVQ_MAX_BATCH_SIZE;
                const bool emit_q8_1 = (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[0]->ne[1] == 1 && !fattn_no_q8_1) ||
                    (node->op == GGML_OP_DSV4_HC_PRE && ggml_nrows(node) == 1) || glu_q8_1;
                if (emit_q8_1) {
                    // (one token: a shared expert may be ahead of the experts that its down projection comes after)
                    ggml_cuda_q8_1_request(cuda_ctx, cgraph, i, /*flat =*/ false, /*padded =*/ glu_q8_1,
                        /*n_ahead =*/ glu_q8_1 && ggml_nrows(node) == 1 ? 256 : 64);
                }

                bool ok = ggml_cuda_glu_with_f16_copy(*cuda_ctx, cgraph, i) || ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (emit_q8_1) {
                    cuda_ctx->q8_1_commit_pending();
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            ggml_cuda_flush_deferred_glu(cuda_ctx);
            ggml_cuda_expert_cpu_merge_pending(cuda_ctx, cgraph);

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
            if (cuda_ctx->session_mode == ggml_backend_cuda_context::SESSION_OFF) {
                ggml_cuda_expert_cache_join(*cuda_ctx);
            }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            // no replay without the executables of all chunks
            if (std::any_of(graph->instances.begin(), graph->instances.end(), [](const ggml_cuda_graph_instance & inst) { return inst.handle == nullptr; })) {
                graph->clear_instances();
            }
            graph->captured_gen = graph->props_gen;
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}

// Capture a graph after two calls in a row that found nothing changed, not one: a capture costs ~2x an eager run,
//   and a short prompt graph that comes back once (the same prompt length on the next chat turn) is never replayed.
//   A one-token graph runs eagerly once more per rebuild. GGML_CUDA_GRAPH_WARMUP sets it.
static int ggml_cuda_graph_n_warmup() {
    static const int n = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_WARMUP");
        return env != nullptr ? std::max(1, atoi(env)) : 2;
    }();
    return n;
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_preload_modules_close();

    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->flags_alloc();

    // every tensor is written again this pass, so no quantized or converted copy from the last one survives
    cuda_ctx->q8_1_input_reset();
    cuda_ctx->cublas_input_reset();
    cuda_ctx->expert_cache_ahead.clear();
    cuda_ctx->expert_cpu_merge = false;
    cuda_ctx->dsv4_fold = {};
    if (cuda_ctx->device == ggml_cuda_expert_cpu_device()) {
        ggml_cuda_expert_cpu_kick();
    }

    // in a session the subgraph is one part of the session's graph, see ggml_backend_cuda_session_plan
    if (cuda_ctx->session_mode != ggml_backend_cuda_context::SESSION_OFF) {
        ggml_cuda_session_reduction_flush(cuda_ctx);
        ggml_cuda_expert_cache_fork(*cuda_ctx); // of the subgraph before this one
        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, nullptr);
        // a subgraph without compute nodes did not take the all-reduce before it
        ggml_cuda_ar_fold_consume(cuda_ctx, nullptr, 0);
        return GGML_STATUS_SUCCESS;
    }
    GGML_ASSERT(!cuda_ctx->ar_fold.recv && cuda_ctx->ar_fold.next == nullptr && !cuda_ctx->ar_fold.carry);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: ggml_cuda_graph_n_warmup calls in a row with no property change
                if (properties_changed) {
                    graph->warmup_stable = 0;
                } else if (++graph->warmup_stable >= ggml_cuda_graph_n_warmup()) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed || graph->captured_gen != graph->props_gen) {
                    // Properties changed, here or in a session since the capture - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    graph->warmup_stable   = 0;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
            if (cuda_graph_update_required && ggml_cuda_graph_capture_paused(cuda_ctx->device)) {
                use_cuda_graph             = false;
                cuda_graph_update_required = false;
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

// A session: subgraphs a device runs in a row for a ggml_backend_meta graph and the all-reduces between them as one CUDA
//   graph. Apart, each subgraph is a graph launch and each all-reduce an eager kernel, and on Volta every such boundary
//   leaves the GPU idle for ~2-2.5 us, twice per all-reduce. plan says from all subgraphs at once whether the session's
//   graph can be replayed, must be captured again or the subgraphs run eagerly (warmup, a changed subgraph); the caller
//   takes the slowest mode of all devices. To capture or run eagerly, begin, graph_compute of each subgraph,
//   session_allreduce after it and end; launch then starts the captured graph.
static const void * ggml_cuda_session_key(ggml_cgraph * cgraph) {
    // next to the key of the first subgraph, which keeps its own entry for its properties
    return (const char *) ggml_cuda_graph_get_key(cgraph) + 1;
}

static int ggml_backend_cuda_session_plan(ggml_backend_t backend, ggml_cgraph ** cgraphs, int n_cgraphs) {
    ggml_cuda_preload_modules_close();
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->session_mode == ggml_backend_cuda_context::SESSION_OFF && n_cgraphs > 0);
    ggml_cuda_set_device(cuda_ctx->device);

    ggml_backend_cuda_context::session_mode_t mode = ggml_backend_cuda_context::SESSION_EAGER;
#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_session_key(cgraphs[0]);
    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        bool graph_compatible = true;
        for (int i = 0; i < n_cgraphs; i++) {
            graph_compatible = graph_compatible && ggml_cuda_graph_check_compability(cgraphs[i]);
        }
        if (graph_compatible) {
            bool properties_changed = (int) graph->session_keys.size() != n_cgraphs;
            // a subgraph whose properties changed since the capture, here or computed alone, even if they match again
            bool stale = (int) graph->session_gens.size() != n_cgraphs;
            graph->session_keys.resize(n_cgraphs);
            for (int i = 0; i < n_cgraphs; i++) {
                const void * key_i = ggml_cuda_graph_get_key(cgraphs[i]);
                properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraphs[i]) || graph->session_keys[i] != key_i ||
                    properties_changed;
                graph->session_keys[i] = key_i;
                stale = stale || graph->session_gens[i] != cuda_ctx->cuda_graph(key_i)->props_gen;
            }

            if (!graph->warmup_complete) {
                if (properties_changed) {
                    graph->warmup_stable = 0;
                } else if (++graph->warmup_stable >= ggml_cuda_graph_n_warmup()) {
                    graph->warmup_complete = true;
                    mode = ggml_backend_cuda_context::SESSION_CAPTURE;
                }
            } else if (properties_changed || stale) {
                graph->warmup_complete = false;
                graph->warmup_stable   = 0;
            } else {
                mode = graph->instances.empty() ? ggml_backend_cuda_context::SESSION_CAPTURE : ggml_backend_cuda_context::SESSION_REPLAY;
            }
        }
    }
    if (mode == ggml_backend_cuda_context::SESSION_CAPTURE && ggml_cuda_graph_capture_paused(cuda_ctx->device)) {
        mode = ggml_backend_cuda_context::SESSION_EAGER; // of all devices, see above
    }
    graph->session_want    = mode;
    graph->session_planned = mode == ggml_backend_cuda_context::SESSION_REPLAY;
#else
    GGML_UNUSED(cgraphs);
#endif // USE_CUDA_GRAPH
    return mode;
}

// per device, set by ggml_backend_cuda_session_begin: see there (each device's sessions run on one thread)
static std::vector<const ggml_tensor *> ggml_cuda_ar_fold_rows_poll[GGML_CUDA_MAX_DEVICES];

// cgraph_next: the first subgraph of the session that follows this one with the all-reduce after the last subgraph
//   between them, nullptr if none
static void ggml_backend_cuda_session_begin(ggml_backend_t backend, ggml_cgraph ** cgraphs, int n_cgraphs, int mode,
        ggml_cgraph * cgraph_next) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->session_mode == ggml_backend_cuda_context::SESSION_OFF && n_cgraphs > 0);
    GGML_ASSERT(mode == ggml_backend_cuda_context::SESSION_EAGER || mode == ggml_backend_cuda_context::SESSION_CAPTURE);
    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->flags_alloc();
    if (cuda_ctx->device == ggml_cuda_expert_cpu_device()) {
        ggml_cuda_expert_cpu_kick();
    }

    const void * graph_key = ggml_cuda_session_key(cgraphs[0]);
#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    graph->session_planned = false;
    if (mode == ggml_backend_cuda_context::SESSION_EAGER && graph->session_want == ggml_backend_cuda_context::SESSION_CAPTURE) {
        graph->warmup_complete = false; // another device runs eagerly this time; capture on the next stable plan
    }
    if (mode == ggml_backend_cuda_context::SESSION_CAPTURE) {
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }
#else
    GGML_ASSERT(mode == ggml_backend_cuda_context::SESSION_EAGER);
#endif // USE_CUDA_GRAPH

    cuda_ctx->session_key  = graph_key;
    cuda_ctx->session_mode = (ggml_backend_cuda_context::session_mode_t) mode;

    // the sums of the all-reduces of a model with hyper-connections go to DSV4_HC_POST: a matvec pushes them only if the
    //   launch after polls them, see ggml_backend_cuda_session_allreduce_next
    bool hc = false;
    for (int k = 0; k < n_cgraphs && !hc; ++k) {
        for (int n = 0; n < cgraphs[k]->n_nodes && !hc; ++n) {
            hc = cgraphs[k]->nodes[n]->op == GGML_OP_DSV4_HC_POST;
        }
    }
    cuda_ctx->ar_fold.hc_session = hc;

    // on Volta (measured there), once a session has a folded norm that feeds a router, every folded norm takes the
    //   instance that prefetches (ggml_cuda_ar_fold_l2_prefetch), the others with nothing to prefetch: two functions of
    //   that kernel in one token made Ornith decode 1.5-2.9% slower. GGML_CUDA_NO_NORM_L2_PREFETCH=1 turns it off.
    static const bool no_l2pf = getenv("GGML_CUDA_NO_NORM_L2_PREFETCH") != nullptr;
    const int  cc    = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool volta = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
    bool l2pf = cuda_ctx->ar_fold.l2pf;
    for (int k = 0; k < n_cgraphs && volta && !no_l2pf && !l2pf; ++k) {
        for (int n = 0; n < cgraphs[k]->n_nodes && !l2pf; ++n) {
            ggml_cuda_l2_prefetch_args pf;
            l2pf = cgraphs[k]->nodes[n]->op == GGML_OP_MUL && ggml_cuda_ar_fold_l2_prefetch(cgraphs[k], n, pf);
        }
    }
    cuda_ctx->ar_fold.l2pf = l2pf;

    // the all-reduces of the rows of a batch whose next subgraph starts with a launch that polls them, the only ones of
    //   more than a row that ggml_backend_cuda_session_allreduce_next folds (the others keep the LL kernel, one launch);
    //   with hyper-connections those of a row too
    std::vector<const ggml_tensor *> & rows_poll = ggml_cuda_ar_fold_rows_poll[cuda_ctx->device];
    rows_poll.clear();
    for (int k = 0; k < n_cgraphs; ++k) {
        ggml_cgraph * next = k + 1 < n_cgraphs ? cgraphs[k + 1] : cgraph_next;
        ggml_tensor * t    = cgraphs[k]->n_nodes > 0 ? cgraphs[k]->nodes[cgraphs[k]->n_nodes - 1] : nullptr;
        if (next == nullptr || t == nullptr || (ggml_nrows(t) <= 1 && !hc)) {
            continue;
        }
        const int i_next = ggml_cuda_first_compute_node(next);
        if (i_next >= 0 && ggml_cuda_ar_fold_consume(cuda_ctx, next, i_next, t) > 0) {
            rows_poll.push_back(t);
        }
    }

    // lines the session before left (see ggml_backend_cuda_session_end): the first subgraph receives them
    ggml_backend_cuda_context::ar_fold_t & f = cuda_ctx->ar_fold;
    GGML_ASSERT(!f.recv && f.captured == nullptr);
    f.carry_in = f.carry;
    if (f.carry) {
        f.recv      = true;
        f.recv_call = f.carry_call;
        f.carry     = false;
    }

    static const bool no_carry = getenv("GGML_CUDA_NO_AR_CARRY") != nullptr;
    f.bound       = nullptr;
    f.bound_poll  = false;
    f.bound_match = -1;
    f.bound_carry = false;
    if (cgraph_next != nullptr) {
        const ggml_cgraph * last = cgraphs[n_cgraphs - 1];
        f.bound = last->nodes[last->n_nodes - 1];
        const int i_next = ggml_cuda_first_compute_node(cgraph_next);
        f.bound_poll = !no_carry && i_next >= 0 &&
            ggml_cuda_ar_fold_consume(cuda_ctx, cgraph_next, i_next, f.bound) > 0;
#ifdef USE_CUDA_GRAPH
        // a next session that may be replayed keeps what it was captured with: it is replayed only if the plans of all
        //   devices, ours too, asked for that
        const auto it = cuda_ctx->cuda_graphs.find(ggml_cuda_session_key(cgraph_next));
        if (it != cuda_ctx->cuda_graphs.end() && !it->second->instances.empty() &&
                it->second->session_want == ggml_backend_cuda_context::SESSION_REPLAY) {
            f.bound_match = it->second->session_carry_in ? 1 : 0;
        }
#endif // USE_CUDA_GRAPH
    }
}

// whether the all-reduce of these tensors (one per device) can be part of a session graph
static bool ggml_backend_cuda_session_allreduce_supported(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx != nullptr && ggml_cuda_p2p_ar_ll_capturable(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors);
}

// The all-reduce of tensors (one per device) after the subgraph about to run: the matmul that writes tensors[rank] may
//   push its rows as the LL lines of every rank, see ggml_backend_cuda_context::ar_fold. GGML_CUDA_NO_AR_FOLD=1 turns
//   it off. With hyper-connections the receive kernel runs unless the fused boundary of the block polls the lines
//   (ggml_cuda_ar_fold_consume). Without that (ar_fold.hc) only the MoE fold pushes (its receive kernel replaces
//   ll_moe_reduce, Qwen3.8-Flash-Next +2.0%); a matvec that pushes plus the receive kernel is one launch more than the LL
//   kernel, which costs DeepSeek-V4-Flash more than it saves.
static void ggml_backend_cuda_session_allreduce_next(void * comm_ctx_v, struct ggml_tensor ** tensors, size_t rank) {
    static const bool no_fold = getenv("GGML_CUDA_NO_AR_FOLD") != nullptr;
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
    GGML_ASSERT(cuda_ctx->session_mode != ggml_backend_cuda_context::SESSION_OFF);
    ggml_backend_cuda_context::ar_fold_t & f = cuda_ctx->ar_fold;
    f.next   = nullptr;
    f.pushed = false;
    // the norm that polls the lines keeps the row in registers, up to 8 columns per thread of its 1024-thread layout (see
    //   rms_norm_pre_add_ar_split_f32); the rows of a draft's verify batch, up to GGML_CUDA_ROW_SPLIT_MT_ROWS of them, each
    //   in their own blocks (rms_norm_add_rms_norm_ar_rows_f32, GGML_CUDA_NO_AR_FOLD_MT=1 turns it off)
    static const bool no_fold_mt = getenv("GGML_CUDA_NO_AR_FOLD_MT") != nullptr;
    const std::vector<const ggml_tensor *> & rows_poll = ggml_cuda_ar_fold_rows_poll[cuda_ctx->device];
    const bool polled  = std::find(rows_poll.begin(), rows_poll.end(), tensors[rank]) != rows_poll.end();
    const bool size_ok = ggml_nrows(tensors[rank]) == 1 ? ggml_nelements(tensors[rank]) <= 8*1024 : !no_fold_mt && polled;
    f.hc = f.hc_session && !polled;
    // GGML_CUDA_AR_CARRY_TEST=1: the all-reduce after the last subgraph is not folded but its lines still go to the next
    //   session, by the push on its own (see ggml_backend_cuda_session_allreduce)
    static const bool carry_test = getenv("GGML_CUDA_AR_CARRY_TEST") != nullptr;
    if (carry_test && tensors[rank] == f.bound) {
        return;
    }
    // the weight scale of a matmul can be applied after its kernel (ggml_cuda_op_mul_mat_scale), its lines would miss it
    if (ggml_get_src_scale(tensors[rank], 0) != nullptr) {
        return;
    }
    if (no_fold || !size_ok || comm_ctx->p2p_ar == nullptr ||
            !ggml_cuda_p2p_ar_fold_args(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors, rank, f.next_call.args)) {
        return;
    }
    f.next_call.comm_ctx = comm_ctx_v;
    std::copy_n(tensors, comm_ctx->backends.size(), f.next_call.tensors);
    f.next_call.rank = rank;
    f.next = tensors[rank];
}

static void ggml_backend_cuda_session_allreduce(void * comm_ctx_v, struct ggml_tensor ** tensors, size_t rank) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
    GGML_ASSERT(cuda_ctx->session_mode != ggml_backend_cuda_context::SESSION_OFF);
    // the matmul pushed the lines: the next subgraph receives them
    ggml_backend_cuda_context::ar_fold_t & f = cuda_ctx->ar_fold;
    const bool pushed = f.pushed && f.next == tensors[rank];
    // the rows of a batch (a draft's verify): pushed here on their own, their matmul keeps 2 rows a block and its scattered
    //   pushes cost more than the LL kernel; the next subgraph polls them as it polls a matmul's
    const bool push_rows = !pushed && f.next == tensors[rank] && ggml_nrows(tensors[rank]) > 1;
    f.next   = nullptr;
    f.pushed = false;
    // after the last subgraph, see ggml_backend_cuda_session_end
    const bool bound = tensors[rank] == f.bound;
    static const bool carry_test = getenv("GGML_CUDA_AR_CARRY_TEST") != nullptr;
    if (bound) {
        f.bound_carry = f.bound_match >= 0 ? f.bound_match == 1 : (pushed || push_rows || carry_test) && f.bound_poll;
    }
    if (pushed || push_rows) {
        GGML_ASSERT(!f.recv);
        ggml_cuda_session_reduction_flush(cuda_ctx);
        if (push_rows) {
            ggml_cuda_ar_fold_launch_push(f.next_call.args, (const float *) tensors[rank]->data, ggml_nelements(tensors[rank]),
                cuda_ctx->stream());
        }
        f.recv_call = f.next_call;
        f.recv      = true;
        return;
    }
    // the replayed graph of the next session polls lines that a push made when it was captured: push them on their own
    if (bound && f.bound_carry) {
        GGML_ASSERT(!f.recv);
        ggml_cuda_ar_fold_call & c = f.recv_call;
        if (comm_ctx->p2p_ar != nullptr && ggml_cuda_p2p_ar_fold_args(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors, rank, c.args)) {
            ggml_cuda_session_reduction_flush(cuda_ctx);
            ggml_cuda_ar_fold_launch_push(c.args, (const float *) tensors[rank]->data, ggml_nelements(tensors[rank]), cuda_ctx->stream());
            c.comm_ctx = comm_ctx_v;
            std::copy_n(tensors, comm_ctx->backends.size(), c.tensors);
            c.rank = rank;
            f.recv = true;
            return;
        }
        f.bound_carry = false;
    }
    // the MoE sum that ended the subgraph, if it is this all-reduce's input, see ggml_cuda_try_fuse_moe_down_shexp
    ggml_backend_cuda_context::session_reduction_t & red = cuda_ctx->session_red;
    const ggml_tensor * t = tensors[rank];
    if (red.dst != nullptr && t->data == red.dst->data && ggml_nelements(t) == ggml_nelements(red.dst) &&
            ggml_nelements(t) == red.experts->ne[0]) {
        ggml_cuda_p2p_ar_launch_ll_moe_reduce(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors, rank,
            (const float *) red.experts->data, (const float *) red.weights->data, (int) red.experts->ne[1],
            red.add_x ? red.add_x->get() : nullptr, red.add_g ? (const float *) red.add_g->data : nullptr);
        red = {};
        return;
    }
    ggml_cuda_session_reduction_flush(cuda_ctx);
    ggml_cuda_p2p_ar_launch_ll(comm_ctx->p2p_ar, comm_ctx->backends.data(), tensors, rank);
}

static void ggml_backend_cuda_session_end(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    const ggml_backend_cuda_context::session_mode_t mode = cuda_ctx->session_mode;
    GGML_ASSERT(mode != ggml_backend_cuda_context::SESSION_OFF);
    // a sum that ended the last subgraph has no all-reduce after it
    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_session_reduction_flush(cuda_ctx);
    // The subgraph that reads an all-reduce after the last one is in the next session. If the next session starts with a
    //   launch that polls the lines of a fold, they are left to it (carry) instead of a receive kernel here: gemma-4-31B
    //   has 15 of its 120 all-reduces a token there. A session graph keeps what it was captured with, so the next one
    //   that is replayed decides it (bound_match), and the launch of a replayed graph moves carry on (session_launch).
    //   GGML_CUDA_NO_AR_CARRY=1 turns it off.
    ggml_backend_cuda_context::ar_fold_t & f = cuda_ctx->ar_fold;
    GGML_ASSERT(!f.carry);
    if (f.recv && f.bound_carry) {
        f.carry_call = f.recv_call;
        f.carry      = true;
        f.recv       = false;
    }
    ggml_cuda_ar_fold_consume(cuda_ctx, nullptr, 0);
    f.next   = nullptr;
    f.pushed = false;
    f.bound  = nullptr;
    ggml_cuda_expert_cache_join(*cuda_ctx);
    cuda_ctx->session_mode = ggml_backend_cuda_context::SESSION_OFF;

#ifdef USE_CUDA_GRAPH
    if (mode == ggml_backend_cuda_context::SESSION_CAPTURE) {
        ggml_cuda_set_device(cuda_ctx->device);
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(cuda_ctx->session_key);
        cudaGraph_t cuda_graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        }
        graph->session_gens.resize(graph->session_keys.size());
        for (size_t i = 0; i < graph->session_keys.size(); i++) {
            graph->session_gens[i] = cuda_ctx->cuda_graph(graph->session_keys[i])->props_gen;
        }
        graph->session_carry_in   = f.carry_in;
        graph->session_carry_out  = f.carry;
        graph->session_carry_call = f.carry_call;
        f.captured = cuda_ctx->session_key;
        // a session graph is one instance, launched by session_launch (no chunks)
        bool ok;
        if (graph->instances.empty()) {
            graph->instances.emplace_back();
            ok = ggml_cuda_graph_instantiate(cuda_ctx, graph, 0, cuda_graph);
        } else {
            GGML_ASSERT(graph->instances.size() == 1);
            ok = ggml_cuda_graph_update_executable(cuda_ctx, graph, 0, cuda_graph);
        }
        if (ok) {
            CUDA_CHECK(cudaGraphDestroy(cuda_graph));
        } else {
            graph->clear_instances();
            GGML_ASSERT(graph->session_nodes == nullptr);
            graph->session_nodes = cuda_graph; // for session_launch, when no device captures any more: the kernels wait for those of the peers
        }
    }
#else
    GGML_UNUSED(mode);
#endif // USE_CUDA_GRAPH
}

// starts the graph of a session that was captured, now or before
static void ggml_backend_cuda_session_launch(ggml_backend_t backend, ggml_cgraph ** cgraphs, int n_cgraphs) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->session_mode == ggml_backend_cuda_context::SESSION_OFF && n_cgraphs > 0);
#ifdef USE_CUDA_GRAPH
    ggml_cuda_set_device(cuda_ctx->device);
    const void * key = ggml_cuda_session_key(cgraphs[0]);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(key);
    GGML_ASSERT(graph->instances.size() == 1 || graph->session_nodes != nullptr);
    graph->session_planned = false;
    if (cuda_ctx->device == ggml_cuda_expert_cpu_device()) {
        ggml_cuda_expert_cpu_kick();
    }
    // the lines of a fold left between sessions (see ggml_backend_cuda_session_end); those of a graph launched right after
    //   its capture moved on then
    ggml_backend_cuda_context::ar_fold_t & f = cuda_ctx->ar_fold;
    if (f.captured == key) {
        f.captured = nullptr;
    } else {
        GGML_ASSERT(f.captured == nullptr && (f.carry || !graph->session_carry_in));
        if (f.carry && !graph->session_carry_in) {
            auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(f.carry_call.comm_ctx);
            ggml_cuda_p2p_ar_launch_ll_recv(comm_ctx->p2p_ar, comm_ctx->backends.data(), f.carry_call.tensors, f.carry_call.rank);
        }
        f.carry      = graph->session_carry_out;
        f.carry_call = graph->session_carry_call;
    }
    if (graph->session_nodes != nullptr) {
        ggml_cuda_graph_run_nodes(graph->session_nodes, cuda_ctx->stream(), cuda_ctx->device);
        CUDA_CHECK(cudaGraphDestroy(graph->session_nodes));
        graph->session_nodes = nullptr;
    } else {
        CUDA_CHECK(cudaGraphLaunch(graph->instances[0], cuda_ctx->stream()));
    }
#else
    GGML_UNUSED(cgraphs);
    GGML_ABORT("fatal error");
#endif // USE_CUDA_GRAPH
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// The alloc deps of the fusions of a few rows whose launch reads an input after the last node that reads it in graph order:
//   without them ggml-alloc may put an output of the group over that input, and the address checks of the fusion then
//   refuse it by layout luck. No node moves here, so the meta backend (-sm tensor) makes them for its graphs too: the
//   tensors of a device sit at the offsets of the meta tensors. Only at the sizes the fusions run at (a prefill graph gets
//   the deps of its add and norms only), and each keeps only what the checks of its fusion read.
// GGML_CUDA_ALLOC_DEPS: unset - the deps of the fusions seen to drop by layout (dsv4_hc_up_pre, after the device KQ mask
//   moved the layout), 0 - none, all - every dep below. All of them keep the fusions of a decode independent of the
//   layout, but the layout they give cost 0.2-0.6% decode on Ornith, Sage, gemma and Qwen3.8-27B with the same kernels
//   (less reuse of memory); use it to tell a fusion dropped by layout luck from a real change in an A/B (kernel counts).
static void ggml_backend_cuda_graph_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_ALLOC_DEPS");
        return env == nullptr ? 1 : strcmp(env, "all") == 0 ? 2 : atoi(env) != 0 ? 1 : 0;
    }();
    if (ggml_cuda_fusion_disabled() || mode == 0) {
        return;
    }
    const bool all = mode == 2;
    ggml_tensor ** nodes   = cgraph->nodes;
    const int      n_nodes = cgraph->n_nodes;

    // a view by its source (the meta backend splits a full view of a tensor as the tensor); an empty tensor, or one with
    //   memory already (a weight, the KV cache), is not placed by ggml-alloc
    const auto keep = [&](const ggml_tensor * t, const ggml_tensor * until) {
        if (t->view_src != nullptr) {
            t = t->view_src;
        }
        if (ggml_nelements(t) > 0 && t->data == nullptr) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), const_cast<ggml_tensor *>(until));
        }
    };
    // the nodes [start, last) and their srcs until the node last
    const auto keep_group = [&](int start, int last) {
        for (int i = start; i < last; ++i) {
            keep(nodes[i], nodes[last]);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (nodes[i]->src[j]) {
                    keep(nodes[i]->src[j], nodes[last]);
                }
            }
        }
    };
    // the gate and up projections of a few tokens and their GLU in one launch (ggml_cuda_can_fuse): the GLU is written
    //   while the input is read. By default too, but as at hc_up_pre only in a graph where every site, and every cut to the
    //   outputs as wide as an input of one, has a few rows: ggml-alloc put the SwiGLU of a dense layer over its norm in one
    //   of two contexts of a model that differ only in where the host experts live (test-llama-archs deepseek2, MoE
    //   cache: the roundtrip failed). GGML_CUDA_NO_GLU_DEP=1 turns the default one off
    static const bool glu_dep = getenv("GGML_CUDA_NO_GLU_DEP") == nullptr;
    std::vector<std::pair<int, int>> glu_sites; // first matmul, GLU
    bool glu_decode = true;
    for (int i = 0; (all || glu_dep) && i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) || node->src[1] == nullptr) {
            continue;
        }
        const ggml_op mm      = node->op;
        const ggml_op bias    = mm == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;
        const ggml_op glu[3]  = { mm, mm, GGML_OP_GLU };
        const ggml_op glub[5] = { mm, bias, mm, bias, GGML_OP_GLU };
        const int out_glu[1]  = { i + 2 };
        const int out_glub[1] = { i + 4 };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, glu, out_glu, 1)) {
            glu_sites.emplace_back(i, i + 2);
        } else if (ggml_can_fuse_subgraph(cgraph, i, 5, glub, out_glub, 1)) {
            glu_sites.emplace_back(i, i + 4);
        } else {
            continue;
        }
        glu_decode = glu_decode && ggml_nrows(node->src[1]) <= MMVQ_MAX_BATCH_SIZE;
    }
    for (int i = 0; !all && glu_decode && !glu_sites.empty() && i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (node->op != GGML_OP_GET_ROWS || node->src[1]->op != GGML_OP_NONE || node->src[1]->type != GGML_TYPE_I32 ||
                node->src[1]->data != nullptr || ggml_nrows(node->src[0]) <= MMVQ_MAX_BATCH_SIZE) {
            continue;
        }
        for (const auto & site : glu_sites) {
            glu_decode = glu_decode && node->src[0]->ne[0] != nodes[site.first]->src[1]->ne[0];
        }
    }
    const bool glu_keep = all || (glu_decode && !glu_sites.empty());

    // the add and norm(s) after a block in a prefill graph (rms_norm_pre_add, rms_norm_add_rms_norm): with the GLU in place
    //   ggml-alloc puts the elided norm partly over the other input of the add (gemma-4-31B, Qwen3.8-27B: one of the two
    //   sites of each layer). Decided by the rows of the ubatch, not by those of a site: the last layer is cut to the outputs
    bool add_norm_prefill = false;
    for (int i = 0; i + 2 < n_nodes && !add_norm_prefill; ++i) {
        add_norm_prefill = nodes[i]->op == GGML_OP_ADD && nodes[i + 1]->op == GGML_OP_RMS_NORM && nodes[i + 1]->src[0] == nodes[i] &&
            nodes[i + 2]->op == GGML_OP_MUL && ggml_nrows(nodes[i]) > MMVQ_MAX_BATCH_SIZE;
    }

    // the last node that reads each tensor, directly or through a view
    std::unordered_map<const ggml_tensor *, int> last_read;
    for (int i = 0; (all || glu_keep || add_norm_prefill) && i < n_nodes; ++i) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = nodes[i]->src[j];
            if (src != nullptr) {
                last_read[src->view_src != nullptr ? src->view_src : src] = i;
            }
        }
    }
    // the src whose memory ggml-alloc gives node i in place (the first one it is the last reader of, of the same layout)
    const auto inplace_src = [&](int i) -> const ggml_tensor * {
        const ggml_tensor * node = nodes[i];
        for (int j = 0; ggml_op_can_inplace(node->op) && j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src != nullptr && src->data == nullptr && src->view_src == nullptr && !(src->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_are_same_layout(node, src)) {
                const auto it = last_read.find(src);
                if (it != last_read.end() && it->second == i) {
                    return src;
                }
            }
        }
        return nullptr;
    };
    // the srcs of the nodes [start, last] that come from outside them until the node last: a launch that elides the
    //   nodes in between reads them while it writes its outputs. Not the one the first node takes in place: the launch
    //   may write exactly over it, and keeping it would only cost that reuse (the all-reduce fold then also stores the
    //   reduced tensor)
    const auto keep_inputs = [&](int start, int last) {
        const ggml_tensor * inplace = inplace_src(start);
        for (int i = start; i <= last; ++i) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * src = nodes[i]->src[j];
                bool inner = src == nullptr || src == inplace;
                for (int k = start; k < i && !inner; ++k) {
                    inner = src == nodes[k] || src->view_src == nodes[k];
                }
                if (!inner) {
                    keep(src, nodes[last]);
                }
            }
        }
    };

    // dsv4_hc_up_pre (qwen4exp): the launch reads the mix of the SCALE while it writes the DSV4_HC_PRE. Only in a graph
    //   where every site is decode-sized (<= 4 rows): in a prefill graph only the last layer, cut to the outputs, can be,
    //   and a dep there would make the node count of a ubatch follow its number of outputs, so that one scheduler sees
    //   graphs of the same size but other shapes and lays them out again (GGML_SCHED_DEBUG_REALLOC aborts on it)
    std::vector<std::pair<int, int>> hc_up_pre;
    bool hc_up_pre_decode = true;
    for (int i = 0; i + 3 < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (node->op != GGML_OP_SCALE) {
            continue;
        }
        int j = i + 3;
        while (j < n_nodes && ggml_cuda_is_view_or_noop(nodes[j])) {
            j++;
        }
        const ggml_tensor * silu = nodes[i + 1];
        const ggml_tensor * mm   = nodes[i + 2];
        if (j < n_nodes && nodes[j]->op == GGML_OP_DSV4_HC_PRE && silu->op == GGML_OP_UNARY &&
                ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && silu->src[0] == node && mm->op == GGML_OP_MUL_MAT &&
                mm->src[1] == silu && nodes[j]->src[1] != nullptr &&
                (nodes[j]->src[1] == mm || nodes[j]->src[1]->view_src == mm)) {
            hc_up_pre.emplace_back(i, j);
            hc_up_pre_decode = hc_up_pre_decode && mm->ne[1] <= 4;
        }
    }
    for (int k = 0; hc_up_pre_decode && k < (int) hc_up_pre.size(); ++k) {
        keep(nodes[hc_up_pre[k].first]->src[0], nodes[hc_up_pre[k].second]);
    }

    // the pooled keys of an indexer in one launch: it reads the members and the positions while it writes the keys
    for (int i = 0; i < n_nodes; ++i) {
        ggml_cuda_kpool_keys_match m;
        if (nodes[i]->op == GGML_OP_GET_ROWS && ggml_cuda_match_kpool_keys(cgraph, i, m)) {
            keep(m.members, nodes[m.last]);
            if (m.rope != nullptr) {
                keep(m.rope->src[1], nodes[m.last]);
            }
            if (m.key_rows != nullptr) {
                keep(m.key_rows->src[1], nodes[m.last]);
            }
        }
    }

    // the cells of the picks are stored while the lists they come from are read, and the attention reads its rows through them
    for (int i = 0; i < n_nodes; ++i) {
        if (nodes[i]->op == GGML_OP_TOP_K) {
            const int last = ggml_cuda_match_top_k_list(cgraph, i);
            if (last >= 0) {
                keep(nodes[ggml_cuda_next_op(cgraph, i + 1)]->src[0], nodes[last]);
            }
        } else if (nodes[i]->op == GGML_OP_ADD) {
            ggml_cuda_engram_args a;
            const int last = ggml_cuda_match_engram(cgraph, i, a);
            if (last >= 0) {
                keep(a.kv,    nodes[last]);
                keep(a.valid, nodes[last]);
            }
        } else if (nodes[i]->op == GGML_OP_GET_ROWS) {
            const int last = ggml_cuda_match_fattn_rows(cgraph, i);
            if (last >= 0) {
                keep(nodes[i]->src[1], nodes[last]);
            }
        }
    }

    // the query of a few tokens with the copies of its rope part (hy_v4_flash): the launch reads both parts in the output of
    //   the projection while it writes the rows
    for (int i = 0; i < n_nodes; ++i) {
        ggml_cuda_mla_q_match m;
        if (nodes[i]->op == GGML_OP_CONT && nodes[i]->ne[2] <= MMVQ_MAX_BATCH_SIZE && ggml_cuda_match_mla_q(cgraph, i, m)) {
            keep(m.nope,         nodes[m.last]);
            keep(m.rope_src,     nodes[m.last]);
            keep(m.rope->src[1], nodes[m.last]);
        }
    }

    // the two launches of NemoChonk that take a dozen small nodes each write all outputs while they read the inputs of the
    //   first node, see ggml_cuda_try_fuse_gdn_inputs and ggml_cuda_try_fuse_stream_mix
    constexpr int64_t n_tokens_keep = 8;
    const auto skip_reshapes = [](const ggml_tensor * t) {
        while (t->op == GGML_OP_RESHAPE) {
            t = t->src[0];
        }
        return t;
    };
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            const ggml_tensor * q = skip_reshapes(node->src[0]);
            if (q->op != GGML_OP_PAD || q->ne[3] > n_tokens_keep || q->src[0]->op != GGML_OP_SCALE || q->src[0]->src[0]->op != GGML_OP_RMS_NORM) {
                continue;
            }
            int last = -1;
            for (int j = i - 1; j >= 0 && j >= i - 64 && last < 0; --j) {
                for (int s = 0; s < 5; ++s) {
                    last = nodes[j] == skip_reshapes(node->src[s]) ? j : last;
                }
            }
            if (last < 0) {
                continue;
            }
            keep(q->src[0]->src[0]->src[0], nodes[last]);
            for (int s = 3; s < 5; ++s) {
                // the product under the gate, or the one whose rows are the steps of beta
                const ggml_tensor * t = node->src[s];
                while (t != nullptr && t->op != GGML_OP_MUL_MAT) {
                    t = t->src[0];
                }
                if (t != nullptr) {
                    keep(t, nodes[last]);
                }
            }
        } else if (node->op == GGML_OP_ADD && node->src[1]->op == GGML_OP_MUL_MAT && node->src[1]->src[0]->ne[0] == 1 &&
                node->ne[0] >= 2 && node->ne[0] <= GGML_CUDA_STREAM_MIX_MAX_STREAMS && node->src[1]->src[0]->ne[1] == node->ne[0]) {
            const ggml_tensor * u = skip_reshapes(node->src[1]->src[1]);
            if (u->ne[1] > n_tokens_keep) {
                continue;
            }
            int last    = -1;
            int n_reads = 0;
            for (int j = ggml_cuda_next_op(cgraph, i + 1); j < n_nodes && nodes[j]->op == GGML_OP_MUL_MAT && nodes[j]->src[1] == node;) {
                const int j_norm = ggml_cuda_next_op(cgraph, j + 1);
                const int j_mul  = ggml_cuda_next_op(cgraph, j_norm + 1);
                if (j_mul < n_nodes && nodes[j_norm]->op == GGML_OP_RMS_NORM && skip_reshapes(nodes[j_norm]->src[0]) == nodes[j] &&
                        nodes[j_mul]->op == GGML_OP_MUL && nodes[j_mul]->src[0] == nodes[j_norm]) {
                    n_reads++;
                    j = j_mul;
                }
                last = j;
                j    = ggml_cuda_next_op(cgraph, j + 1);
            }
            if (n_reads > 0) {
                keep(node->src[0], nodes[last]);
                keep(u, nodes[last]);
                if (u->op == GGML_OP_ADD) {
                    keep(u->src[0], nodes[last]);
                    keep(u->src[1], nodes[last]);
                }
            }
        }
    }
    for (const auto & site : glu_sites) {
        if (glu_keep && ggml_nrows(nodes[site.first]->src[1]) <= MMVQ_MAX_BATCH_SIZE) {
            keep_inputs(site.first, site.second);
        }
    }

    // the SWIGLU of a shared expert in the launch of its gate and up (ggml_cuda_try_fuse_mmvq_group): it is written while the
    //   launch reads their input. Only in a graph where all of them have one row, see hc_up_pre
    std::vector<int> glu_group;
    bool glu_group_decode = true;
    for (int i = 3; i < n_nodes; ++i) {
        const ggml_tensor * glu = nodes[i];
        const ggml_tensor * g   = glu->src[0];
        const ggml_tensor * u   = glu->src[1];
        if (glu->op == GGML_OP_GLU && u != nullptr && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                ((nodes[i - 1] == u && nodes[i - 2] == g) || (nodes[i - 1] == g && nodes[i - 2] == u)) &&
                g->op == GGML_OP_MUL_MAT && u->op == GGML_OP_MUL_MAT && g->src[1] == u->src[1] &&
                nodes[i - 3]->op == GGML_OP_MUL_MAT && nodes[i - 3]->src[1] == g->src[1] && nodes[i - 3]->ne[0] % 4 == 0) {
            glu_group.push_back(i);
            glu_group_decode = glu_group_decode && ggml_nrows(glu) == 1;
        }
    }
    for (int k = 0; glu_group_decode && k < (int) glu_group.size(); ++k) {
        keep(nodes[glu_group[k]]->src[0]->src[1], nodes[glu_group[k]]);
    }

    // the top-k fold of a router (ggml_cuda_topk_moe_fold): its launch writes the expert selection before the nodes up to
    //   the topk_moe run, so what they touch must not lie under it. Also by default where a shared expert's projections run
    //   in between with weights unlike the routed experts' (Ornith-122B: q8_0 vs q6_K): its GLU then cannot ride in the
    //   experts' launch (ggml_cuda_try_defer_glu) and ggml-alloc put the selection over its gate (the fold refused in every
    //   layer). GGML_CUDA_NO_ROUTER_DEP=1 turns that one off. Only in a graph where every router has one row, for the
    //   reason given at hc_up_pre: in a prompt chunk with one output the router of the last layer has one row too. That
    //   layer can be all a split of the graph holds, so the rows of what was cut to the outputs (a GET_ROWS of an input,
    //   or the scheduler's copy of it, from an activation as wide as the router's input) count as well
    static const bool router_dep = getenv("GGML_CUDA_NO_ROUTER_DEP") == nullptr;
    std::vector<std::array<int, 3>> routers; // router, gating op, last node of the topk_moe
    std::vector<const ggml_tensor *> cuts;
    for (int i = 0; (all || router_dep) && i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (node->op == GGML_OP_GET_ROWS) {
            const ggml_tensor * base = node->src[0]->view_src != nullptr ? node->src[0]->view_src : node->src[0];
            const ggml_tensor * ids  = node->src[1];
            if (ids->op == GGML_OP_NONE && ids->type == GGML_TYPE_I32 && ids->data == nullptr && base->data == nullptr) {
                cuts.push_back(node->src[0]);
            }
            continue;
        }
        if (i + 2 >= n_nodes || node->op != GGML_OP_MUL_MAT || nodes[i + 1]->op != GGML_OP_MUL_MAT ||
                nodes[i + 1]->src[1] != node->src[1]) {
            continue;
        }
        for (int k = i + 2; k < n_nodes && k <= i + 17; k++) {
            const ggml_tensor * g = nodes[k];
            if ((g->op == GGML_OP_SOFT_MAX || g->op == GGML_OP_UNARY || g->op == GGML_OP_ARGSORT) && g->src[0] == node) {
                ggml_cuda_topk_moe_plan p;
                if (ggml_cuda_topk_moe_plan_at(cgraph, k, p)) {
                    routers.push_back({ i, k, k + p.n_ops - 1 });
                }
                break;
            }
        }
    }
    bool routers_decode = true;
    for (const auto & r : routers) {
        const ggml_tensor * router = nodes[r[0]];
        routers_decode = routers_decode && ggml_nrows(router) <= 1;
        for (const ggml_tensor * cut : cuts) {
            routers_decode = routers_decode && (cut->ne[0] != router->src[1]->ne[0] || ggml_nrows(cut) <= 1);
        }
    }
    for (int r = 0; routers_decode && r < (int) routers.size(); ++r) {
        const int i = routers[r][0];
        const int k = routers[r][1];
        if (ggml_nrows(nodes[i]) != 1) {
            continue;
        }
        bool unlike = all;
        for (int e = k + 1; !unlike && e < n_nodes && e <= k + 32; e++) {
            if (nodes[e]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            const ggml_tensor * we = nodes[e]->src[0];
            for (int j = i + 2; j < k; j++) {
                const ggml_tensor * w = nodes[j]->op == GGML_OP_MUL_MAT ? nodes[j]->src[0] : nullptr;
                unlike = unlike || (w != nullptr && (w->type != we->type || w->ne[0] != we->ne[0] || w->ne[1] != we->ne[1]));
            }
            break;
        }
        if (!unlike) {
            continue;
        }
        for (int j = i + 2; j < k; j++) {
            keep(nodes[j], nodes[routers[r][2]]);
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (nodes[j]->src[s] != nullptr) {
                    keep(nodes[j]->src[s], nodes[routers[r][2]]);
                }
            }
        }
    }

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];

        // the convolution state of a few tokens (ggml_cuda_ssm_conv_state_fusion_match): the launch at the CONCAT reads the
        //   cache row, the ids and the new tokens while it writes the SILU after the SSM_CONV, and at one token it runs in
        //   the epilogue of the projection the new tokens view (ggml_cuda_gdn_conv_fold); from that projection or the
        //   GET_ROWS of the cache row, whichever comes first
        if (all && node->op == GGML_OP_CONCAT && node->src[0] != nullptr && node->src[1] != nullptr) {
            int conv = -1;
            for (int k = i + 1; k < n_nodes && k <= i + 64; k++) {
                if (nodes[k]->op == GGML_OP_SSM_CONV && nodes[k]->src[0] == node) {
                    conv = k;
                    break;
                }
            }
            if (conv >= 0 && conv + 1 < n_nodes && nodes[conv]->ne[1] <= GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS) {
                int silu = conv + 1;
                if (nodes[silu]->op == GGML_OP_RESHAPE && nodes[silu]->src[0] == nodes[conv] && silu + 1 < n_nodes) {
                    silu++;
                }
                const ggml_tensor * gr = node->src[0];
                while ((gr->op == GGML_OP_RESHAPE || gr->op == GGML_OP_VIEW) && gr->src[0] != nullptr) {
                    gr = gr->src[0];
                }
                const ggml_tensor * x = node->src[1]->view_src != nullptr ? node->src[1]->view_src : node->src[1];
                int first = i;
                for (int k = i - 1; k >= 0 && k >= i - 64; k--) {
                    if (nodes[k] == gr || nodes[k] == x) {
                        first = k;
                    }
                }
                keep_group(first, silu);
            }
        }

        // the weighted sum of the routed experts at one token, in the experts' launch with the down projection of a shared
        //   expert added (ggml_cuda_try_fuse_moe_down_shexp) or alone: it reads the router weights, the expert scales and the
        //   gate (the sum may sit on the rows of the experts)
        ggml_cuda_moe_weighted_reduction_match match;
        if (all && node->op == GGML_OP_MUL && ggml_cuda_match_moe_weighted_reduction(cgraph, i, match) &&
                match.dst->ne[1] == 1) {
            const ggml_tensor * dst = match.dst;
            const ggml_tensor * g   = nullptr;
            const int t = i + match.node_count;
            if (t < n_nodes && nodes[t]->op == GGML_OP_MUL_MAT) {
                const bool gated   = t + 3 < n_nodes && nodes[t + 1]->op == GGML_OP_UNARY;
                const int  add_idx = t + (gated ? 3 : 1);
                if (add_idx < n_nodes && nodes[add_idx]->op == GGML_OP_ADD &&
                        (nodes[add_idx]->src[0] == match.dst || nodes[add_idx]->src[1] == match.dst)) {
                    dst = nodes[add_idx];
                    g   = gated ? nodes[t + 1]->src[0] : nullptr;
                }
            }
            keep(match.weights, dst);
            if (match.expert_scale != nullptr) {
                keep(match.expert_scale, dst);
            }
            if (g != nullptr) {
                keep(g, dst);
            }
        }

        // a gated norm in the prologue of the matmul that reads it (ggml_cuda_try_fuse_norm_gated_mm): the launch reads x
        //   and the gate while it writes the matmul
        if (all && node->op == GGML_OP_RMS_NORM && i + 4 < n_nodes && nodes[i + 1]->op == GGML_OP_MUL &&
                nodes[i + 2]->op == GGML_OP_UNARY && nodes[i + 3]->op == GGML_OP_MUL) {
            int j = i + 4;
            while (j < n_nodes && j - i < 7 && nodes[j]->op == GGML_OP_RESHAPE) {
                j++;
            }
            if (j < n_nodes && nodes[j]->op == GGML_OP_MUL_MAT && ggml_nrows(nodes[j]->src[1]) <= MMVQ_MAX_BATCH_SIZE) {
                keep_inputs(i, j);
            }
        }

        // a GET_ROWS and the ADD that reads it in one launch (ggml_cuda_should_fuse_get_rows_add), a few rows: the launch
        //   reads the source rows while it writes the sum
        if (all && node->op == GGML_OP_GET_ROWS && i + 1 < n_nodes && nodes[i + 1]->op == GGML_OP_ADD &&
                (nodes[i + 1]->src[0] == node || nodes[i + 1]->src[1] == node) && ggml_nrows(node) <= MMVQ_MAX_BATCH_SIZE) {
            keep_inputs(i, i + 1);
        }

        // the add and norms after an all-reduce that poll its lines (ggml_cuda_ar_fold_consume), one row, and those of a prefill
        if (add_norm_prefill || (all && ggml_nrows(node) == 1)) {
            static const ggml_op add_norm[3]  = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            static const ggml_op gathered[5]  = { GGML_OP_GET_ROWS, GGML_OP_GET_ROWS, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            static const ggml_op sandwich[5]  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            static const ggml_op sandwich6[6] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const int out_add_norm[2]  = { i, i + 2 };
            const int out_gathered[2]  = { i + 2, i + 4 };
            const int out_sandwich[2]  = { i + 2, i + 4 };
            const int out_sandwich6[2] = { i + 3, i + 5 };
            if (ggml_can_fuse_subgraph(cgraph, i, 3, add_norm, out_add_norm, 2)) {
                keep_inputs(i, i + 2);
            } else if (ggml_can_fuse_subgraph(cgraph, i, 5, gathered, out_gathered, 2) && ggml_nrows(node->src[0]) == 1 &&
                    ggml_nrows(nodes[i + 1]->src[0]) == 1) {
                keep_inputs(i, i + 4);
            } else if (ggml_can_fuse_subgraph(cgraph, i, 6, sandwich6, out_sandwich6, 2)) {
                keep_inputs(i, i + 5);
            } else if (ggml_can_fuse_subgraph(cgraph, i, 5, sandwich, out_sandwich, 2)) {
                keep_inputs(i, i + 4);
            }
        }
    }
}

// GGML_CUDA_GRAPH_OPT=1 turns on the concurrent stream interleave of graph_optimize
static bool ggml_cuda_graph_opt_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GRAPH_OPT", 0) == 1;
    return enabled;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_internal_async_reorder(cgraph);

    const bool disable_fusion = ggml_cuda_fusion_disabled();

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        const bool shared_expert = ggml_cuda_mmvq_shared_expert_supported(ggml_cuda_info().devices[cuda_ctx->device].cc);
        for (int i = 0; shared_expert && i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            // The gate and up outputs are not kept: the fused kernel never writes them, so the GLU output may reuse them in place.
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                    for (const ggml_tensor * mm : { gate, up }) {
                        for (int j = 0; j < GGML_MAX_SRC; ++j) {
                            if (mm->src[j]) {
                                params->add_alloc_dep(params->user_data, mm->src[j], glu);
                            }
                        }
                    }
                    i += 2;
                    continue;
                }
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13 + ggml_cuda_topk_moe_n_group_ops);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD });
                            if (args.n_groups > 1) {
                                ops.insert(ops.end(), std::begin(ggml_cuda_topk_moe_group_ops),
                                           std::end(ggml_cuda_topk_moe_group_ops));
                            }
                            ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i + (int) ops.size() - 2;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                                    GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            // until the last node of the fused group, not the node after it (which may not exist)
                            add_alloc_deps(i, i + ops.size() - 1);
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
        ggml_backend_cuda_graph_alloc_deps(cgraph, params);
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    if (!ggml_cuda_graph_opt_enabled()) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}

// pins memory for a while on the caller's request (the loader's staging ring), so unlike register_host_buffer it is
// not behind GGML_CUDA_REGISTER_HOST; GGML_CUDA_NO_PINNED still turns it off. Portable: copies to every device DMA.
static bool ggml_backend_cuda_pin_host_buffer(void * buffer, size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return false;
    }

    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to pin %.2f MiB of host memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
}

static void ggml_backend_cuda_unpin_host_buffer(void * buffer) {
    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                // the BF16 result paths are not tested on AMD and Moore Threads GPUs
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                // the BF16 result paths are not tested on NVIDIA GPUs below compute capability 8.0
                if (op->type == GGML_TYPE_BF16 && GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE) {
                    return false;
                }
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, b->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                // rows copied unchanged into a dst of the source type
                if (op->type == op->src[0]->type) {
                    return true;
                }
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT32_MAX - 1024;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            // the rms_norm kernels and every fold of norm.cu are F32 only (#32135 BF16 not taken)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // the kernel bounds-checks a d_inner that the block size does not divide, ssm_conv_f32_cuda has these widths
            const int64_t d_conv = op->src[1]->ne[0];
            const bool    nc_ok  = d_conv == 2 || d_conv == 3 || d_conv == 4 || d_conv == 5 || d_conv == 7 || d_conv == 9 || d_conv == 15;
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && nc_ok;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            // src0 gives the kernel shape only, its data is never read
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            // bitonic path: the row padded to a power of 2 must fit in an int
            return op->src[0]->ne[0] <= (1 << 30);
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            // the kernels and folds read q, k and v as F32
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32 &&
                ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS_MEAN:
            return ggml_cuda_get_rows_mean_supported(op);
        case GGML_OP_KQ_MASK:
            return ggml_cuda_kq_mask_supported(op);
        case GGML_OP_FLASH_ATTN_EXT: {
            // the 576/512 (MLA) kernels read V from the first 512 columns of the K rows (V_is_K_view in fattn-mma-f16.cuh):
            //   another V is left to another backend
            const ggml_tensor * K = op->src[1];
            const ggml_tensor * V = op->src[2];
            if (K->ne[0] == 576 && !(V->view_src != nullptr && (V->view_src == K ||
                    (V->view_src == K->view_src && V->view_offs == K->view_offs && V->nb[1] == K->nb[1])))) {
                return false;
            }
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        }
        case GGML_OP_FILL:
            // BF16 is needed by the generic reduction of BF16 partial sums in the meta backend (the NCCL path takes F32 only)
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16;
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_PAGE_TOP_K:
            return ggml_cuda_page_top_k_supported(op);
        case GGML_OP_PAGE_STATS:
            return ggml_cuda_page_stats_supported(op);
        case GGML_OP_MLA_UP:
            return ggml_cuda_mla_up_supported(op);
        case GGML_OP_REL_POS_MASK:
            return ggml_cuda_supports_rel_pos_mask(op);
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// Expert cache in device memory for a MoE weight left in host memory, see expert-cache.cuh.
static void * ggml_backend_cuda_expert_cache_create(ggml_backend_dev_t dev, const void * host_buf, size_t host_buf_size,
        const void * host_ptr, int64_t n_expert, int cap, size_t expert_bytes, size_t chunk_full, size_t chunk_dev,
        size_t offset_dev, int64_t n_chunks, int max_ids, size_t slot_stride, int32_t * cap_now) {
    if (dev == nullptr || ggml_backend_dev_backend_reg(dev) != ggml_backend_cuda_reg()) {
        return nullptr;
    }
    const int device = ((ggml_backend_cuda_device_context *) dev->context)->device;
    return ggml_cuda_expert_cache_create(device, host_buf, host_buf_size, host_ptr, n_expert, cap, expert_bytes,
        chunk_full, chunk_dev, offset_dev, n_chunks, max_ids, slot_stride, cap_now);
}

static bool ggml_backend_cuda_expert_cache_lend(ggml_backend_t backend, int32_t * cap_now, int cap, void * zero, size_t zero_size) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    return ggml_cuda_expert_cache_lend(*(ggml_backend_cuda_context *) backend->context, cap_now, cap, zero, zero_size);
}

// A buffer of the device's default type over device memory the caller owns: freeing it leaves the memory alone
static ggml_backend_buffer_t ggml_backend_cuda_buffer_from_dev_ptr(ggml_backend_dev_t dev, void * ptr, size_t size) {
    if (dev == nullptr || ggml_backend_dev_backend_reg(dev) != ggml_backend_cuda_reg() || ptr == nullptr) {
        return nullptr;
    }
    const int device = ((ggml_backend_cuda_device_context *) dev->context)->device;
    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(device, ptr);
    ctx->owned = false;
    return ggml_backend_buffer_init(ggml_backend_cuda_buffer_type(device), ggml_backend_cuda_buffer_interface, ctx, size);
}

static void ggml_backend_cuda_expert_cache_free(void * cache) {
    ggml_cuda_expert_cache_free(cache);
}

static bool ggml_backend_cuda_expert_cache_fill(ggml_backend_t backend, void * cache, const void * pool_data, void * dst) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    return ggml_cuda_expert_cache_fill(*(ggml_backend_cuda_context *) backend->context, cache, pool_data, dst);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allgather_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allgather_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_prepare") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_prepare;
    }
    if (strcmp(name, "ggml_backend_comm_set_reduce_f32") == 0) {
        return (void *)ggml_backend_cuda_comm_set_reduce_f32;
    }
    if (strcmp(name, "ggml_backend_expert_cache_create") == 0) {
        return (void *)ggml_backend_cuda_expert_cache_create;
    }
    if (strcmp(name, "ggml_backend_expert_cache_free") == 0) {
        return (void *)ggml_backend_cuda_expert_cache_free;
    }
    if (strcmp(name, "ggml_backend_expert_cache_fill") == 0) {
        return (void *)ggml_backend_cuda_expert_cache_fill;
    }
    if (strcmp(name, "ggml_backend_expert_cache_read_slots") == 0) {
        return (void *)ggml_cuda_expert_cache_read_slots;
    }
    if (strcmp(name, "ggml_backend_expert_cache_warm_tag") == 0) {
        return (void *)ggml_cuda_expert_cache_warm_tag;
    }
    if (strcmp(name, "ggml_backend_expert_cache_lend") == 0) {
        return (void *)ggml_backend_cuda_expert_cache_lend;
    }
    if (strcmp(name, "ggml_backend_dev_buffer_from_dev_ptr") == 0) {
        return (void *)ggml_backend_cuda_buffer_from_dev_ptr;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_launch") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_launch;
    }
    if (strcmp(name, "ggml_backend_session_plan") == 0) {
        return (void *)ggml_backend_cuda_session_plan;
    }
    if (strcmp(name, "ggml_backend_unit_major_to_rows") == 0) {
        return (void *)ggml_backend_cuda_unit_major_to_rows;
    }
    if (strcmp(name, "ggml_backend_set_tensors_batch") == 0) {
        return (void *)ggml_backend_cuda_set_tensors_batch;
    }
    if (strcmp(name, "ggml_backend_session_begin") == 0) {
        return (void *)ggml_backend_cuda_session_begin;
    }
    if (strcmp(name, "ggml_backend_session_launch") == 0) {
        return (void *)ggml_backend_cuda_session_launch;
    }
    if (strcmp(name, "ggml_backend_session_allreduce_supported") == 0) {
        return (void *)ggml_backend_cuda_session_allreduce_supported;
    }
    if (strcmp(name, "ggml_backend_session_allreduce") == 0) {
        return (void *)ggml_backend_cuda_session_allreduce;
    }
    if (strcmp(name, "ggml_backend_session_allreduce_next") == 0) {
        return (void *)ggml_backend_cuda_session_allreduce_next;
    }
    if (strcmp(name, "ggml_backend_session_end") == 0) {
        return (void *)ggml_backend_cuda_session_end;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_pin_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_pin_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unpin_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unpin_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_graph_alloc_deps") == 0) {
        return (void *)ggml_backend_cuda_graph_alloc_deps;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

// the records of the spin waits that timed out, one per device (see spin.cuh), in pinned host memory; nullptr if it
//   could not be allocated, then the waits only trap
static ggml_cuda_spin_record * ggml_cuda_spin_records = nullptr;

// GGML_CUDA_SPIN_TIMEOUT_S: the limit of the kernels' spin waits in seconds, 0 = none (see spin.cuh)
void ggml_cuda_spin_init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    std::call_once(once[device], [device]() {
        static const char * env = getenv("GGML_CUDA_SPIN_TIMEOUT_S");
        ggml_cuda_set_device(device);
        static std::once_flag once_alloc;
        std::call_once(once_alloc, []() {
            void * p = nullptr;
            if (cudaHostAlloc(&p, GGML_CUDA_MAX_DEVICES*sizeof(ggml_cuda_spin_record), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            memset(p, 0, GGML_CUDA_MAX_DEVICES*sizeof(ggml_cuda_spin_record));
            ggml_cuda_spin_records = (ggml_cuda_spin_record *) p;
        });
        ggml_cuda_spin_config cfg = { GGML_CUDA_SPIN_LIMIT_DEFAULT, nullptr };
        if (env != nullptr) {
            const double s = atof(env);
            cfg.limit = 0;
            if (s > 0.0) {
                const double units = s*1e9 / (double) (1ull << GGML_CUDA_SPIN_SHIFT);
                cfg.limit = units >= GGML_CUDA_SPIN_LIMIT_MAX ? GGML_CUDA_SPIN_LIMIT_MAX : std::max(1u, (unsigned int) units);
            }
            if (cfg.limit == 0) {
                GGML_LOG_INFO("%s: device %d: no limit on spin waits (GGML_CUDA_SPIN_TIMEOUT_S=%s)\n", __func__, device, env);
            } else {
                GGML_LOG_INFO("%s: device %d: spin waits abort after %.1f s (GGML_CUDA_SPIN_TIMEOUT_S=%s)\n", __func__, device,
                    cfg.limit * (double) (1ull << GGML_CUDA_SPIN_SHIFT) * 1e-9, env);
            }
        }
        if (ggml_cuda_spin_records != nullptr) {
            void * dev = nullptr;
            if (cudaHostGetDevicePointer(&dev, ggml_cuda_spin_records + device, 0) == cudaSuccess) {
                cfg.record = (ggml_cuda_spin_record *) dev;
            } else {
                (void) cudaGetLastError();
            }
        }
        ggml_cuda_spin_set_allreduce(cfg);
        ggml_cuda_spin_set_allreduce_p2p(cfg);
        ggml_cuda_spin_set_mmvf(cfg);
        ggml_cuda_spin_set_norm(cfg);
        ggml_cuda_spin_set_expert_cpu(cfg);
        ggml_cuda_spin_set_fattn_tile(cfg);
        ggml_cuda_spin_set_hc_sums(cfg);
        ggml_cuda_spin_set_mmvq(cfg);
        ggml_cuda_spin_set_mmvq_ring(cfg);
        ggml_cuda_spin_set_mmvq_group(cfg);
        ggml_cuda_spin_set_mmvq_chain(cfg);
        ggml_cuda_spin_set_mmvq_mla(cfg);
    });
}

void ggml_cuda_spin_print() {
    static const char * names[GGML_CUDA_SPIN_SITE_COUNT] = {
        "ggml_cuda_p2p_ar_kernel", "ggml_cuda_p2p_ag_kernel", "ggml_cuda_p2p_ar_ll_kernel", "ggml_cuda_p2p_ar_ll_kernel_n",
        "ggml_cuda_p2p_ar_ll_kernel_n (receive)", "ggml_cuda_p2p_ar_ll_moe_reduce_kernel", "rms_norm_pre_add_ar_f32",
        "rms_norm_pre_add_ar_f32 (q8_1 blocks)", "rms_norm_pre_add_ar_split_f32", "ggml_cuda_ar_kernel", "mul_mat_vec_f_router",
        "ggml_cuda_block_sync", "row_split_reduce", "rms_norm_pre_add_f32 (q8_1 blocks)", "rms_norm_add_rms_norm_f32 (q8_1 blocks)",
        "expert_cpu_wait_add", "rms_norm_add_rms_norm_ar_split_f32", "mul_mat_vec_q (q8_1 copy)",
        "mul_mat_vec_q8_0_ring", "rms_norm_mul_mat_f32 (all-reduce)", "mul_mat_vec_q_chain",
    };
    if (ggml_cuda_spin_records == nullptr) {
        return;
    }
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        const volatile ggml_cuda_spin_record & r = ggml_cuda_spin_records[d];
        const unsigned int site = r.site;
        if (site == 0 || site > GGML_CUDA_SPIN_SITE_COUNT) {
            continue;
        }
        const char * name = names[site - 1];
        const double s    = r.limit * (double) (1ull << GGML_CUDA_SPIN_SHIFT) * 1e-9;
        if (r.peer >= 0) {
            fprintf(stderr, "%s%d: %s (rank %d) waited %.1f s for rank %d, which faulted or stopped "
                "(GGML_CUDA_SPIN_TIMEOUT_S sets the limit, 0 = none)\n", GGML_CUDA_NAME, d, name, r.rank, s, r.peer);
        } else if (r.peer == GGML_CUDA_SPIN_PEER_HOST) {
            fprintf(stderr, "%s%d: %s waited %.1f s for the CPU threads (GGML_CUDA_SPIN_TIMEOUT_S sets the limit, 0 = none)\n",
                GGML_CUDA_NAME, d, name, s);
        } else if (r.peer == GGML_CUDA_SPIN_PEER_DEVICE) {
            fprintf(stderr, "%s%d: %s waited %.1f s for another device, which faulted or stopped "
                "(GGML_CUDA_SPIN_TIMEOUT_S sets the limit, 0 = none)\n", GGML_CUDA_NAME, d, name, s);
        } else {
            fprintf(stderr, "%s%d: %s waited %.1f s for the other blocks of its launch "
                "(GGML_CUDA_SPIN_TIMEOUT_S sets the limit, 0 = none)\n", GGML_CUDA_NAME, d, name, s);
        }
    }
    fflush(stderr);
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    ggml_cuda_spin_init(device);
    ggml_cuda_preload_modules(device);

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
