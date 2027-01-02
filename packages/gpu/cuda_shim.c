// Optional runtime dynamic loader for the vendor CUDA Driver API (libcuda.so.1).
// Compiles with zero CUDA headers and zero link-time -lcuda dependency.
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#include <pthread.h>
#define BML_CUDA_POSIX 1
#else
#define BML_CUDA_POSIX 0
#endif

// Return codes shared with Blood bml.gpu:
//   >= 0 : success (for probe: byte length of device name)
//   -1   : CUDA runtime / driver unavailable (dlopen failed, cuInit failed, or 0 devices)
//   <= -2: CUDA Driver API runtime failure (-1000 - CUresult, or -2 for argument validation)
#define BML_CUDA_OK 0
#define BML_CUDA_ERR_UNAVAILABLE (-1)
#define BML_CUDA_ERR_INVALID_ARGS (-2)
#define BML_CUDA_ERR_DRIVER_BASE (-1000)

#define BML_STATELESS_FUNC_CAP 64
#define BML_MOD_CACHE_CAP 64
#define BML_FUNC_SLOT_INIT_CAP 256u
#define BML_FUNC_SLOT_MAX_CAP 65536u
#define BML_INVALID_SLOT 0xFFFFFFFFu

// CUDA driver constants (stable ABI since CUDA 4.0)
#define BML_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define BML_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define BML_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define BML_CU_EVENT_DISABLE_TIMING 2
#define BML_CU_ERROR_NOT_READY 600
#define BML_CU_MEMHOSTALLOC_PORTABLE 1

static int mul_u64_overflow(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) {
        *out = 0ULL;
        return 1;
    }
    *out = a * b;
    return 0;
}

static int u64_to_size_checked(uint64_t v, size_t *out) {
    if (v > (uint64_t)SIZE_MAX) {
        *out = 0u;
        return 0;
    }
    *out = (size_t)v;
    return 1;
}

#if BML_CUDA_POSIX

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit_t)(unsigned int);
typedef CUresult (*fn_cuDriverGetVersion_t)(int *);
typedef CUresult (*fn_cuDeviceGetCount_t)(int *);
typedef CUresult (*fn_cuDeviceGet_t)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName_t)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem_t)(size_t *, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute_t)(int *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate_t)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent_t)(CUcontext);
typedef CUresult (*fn_cuCtxDestroy_t)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize_t)(void);
typedef CUresult (*fn_cuMemAlloc_t)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_t)(CUdeviceptr);
typedef CUresult (*fn_cuMemHostAlloc_t)(void **, size_t, unsigned int);
typedef CUresult (*fn_cuMemAllocHost_t)(void **, size_t);
typedef CUresult (*fn_cuMemFreeHost_t)(void *);
typedef CUresult (*fn_cuMemsetD8Async_t)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyHtoD_t)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_t)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemcpyHtoDAsync_t)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync_t)(void *, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoD_t)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemcpyDtoDAsync_t)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuStreamCreate_t)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamDestroy_t)(CUstream);
typedef CUresult (*fn_cuStreamSynchronize_t)(CUstream);
typedef CUresult (*fn_cuEventCreate_t)(CUevent *, unsigned int);
typedef CUresult (*fn_cuEventDestroy_t)(CUevent);
typedef CUresult (*fn_cuEventRecord_t)(CUevent, CUstream);
typedef CUresult (*fn_cuEventQuery_t)(CUevent);
typedef CUresult (*fn_cuEventSynchronize_t)(CUevent);
typedef CUresult (*fn_cuModuleLoadData_t)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleUnload_t)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction_t)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuLaunchKernel_t)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int,
    CUstream,
    void **,
    void **
);

typedef struct {
    int used;
    char name[64];
    CUfunction func;
} BmlFuncCacheEntry;

typedef struct {
    int used;
    uint64_t key_lo;
    uint64_t key_hi;
    uint32_t refcount;
    CUmodule module;
} BmlModCacheEntry;

typedef struct {
    int used;
    int mod_idx;
    CUfunction func;
} BmlFuncSlotEntry;

typedef struct {
    void *lib;
    fn_cuInit_t cuInit;
    fn_cuDriverGetVersion_t cuDriverGetVersion;
    fn_cuDeviceGetCount_t cuDeviceGetCount;
    fn_cuDeviceGet_t cuDeviceGet;
    fn_cuDeviceGetName_t cuDeviceGetName;
    fn_cuDeviceTotalMem_t cuDeviceTotalMem;
    fn_cuDeviceGetAttribute_t cuDeviceGetAttribute;
    fn_cuCtxCreate_t cuCtxCreate;
    fn_cuCtxSetCurrent_t cuCtxSetCurrent;
    fn_cuCtxDestroy_t cuCtxDestroy;
    fn_cuCtxSynchronize_t cuCtxSynchronize;
    fn_cuMemAlloc_t cuMemAlloc;
    fn_cuMemFree_t cuMemFree;
    fn_cuMemHostAlloc_t cuMemHostAlloc;
    fn_cuMemAllocHost_t cuMemAllocHost;
    fn_cuMemFreeHost_t cuMemFreeHost;
    fn_cuMemsetD8Async_t cuMemsetD8Async;
    fn_cuMemcpyHtoD_t cuMemcpyHtoD;
    fn_cuMemcpyDtoH_t cuMemcpyDtoH;
    fn_cuMemcpyHtoDAsync_t cuMemcpyHtoDAsync;
    fn_cuMemcpyDtoHAsync_t cuMemcpyDtoHAsync;
    fn_cuMemcpyDtoD_t cuMemcpyDtoD;
    fn_cuMemcpyDtoDAsync_t cuMemcpyDtoDAsync;
    fn_cuStreamCreate_t cuStreamCreate;
    fn_cuStreamDestroy_t cuStreamDestroy;
    fn_cuStreamSynchronize_t cuStreamSynchronize;
    fn_cuEventCreate_t cuEventCreate;
    fn_cuEventDestroy_t cuEventDestroy;
    fn_cuEventRecord_t cuEventRecord;
    fn_cuEventQuery_t cuEventQuery;
    fn_cuEventSynchronize_t cuEventSynchronize;
    fn_cuModuleLoadData_t cuModuleLoadData;
    fn_cuModuleUnload_t cuModuleUnload;
    fn_cuModuleGetFunction_t cuModuleGetFunction;
    fn_cuLaunchKernel_t cuLaunchKernel;

    int probed;
    int available;
    CUdevice device;
    char device_name[256];
    size_t device_name_len;
    uint64_t total_mem_bytes;
    int32_t driver_version;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sm_count;

    int has_ctx;
    CUcontext ctx;

    // Stateless fast path (protected by g_stateless_mutex so GpuSession streams never contend on it)
    int has_stateless_mod;
    CUmodule stateless_mod;
    const uint8_t *last_ptx_ptr;
    char *stateless_ptx_copy;
    size_t stateless_ptx_len;
    BmlFuncCacheEntry stateless_funcs[BML_STATELESS_FUNC_CAP];
    CUstream stateless_stream;
    CUdeviceptr scratch_a;
    size_t scratch_a_cap;
    CUdeviceptr scratch_b;
    size_t scratch_b_cap;
    CUdeviceptr scratch_out;
    size_t scratch_out_cap;

    // Multi-session refcounted module cache and dynamically allocated physical function slots
    BmlModCacheEntry mods[BML_MOD_CACHE_CAP];
    BmlFuncSlotEntry *func_slots;
    uint32_t func_slots_cap;
} BmlCudaDriver;

// g_cuda_mutex protects driver/context/module/slot metadata only (never held across blocking syncs).
static pthread_mutex_t g_cuda_mutex = PTHREAD_MUTEX_INITIALIZER;
// g_stateless_mutex serializes stateless scratch_a/b/out + stateless_stream callers.
static pthread_mutex_t g_stateless_mutex = PTHREAD_MUTEX_INITIALIZER;
static BmlCudaDriver g_default_driver;
static _Thread_local CUcontext t_current_ctx = NULL;

static int load_sym_into(void *lib, const char *name, void *out_fn_ptr, size_t fn_ptr_size) {
    void *sym = dlsym(lib, name);
    if (!sym) {
        return 0;
    }
    memcpy(out_fn_ptr, &sym, fn_ptr_size);
    return 1;
}

#define BML_RESOLVE(drv, sym_field, sym_name) \
    load_sym_into((drv)->lib, (sym_name), &(drv)->sym_field, sizeof((drv)->sym_field))

static int resolve_all_symbols(BmlCudaDriver *drv) {
    if (!BML_RESOLVE(drv, cuInit, "cuInit")) return 0;
    if (!BML_RESOLVE(drv, cuDriverGetVersion, "cuDriverGetVersion")) return 0;
    if (!BML_RESOLVE(drv, cuDeviceGetCount, "cuDeviceGetCount")) return 0;
    if (!BML_RESOLVE(drv, cuDeviceGet, "cuDeviceGet")) return 0;
    if (!BML_RESOLVE(drv, cuDeviceGetName, "cuDeviceGetName")) return 0;
    if (!BML_RESOLVE(drv, cuDeviceTotalMem, "cuDeviceTotalMem_v2")) {
        if (!BML_RESOLVE(drv, cuDeviceTotalMem, "cuDeviceTotalMem")) return 0;
    }
    (void)BML_RESOLVE(drv, cuDeviceGetAttribute, "cuDeviceGetAttribute");
    if (!BML_RESOLVE(drv, cuCtxCreate, "cuCtxCreate_v2")) return 0;
    (void)BML_RESOLVE(drv, cuCtxSetCurrent, "cuCtxSetCurrent");
    if (!BML_RESOLVE(drv, cuCtxDestroy, "cuCtxDestroy_v2")) return 0;
    if (!BML_RESOLVE(drv, cuCtxSynchronize, "cuCtxSynchronize")) return 0;
    if (!BML_RESOLVE(drv, cuMemAlloc, "cuMemAlloc_v2")) return 0;
    if (!BML_RESOLVE(drv, cuMemFree, "cuMemFree_v2")) return 0;
    (void)BML_RESOLVE(drv, cuMemHostAlloc, "cuMemHostAlloc");
    (void)BML_RESOLVE(drv, cuMemAllocHost, "cuMemAllocHost_v2");
    (void)BML_RESOLVE(drv, cuMemFreeHost, "cuMemFreeHost");
    (void)BML_RESOLVE(drv, cuMemsetD8Async, "cuMemsetD8Async");
    if (!BML_RESOLVE(drv, cuMemcpyHtoD, "cuMemcpyHtoD_v2")) return 0;
    if (!BML_RESOLVE(drv, cuMemcpyDtoH, "cuMemcpyDtoH_v2")) return 0;
    (void)BML_RESOLVE(drv, cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
    (void)BML_RESOLVE(drv, cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
    (void)BML_RESOLVE(drv, cuMemcpyDtoD, "cuMemcpyDtoD_v2");
    (void)BML_RESOLVE(drv, cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2");
    (void)BML_RESOLVE(drv, cuStreamCreate, "cuStreamCreate");
    (void)BML_RESOLVE(drv, cuStreamDestroy, "cuStreamDestroy_v2");
    (void)BML_RESOLVE(drv, cuStreamSynchronize, "cuStreamSynchronize");
    (void)BML_RESOLVE(drv, cuEventCreate, "cuEventCreate");
    (void)BML_RESOLVE(drv, cuEventDestroy, "cuEventDestroy_v2");
    (void)BML_RESOLVE(drv, cuEventRecord, "cuEventRecord");
    (void)BML_RESOLVE(drv, cuEventQuery, "cuEventQuery");
    (void)BML_RESOLVE(drv, cuEventSynchronize, "cuEventSynchronize");
    if (!BML_RESOLVE(drv, cuModuleLoadData, "cuModuleLoadData")) return 0;
    if (!BML_RESOLVE(drv, cuModuleUnload, "cuModuleUnload")) return 0;
    if (!BML_RESOLVE(drv, cuModuleGetFunction, "cuModuleGetFunction")) return 0;
    if (!BML_RESOLVE(drv, cuLaunchKernel, "cuLaunchKernel")) return 0;
    return 1;
}

static int32_t driver_err_code(CUresult rc) {
    if (rc == 0) return BML_CUDA_OK;
    int32_t code = (rc > 0 && rc < 100000) ? (int32_t)rc : 999;
    return BML_CUDA_ERR_DRIVER_BASE - code;
}

static int verify_custom_lib(const char *lib_path) {
    if (!lib_path || lib_path[0] == '\0') {
        return 1;
    }
    void *custom = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
    if (!custom) {
        return 0;
    }
    dlclose(custom);
    return 1;
}

static int32_t probe_custom_path(
    const char *lib_path,
    uint8_t *name_out,
    size_t name_cap,
    uint64_t *mem_out,
    int32_t *ver_out
) {
    BmlCudaDriver tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.lib = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
    if (!tmp.lib) {
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    if (!resolve_all_symbols(&tmp) || tmp.cuInit(0) != 0) {
        dlclose(tmp.lib);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    int count = 0;
    if (tmp.cuDeviceGetCount(&count) != 0 || count <= 0) {
        dlclose(tmp.lib);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    int ver = 0;
    if (tmp.cuDriverGetVersion(&ver) != 0) {
        dlclose(tmp.lib);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    CUdevice dev = 0;
    if (tmp.cuDeviceGet(&dev, 0) != 0) {
        dlclose(tmp.lib);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    char name_buf[256];
    memset(name_buf, 0, sizeof(name_buf));
    if (tmp.cuDeviceGetName(name_buf, (int)sizeof(name_buf) - 1, dev) != 0) {
        dlclose(tmp.lib);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    size_t mem = 0;
    if (tmp.cuDeviceTotalMem(&mem, dev) != 0) {
        dlclose(tmp.lib);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    size_t nlen = strlen(name_buf);
    if (name_out && name_cap > 0) {
        size_t copy_n = nlen < name_cap ? nlen : name_cap;
        memcpy(name_out, name_buf, copy_n);
    }
    if (mem_out) *mem_out = (uint64_t)mem;
    if (ver_out) *ver_out = (int32_t)ver;
    dlclose(tmp.lib);
    return (int32_t)nlen;
}

// Must be called with g_cuda_mutex held.
static int ensure_default_probed(void) {
    if (g_default_driver.probed) {
        return g_default_driver.available;
    }
    g_default_driver.probed = 1;
    g_default_driver.available = 0;

    const char *disable = getenv("BML_CUDA_DISABLE");
    if (disable && (strcmp(disable, "1") == 0 || strcmp(disable, "true") == 0)) {
        return 0;
    }
    const char *in_colab = getenv("COLAB_RELEASE_TAG");
    if (!in_colab) {
        in_colab = getenv("COLAB_GPU");
    }
    const char *is_wsl = getenv("WSL_DISTRO_NAME");
    if (!is_wsl) {
        is_wsl = getenv("WSL_INTEROP");
    }
    const char *allow_local = getenv("BML_ALLOW_LOCAL_CUDA");
    int local_allowed = (allow_local && strcmp(allow_local, "1") == 0);
    if (is_wsl && !in_colab && !local_allowed) {
        return 0;
    }

    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h && local_allowed) {
        h = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!h) {
        return 0;
    }
    g_default_driver.lib = h;
    if (!resolve_all_symbols(&g_default_driver)) {
        dlclose(h);
        g_default_driver.lib = NULL;
        return 0;
    }
    if (g_default_driver.cuInit(0) != 0) {
        dlclose(h);
        g_default_driver.lib = NULL;
        return 0;
    }
    int count = 0;
    if (g_default_driver.cuDeviceGetCount(&count) != 0 || count <= 0) {
        dlclose(h);
        g_default_driver.lib = NULL;
        return 0;
    }
    int ver = 0;
    if (g_default_driver.cuDriverGetVersion(&ver) != 0) {
        dlclose(h);
        g_default_driver.lib = NULL;
        return 0;
    }
    CUdevice dev = 0;
    if (g_default_driver.cuDeviceGet(&dev, 0) != 0) {
        dlclose(h);
        g_default_driver.lib = NULL;
        return 0;
    }
    memset(g_default_driver.device_name, 0, sizeof(g_default_driver.device_name));
    if (g_default_driver.cuDeviceGetName(
            g_default_driver.device_name,
            (int)sizeof(g_default_driver.device_name) - 1,
            dev
        ) != 0) {
        dlclose(h);
        g_default_driver.lib = NULL;
        return 0;
    }
    size_t mem = 0;
    if (g_default_driver.cuDeviceTotalMem(&mem, dev) != 0) {
        dlclose(h);
        g_default_driver.lib = NULL;
        return 0;
    }

    int maj = 0, minr = 0, sms = 0;
    if (g_default_driver.cuDeviceGetAttribute) {
        (void)g_default_driver.cuDeviceGetAttribute(&maj, BML_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        (void)g_default_driver.cuDeviceGetAttribute(&minr, BML_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        (void)g_default_driver.cuDeviceGetAttribute(&sms, BML_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    }

    g_default_driver.device = dev;
    g_default_driver.device_name_len = strlen(g_default_driver.device_name);
    g_default_driver.total_mem_bytes = (uint64_t)mem;
    g_default_driver.driver_version = (int32_t)ver;
    g_default_driver.cc_major = (int32_t)maj;
    g_default_driver.cc_minor = (int32_t)minr;
    g_default_driver.sm_count = (int32_t)sms;
    g_default_driver.available = 1;
    return 1;
}

// Must be called with g_cuda_mutex held. Always checks cuCtxSetCurrent before updating t_current_ctx.
static int32_t bind_existing_ctx_locked(void) {
    if (!g_default_driver.has_ctx) {
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    if (g_default_driver.cuCtxSetCurrent && t_current_ctx != g_default_driver.ctx) {
        CUresult rc = g_default_driver.cuCtxSetCurrent(g_default_driver.ctx);
        if (rc != 0) {
            t_current_ctx = NULL;
            return driver_err_code(rc);
        }
        t_current_ctx = g_default_driver.ctx;
    }
    return BML_CUDA_OK;
}

// Must be called with g_cuda_mutex held.
static int32_t ensure_ctx(const char *lib_path) {
    if (!verify_custom_lib(lib_path)) {
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    if (!ensure_default_probed()) {
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    if (!g_default_driver.has_ctx) {
        CUcontext ctx = NULL;
        CUresult rc = g_default_driver.cuCtxCreate(&ctx, 0u, g_default_driver.device);
        if (rc != 0) {
            t_current_ctx = NULL;
            return driver_err_code(rc);
        }
        g_default_driver.ctx = ctx;
        g_default_driver.has_ctx = 1;
        t_current_ctx = ctx;
        return BML_CUDA_OK;
    }
    return bind_existing_ctx_locked();
}

static void clear_stateless_funcs(void) {
    memset(g_default_driver.stateless_funcs, 0, sizeof(g_default_driver.stateless_funcs));
}

// Must be called with g_stateless_mutex and g_cuda_mutex (or bound ctx) held.
static int32_t ensure_stateless_stream_locked(void) {
    if (g_default_driver.stateless_stream) {
        return BML_CUDA_OK;
    }
    if (!g_default_driver.cuStreamCreate) {
        return BML_CUDA_OK;
    }
    CUstream st = NULL;
    CUresult rc = g_default_driver.cuStreamCreate(&st, 0u);
    if (rc != 0) {
        return driver_err_code(rc);
    }
    g_default_driver.stateless_stream = st;
    return BML_CUDA_OK;
}

// Must be called with g_stateless_mutex held and ctx bound on calling thread.
static int32_t ensure_scratch_bound(fn_cuMemAlloc_t fn_alloc, fn_cuMemFree_t fn_free, CUdeviceptr *ptr, size_t *cap, size_t needed) {
    if (*cap >= needed && *ptr != 0) {
        return BML_CUDA_OK;
    }
    if (needed > SIZE_MAX - 255u) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (*ptr != 0) {
        (void)fn_free(*ptr);
        *ptr = 0;
        *cap = 0;
    }
    size_t alloc = needed < 4096u ? 4096u : needed;
    // Align up to 256 bytes for clean DMA boundaries.
    alloc = (alloc + 255u) & ~(size_t)255u;
    CUdeviceptr next = 0;
    CUresult rc = fn_alloc(&next, alloc);
    if (rc != 0) {
        return driver_err_code(rc);
    }
    *ptr = next;
    *cap = alloc;
    return BML_CUDA_OK;
}

// Must be called with g_stateless_mutex and g_cuda_mutex held.
static int32_t ensure_ctx_and_function_locked(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    CUfunction *out_func
) {
    if (!ptx || ptx_len == 0 || ptx_len == SIZE_MAX || !kernel_name || kernel_name[0] == '\0' || !out_func) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    int32_t ctx_rc = ensure_ctx(lib_path);
    if (ctx_rc != BML_CUDA_OK) {
        return ctx_rc;
    }

    int same_ptx = g_default_driver.has_stateless_mod
        && g_default_driver.stateless_ptx_len == ptx_len
        && (g_default_driver.last_ptx_ptr == ptx
            || (g_default_driver.stateless_ptx_copy != NULL
                && memcmp(g_default_driver.stateless_ptx_copy, ptx, ptx_len) == 0));

    if (!same_ptx) {
        if (g_default_driver.has_stateless_mod) {
            (void)g_default_driver.cuModuleUnload(g_default_driver.stateless_mod);
            g_default_driver.stateless_mod = NULL;
            g_default_driver.has_stateless_mod = 0;
        }
        clear_stateless_funcs();
        if (g_default_driver.stateless_ptx_copy) {
            free(g_default_driver.stateless_ptx_copy);
            g_default_driver.stateless_ptx_copy = NULL;
            g_default_driver.stateless_ptx_len = 0;
            g_default_driver.last_ptx_ptr = NULL;
        }
        char *ptx_cstr = (char *)malloc(ptx_len + 1u);
        if (!ptx_cstr) {
            return BML_CUDA_ERR_DRIVER_BASE - 2;
        }
        memcpy(ptx_cstr, ptx, ptx_len);
        ptx_cstr[ptx_len] = '\0';

        CUmodule mod = NULL;
        CUresult rc = g_default_driver.cuModuleLoadData(&mod, (const void *)ptx_cstr);
        if (rc != 0) {
            free(ptx_cstr);
            return driver_err_code(rc);
        }
        g_default_driver.stateless_mod = mod;
        g_default_driver.has_stateless_mod = 1;
        g_default_driver.stateless_ptx_copy = ptx_cstr;
        g_default_driver.stateless_ptx_len = ptx_len;
        g_default_driver.last_ptx_ptr = ptx;
    }

    int free_idx = -1;
    for (int i = 0; i < BML_STATELESS_FUNC_CAP; i++) {
        BmlFuncCacheEntry *e = &g_default_driver.stateless_funcs[i];
        if (e->used) {
            if (strcmp(e->name, kernel_name) == 0) {
                *out_func = e->func;
                return BML_CUDA_OK;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }

    CUfunction func = NULL;
    CUresult rc = g_default_driver.cuModuleGetFunction(&func, g_default_driver.stateless_mod, kernel_name);
    if (rc != 0) {
        return driver_err_code(rc);
    }
    size_t klen = strlen(kernel_name);
    if (free_idx >= 0 && klen < sizeof(g_default_driver.stateless_funcs[0].name)) {
        BmlFuncCacheEntry *e = &g_default_driver.stateless_funcs[free_idx];
        e->used = 1;
        memcpy(e->name, kernel_name, klen + 1u);
        e->func = func;
    }
    *out_func = func;
    return BML_CUDA_OK;
}

static CUresult copy_htod_fast_fns(
    fn_cuMemcpyHtoDAsync_t fn_async,
    fn_cuMemcpyHtoD_t fn_sync,
    CUdeviceptr dst,
    const void *src,
    size_t nbytes,
    CUstream st
) {
    if (fn_async && st) {
        return fn_async(dst, src, nbytes, st);
    }
    return fn_sync(dst, src, nbytes);
}

static CUresult copy_dtoh_fast_fns(
    fn_cuMemcpyDtoHAsync_t fn_async,
    fn_cuMemcpyDtoH_t fn_sync,
    void *dst,
    CUdeviceptr src,
    size_t nbytes,
    CUstream st
) {
    if (fn_async && st) {
        return fn_async(dst, src, nbytes, st);
    }
    return fn_sync(dst, src, nbytes);
}

static CUresult sync_stream_fast_fns(
    fn_cuStreamSynchronize_t fn_st_sync,
    fn_cuCtxSynchronize_t fn_ctx_sync,
    CUstream st
) {
    if (fn_st_sync && st) {
        return fn_st_sync(st);
    }
    return fn_ctx_sync();
}

static int32_t exec_unary_bytes(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len64,
    const char *kernel_name,
    const void *x,
    void *out,
    uint64_t count,
    uint64_t elem_bytes
) {
    if (count == 0ULL) {
        if (!verify_custom_lib(lib_path)) return BML_CUDA_ERR_UNAVAILABLE;
        pthread_mutex_lock(&g_cuda_mutex);
        int ok = ensure_default_probed();
        pthread_mutex_unlock(&g_cuda_mutex);
        return ok ? BML_CUDA_OK : BML_CUDA_ERR_UNAVAILABLE;
    }
    if (!x || !out) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t nbytes64 = 0ULL;
    size_t nbytes = 0u, ptx_len = 0u;
    if (mul_u64_overflow(count, elem_bytes, &nbytes64)
        || !u64_to_size_checked(nbytes64, &nbytes)
        || !u64_to_size_checked(ptx_len64, &ptx_len)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }

    pthread_mutex_lock(&g_stateless_mutex);
    pthread_mutex_lock(&g_cuda_mutex);
    CUfunction func = NULL;
    int32_t prep = ensure_ctx_and_function_locked(lib_path, ptx, ptx_len, kernel_name, &func);
    if (prep == BML_CUDA_OK) prep = ensure_stateless_stream_locked();
    CUstream st = g_default_driver.stateless_stream;
    fn_cuMemAlloc_t fn_alloc = g_default_driver.cuMemAlloc;
    fn_cuMemFree_t fn_free = g_default_driver.cuMemFree;
    fn_cuMemcpyHtoDAsync_t fn_h2d_async = g_default_driver.cuMemcpyHtoDAsync;
    fn_cuMemcpyHtoD_t fn_h2d = g_default_driver.cuMemcpyHtoD;
    fn_cuMemcpyDtoHAsync_t fn_d2h_async = g_default_driver.cuMemcpyDtoHAsync;
    fn_cuMemcpyDtoH_t fn_d2h = g_default_driver.cuMemcpyDtoH;
    fn_cuLaunchKernel_t fn_launch = g_default_driver.cuLaunchKernel;
    fn_cuStreamSynchronize_t fn_st_sync = g_default_driver.cuStreamSynchronize;
    fn_cuCtxSynchronize_t fn_ctx_sync = g_default_driver.cuCtxSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);

    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_a, &g_default_driver.scratch_a_cap, nbytes);
    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_out, &g_default_driver.scratch_out_cap, nbytes);
    if (prep != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_stateless_mutex);
        return prep;
    }

    CUdeviceptr d_x = g_default_driver.scratch_a;
    CUdeviceptr d_out = g_default_driver.scratch_out;
    CUresult rc = copy_htod_fast_fns(fn_h2d_async, fn_h2d, d_x, x, nbytes, st);
    if (rc == 0) {
        uint64_t n_u64 = count;
        void *params[3] = { &d_x, &d_out, &n_u64 };
        uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
        if (blocks > 65535ULL) blocks = 65535ULL;
        rc = fn_launch(
            func,
            (unsigned int)blocks, 1u, 1u,
            256u, 1u, 1u,
            0u,
            st,
            params,
            NULL
        );
    }
    if (rc == 0) {
        rc = copy_dtoh_fast_fns(fn_d2h_async, fn_d2h, out, d_out, nbytes, st);
    }
    if (rc == 0) {
        rc = sync_stream_fast_fns(fn_st_sync, fn_ctx_sync, st);
    }
    pthread_mutex_unlock(&g_stateless_mutex);
    return driver_err_code(rc);
}

static int32_t exec_binary_bytes(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len64,
    const char *kernel_name,
    const void *a,
    const void *b,
    void *out,
    uint64_t count,
    uint64_t elem_bytes
) {
    if (count == 0ULL) {
        if (!verify_custom_lib(lib_path)) return BML_CUDA_ERR_UNAVAILABLE;
        pthread_mutex_lock(&g_cuda_mutex);
        int ok = ensure_default_probed();
        pthread_mutex_unlock(&g_cuda_mutex);
        return ok ? BML_CUDA_OK : BML_CUDA_ERR_UNAVAILABLE;
    }
    if (!a || !b || !out) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t nbytes64 = 0ULL;
    size_t nbytes = 0u, ptx_len = 0u;
    if (mul_u64_overflow(count, elem_bytes, &nbytes64)
        || !u64_to_size_checked(nbytes64, &nbytes)
        || !u64_to_size_checked(ptx_len64, &ptx_len)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }

    pthread_mutex_lock(&g_stateless_mutex);
    pthread_mutex_lock(&g_cuda_mutex);
    CUfunction func = NULL;
    int32_t prep = ensure_ctx_and_function_locked(lib_path, ptx, ptx_len, kernel_name, &func);
    if (prep == BML_CUDA_OK) prep = ensure_stateless_stream_locked();
    CUstream st = g_default_driver.stateless_stream;
    fn_cuMemAlloc_t fn_alloc = g_default_driver.cuMemAlloc;
    fn_cuMemFree_t fn_free = g_default_driver.cuMemFree;
    fn_cuMemcpyHtoDAsync_t fn_h2d_async = g_default_driver.cuMemcpyHtoDAsync;
    fn_cuMemcpyHtoD_t fn_h2d = g_default_driver.cuMemcpyHtoD;
    fn_cuMemcpyDtoHAsync_t fn_d2h_async = g_default_driver.cuMemcpyDtoHAsync;
    fn_cuMemcpyDtoH_t fn_d2h = g_default_driver.cuMemcpyDtoH;
    fn_cuLaunchKernel_t fn_launch = g_default_driver.cuLaunchKernel;
    fn_cuStreamSynchronize_t fn_st_sync = g_default_driver.cuStreamSynchronize;
    fn_cuCtxSynchronize_t fn_ctx_sync = g_default_driver.cuCtxSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);

    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_a, &g_default_driver.scratch_a_cap, nbytes);
    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_b, &g_default_driver.scratch_b_cap, nbytes);
    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_out, &g_default_driver.scratch_out_cap, nbytes);
    if (prep != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_stateless_mutex);
        return prep;
    }

    CUdeviceptr d_a = g_default_driver.scratch_a;
    CUdeviceptr d_b = g_default_driver.scratch_b;
    CUdeviceptr d_out = g_default_driver.scratch_out;
    CUresult rc = copy_htod_fast_fns(fn_h2d_async, fn_h2d, d_a, a, nbytes, st);
    if (rc == 0) {
        rc = copy_htod_fast_fns(fn_h2d_async, fn_h2d, d_b, b, nbytes, st);
    }
    if (rc == 0) {
        uint64_t n_u64 = count;
        void *params[4] = { &d_a, &d_b, &d_out, &n_u64 };
        uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
        if (blocks > 65535ULL) blocks = 65535ULL;
        rc = fn_launch(
            func,
            (unsigned int)blocks, 1u, 1u,
            256u, 1u, 1u,
            0u,
            st,
            params,
            NULL
        );
    }
    if (rc == 0) {
        rc = copy_dtoh_fast_fns(fn_d2h_async, fn_d2h, out, d_out, nbytes, st);
    }
    if (rc == 0) {
        rc = sync_stream_fast_fns(fn_st_sync, fn_ctx_sync, st);
    }
    pthread_mutex_unlock(&g_stateless_mutex);
    return driver_err_code(rc);
}

static int32_t exec_matmul_bytes(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len64,
    const char *kernel_name,
    const void *a,
    uint64_t a_len,
    const void *b,
    uint64_t b_len,
    void *out,
    uint64_t out_len,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    uint64_t elem_bytes,
    uint64_t tile_m,
    uint64_t tile_n
) {
    uint64_t mk = 0ULL, kn = 0ULL, mn = 0ULL;
    if (mul_u64_overflow(m, k, &mk) || mul_u64_overflow(k, n, &kn) || mul_u64_overflow(m, n, &mn)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (a_len != mk || b_len != kn || out_len != mn) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (tile_m == 0ULL || tile_n == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t out_bytes64 = 0ULL;
    size_t out_bytes = 0u;
    if (mul_u64_overflow(out_len, elem_bytes, &out_bytes64) || !u64_to_size_checked(out_bytes64, &out_bytes)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0ULL || n == 0ULL || k == 0ULL) {
        if (!verify_custom_lib(lib_path)) return BML_CUDA_ERR_UNAVAILABLE;
        pthread_mutex_lock(&g_cuda_mutex);
        int ok = ensure_default_probed();
        pthread_mutex_unlock(&g_cuda_mutex);
        if (!ok) return BML_CUDA_ERR_UNAVAILABLE;
        if (out && out_bytes > 0u) {
            memset(out, 0, out_bytes);
        }
        return BML_CUDA_OK;
    }
    if (!a || !b || !out) return BML_CUDA_ERR_INVALID_ARGS;

    uint64_t a_bytes64 = 0ULL, b_bytes64 = 0ULL;
    size_t a_bytes = 0u, b_bytes = 0u, ptx_len = 0u;
    if (mul_u64_overflow(a_len, elem_bytes, &a_bytes64)
        || mul_u64_overflow(b_len, elem_bytes, &b_bytes64)
        || !u64_to_size_checked(a_bytes64, &a_bytes)
        || !u64_to_size_checked(b_bytes64, &b_bytes)
        || !u64_to_size_checked(ptx_len64, &ptx_len)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }

    uint64_t gx = 1ULL + (n - 1ULL) / tile_n;
    uint64_t gy = 1ULL + (m - 1ULL) / tile_m;
    if (gx == 0ULL || gy == 0ULL || gx > 2147483647ULL || gy > 65535ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }

    pthread_mutex_lock(&g_stateless_mutex);
    pthread_mutex_lock(&g_cuda_mutex);
    CUfunction func = NULL;
    int32_t prep = ensure_ctx_and_function_locked(lib_path, ptx, ptx_len, kernel_name, &func);
    if (prep == BML_CUDA_OK) prep = ensure_stateless_stream_locked();
    CUstream st = g_default_driver.stateless_stream;
    fn_cuMemAlloc_t fn_alloc = g_default_driver.cuMemAlloc;
    fn_cuMemFree_t fn_free = g_default_driver.cuMemFree;
    fn_cuMemcpyHtoDAsync_t fn_h2d_async = g_default_driver.cuMemcpyHtoDAsync;
    fn_cuMemcpyHtoD_t fn_h2d = g_default_driver.cuMemcpyHtoD;
    fn_cuMemcpyDtoHAsync_t fn_d2h_async = g_default_driver.cuMemcpyDtoHAsync;
    fn_cuMemcpyDtoH_t fn_d2h = g_default_driver.cuMemcpyDtoH;
    fn_cuLaunchKernel_t fn_launch = g_default_driver.cuLaunchKernel;
    fn_cuStreamSynchronize_t fn_st_sync = g_default_driver.cuStreamSynchronize;
    fn_cuCtxSynchronize_t fn_ctx_sync = g_default_driver.cuCtxSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);

    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_a, &g_default_driver.scratch_a_cap, a_bytes);
    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_b, &g_default_driver.scratch_b_cap, b_bytes);
    if (prep == BML_CUDA_OK) prep = ensure_scratch_bound(fn_alloc, fn_free, &g_default_driver.scratch_out, &g_default_driver.scratch_out_cap, out_bytes);
    if (prep != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_stateless_mutex);
        return prep;
    }

    CUdeviceptr d_a = g_default_driver.scratch_a;
    CUdeviceptr d_b = g_default_driver.scratch_b;
    CUdeviceptr d_out = g_default_driver.scratch_out;

    CUresult rc = copy_htod_fast_fns(fn_h2d_async, fn_h2d, d_a, a, a_bytes, st);
    if (rc == 0) {
        rc = copy_htod_fast_fns(fn_h2d_async, fn_h2d, d_b, b, b_bytes, st);
    }
    if (rc == 0) {
        void *params[6] = { &d_a, &d_b, &d_out, &m, &k, &n };
        rc = fn_launch(
            func,
            (unsigned int)gx, (unsigned int)gy, 1u,
            16u, 16u, 1u,
            0u,
            st,
            params,
            NULL
        );
    }
    if (rc == 0) {
        rc = copy_dtoh_fast_fns(fn_d2h_async, fn_d2h, out, d_out, out_bytes, st);
    }
    if (rc == 0) {
        rc = sync_stream_fast_fns(fn_st_sync, fn_ctx_sync, st);
    }
    pthread_mutex_unlock(&g_stateless_mutex);
    return driver_err_code(rc);
}

// Must be called with g_cuda_mutex held and ctx bound.
static int32_t alloc_phys_func_slot_locked(uint32_t *out_slot) {
    for (uint32_t i = 0; i < g_default_driver.func_slots_cap; i++) {
        if (!g_default_driver.func_slots[i].used) {
            *out_slot = i;
            return BML_CUDA_OK;
        }
    }
    uint32_t old_cap = g_default_driver.func_slots_cap;
    if (old_cap >= BML_FUNC_SLOT_MAX_CAP) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint32_t next_cap = old_cap == 0u ? BML_FUNC_SLOT_INIT_CAP : old_cap * 2u;
    if (next_cap > BML_FUNC_SLOT_MAX_CAP) {
        next_cap = BML_FUNC_SLOT_MAX_CAP;
    }
    BmlFuncSlotEntry *next_arr = (BmlFuncSlotEntry *)realloc(
        g_default_driver.func_slots,
        (size_t)next_cap * sizeof(BmlFuncSlotEntry)
    );
    if (!next_arr) {
        return BML_CUDA_ERR_DRIVER_BASE - 2;
    }
    memset(next_arr + old_cap, 0, (size_t)(next_cap - old_cap) * sizeof(BmlFuncSlotEntry));
    g_default_driver.func_slots = next_arr;
    g_default_driver.func_slots_cap = next_cap;
    *out_slot = old_cap;
    return BML_CUDA_OK;
}

// Must be called with g_cuda_mutex held and ctx bound.
static void release_func_slot_locked(uint32_t slot) {
    if (slot >= g_default_driver.func_slots_cap || !g_default_driver.func_slots) return;
    BmlFuncSlotEntry *fe = &g_default_driver.func_slots[slot];
    if (!fe->used) return;
    int mi = fe->mod_idx;
    fe->used = 0;
    fe->mod_idx = -1;
    fe->func = NULL;
    if (mi >= 0 && mi < BML_MOD_CACHE_CAP) {
        BmlModCacheEntry *me = &g_default_driver.mods[mi];
        if (me->used && me->refcount > 0u) {
            me->refcount -= 1u;
            if (me->refcount == 0u) {
                (void)g_default_driver.cuModuleUnload(me->module);
                me->module = NULL;
                me->key_lo = 0u;
                me->key_hi = 0u;
                me->used = 0;
            }
        }
    }
}

#endif // BML_CUDA_POSIX

// ---------------------------------------------------------------------------
// Probe & stateless C ABI exports (all slice lengths use 64-bit uint64_t)
// ---------------------------------------------------------------------------

int32_t bml_cuda_probe(
    const char *lib_path,
    uint8_t *name_out,
    uint64_t name_cap64,
    uint64_t *mem_out,
    int32_t *ver_out
) {
    if (mem_out) *mem_out = 0;
    if (ver_out) *ver_out = 0;
#if BML_CUDA_POSIX
    size_t name_cap = name_cap64 > (uint64_t)SIZE_MAX ? SIZE_MAX : (size_t)name_cap64;
    if (lib_path && lib_path[0] != '\0') {
        return probe_custom_path(lib_path, name_out, name_cap, mem_out, ver_out);
    }
    pthread_mutex_lock(&g_cuda_mutex);
    if (!ensure_default_probed()) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    size_t nlen = g_default_driver.device_name_len;
    if (name_out && name_cap > 0u) {
        size_t copy_n = nlen < name_cap ? nlen : name_cap;
        memcpy(name_out, g_default_driver.device_name, copy_n);
        nlen = copy_n;
    }
    if (mem_out) *mem_out = g_default_driver.total_mem_bytes;
    if (ver_out) *ver_out = g_default_driver.driver_version;
    pthread_mutex_unlock(&g_cuda_mutex);
    return (int32_t)nlen;
#else
    (void)lib_path; (void)name_out; (void)name_cap64;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_device_caps(
    const char *lib_path,
    int32_t *cc_major_out,
    int32_t *cc_minor_out,
    int32_t *sm_count_out
) {
    if (cc_major_out) *cc_major_out = 0;
    if (cc_minor_out) *cc_minor_out = 0;
    if (sm_count_out) *sm_count_out = 0;
#if BML_CUDA_POSIX
    if (lib_path && lib_path[0] != '\0') {
        if (!verify_custom_lib(lib_path)) return BML_CUDA_ERR_UNAVAILABLE;
    }
    pthread_mutex_lock(&g_cuda_mutex);
    if (!ensure_default_probed()) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    if (cc_major_out) *cc_major_out = g_default_driver.cc_major;
    if (cc_minor_out) *cc_minor_out = g_default_driver.cc_minor;
    if (sm_count_out) *sm_count_out = g_default_driver.sm_count;
    pthread_mutex_unlock(&g_cuda_mutex);
    return BML_CUDA_OK;
#else
    (void)lib_path;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_unary_f64(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len,
    const char *kernel_name,
    const double *x,
    uint64_t x_len,
    double *out,
    uint64_t out_len
) {
    if (x_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_unary_bytes(lib_path, ptx, ptx_len, kernel_name, x, out, out_len, (uint64_t)sizeof(double));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)x; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_unary_f32(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len,
    const char *kernel_name,
    const float *x,
    uint64_t x_len,
    float *out,
    uint64_t out_len
) {
    if (x_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_unary_bytes(lib_path, ptx, ptx_len, kernel_name, x, out, out_len, (uint64_t)sizeof(float));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)x; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_binary_f64(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len,
    const char *kernel_name,
    const double *a,
    uint64_t a_len,
    const double *b,
    uint64_t b_len,
    double *out,
    uint64_t out_len
) {
    if (a_len != out_len || b_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_binary_bytes(lib_path, ptx, ptx_len, kernel_name, a, b, out, out_len, (uint64_t)sizeof(double));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)a; (void)b; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_binary_f32(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len,
    const char *kernel_name,
    const float *a,
    uint64_t a_len,
    const float *b,
    uint64_t b_len,
    float *out,
    uint64_t out_len
) {
    if (a_len != out_len || b_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_binary_bytes(lib_path, ptx, ptx_len, kernel_name, a, b, out, out_len, (uint64_t)sizeof(float));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)a; (void)b; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_matmul_f64(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len,
    const char *kernel_name,
    const double *a,
    uint64_t a_len,
    const double *b,
    uint64_t b_len,
    double *out,
    uint64_t out_len,
    uint64_t m,
    uint64_t k,
    uint64_t n
) {
#if BML_CUDA_POSIX
    return exec_matmul_bytes(lib_path, ptx, ptx_len, kernel_name, a, a_len, b, b_len, out, out_len, m, k, n, (uint64_t)sizeof(double), 32ULL, 32ULL);
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name;
    (void)a; (void)a_len; (void)b; (void)b_len; (void)out; (void)out_len;
    (void)m; (void)k; (void)n;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_matmul_f32(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len,
    const char *kernel_name,
    const float *a,
    uint64_t a_len,
    const float *b,
    uint64_t b_len,
    float *out,
    uint64_t out_len,
    uint64_t m,
    uint64_t k,
    uint64_t n
) {
#if BML_CUDA_POSIX
    return exec_matmul_bytes(lib_path, ptx, ptx_len, kernel_name, a, a_len, b, b_len, out, out_len, m, k, n, (uint64_t)sizeof(float), 128ULL, 128ULL);
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name;
    (void)a; (void)a_len; (void)b; (void)b_len; (void)out; (void)out_len;
    (void)m; (void)k; (void)n;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_matmul_f32_exact(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len,
    const char *kernel_name,
    const float *a,
    uint64_t a_len,
    const float *b,
    uint64_t b_len,
    float *out,
    uint64_t out_len,
    uint64_t m,
    uint64_t k,
    uint64_t n
) {
#if BML_CUDA_POSIX
    return exec_matmul_bytes(lib_path, ptx, ptx_len, kernel_name, a, a_len, b, b_len, out, out_len, m, k, n, (uint64_t)sizeof(float), 32ULL, 32ULL);
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name;
    (void)a; (void)a_len; (void)b; (void)b_len; (void)out; (void)out_len;
    (void)m; (void)k; (void)n;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

// ---------------------------------------------------------------------------
// Resident / stream / event / cache C ABI exports (paired with pkg/gpu)
// ---------------------------------------------------------------------------

int32_t bml_cuda_cache_compile_kernel(
    const char *lib_path,
    const uint8_t *ptx,
    uint64_t ptx_len64,
    const char *kernel_name,
    uint64_t mod_key_lo,
    uint64_t mod_key_hi,
    uint32_t *slot_out
) {
    if (slot_out) *slot_out = BML_INVALID_SLOT;
#if BML_CUDA_POSIX
    size_t ptx_len = 0u;
    if (!slot_out || !ptx || ptx_len64 == 0ULL
        || !u64_to_size_checked(ptx_len64, &ptx_len) || ptx_len == SIZE_MAX
        || !kernel_name || kernel_name[0] == '\0') {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t ctx_rc = ensure_ctx(lib_path);
    if (ctx_rc != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return ctx_rc;
    }

    uint32_t phys_slot = BML_INVALID_SLOT;
    int32_t slot_rc = alloc_phys_func_slot_locked(&phys_slot);
    if (slot_rc != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return slot_rc;
    }

    int mod_idx = -1;
    int free_mod = -1;
    for (int i = 0; i < BML_MOD_CACHE_CAP; i++) {
        if (g_default_driver.mods[i].used) {
            if (g_default_driver.mods[i].key_lo == mod_key_lo
                && g_default_driver.mods[i].key_hi == mod_key_hi) {
                mod_idx = i;
                break;
            }
        } else if (free_mod < 0) {
            free_mod = i;
        }
    }

    if (mod_idx < 0) {
        if (free_mod < 0) {
            pthread_mutex_unlock(&g_cuda_mutex);
            return BML_CUDA_ERR_INVALID_ARGS;
        }
        char *ptx_cstr = (char *)malloc(ptx_len + 1u);
        if (!ptx_cstr) {
            pthread_mutex_unlock(&g_cuda_mutex);
            return BML_CUDA_ERR_DRIVER_BASE - 2;
        }
        memcpy(ptx_cstr, ptx, ptx_len);
        ptx_cstr[ptx_len] = '\0';
        CUmodule mod = NULL;
        CUresult lrc = g_default_driver.cuModuleLoadData(&mod, (const void *)ptx_cstr);
        free(ptx_cstr);
        if (lrc != 0) {
            pthread_mutex_unlock(&g_cuda_mutex);
            return driver_err_code(lrc);
        }
        mod_idx = free_mod;
        g_default_driver.mods[mod_idx].used = 1;
        g_default_driver.mods[mod_idx].key_lo = mod_key_lo;
        g_default_driver.mods[mod_idx].key_hi = mod_key_hi;
        g_default_driver.mods[mod_idx].refcount = 0u;
        g_default_driver.mods[mod_idx].module = mod;
    }

    CUfunction func = NULL;
    CUresult frc = g_default_driver.cuModuleGetFunction(&func, g_default_driver.mods[mod_idx].module, kernel_name);
    if (frc != 0) {
        if (g_default_driver.mods[mod_idx].refcount == 0u) {
            (void)g_default_driver.cuModuleUnload(g_default_driver.mods[mod_idx].module);
            g_default_driver.mods[mod_idx].module = NULL;
            g_default_driver.mods[mod_idx].key_lo = 0u;
            g_default_driver.mods[mod_idx].key_hi = 0u;
            g_default_driver.mods[mod_idx].used = 0;
        }
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(frc);
    }

    g_default_driver.mods[mod_idx].refcount += 1u;
    g_default_driver.func_slots[phys_slot].used = 1;
    g_default_driver.func_slots[phys_slot].mod_idx = mod_idx;
    g_default_driver.func_slots[phys_slot].func = func;
    *slot_out = phys_slot;
    pthread_mutex_unlock(&g_cuda_mutex);
    return BML_CUDA_OK;
#else
    (void)lib_path; (void)ptx; (void)ptx_len64; (void)kernel_name;
    (void)mod_key_lo; (void)mod_key_hi;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_cache_evict_kernel(uint32_t slot) {
#if BML_CUDA_POSIX
    if (slot == BML_INVALID_SLOT) return BML_CUDA_OK;
    pthread_mutex_lock(&g_cuda_mutex);
    if (slot >= g_default_driver.func_slots_cap) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (bind_existing_ctx_locked() == BML_CUDA_OK) {
        release_func_slot_locked(slot);
    }
    pthread_mutex_unlock(&g_cuda_mutex);
    return BML_CUDA_OK;
#else
    (void)slot;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_stream_create(const char *lib_path, uint64_t *stream_out) {
    if (stream_out) *stream_out = 0;
#if BML_CUDA_POSIX
    if (!stream_out) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t ctx_rc = ensure_ctx(lib_path);
    if (ctx_rc != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return ctx_rc;
    }
    fn_cuStreamCreate_t fn_create = g_default_driver.cuStreamCreate;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (!fn_create) {
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    CUstream st = NULL;
    CUresult rc = fn_create(&st, 0u);
    if (rc != 0) return driver_err_code(rc);
    *stream_out = (uint64_t)(uintptr_t)st;
    return BML_CUDA_OK;
#else
    (void)lib_path;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_stream_destroy(uint64_t stream) {
#if BML_CUDA_POSIX
    if (stream == 0) return BML_CUDA_OK;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuStreamDestroy_t fn_destroy = g_default_driver.cuStreamDestroy;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc == BML_CUDA_OK && fn_destroy) {
        (void)fn_destroy((CUstream)(uintptr_t)stream);
    }
    return BML_CUDA_OK;
#else
    (void)stream;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_stream_sync(uint64_t stream) {
#if BML_CUDA_POSIX
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuStreamSynchronize_t fn_st_sync = g_default_driver.cuStreamSynchronize;
    fn_cuCtxSynchronize_t fn_ctx_sync = g_default_driver.cuCtxSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) {
        return crc;
    }
    // Release g_cuda_mutex across blocking stream synchronization so other sessions proceed in parallel.
    CUresult rc = sync_stream_fast_fns(fn_st_sync, fn_ctx_sync, (CUstream)(uintptr_t)stream);
    return driver_err_code(rc);
#else
    (void)stream;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_event_create(const char *lib_path, uint64_t *event_out) {
    if (event_out) *event_out = 0;
#if BML_CUDA_POSIX
    if (!event_out) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t ctx_rc = ensure_ctx(lib_path);
    if (ctx_rc != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return ctx_rc;
    }
    fn_cuEventCreate_t fn_create = g_default_driver.cuEventCreate;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (!fn_create) {
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    CUevent ev = NULL;
    CUresult rc = fn_create(&ev, BML_CU_EVENT_DISABLE_TIMING);
    if (rc != 0) return driver_err_code(rc);
    *event_out = (uint64_t)(uintptr_t)ev;
    return BML_CUDA_OK;
#else
    (void)lib_path;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_event_destroy(uint64_t event) {
#if BML_CUDA_POSIX
    if (event == 0) return BML_CUDA_OK;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuEventDestroy_t fn_destroy = g_default_driver.cuEventDestroy;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc == BML_CUDA_OK && fn_destroy) {
        (void)fn_destroy((CUevent)(uintptr_t)event);
    }
    return BML_CUDA_OK;
#else
    (void)event;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_event_record(uint64_t event, uint64_t stream) {
#if BML_CUDA_POSIX
    if (event == 0) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuEventRecord_t fn_rec = g_default_driver.cuEventRecord;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) return crc;
    if (!fn_rec) return BML_CUDA_ERR_UNAVAILABLE;
    CUresult rc = fn_rec((CUevent)(uintptr_t)event, (CUstream)(uintptr_t)stream);
    return driver_err_code(rc);
#else
    (void)event; (void)stream;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_event_query(uint64_t event, int32_t *done_out) {
    if (done_out) *done_out = 0;
#if BML_CUDA_POSIX
    if (event == 0 || !done_out) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuEventQuery_t fn_q = g_default_driver.cuEventQuery;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) return crc;
    if (!fn_q) return BML_CUDA_ERR_UNAVAILABLE;
    CUresult rc = fn_q((CUevent)(uintptr_t)event);
    if (rc == 0) {
        *done_out = 1;
        return BML_CUDA_OK;
    }
    if (rc == BML_CU_ERROR_NOT_READY) {
        *done_out = 0;
        return BML_CUDA_OK;
    }
    return driver_err_code(rc);
#else
    (void)event;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_event_sync(uint64_t event) {
#if BML_CUDA_POSIX
    if (event == 0) return BML_CUDA_OK;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuEventSynchronize_t fn_sync = g_default_driver.cuEventSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) return crc;
    if (!fn_sync) return BML_CUDA_ERR_UNAVAILABLE;
    // Release g_cuda_mutex across blocking event synchronization.
    CUresult rc = fn_sync((CUevent)(uintptr_t)event);
    return driver_err_code(rc);
#else
    (void)event;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_alloc_device(const char *lib_path, uint64_t nbytes64, uint64_t *dev_ptr_out) {
    if (dev_ptr_out) *dev_ptr_out = 0;
#if BML_CUDA_POSIX
    if (!dev_ptr_out) return BML_CUDA_ERR_INVALID_ARGS;
    if (nbytes64 == 0ULL) {
        if (!verify_custom_lib(lib_path)) return BML_CUDA_ERR_UNAVAILABLE;
        pthread_mutex_lock(&g_cuda_mutex);
        int ok = ensure_default_probed();
        pthread_mutex_unlock(&g_cuda_mutex);
        return ok ? BML_CUDA_OK : BML_CUDA_ERR_UNAVAILABLE;
    }
    size_t nbytes = 0u;
    if (!u64_to_size_checked(nbytes64, &nbytes)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t ctx_rc = ensure_ctx(lib_path);
    fn_cuMemAlloc_t fn_alloc = g_default_driver.cuMemAlloc;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (ctx_rc != BML_CUDA_OK) return ctx_rc;
    CUdeviceptr ptr = 0;
    CUresult rc = fn_alloc(&ptr, nbytes);
    if (rc != 0) return driver_err_code(rc);
    *dev_ptr_out = (uint64_t)ptr;
    return BML_CUDA_OK;
#else
    (void)lib_path; (void)nbytes64;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_free_device(uint64_t dev_ptr) {
#if BML_CUDA_POSIX
    if (dev_ptr == 0) return BML_CUDA_OK;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuMemFree_t fn_free = g_default_driver.cuMemFree;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc == BML_CUDA_OK && fn_free) {
        (void)fn_free((CUdeviceptr)dev_ptr);
    }
    return BML_CUDA_OK;
#else
    (void)dev_ptr;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_memset_zero_async(uint64_t dev_ptr, uint64_t nbytes64, uint64_t stream) {
#if BML_CUDA_POSIX
    if (nbytes64 == 0ULL || dev_ptr == 0ULL) return BML_CUDA_OK;
    size_t nbytes = 0u;
    if (!u64_to_size_checked(nbytes64, &nbytes)) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuMemsetD8Async_t fn_ms = g_default_driver.cuMemsetD8Async;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) return crc;
    if (!fn_ms) return BML_CUDA_ERR_UNAVAILABLE;
    CUresult rc = fn_ms((CUdeviceptr)dev_ptr, 0u, nbytes, (CUstream)(uintptr_t)stream);
    return driver_err_code(rc);
#else
    (void)dev_ptr; (void)nbytes64; (void)stream;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_alloc_pinned(const char *lib_path, uint64_t nbytes64, uint64_t *host_ptr_out) {
    if (host_ptr_out) *host_ptr_out = 0;
#if BML_CUDA_POSIX
    if (!host_ptr_out) return BML_CUDA_ERR_INVALID_ARGS;
    if (nbytes64 == 0ULL) return BML_CUDA_OK;
    size_t nbytes = 0u;
    if (!u64_to_size_checked(nbytes64, &nbytes)) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t ctx_rc = ensure_ctx(lib_path);
    fn_cuMemHostAlloc_t fn_host_alloc = g_default_driver.cuMemHostAlloc;
    fn_cuMemAllocHost_t fn_alloc_host = g_default_driver.cuMemAllocHost;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (ctx_rc != BML_CUDA_OK) return ctx_rc;
    void *ptr = NULL;
    CUresult rc = 0;
    if (fn_host_alloc) {
        rc = fn_host_alloc(&ptr, nbytes, BML_CU_MEMHOSTALLOC_PORTABLE);
    } else if (fn_alloc_host) {
        rc = fn_alloc_host(&ptr, nbytes);
    } else {
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    if (rc != 0) return driver_err_code(rc);
    *host_ptr_out = (uint64_t)(uintptr_t)ptr;
    return BML_CUDA_OK;
#else
    (void)lib_path; (void)nbytes64;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_free_pinned(uint64_t host_ptr) {
#if BML_CUDA_POSIX
    if (host_ptr == 0) return BML_CUDA_OK;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuMemFreeHost_t fn_free = g_default_driver.cuMemFreeHost;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc == BML_CUDA_OK && fn_free) {
        (void)fn_free((void *)(uintptr_t)host_ptr);
    }
    return BML_CUDA_OK;
#else
    (void)host_ptr;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

static int32_t upload_bytes_async(
    uint64_t dev_ptr,
    const void *src,
    uint64_t count,
    uint64_t elem_bytes,
    uint64_t stream,
    uint64_t pinned_ptr,
    uint64_t pinned_cap,
    uint64_t pinned_offset
) {
#if BML_CUDA_POSIX
    uint64_t nbytes64 = 0ULL;
    size_t nbytes = 0u;
    if (mul_u64_overflow(count, elem_bytes, &nbytes64) || !u64_to_size_checked(nbytes64, &nbytes)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (nbytes == 0u) return BML_CUDA_OK;
    if (dev_ptr == 0ULL || !src) return BML_CUDA_ERR_INVALID_ARGS;
    if (pinned_ptr != 0ULL) {
        if (pinned_offset > pinned_cap || nbytes64 > pinned_cap - pinned_offset) {
            return BML_CUDA_ERR_INVALID_ARGS;
        }
    }

    // Verify active CUDA context BEFORE touching pinned_ptr on the host.
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuMemcpyHtoDAsync_t fn_h2d_async = g_default_driver.cuMemcpyHtoDAsync;
    fn_cuMemcpyHtoD_t fn_h2d = g_default_driver.cuMemcpyHtoD;
    fn_cuStreamSynchronize_t fn_st_sync = g_default_driver.cuStreamSynchronize;
    fn_cuCtxSynchronize_t fn_ctx_sync = g_default_driver.cuCtxSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) return crc;

    CUstream st = (CUstream)(uintptr_t)stream;
    if (pinned_ptr != 0ULL) {
        uint8_t *dst_host = (uint8_t *)(uintptr_t)pinned_ptr + (size_t)pinned_offset;
        memcpy(dst_host, src, nbytes);
        CUresult rc = copy_htod_fast_fns(fn_h2d_async, fn_h2d, (CUdeviceptr)dev_ptr, dst_host, nbytes, st);
        return driver_err_code(rc);
    }

    // Payloads > STAGING_MAX_BYTES have no pinned staging slice: drain stream and run synchronous HtoD
    // so borrowed pageable host memory is completely consumed before upload returns.
    CUresult src_sync = sync_stream_fast_fns(fn_st_sync, fn_ctx_sync, st);
    if (src_sync != 0) return driver_err_code(src_sync);
    CUresult rc = fn_h2d((CUdeviceptr)dev_ptr, src, nbytes);
    return driver_err_code(rc);
#else
    (void)dev_ptr; (void)src; (void)count; (void)elem_bytes; (void)stream;
    (void)pinned_ptr; (void)pinned_cap; (void)pinned_offset;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_upload_f64_async(
    uint64_t dev_ptr,
    const double *src,
    uint64_t len,
    uint64_t stream,
    uint64_t pinned_ptr,
    uint64_t pinned_cap,
    uint64_t pinned_offset
) {
    return upload_bytes_async(dev_ptr, src, len, (uint64_t)sizeof(double), stream, pinned_ptr, pinned_cap, pinned_offset);
}

int32_t bml_cuda_upload_f32_async(
    uint64_t dev_ptr,
    const float *src,
    uint64_t len,
    uint64_t stream,
    uint64_t pinned_ptr,
    uint64_t pinned_cap,
    uint64_t pinned_offset
) {
    return upload_bytes_async(dev_ptr, src, len, (uint64_t)sizeof(float), stream, pinned_ptr, pinned_cap, pinned_offset);
}

int32_t bml_cuda_upload_u16_async(
    uint64_t dev_ptr,
    const uint16_t *src,
    uint64_t len,
    uint64_t stream,
    uint64_t pinned_ptr,
    uint64_t pinned_cap,
    uint64_t pinned_offset
) {
    return upload_bytes_async(dev_ptr, src, len, (uint64_t)sizeof(uint16_t), stream, pinned_ptr, pinned_cap, pinned_offset);
}

int32_t bml_cuda_upload_u8_async(
    uint64_t dev_ptr,
    const uint8_t *src,
    uint64_t len,
    uint64_t stream,
    uint64_t pinned_ptr,
    uint64_t pinned_cap,
    uint64_t pinned_offset
) {
    return upload_bytes_async(dev_ptr, src, len, (uint64_t)sizeof(uint8_t), stream, pinned_ptr, pinned_cap, pinned_offset);
}

static int32_t download_bytes_sync(void *dst, uint64_t count, uint64_t elem_bytes, uint64_t dev_ptr, uint64_t stream) {
#if BML_CUDA_POSIX
    uint64_t nbytes64 = 0ULL;
    size_t nbytes = 0u;
    if (mul_u64_overflow(count, elem_bytes, &nbytes64) || !u64_to_size_checked(nbytes64, &nbytes)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (nbytes == 0u) return BML_CUDA_OK;
    if (dev_ptr == 0ULL || !dst) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuMemcpyDtoHAsync_t fn_d2h_async = g_default_driver.cuMemcpyDtoHAsync;
    fn_cuMemcpyDtoH_t fn_d2h = g_default_driver.cuMemcpyDtoH;
    fn_cuStreamSynchronize_t fn_st_sync = g_default_driver.cuStreamSynchronize;
    fn_cuCtxSynchronize_t fn_ctx_sync = g_default_driver.cuCtxSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) return crc;

    CUstream st = (CUstream)(uintptr_t)stream;
    CUresult rc = copy_dtoh_fast_fns(fn_d2h_async, fn_d2h, dst, (CUdeviceptr)dev_ptr, nbytes, st);
    if (rc == 0) {
        rc = sync_stream_fast_fns(fn_st_sync, fn_ctx_sync, st);
    }
    return driver_err_code(rc);
#else
    (void)dst; (void)count; (void)elem_bytes; (void)dev_ptr; (void)stream;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_download_f64_sync(double *dst, uint64_t len, uint64_t dev_ptr, uint64_t stream) {
    return download_bytes_sync(dst, len, (uint64_t)sizeof(double), dev_ptr, stream);
}

int32_t bml_cuda_download_f32_sync(float *dst, uint64_t len, uint64_t dev_ptr, uint64_t stream) {
    return download_bytes_sync(dst, len, (uint64_t)sizeof(float), dev_ptr, stream);
}

int32_t bml_cuda_download_u16_sync(uint16_t *dst, uint64_t len, uint64_t dev_ptr, uint64_t stream) {
    return download_bytes_sync(dst, len, (uint64_t)sizeof(uint16_t), dev_ptr, stream);
}

int32_t bml_cuda_download_u8_sync(uint8_t *dst, uint64_t len, uint64_t dev_ptr, uint64_t stream) {
    return download_bytes_sync(dst, len, (uint64_t)sizeof(uint8_t), dev_ptr, stream);
}

#if BML_CUDA_POSIX
static int32_t get_slot_func_and_launch_fn(uint32_t slot, CUfunction *out_func, fn_cuLaunchKernel_t *out_launch) {
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    if (crc != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return crc;
    }
    if (slot >= g_default_driver.func_slots_cap
        || !g_default_driver.func_slots
        || !g_default_driver.func_slots[slot].used) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    *out_func = g_default_driver.func_slots[slot].func;
    *out_launch = g_default_driver.cuLaunchKernel;
    pthread_mutex_unlock(&g_cuda_mutex);
    return BML_CUDA_OK;
}
#endif

int32_t bml_cuda_launch_unary(uint32_t slot, uint64_t stream, uint64_t d_x, uint64_t d_out, uint64_t count) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[3] = { &px, &po, &count };
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_out; (void)count;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_binary(uint32_t slot, uint64_t stream, uint64_t d_a, uint64_t d_b, uint64_t d_out, uint64_t count) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[4] = { &pa, &pb, &po, &count };
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_out; (void)count;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_row_bias(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_bias,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols
) {
#if BML_CUDA_POSIX
    uint64_t total = 0ULL;
    if (mul_u64_overflow(rows, cols, &total)) return BML_CUDA_ERR_INVALID_ARGS;
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_bias == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr pb = (CUdeviceptr)d_bias;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[5] = { &px, &pb, &po, &rows, &cols };
    uint64_t gx = 1ULL + (cols - 1ULL) / 256ULL;
    if (gx > 65535ULL) gx = 65535ULL;
    uint64_t gy = rows <= 65535ULL ? rows : 65535ULL;
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_bias; (void)d_out; (void)rows; (void)cols;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_matmul(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_out,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    uint32_t tile_m,
    uint32_t tile_n
) {
#if BML_CUDA_POSIX
    uint64_t mk = 0ULL, kn = 0ULL, mn = 0ULL;
    if (mul_u64_overflow(m, k, &mk) || mul_u64_overflow(k, n, &kn) || mul_u64_overflow(m, n, &mn)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0ULL || n == 0ULL || k == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_out == 0ULL || tile_m == 0u || tile_n == 0u) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (n - 1ULL) / (uint64_t)tile_n;
    uint64_t gy = 1ULL + (m - 1ULL) / (uint64_t)tile_m;
    if (gx == 0ULL || gy == 0ULL || gx > 2147483647ULL || gy > 65535ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[6] = { &pa, &pb, &po, &m, &k, &n };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        16u, 16u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_out;
    (void)m; (void)k; (void)n; (void)tile_m; (void)tile_n;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_matmul_bias_relu(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_bias,
    uint64_t d_out,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    uint32_t tile_m,
    uint32_t tile_n
) {
#if BML_CUDA_POSIX
    uint64_t mk = 0ULL, kn = 0ULL, mn = 0ULL;
    if (mul_u64_overflow(m, k, &mk) || mul_u64_overflow(k, n, &kn) || mul_u64_overflow(m, n, &mn)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0ULL || n == 0ULL || k == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_bias == 0ULL || d_out == 0ULL || tile_m == 0u || tile_n == 0u) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (n - 1ULL) / (uint64_t)tile_n;
    uint64_t gy = 1ULL + (m - 1ULL) / (uint64_t)tile_m;
    if (gx == 0ULL || gy == 0ULL || gx > 2147483647ULL || gy > 65535ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr pbi = (CUdeviceptr)d_bias;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[7] = { &pa, &pb, &pbi, &po, &m, &k, &n };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        16u, 16u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_bias; (void)d_out;
    (void)m; (void)k; (void)n; (void)tile_m; (void)tile_n;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_unary_f32_param(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_out,
    uint64_t count,
    float param_f32
) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[4] = { &px, &po, &count, &param_f32 };
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_out; (void)count; (void)param_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_tc_matmul(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_out,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    uint32_t tile_m,
    uint32_t tile_n,
    uint32_t block_threads
) {
#if BML_CUDA_POSIX
    uint64_t mk = 0ULL, kn = 0ULL, mn = 0ULL;
    if (mul_u64_overflow(m, k, &mk) || mul_u64_overflow(k, n, &kn) || mul_u64_overflow(m, n, &mn)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0ULL || n == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_out == 0ULL
        || tile_m == 0u || tile_n == 0u || block_threads == 0u || block_threads > 1024u) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (n - 1ULL) / (uint64_t)tile_n;
    uint64_t gy = 1ULL + (m - 1ULL) / (uint64_t)tile_m;
    if (gx == 0ULL || gy == 0ULL || gx > 2147483647ULL || gy > 65535ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[6] = { &pa, &pb, &po, &m, &k, &n };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        (unsigned int)block_threads, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_out;
    (void)m; (void)k; (void)n; (void)tile_m; (void)tile_n; (void)block_threads;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_tc_matmul_bias_relu(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_bias,
    uint64_t d_out,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    uint32_t tile_m,
    uint32_t tile_n,
    uint32_t block_threads
) {
#if BML_CUDA_POSIX
    uint64_t mk = 0ULL, kn = 0ULL, mn = 0ULL;
    if (mul_u64_overflow(m, k, &mk) || mul_u64_overflow(k, n, &kn) || mul_u64_overflow(m, n, &mn)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0ULL || n == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_bias == 0ULL || d_out == 0ULL
        || tile_m == 0u || tile_n == 0u || block_threads == 0u || block_threads > 1024u) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (n - 1ULL) / (uint64_t)tile_n;
    uint64_t gy = 1ULL + (m - 1ULL) / (uint64_t)tile_m;
    if (gx == 0ULL || gy == 0ULL || gx > 2147483647ULL || gy > 65535ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr pbi = (CUdeviceptr)d_bias;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[7] = { &pa, &pb, &pbi, &po, &m, &k, &n };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        (unsigned int)block_threads, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_bias; (void)d_out;
    (void)m; (void)k; (void)n; (void)tile_m; (void)tile_n; (void)block_threads;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_tc_fp8_matmul(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_out,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    float alpha_f32,
    uint32_t tile_m,
    uint32_t tile_n,
    uint32_t block_threads
) {
#if BML_CUDA_POSIX
    uint64_t mk = 0ULL, kn = 0ULL, mn = 0ULL;
    if (mul_u64_overflow(m, k, &mk) || mul_u64_overflow(k, n, &kn) || mul_u64_overflow(m, n, &mn)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0ULL || n == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_out == 0ULL
        || tile_m == 0u || tile_n == 0u || block_threads == 0u || block_threads > 1024u) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (n - 1ULL) / (uint64_t)tile_n;
    uint64_t gy = 1ULL + (m - 1ULL) / (uint64_t)tile_m;
    if (gx == 0ULL || gy == 0ULL || gx > 2147483647ULL || gy > 65535ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[7] = { &pa, &pb, &po, &m, &k, &n, &alpha_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        (unsigned int)block_threads, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_out;
    (void)m; (void)k; (void)n; (void)alpha_f32; (void)tile_m; (void)tile_n; (void)block_threads;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_tc_fp8_bias_epilogue(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_bias,
    uint64_t d_out,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    float alpha_f32,
    float inv_out_scale_f32,
    uint32_t tile_m,
    uint32_t tile_n,
    uint32_t block_threads
) {
#if BML_CUDA_POSIX
    uint64_t mk = 0ULL, kn = 0ULL, mn = 0ULL;
    if (mul_u64_overflow(m, k, &mk) || mul_u64_overflow(k, n, &kn) || mul_u64_overflow(m, n, &mn)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0ULL || n == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_bias == 0ULL || d_out == 0ULL
        || tile_m == 0u || tile_n == 0u || block_threads == 0u || block_threads > 1024u) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (n - 1ULL) / (uint64_t)tile_n;
    uint64_t gy = 1ULL + (m - 1ULL) / (uint64_t)tile_m;
    if (gx == 0ULL || gy == 0ULL || gx > 2147483647ULL || gy > 65535ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr pbi = (CUdeviceptr)d_bias;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[9] = { &pa, &pb, &pbi, &po, &m, &k, &n, &alpha_f32, &inv_out_scale_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        (unsigned int)block_threads, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_bias; (void)d_out;
    (void)m; (void)k; (void)n; (void)alpha_f32; (void)inv_out_scale_f32;
    (void)tile_m; (void)tile_n; (void)block_threads;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_saxpy_f32(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_y,
    uint64_t d_out,
    uint64_t n,
    float alpha_f32
) {
#if BML_CUDA_POSIX
    if (n == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_y == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (n - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr py = (CUdeviceptr)d_y;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[5] = { &px, &py, &po, &n, &alpha_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_y; (void)d_out; (void)n; (void)alpha_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_row_unary(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    // 1 warp (32 lanes) per row, 256 threads (8 warps) per block -> ceil(rows * 32 / 256).
    uint64_t blocks = 1ULL + (rows - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[4] = { &px, &po, &rows, &cols };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_out; (void)rows; (void)cols;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_row_f32_param(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols,
    float param_f32
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    // 1 warp (32 lanes) per row, 256 threads (8 warps) per block -> ceil(rows * 32 / 256).
    uint64_t blocks = 1ULL + (rows - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[5] = { &px, &po, &rows, &cols, &param_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_out; (void)rows; (void)cols; (void)param_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_copy_dtod_async(
    uint64_t dst_ptr,
    uint64_t src_ptr,
    uint64_t nbytes64,
    uint64_t stream
) {
#if BML_CUDA_POSIX
    if (nbytes64 == 0ULL) return BML_CUDA_OK;
    if (dst_ptr == 0ULL || src_ptr == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    size_t nbytes = 0u;
    if (!u64_to_size_checked(nbytes64, &nbytes)) return BML_CUDA_ERR_INVALID_ARGS;
    pthread_mutex_lock(&g_cuda_mutex);
    int32_t crc = bind_existing_ctx_locked();
    fn_cuMemcpyDtoDAsync_t fn_d2d_async = g_default_driver.cuMemcpyDtoDAsync;
    fn_cuMemcpyDtoD_t fn_d2d = g_default_driver.cuMemcpyDtoD;
    fn_cuStreamSynchronize_t fn_st_sync = g_default_driver.cuStreamSynchronize;
    fn_cuCtxSynchronize_t fn_ctx_sync = g_default_driver.cuCtxSynchronize;
    pthread_mutex_unlock(&g_cuda_mutex);
    if (crc != BML_CUDA_OK) return crc;
    CUstream st = (CUstream)(uintptr_t)stream;
    if (fn_d2d_async && st) {
        CUresult rc = fn_d2d_async((CUdeviceptr)dst_ptr, (CUdeviceptr)src_ptr, nbytes, st);
        return driver_err_code(rc);
    }
    if (fn_d2d) {
        CUresult s_rc = sync_stream_fast_fns(fn_st_sync, fn_ctx_sync, st);
        if (s_rc != 0) return driver_err_code(s_rc);
        CUresult rc = fn_d2d((CUdeviceptr)dst_ptr, (CUdeviceptr)src_ptr, nbytes);
        return driver_err_code(rc);
    }
    return BML_CUDA_ERR_UNAVAILABLE;
#else
    (void)dst_ptr; (void)src_ptr; (void)nbytes64; (void)stream;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_fill_f32(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_out,
    uint64_t count,
    float val_f32
) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[3] = { &po, &count, &val_f32 };
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_out; (void)count; (void)val_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_row_binary(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (rows - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[5] = { &pa, &pb, &po, &rows, &cols };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_out; (void)rows; (void)cols;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_row_binary_f32_param(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols,
    float param_f32
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (rows - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[6] = { &pa, &pb, &po, &rows, &cols, &param_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_out; (void)rows; (void)cols; (void)param_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_layernorm_affine_fwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_gamma,
    uint64_t d_beta,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols,
    float eps_f32
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_gamma == 0ULL || d_beta == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (rows - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr pg = (CUdeviceptr)d_gamma;
    CUdeviceptr pb = (CUdeviceptr)d_beta;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[7] = { &px, &pg, &pb, &po, &rows, &cols, &eps_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_gamma; (void)d_beta; (void)d_out;
    (void)rows; (void)cols; (void)eps_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_layernorm_affine_bwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_gamma,
    uint64_t d_dy,
    uint64_t d_dx,
    uint64_t d_dgamma,
    uint64_t d_dbeta,
    uint64_t rows,
    uint64_t cols,
    float eps_f32
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_gamma == 0ULL || d_dy == 0ULL || d_dx == 0ULL || d_dgamma == 0ULL || d_dbeta == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (rows - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr pg = (CUdeviceptr)d_gamma;
    CUdeviceptr pdy = (CUdeviceptr)d_dy;
    CUdeviceptr pdx = (CUdeviceptr)d_dx;
    CUdeviceptr pdg = (CUdeviceptr)d_dgamma;
    CUdeviceptr pdb = (CUdeviceptr)d_dbeta;
    void *params[9] = { &px, &pg, &pdy, &pdx, &pdg, &pdb, &rows, &cols, &eps_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_gamma; (void)d_dy;
    (void)d_dx; (void)d_dgamma; (void)d_dbeta; (void)rows; (void)cols; (void)eps_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_mse_bwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_pred,
    uint64_t d_target,
    uint64_t d_grad_out,
    uint64_t d_dpred,
    uint64_t d_dtarget,
    uint64_t count
) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_pred == 0ULL || d_target == 0ULL || d_grad_out == 0ULL || d_dpred == 0ULL || d_dtarget == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pp = (CUdeviceptr)d_pred;
    CUdeviceptr pt = (CUdeviceptr)d_target;
    CUdeviceptr pgo = (CUdeviceptr)d_grad_out;
    CUdeviceptr pdp = (CUdeviceptr)d_dpred;
    CUdeviceptr pdt = (CUdeviceptr)d_dtarget;
    void *params[6] = { &pp, &pt, &pgo, &pdp, &pdt, &count };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_pred; (void)d_target;
    (void)d_grad_out; (void)d_dpred; (void)d_dtarget; (void)count;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_ce_bwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_logits,
    uint64_t d_targets,
    uint64_t d_grad_out,
    uint64_t d_dlogits,
    uint64_t d_dtargets,
    uint64_t rows,
    uint64_t cols,
    float ls_f32
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_logits == 0ULL || d_targets == 0ULL || d_grad_out == 0ULL || d_dlogits == 0ULL || d_dtargets == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (rows - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pz = (CUdeviceptr)d_logits;
    CUdeviceptr pt = (CUdeviceptr)d_targets;
    CUdeviceptr pgo = (CUdeviceptr)d_grad_out;
    CUdeviceptr pdz = (CUdeviceptr)d_dlogits;
    CUdeviceptr pdt = (CUdeviceptr)d_dtargets;
    void *params[8] = { &pz, &pt, &pgo, &pdz, &pdt, &rows, &cols, &ls_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_logits; (void)d_targets;
    (void)d_grad_out; (void)d_dlogits; (void)d_dtargets; (void)rows; (void)cols; (void)ls_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_bcast_binary(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols,
    uint64_t a_rs,
    uint64_t a_cs,
    uint64_t b_rs,
    uint64_t b_cs
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t gx = 1ULL + (cols - 1ULL) / 256ULL;
    if (gx > 65535ULL) gx = 65535ULL;
    uint64_t gy = rows <= 65535ULL ? rows : 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[9] = { &pa, &pb, &po, &rows, &cols, &a_rs, &a_cs, &b_rs, &b_cs };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, (unsigned int)gy, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b; (void)d_out;
    (void)rows; (void)cols; (void)a_rs; (void)a_cs; (void)b_rs; (void)b_cs;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_sum_rows(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_out,
    uint64_t rows,
    uint64_t cols
) {
#if BML_CUDA_POSIX
    if (rows == 0ULL || cols == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t gx = 1ULL + (cols - 1ULL) / 32ULL;
    if (gx > 65535ULL) gx = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[4] = { &px, &po, &rows, &cols };
    CUresult rc = fn_launch(
        func,
        (unsigned int)gx, 1u, 1u,
        32u, 8u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_out; (void)rows; (void)cols;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_sgd_step(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_p,
    uint64_t d_g,
    uint64_t d_v,
    uint64_t count,
    float lr_f32,
    float momentum_f32,
    float wd_f32
) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_p == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pp = (CUdeviceptr)d_p;
    CUdeviceptr pg = (CUdeviceptr)d_g;
    CUdeviceptr pv = (CUdeviceptr)d_v;
    void *params[7] = { &pp, &pg, &pv, &count, &lr_f32, &momentum_f32, &wd_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_p; (void)d_g; (void)d_v;
    (void)count; (void)lr_f32; (void)momentum_f32; (void)wd_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_adamw_step(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_p,
    uint64_t d_g,
    uint64_t d_m,
    uint64_t d_v,
    uint64_t count,
    float lr_f32,
    float beta1_f32,
    float beta2_f32,
    float eps_f32,
    float wd_f32,
    float inv_bc1_f32,
    float inv_bc2_f32
) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_p == 0ULL || d_m == 0ULL || d_v == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pp = (CUdeviceptr)d_p;
    CUdeviceptr pg = (CUdeviceptr)d_g;
    CUdeviceptr pm = (CUdeviceptr)d_m;
    CUdeviceptr pv = (CUdeviceptr)d_v;
    void *params[12] = {
        &pp, &pg, &pm, &pv, &count,
        &lr_f32, &beta1_f32, &beta2_f32, &eps_f32, &wd_f32, &inv_bc1_f32, &inv_bc2_f32
    };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_p; (void)d_g; (void)d_m; (void)d_v;
    (void)count; (void)lr_f32; (void)beta1_f32; (void)beta2_f32;
    (void)eps_f32; (void)wd_f32; (void)inv_bc1_f32; (void)inv_bc2_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_im2col_col2im(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t n,
    uint64_t c_in,
    uint64_t h_in,
    uint64_t w_in,
    uint64_t c_in_g,
    uint64_t c_in_off,
    uint64_t kh,
    uint64_t kw,
    uint64_t sh,
    uint64_t sw,
    uint64_t ph,
    uint64_t pw,
    uint64_t dh,
    uint64_t dw,
    uint64_t h_out,
    uint64_t w_out,
    uint64_t total_elems
) {
#if BML_CUDA_POSIX
    if (total_elems == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_b == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (total_elems - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    void *params[18] = {
        &pa, &pb, &n, &c_in, &h_in, &w_in, &c_in_g, &c_in_off,
        &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw, &h_out, &w_out
    };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_b;
    (void)n; (void)c_in; (void)h_in; (void)w_in; (void)c_in_g; (void)c_in_off;
    (void)kh; (void)kw; (void)sh; (void)sw; (void)ph; (void)pw; (void)dh; (void)dw;
    (void)h_out; (void)w_out; (void)total_elems;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_nchw_group_xfer(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_src,
    uint64_t d_bias,
    uint64_t d_dst,
    uint64_t n,
    uint64_t c_out,
    uint64_t c_out_g,
    uint64_t c_out_off,
    uint64_t hw
) {
#if BML_CUDA_POSIX
    uint64_t nhw = 0ULL, total = 0ULL;
    if (mul_u64_overflow(n, hw, &nhw) || mul_u64_overflow(nhw, c_out_g, &total)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (total == 0ULL) return BML_CUDA_OK;
    if (d_src == 0ULL || d_dst == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr ps = (CUdeviceptr)d_src;
    CUdeviceptr pb = (CUdeviceptr)d_bias;
    CUdeviceptr pd = (CUdeviceptr)d_dst;
    void *params[8] = { &ps, &pb, &pd, &n, &c_out, &c_out_g, &c_out_off, &hw };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_src; (void)d_bias; (void)d_dst;
    (void)n; (void)c_out; (void)c_out_g; (void)c_out_off; (void)hw;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_sum_nchw_channel(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_dy,
    uint64_t d_db,
    uint64_t n,
    uint64_t c,
    uint64_t hw
) {
#if BML_CUDA_POSIX
    if (n == 0ULL || c == 0ULL || hw == 0ULL) return BML_CUDA_OK;
    if (d_dy == 0ULL || d_db == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (c - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pdy = (CUdeviceptr)d_dy;
    CUdeviceptr pdb = (CUdeviceptr)d_db;
    void *params[5] = { &pdy, &pdb, &n, &c, &hw };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_dy; (void)d_db; (void)n; (void)c; (void)hw;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_bn2d_train_fwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_gamma,
    uint64_t d_beta,
    uint64_t d_rmean,
    uint64_t d_rvar,
    uint64_t d_out,
    uint64_t d_smean,
    uint64_t d_sinv,
    uint64_t n,
    uint64_t c,
    uint64_t hw,
    float eps_f32,
    float mom_f32
) {
#if BML_CUDA_POSIX
    if (n == 0ULL || c == 0ULL || hw == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_gamma == 0ULL || d_beta == 0ULL || d_out == 0ULL || d_smean == 0ULL || d_sinv == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (c - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr pg = (CUdeviceptr)d_gamma;
    CUdeviceptr pb = (CUdeviceptr)d_beta;
    CUdeviceptr prm = (CUdeviceptr)d_rmean;
    CUdeviceptr prv = (CUdeviceptr)d_rvar;
    CUdeviceptr po = (CUdeviceptr)d_out;
    CUdeviceptr psm = (CUdeviceptr)d_smean;
    CUdeviceptr psi = (CUdeviceptr)d_sinv;
    void *params[13] = { &px, &pg, &pb, &prm, &prv, &po, &psm, &psi, &n, &c, &hw, &eps_f32, &mom_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_gamma; (void)d_beta;
    (void)d_rmean; (void)d_rvar; (void)d_out; (void)d_smean; (void)d_sinv;
    (void)n; (void)c; (void)hw; (void)eps_f32; (void)mom_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_bn2d_train_bwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_gamma,
    uint64_t d_dy,
    uint64_t d_smean,
    uint64_t d_sinv,
    uint64_t d_dx,
    uint64_t d_dgamma,
    uint64_t d_dbeta,
    uint64_t n,
    uint64_t c,
    uint64_t hw
) {
#if BML_CUDA_POSIX
    if (n == 0ULL || c == 0ULL || hw == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_gamma == 0ULL || d_dy == 0ULL || d_smean == 0ULL
        || d_sinv == 0ULL || d_dx == 0ULL || d_dgamma == 0ULL || d_dbeta == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (c - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr pg = (CUdeviceptr)d_gamma;
    CUdeviceptr pdy = (CUdeviceptr)d_dy;
    CUdeviceptr psm = (CUdeviceptr)d_smean;
    CUdeviceptr psi = (CUdeviceptr)d_sinv;
    CUdeviceptr pdx = (CUdeviceptr)d_dx;
    CUdeviceptr pdg = (CUdeviceptr)d_dgamma;
    CUdeviceptr pdb = (CUdeviceptr)d_dbeta;
    void *params[11] = { &px, &pg, &pdy, &psm, &psi, &pdx, &pdg, &pdb, &n, &c, &hw };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_gamma; (void)d_dy;
    (void)d_smean; (void)d_sinv; (void)d_dx; (void)d_dgamma; (void)d_dbeta;
    (void)n; (void)c; (void)hw;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_bn2d_infer_fwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_gamma,
    uint64_t d_beta,
    uint64_t d_rmean,
    uint64_t d_rvar,
    uint64_t d_out,
    uint64_t n,
    uint64_t c,
    uint64_t hw,
    float eps_f32
) {
#if BML_CUDA_POSIX
    uint64_t nc = 0ULL, total = 0ULL;
    if (mul_u64_overflow(n, c, &nc) || mul_u64_overflow(nc, hw, &total)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (total == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_gamma == 0ULL || d_beta == 0ULL || d_rmean == 0ULL || d_rvar == 0ULL || d_out == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr pg = (CUdeviceptr)d_gamma;
    CUdeviceptr pb = (CUdeviceptr)d_beta;
    CUdeviceptr prm = (CUdeviceptr)d_rmean;
    CUdeviceptr prv = (CUdeviceptr)d_rvar;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[10] = { &px, &pg, &pb, &prm, &prv, &po, &n, &c, &hw, &eps_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_gamma; (void)d_beta;
    (void)d_rmean; (void)d_rvar; (void)d_out; (void)n; (void)c; (void)hw; (void)eps_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_bn2d_infer_bwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_gamma,
    uint64_t d_rmean,
    uint64_t d_rvar,
    uint64_t d_dy,
    uint64_t d_dx,
    uint64_t d_dgamma,
    uint64_t d_dbeta,
    uint64_t n,
    uint64_t c,
    uint64_t hw,
    float eps_f32
) {
#if BML_CUDA_POSIX
    if (n == 0ULL || c == 0ULL || hw == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_gamma == 0ULL || d_rmean == 0ULL || d_rvar == 0ULL
        || d_dy == 0ULL || d_dx == 0ULL || d_dgamma == 0ULL || d_dbeta == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (c - 1ULL) / 8ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr pg = (CUdeviceptr)d_gamma;
    CUdeviceptr prm = (CUdeviceptr)d_rmean;
    CUdeviceptr prv = (CUdeviceptr)d_rvar;
    CUdeviceptr pdy = (CUdeviceptr)d_dy;
    CUdeviceptr pdx = (CUdeviceptr)d_dx;
    CUdeviceptr pdg = (CUdeviceptr)d_dgamma;
    CUdeviceptr pdb = (CUdeviceptr)d_dbeta;
    void *params[12] = { &px, &pg, &prm, &prv, &pdy, &pdx, &pdg, &pdb, &n, &c, &hw, &eps_f32 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_gamma; (void)d_rmean; (void)d_rvar;
    (void)d_dy; (void)d_dx; (void)d_dgamma; (void)d_dbeta; (void)n; (void)c; (void)hw; (void)eps_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_max_pool2d_fwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_out,
    uint64_t d_argmax,
    uint64_t n,
    uint64_t c,
    uint64_t h_in,
    uint64_t w_in,
    uint64_t kh,
    uint64_t kw,
    uint64_t sh,
    uint64_t sw,
    uint64_t ph,
    uint64_t pw,
    uint64_t h_out,
    uint64_t w_out
) {
#if BML_CUDA_POSIX
    uint64_t nc = 0ULL, hw = 0ULL, total = 0ULL;
    if (mul_u64_overflow(n, c, &nc) || mul_u64_overflow(h_out, w_out, &hw) || mul_u64_overflow(nc, hw, &total)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (total == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_out == 0ULL || d_argmax == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr po = (CUdeviceptr)d_out;
    CUdeviceptr pa = (CUdeviceptr)d_argmax;
    void *params[15] = { &px, &po, &pa, &n, &c, &h_in, &w_in, &kh, &kw, &sh, &sw, &ph, &pw, &h_out, &w_out };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_out; (void)d_argmax;
    (void)n; (void)c; (void)h_in; (void)w_in; (void)kh; (void)kw;
    (void)sh; (void)sw; (void)ph; (void)pw; (void)h_out; (void)w_out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_max_pool2d_bwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_dy,
    uint64_t d_argmax,
    uint64_t d_dx,
    uint64_t n,
    uint64_t c,
    uint64_t h_in,
    uint64_t w_in,
    uint64_t h_out,
    uint64_t w_out
) {
#if BML_CUDA_POSIX
    uint64_t nc = 0ULL, hw = 0ULL, total = 0ULL;
    if (mul_u64_overflow(n, c, &nc) || mul_u64_overflow(h_out, w_out, &hw) || mul_u64_overflow(nc, hw, &total)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (total == 0ULL) return BML_CUDA_OK;
    if (d_dy == 0ULL || d_argmax == 0ULL || d_dx == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pdy = (CUdeviceptr)d_dy;
    CUdeviceptr pa = (CUdeviceptr)d_argmax;
    CUdeviceptr pdx = (CUdeviceptr)d_dx;
    void *params[9] = { &pdy, &pa, &pdx, &n, &c, &h_in, &w_in, &h_out, &w_out };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_dy; (void)d_argmax; (void)d_dx;
    (void)n; (void)c; (void)h_in; (void)w_in; (void)h_out; (void)w_out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_embedding(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_idx,
    uint64_t d_b,
    uint64_t num,
    uint64_t vocab,
    uint64_t dim
) {
#if BML_CUDA_POSIX
    uint64_t total = 0ULL;
    if (mul_u64_overflow(num, dim, &total)) return BML_CUDA_ERR_INVALID_ARGS;
    if (total == 0ULL) return BML_CUDA_OK;
    if (d_a == 0ULL || d_idx == 0ULL || d_b == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr pa = (CUdeviceptr)d_a;
    CUdeviceptr pi = (CUdeviceptr)d_idx;
    CUdeviceptr pb = (CUdeviceptr)d_b;
    void *params[6] = { &pa, &pi, &pb, &num, &vocab, &dim };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_a; (void)d_idx; (void)d_b;
    (void)num; (void)vocab; (void)dim;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_philox_dropout(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_x,
    uint64_t d_out,
    uint64_t count,
    uint64_t seed,
    uint64_t offset,
    float keep_prob,
    float inv_keep
) {
#if BML_CUDA_POSIX
    if (count == 0ULL) return BML_CUDA_OK;
    if (d_x == 0ULL || d_out == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (count - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr px = (CUdeviceptr)d_x;
    CUdeviceptr po = (CUdeviceptr)d_out;
    void *params[7] = { &px, &po, &count, &seed, &offset, &keep_prob, &inv_keep };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_x; (void)d_out;
    (void)count; (void)seed; (void)offset; (void)keep_prob; (void)inv_keep;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_sdpa_fwd_tiled(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_q,
    uint64_t d_k,
    uint64_t d_v,
    uint64_t d_o,
    uint64_t d_lse,
    uint64_t bh,
    uint64_t s_q,
    uint64_t s_k,
    uint64_t d_k_dim,
    uint64_t d_v_dim,
    uint64_t causal,
    float scale_f32,
    uint64_t tile_q
) {
#if BML_CUDA_POSIX
    if (tile_q == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    if (bh == 0ULL || s_q == 0ULL || s_k == 0ULL || d_k_dim == 0ULL || d_v_dim == 0ULL) return BML_CUDA_OK;
    if (d_q == 0ULL || d_k == 0ULL || d_v == 0ULL || d_o == 0ULL || d_lse == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (s_q - 1ULL) / tile_q;
    if (gx > 2147483647ULL) return BML_CUDA_ERR_INVALID_ARGS;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    uint64_t q_step_bytes = s_q * d_k_dim * sizeof(float);
    uint64_t k_step_bytes = s_k * d_k_dim * sizeof(float);
    uint64_t v_step_bytes = s_k * d_v_dim * sizeof(float);
    uint64_t o_step_bytes = s_q * d_v_dim * sizeof(float);
    uint64_t l_step_bytes = s_q * sizeof(float);
    uint64_t done = 0ULL;
    while (done < bh) {
        uint64_t rem = bh - done;
        uint64_t chunk = rem > 65535ULL ? 65535ULL : rem;
        CUdeviceptr pq = (CUdeviceptr)(d_q + done * q_step_bytes);
        CUdeviceptr pk = (CUdeviceptr)(d_k + done * k_step_bytes);
        CUdeviceptr pv = (CUdeviceptr)(d_v + done * v_step_bytes);
        CUdeviceptr po = (CUdeviceptr)(d_o + done * o_step_bytes);
        CUdeviceptr pl = (CUdeviceptr)(d_lse + done * l_step_bytes);
        uint64_t bh_arg = chunk;
        void *params[12] = { &pq, &pk, &pv, &po, &pl, &bh_arg, &s_q, &s_k, &d_k_dim, &d_v_dim, &causal, &scale_f32 };
        CUresult rc = fn_launch(
            func,
            (unsigned int)gx, (unsigned int)chunk, 1u,
            128u, 1u, 1u,
            0u,
            (CUstream)(uintptr_t)stream,
            params,
            NULL
        );
        if (rc != 0) return driver_err_code(rc);
        done += chunk;
    }
    return BML_CUDA_OK;
#else
    (void)slot; (void)stream; (void)d_q; (void)d_k; (void)d_v; (void)d_o; (void)d_lse;
    (void)bh; (void)s_q; (void)s_k; (void)d_k_dim; (void)d_v_dim; (void)causal; (void)scale_f32; (void)tile_q;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_sdpa_fwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_q,
    uint64_t d_k,
    uint64_t d_v,
    uint64_t d_o,
    uint64_t d_lse,
    uint64_t bh,
    uint64_t s_q,
    uint64_t s_k,
    uint64_t d_k_dim,
    uint64_t d_v_dim,
    uint64_t causal,
    float scale_f32
) {
    uint64_t tile_q = (causal >> 32) != 0ULL ? (causal >> 32) : 4ULL;
    uint64_t causal_flag = causal & 1ULL;
    return bml_cuda_launch_sdpa_fwd_tiled(
        slot, stream, d_q, d_k, d_v, d_o, d_lse,
        bh, s_q, s_k, d_k_dim, d_v_dim, causal_flag, scale_f32, tile_q
    );
}

int32_t bml_cuda_launch_sdpa_bwd(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_q,
    uint64_t d_k,
    uint64_t d_v,
    uint64_t d_do,
    uint64_t d_lse,
    uint64_t d_delta,
    uint64_t d_dq,
    uint64_t d_dk,
    uint64_t d_dv,
    uint64_t bh,
    uint64_t s_q,
    uint64_t s_k,
    uint64_t d_k_dim,
    uint64_t d_v_dim,
    uint64_t causal,
    float scale_f32
) {
#if BML_CUDA_POSIX
    if (bh == 0ULL || s_q == 0ULL || s_k == 0ULL || d_k_dim == 0ULL || d_v_dim == 0ULL) return BML_CUDA_OK;
    if (d_q == 0ULL || d_k == 0ULL || d_v == 0ULL || d_do == 0ULL || d_lse == 0ULL
        || d_delta == 0ULL || d_dq == 0ULL || d_dk == 0ULL || d_dv == 0ULL) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t gx = 1ULL + (s_q - 1ULL) / 4ULL;
    if (gx > 2147483647ULL) return BML_CUDA_ERR_INVALID_ARGS;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    uint64_t q_step_bytes = s_q * d_k_dim * sizeof(float);
    uint64_t k_step_bytes = s_k * d_k_dim * sizeof(float);
    uint64_t v_step_bytes = s_k * d_v_dim * sizeof(float);
    uint64_t o_step_bytes = s_q * d_v_dim * sizeof(float);
    uint64_t l_step_bytes = s_q * sizeof(float);
    uint64_t done = 0ULL;
    while (done < bh) {
        uint64_t rem = bh - done;
        uint64_t chunk = rem > 65535ULL ? 65535ULL : rem;
        CUdeviceptr pq = (CUdeviceptr)(d_q + done * q_step_bytes);
        CUdeviceptr pk = (CUdeviceptr)(d_k + done * k_step_bytes);
        CUdeviceptr pv = (CUdeviceptr)(d_v + done * v_step_bytes);
        CUdeviceptr pdo = (CUdeviceptr)(d_do + done * o_step_bytes);
        CUdeviceptr pl = (CUdeviceptr)(d_lse + done * l_step_bytes);
        CUdeviceptr pdl = (CUdeviceptr)(d_delta + done * l_step_bytes);
        CUdeviceptr pdq = (CUdeviceptr)(d_dq + done * q_step_bytes);
        CUdeviceptr pdk = (CUdeviceptr)(d_dk + done * k_step_bytes);
        CUdeviceptr pdv = (CUdeviceptr)(d_dv + done * v_step_bytes);
        uint64_t bh_arg = chunk;
        void *params[16] = {
            &pq, &pk, &pv, &pdo, &pl, &pdl, &pdq, &pdk, &pdv,
            &bh_arg, &s_q, &s_k, &d_k_dim, &d_v_dim, &causal, &scale_f32
        };
        CUresult rc = fn_launch(
            func,
            (unsigned int)gx, (unsigned int)chunk, 1u,
            128u, 1u, 1u,
            0u,
            (CUstream)(uintptr_t)stream,
            params,
            NULL
        );
        if (rc != 0) return driver_err_code(rc);
        done += chunk;
    }
    return BML_CUDA_OK;
#else
    (void)slot; (void)stream; (void)d_q; (void)d_k; (void)d_v; (void)d_do;
    (void)d_lse; (void)d_delta; (void)d_dq; (void)d_dk; (void)d_dv;
    (void)bh; (void)s_q; (void)s_k; (void)d_k_dim; (void)d_v_dim; (void)causal; (void)scale_f32;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_permute_0213(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_src,
    uint64_t d_dst,
    uint64_t d0,
    uint64_t d1,
    uint64_t d2,
    uint64_t d3
) {
#if BML_CUDA_POSIX
    uint64_t p01 = 0ULL, p23 = 0ULL, total = 0ULL;
    if (mul_u64_overflow(d0, d1, &p01) || mul_u64_overflow(d2, d3, &p23) || mul_u64_overflow(p01, p23, &total)) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (total == 0ULL) return BML_CUDA_OK;
    if (d_src == 0ULL || d_dst == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr psrc = (CUdeviceptr)d_src;
    CUdeviceptr pdst = (CUdeviceptr)d_dst;
    void *params[6] = { &psrc, &pdst, &d0, &d1, &d2, &d3 };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_src; (void)d_dst;
    (void)d0; (void)d1; (void)d2; (void)d3;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_launch_submatrix_cols(
    uint32_t slot,
    uint64_t stream,
    uint64_t d_src,
    uint64_t d_dst,
    uint64_t rows,
    uint64_t src_cols,
    uint64_t src_off,
    uint64_t dst_cols,
    uint64_t dst_off,
    uint64_t copy_cols
) {
#if BML_CUDA_POSIX
    uint64_t total = 0ULL;
    if (mul_u64_overflow(rows, copy_cols, &total)) return BML_CUDA_ERR_INVALID_ARGS;
    if (total == 0ULL) return BML_CUDA_OK;
    if (d_src == 0ULL || d_dst == 0ULL) return BML_CUDA_ERR_INVALID_ARGS;
    if (src_off > src_cols || copy_cols > src_cols - src_off
        || dst_off > dst_cols || copy_cols > dst_cols - dst_off) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
    if (blocks > 65535ULL) blocks = 65535ULL;
    CUfunction func = NULL;
    fn_cuLaunchKernel_t fn_launch = NULL;
    int32_t frc = get_slot_func_and_launch_fn(slot, &func, &fn_launch);
    if (frc != BML_CUDA_OK) return frc;
    CUdeviceptr psrc = (CUdeviceptr)d_src;
    CUdeviceptr pdst = (CUdeviceptr)d_dst;
    void *params[8] = { &psrc, &pdst, &rows, &src_cols, &src_off, &dst_cols, &dst_off, &copy_cols };
    CUresult rc = fn_launch(
        func,
        (unsigned int)blocks, 1u, 1u,
        256u, 1u, 1u,
        0u,
        (CUstream)(uintptr_t)stream,
        params,
        NULL
    );
    return driver_err_code(rc);
#else
    (void)slot; (void)stream; (void)d_src; (void)d_dst;
    (void)rows; (void)src_cols; (void)src_off; (void)dst_cols; (void)dst_off; (void)copy_cols;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}
