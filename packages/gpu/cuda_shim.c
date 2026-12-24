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

#if BML_CUDA_POSIX

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit_t)(unsigned int);
typedef CUresult (*fn_cuDriverGetVersion_t)(int *);
typedef CUresult (*fn_cuDeviceGetCount_t)(int *);
typedef CUresult (*fn_cuDeviceGet_t)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName_t)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem_t)(size_t *, CUdevice);
typedef CUresult (*fn_cuCtxCreate_t)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent_t)(CUcontext);
typedef CUresult (*fn_cuCtxDestroy_t)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize_t)(void);
typedef CUresult (*fn_cuMemAlloc_t)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_t)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_t)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_t)(void *, CUdeviceptr, size_t);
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
    void *lib;
    fn_cuInit_t cuInit;
    fn_cuDriverGetVersion_t cuDriverGetVersion;
    fn_cuDeviceGetCount_t cuDeviceGetCount;
    fn_cuDeviceGet_t cuDeviceGet;
    fn_cuDeviceGetName_t cuDeviceGetName;
    fn_cuDeviceTotalMem_t cuDeviceTotalMem;
    fn_cuCtxCreate_t cuCtxCreate;
    fn_cuCtxSetCurrent_t cuCtxSetCurrent;
    fn_cuCtxDestroy_t cuCtxDestroy;
    fn_cuCtxSynchronize_t cuCtxSynchronize;
    fn_cuMemAlloc_t cuMemAlloc;
    fn_cuMemFree_t cuMemFree;
    fn_cuMemcpyHtoD_t cuMemcpyHtoD;
    fn_cuMemcpyDtoH_t cuMemcpyDtoH;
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

    int has_ctx;
    CUcontext ctx;

    int has_module;
    CUmodule module;
    char *module_ptx_copy;
    size_t module_ptx_len;
} BmlCudaDriver;

static pthread_mutex_t g_cuda_mutex = PTHREAD_MUTEX_INITIALIZER;
static BmlCudaDriver g_default_driver;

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
    if (!BML_RESOLVE(drv, cuCtxCreate, "cuCtxCreate_v2")) return 0;
    // cuCtxSetCurrent is standard since CUDA 4.0; optional fallback if absent.
    (void)BML_RESOLVE(drv, cuCtxSetCurrent, "cuCtxSetCurrent");
    if (!BML_RESOLVE(drv, cuCtxDestroy, "cuCtxDestroy_v2")) return 0;
    if (!BML_RESOLVE(drv, cuCtxSynchronize, "cuCtxSynchronize")) return 0;
    if (!BML_RESOLVE(drv, cuMemAlloc, "cuMemAlloc_v2")) return 0;
    if (!BML_RESOLVE(drv, cuMemFree, "cuMemFree_v2")) return 0;
    if (!BML_RESOLVE(drv, cuMemcpyHtoD, "cuMemcpyHtoD_v2")) return 0;
    if (!BML_RESOLVE(drv, cuMemcpyDtoH, "cuMemcpyDtoH_v2")) return 0;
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

// Probe an explicit override path without mutating g_default_driver.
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

    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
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

    g_default_driver.device = dev;
    g_default_driver.device_name_len = strlen(g_default_driver.device_name);
    g_default_driver.total_mem_bytes = (uint64_t)mem;
    g_default_driver.driver_version = (int32_t)ver;
    g_default_driver.available = 1;
    return 1;
}

// Must be called with g_cuda_mutex held.
static int32_t ensure_ctx_and_function(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    CUfunction *out_func
) {
    if (!ptx || ptx_len == 0 || !kernel_name || kernel_name[0] == '\0' || !out_func) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    // Non-empty override library path: verify dlopen first so missing-library tests fail cleanly.
    if (lib_path && lib_path[0] != '\0') {
        void *custom = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
        if (!custom) {
            return BML_CUDA_ERR_UNAVAILABLE;
        }
        dlclose(custom);
    }
    if (!ensure_default_probed()) {
        return BML_CUDA_ERR_UNAVAILABLE;
    }

    CUresult rc = 0;
    if (!g_default_driver.has_ctx) {
        CUcontext ctx = NULL;
        rc = g_default_driver.cuCtxCreate(&ctx, 0u, g_default_driver.device);
        if (rc != 0) {
            return driver_err_code(rc);
        }
        g_default_driver.ctx = ctx;
        g_default_driver.has_ctx = 1;
    } else if (g_default_driver.cuCtxSetCurrent) {
        rc = g_default_driver.cuCtxSetCurrent(g_default_driver.ctx);
        if (rc != 0) {
            return driver_err_code(rc);
        }
    }

    int same_ptx = g_default_driver.has_module
        && g_default_driver.module_ptx_copy != NULL
        && g_default_driver.module_ptx_len == ptx_len
        && memcmp(g_default_driver.module_ptx_copy, ptx, ptx_len) == 0;

    if (!same_ptx) {
        if (g_default_driver.has_module) {
            (void)g_default_driver.cuModuleUnload(g_default_driver.module);
            g_default_driver.module = NULL;
            g_default_driver.has_module = 0;
        }
        if (g_default_driver.module_ptx_copy) {
            free(g_default_driver.module_ptx_copy);
            g_default_driver.module_ptx_copy = NULL;
            g_default_driver.module_ptx_len = 0;
        }
        char *ptx_cstr = (char *)malloc(ptx_len + 1u);
        if (!ptx_cstr) {
            return BML_CUDA_ERR_DRIVER_BASE - 2;
        }
        memcpy(ptx_cstr, ptx, ptx_len);
        ptx_cstr[ptx_len] = '\0';

        CUmodule mod = NULL;
        rc = g_default_driver.cuModuleLoadData(&mod, (const void *)ptx_cstr);
        if (rc != 0) {
            free(ptx_cstr);
            return driver_err_code(rc);
        }
        g_default_driver.module = mod;
        g_default_driver.has_module = 1;
        g_default_driver.module_ptx_copy = ptx_cstr;
        g_default_driver.module_ptx_len = ptx_len;
    }

    CUfunction func = NULL;
    rc = g_default_driver.cuModuleGetFunction(&func, g_default_driver.module, kernel_name);
    if (rc != 0) {
        return driver_err_code(rc);
    }
    *out_func = func;
    return BML_CUDA_OK;
}

static int32_t exec_unary_bytes(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const void *x,
    void *out,
    size_t count,
    size_t elem_bytes
) {
    if (count == 0) {
        if (lib_path && lib_path[0] != '\0') {
            void *custom = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
            if (!custom) return BML_CUDA_ERR_UNAVAILABLE;
            dlclose(custom);
        }
        pthread_mutex_lock(&g_cuda_mutex);
        int ok = ensure_default_probed();
        pthread_mutex_unlock(&g_cuda_mutex);
        return ok ? BML_CUDA_OK : BML_CUDA_ERR_UNAVAILABLE;
    }
    if (!x || !out) return BML_CUDA_ERR_INVALID_ARGS;

    pthread_mutex_lock(&g_cuda_mutex);
    CUfunction func = NULL;
    int32_t prep = ensure_ctx_and_function(lib_path, ptx, ptx_len, kernel_name, &func);
    if (prep != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return prep;
    }

    size_t nbytes = count * elem_bytes;
    CUdeviceptr d_x = 0;
    CUdeviceptr d_out = 0;
    CUresult rc = g_default_driver.cuMemAlloc(&d_x, nbytes);
    if (rc != 0) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }
    rc = g_default_driver.cuMemAlloc(&d_out, nbytes);
    if (rc != 0) {
        (void)g_default_driver.cuMemFree(d_x);
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }

    rc = g_default_driver.cuMemcpyHtoD(d_x, x, nbytes);
    if (rc == 0) {
        uint64_t n_u64 = (uint64_t)count;
        void *params[3] = { &d_x, &d_out, &n_u64 };
        uint64_t blocks = ((uint64_t)count + 255ULL) / 256ULL;
        if (blocks > 65535ULL) blocks = 65535ULL;
        rc = g_default_driver.cuLaunchKernel(
            func,
            (unsigned int)blocks, 1u, 1u,
            256u, 1u, 1u,
            0u,
            NULL,
            params,
            NULL
        );
    }
    if (rc == 0) {
        rc = g_default_driver.cuCtxSynchronize();
    }
    if (rc == 0) {
        rc = g_default_driver.cuMemcpyDtoH(out, d_out, nbytes);
    }

    (void)g_default_driver.cuMemFree(d_out);
    (void)g_default_driver.cuMemFree(d_x);
    pthread_mutex_unlock(&g_cuda_mutex);
    return driver_err_code(rc);
}

static int32_t exec_binary_bytes(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const void *a,
    const void *b,
    void *out,
    size_t count,
    size_t elem_bytes
) {
    if (count == 0) {
        if (lib_path && lib_path[0] != '\0') {
            void *custom = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
            if (!custom) return BML_CUDA_ERR_UNAVAILABLE;
            dlclose(custom);
        }
        pthread_mutex_lock(&g_cuda_mutex);
        int ok = ensure_default_probed();
        pthread_mutex_unlock(&g_cuda_mutex);
        return ok ? BML_CUDA_OK : BML_CUDA_ERR_UNAVAILABLE;
    }
    if (!a || !b || !out) return BML_CUDA_ERR_INVALID_ARGS;

    pthread_mutex_lock(&g_cuda_mutex);
    CUfunction func = NULL;
    int32_t prep = ensure_ctx_and_function(lib_path, ptx, ptx_len, kernel_name, &func);
    if (prep != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return prep;
    }

    size_t nbytes = count * elem_bytes;
    CUdeviceptr d_a = 0;
    CUdeviceptr d_b = 0;
    CUdeviceptr d_out = 0;
    CUresult rc = g_default_driver.cuMemAlloc(&d_a, nbytes);
    if (rc != 0) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }
    rc = g_default_driver.cuMemAlloc(&d_b, nbytes);
    if (rc != 0) {
        (void)g_default_driver.cuMemFree(d_a);
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }
    rc = g_default_driver.cuMemAlloc(&d_out, nbytes);
    if (rc != 0) {
        (void)g_default_driver.cuMemFree(d_b);
        (void)g_default_driver.cuMemFree(d_a);
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }

    rc = g_default_driver.cuMemcpyHtoD(d_a, a, nbytes);
    if (rc == 0) {
        rc = g_default_driver.cuMemcpyHtoD(d_b, b, nbytes);
    }
    if (rc == 0) {
        uint64_t n_u64 = (uint64_t)count;
        void *params[4] = { &d_a, &d_b, &d_out, &n_u64 };
        uint64_t blocks = ((uint64_t)count + 255ULL) / 256ULL;
        if (blocks > 65535ULL) blocks = 65535ULL;
        rc = g_default_driver.cuLaunchKernel(
            func,
            (unsigned int)blocks, 1u, 1u,
            256u, 1u, 1u,
            0u,
            NULL,
            params,
            NULL
        );
    }
    if (rc == 0) {
        rc = g_default_driver.cuCtxSynchronize();
    }
    if (rc == 0) {
        rc = g_default_driver.cuMemcpyDtoH(out, d_out, nbytes);
    }

    (void)g_default_driver.cuMemFree(d_out);
    (void)g_default_driver.cuMemFree(d_b);
    (void)g_default_driver.cuMemFree(d_a);
    pthread_mutex_unlock(&g_cuda_mutex);
    return driver_err_code(rc);
}

static int32_t exec_matmul_bytes(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const void *a,
    size_t a_len,
    const void *b,
    size_t b_len,
    void *out,
    size_t out_len,
    uint64_t m,
    uint64_t k,
    uint64_t n,
    size_t elem_bytes
) {
    if ((uint64_t)a_len != m * k || (uint64_t)b_len != k * n || (uint64_t)out_len != m * n) {
        return BML_CUDA_ERR_INVALID_ARGS;
    }
    if (m == 0 || n == 0 || k == 0) {
        if (lib_path && lib_path[0] != '\0') {
            void *custom = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
            if (!custom) return BML_CUDA_ERR_UNAVAILABLE;
            dlclose(custom);
        }
        pthread_mutex_lock(&g_cuda_mutex);
        int ok = ensure_default_probed();
        pthread_mutex_unlock(&g_cuda_mutex);
        if (!ok) return BML_CUDA_ERR_UNAVAILABLE;
        if (out && out_len > 0) {
            memset(out, 0, out_len * elem_bytes);
        }
        return BML_CUDA_OK;
    }
    if (!a || !b || !out) return BML_CUDA_ERR_INVALID_ARGS;

    pthread_mutex_lock(&g_cuda_mutex);
    CUfunction func = NULL;
    int32_t prep = ensure_ctx_and_function(lib_path, ptx, ptx_len, kernel_name, &func);
    if (prep != BML_CUDA_OK) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return prep;
    }

    size_t a_bytes = a_len * elem_bytes;
    size_t b_bytes = b_len * elem_bytes;
    size_t out_bytes = out_len * elem_bytes;

    CUdeviceptr d_a = 0;
    CUdeviceptr d_b = 0;
    CUdeviceptr d_out = 0;
    CUresult rc = g_default_driver.cuMemAlloc(&d_a, a_bytes);
    if (rc != 0) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }
    rc = g_default_driver.cuMemAlloc(&d_b, b_bytes);
    if (rc != 0) {
        (void)g_default_driver.cuMemFree(d_a);
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }
    rc = g_default_driver.cuMemAlloc(&d_out, out_bytes);
    if (rc != 0) {
        (void)g_default_driver.cuMemFree(d_b);
        (void)g_default_driver.cuMemFree(d_a);
        pthread_mutex_unlock(&g_cuda_mutex);
        return driver_err_code(rc);
    }

    rc = g_default_driver.cuMemcpyHtoD(d_a, a, a_bytes);
    if (rc == 0) {
        rc = g_default_driver.cuMemcpyHtoD(d_b, b, b_bytes);
    }
    if (rc == 0) {
        void *params[6] = { &d_a, &d_b, &d_out, &m, &k, &n };
        uint64_t gx = (n + 15ULL) / 16ULL;
        uint64_t gy = (m + 15ULL) / 16ULL;
        if (gx > 65535ULL) gx = 65535ULL;
        if (gy > 65535ULL) gy = 65535ULL;
        rc = g_default_driver.cuLaunchKernel(
            func,
            (unsigned int)gx, (unsigned int)gy, 1u,
            16u, 16u, 1u,
            0u,
            NULL,
            params,
            NULL
        );
    }
    if (rc == 0) {
        rc = g_default_driver.cuCtxSynchronize();
    }
    if (rc == 0) {
        rc = g_default_driver.cuMemcpyDtoH(out, d_out, out_bytes);
    }

    (void)g_default_driver.cuMemFree(d_out);
    (void)g_default_driver.cuMemFree(d_b);
    (void)g_default_driver.cuMemFree(d_a);
    pthread_mutex_unlock(&g_cuda_mutex);
    return driver_err_code(rc);
}

#endif // BML_CUDA_POSIX

int32_t bml_cuda_probe(
    const char *lib_path,
    uint8_t *name_out,
    size_t name_cap,
    uint64_t *mem_out,
    int32_t *ver_out
) {
    if (mem_out) *mem_out = 0;
    if (ver_out) *ver_out = 0;
#if BML_CUDA_POSIX
    if (lib_path && lib_path[0] != '\0') {
        return probe_custom_path(lib_path, name_out, name_cap, mem_out, ver_out);
    }
    pthread_mutex_lock(&g_cuda_mutex);
    if (!ensure_default_probed()) {
        pthread_mutex_unlock(&g_cuda_mutex);
        return BML_CUDA_ERR_UNAVAILABLE;
    }
    size_t nlen = g_default_driver.device_name_len;
    if (name_out && name_cap > 0) {
        size_t copy_n = nlen < name_cap ? nlen : name_cap;
        memcpy(name_out, g_default_driver.device_name, copy_n);
        nlen = copy_n;
    }
    if (mem_out) *mem_out = g_default_driver.total_mem_bytes;
    if (ver_out) *ver_out = g_default_driver.driver_version;
    pthread_mutex_unlock(&g_cuda_mutex);
    return (int32_t)nlen;
#else
    (void)lib_path;
    (void)name_out;
    (void)name_cap;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_unary_f64(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const double *x,
    size_t x_len,
    double *out,
    size_t out_len
) {
    if (x_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_unary_bytes(lib_path, ptx, ptx_len, kernel_name, x, out, out_len, sizeof(double));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)x; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_unary_f32(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const float *x,
    size_t x_len,
    float *out,
    size_t out_len
) {
    if (x_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_unary_bytes(lib_path, ptx, ptx_len, kernel_name, x, out, out_len, sizeof(float));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)x; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_binary_f64(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const double *a,
    size_t a_len,
    const double *b,
    size_t b_len,
    double *out,
    size_t out_len
) {
    if (a_len != out_len || b_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_binary_bytes(lib_path, ptx, ptx_len, kernel_name, a, b, out, out_len, sizeof(double));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)a; (void)b; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_binary_f32(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const float *a,
    size_t a_len,
    const float *b,
    size_t b_len,
    float *out,
    size_t out_len
) {
    if (a_len != out_len || b_len != out_len) return BML_CUDA_ERR_INVALID_ARGS;
#if BML_CUDA_POSIX
    return exec_binary_bytes(lib_path, ptx, ptx_len, kernel_name, a, b, out, out_len, sizeof(float));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name; (void)a; (void)b; (void)out;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}

int32_t bml_cuda_matmul_f64(
    const char *lib_path,
    const uint8_t *ptx,
    size_t ptx_len,
    const char *kernel_name,
    const double *a,
    size_t a_len,
    const double *b,
    size_t b_len,
    double *out,
    size_t out_len,
    uint64_t m,
    uint64_t k,
    uint64_t n
) {
#if BML_CUDA_POSIX
    return exec_matmul_bytes(lib_path, ptx, ptx_len, kernel_name, a, a_len, b, b_len, out, out_len, m, k, n, sizeof(double));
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
    size_t ptx_len,
    const char *kernel_name,
    const float *a,
    size_t a_len,
    const float *b,
    size_t b_len,
    float *out,
    size_t out_len,
    uint64_t m,
    uint64_t k,
    uint64_t n
) {
#if BML_CUDA_POSIX
    return exec_matmul_bytes(lib_path, ptx, ptx_len, kernel_name, a, a_len, b, b_len, out, out_len, m, k, n, sizeof(float));
#else
    (void)lib_path; (void)ptx; (void)ptx_len; (void)kernel_name;
    (void)a; (void)a_len; (void)b; (void)b_len; (void)out; (void)out_len;
    (void)m; (void)k; (void)n;
    return BML_CUDA_ERR_UNAVAILABLE;
#endif
}
