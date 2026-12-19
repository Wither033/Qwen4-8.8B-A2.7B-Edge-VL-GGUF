#pragma once

// Self-contained RKNN Runtime v2.3.0 C ABI bridge for llama.cpp tools/mtmd
// Dynamically loads librknnrt.so via dlopen() — zero extra build/link dependencies.
// Apache-2.0 License

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>

namespace mtmd_rknn {

using rknn_context = uint64_t;
constexpr int RKNN_SUCC = 0;

enum rknn_tensor_type : uint32_t {
    RKNN_TENSOR_FLOAT32 = 0,
    RKNN_TENSOR_FLOAT16 = 1,
    RKNN_TENSOR_INT8    = 2,
    RKNN_TENSOR_UINT8   = 3,
};

enum rknn_tensor_format : uint32_t {
    RKNN_TENSOR_NCHW = 0,
    RKNN_TENSOR_NHWC = 1,
};

enum rknn_core_mask : uint32_t {
    RKNN_NPU_CORE_AUTO  = 0,
    RKNN_NPU_CORE_0     = 1,
    RKNN_NPU_CORE_1     = 2,
    RKNN_NPU_CORE_2     = 4,
    RKNN_NPU_CORE_0_1   = 3,
    RKNN_NPU_CORE_0_1_2 = 7,
};

struct rknn_input {
    uint32_t           index;
    void *             buf;
    uint32_t           size;
    uint8_t            pass_through;
    rknn_tensor_type   type;
    rknn_tensor_format fmt;
};

struct rknn_output {
    uint8_t  want_float;
    uint8_t  is_prealloc;
    uint32_t index;
    void *   buf;
    uint32_t size;
};

inline bool is_enabled() {
    const char * p = std::getenv("MTMD_RKNN_MODEL");
    return p != nullptr && p[0] != '\0';
}

inline int target_img_size() {
    const char * s = std::getenv("MTMD_RKNN_IMG_SIZE");
    if (s && s[0]) {
        int v = std::atoi(s);
        if (v >= 64 && v <= 2048 && (v % 32) == 0) {
            return v;
        }
    }
    return 512;
}

class Bridge {
public:
    static Bridge & instance() {
        static Bridge inst;
        return inst;
    }

    bool encode_rgb_f32(const std::vector<float> & f32_hwc, int nx, int ny, std::vector<float> & out_embd) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!ensure_init()) {
            return false;
        }
        const int expect = target_img_size();
        if (nx != expect || ny != expect) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: image size %dx%d != expected %dx%d\n", nx, ny, expect, expect);
            return false;
        }
        const size_t n_bytes = (size_t) nx * (size_t) ny * 3;
        if (f32_hwc.size() != n_bytes) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: buf size %zu != %zu\n", f32_hwc.size(), n_bytes);
            return false;
        }

        auto t0 = std::chrono::steady_clock::now();

        u8_buf_.resize(n_bytes);
        for (size_t i = 0; i < n_bytes; ++i) {
            float v = std::round(f32_hwc[i] * 127.5f + 127.5f);
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            u8_buf_[i] = (uint8_t) v;
        }

        rknn_input inputs[1];
        std::memset(inputs, 0, sizeof(inputs));
        inputs[0].index        = 0;
        inputs[0].type         = RKNN_TENSOR_UINT8;
        inputs[0].size         = (uint32_t) n_bytes;
        inputs[0].fmt          = RKNN_TENSOR_NHWC;
        inputs[0].pass_through = 0;
        inputs[0].buf          = u8_buf_.data();

        int ret = fn_inputs_set_(ctx_, 1, inputs);
        if (ret != RKNN_SUCC) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: rknn_inputs_set failed (%d)\n", ret);
            return false;
        }

        ret = fn_run_(ctx_, nullptr);
        if (ret != RKNN_SUCC) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: rknn_run failed (%d)\n", ret);
            return false;
        }

        rknn_output outputs[1];
        std::memset(outputs, 0, sizeof(outputs));
        outputs[0].index       = 0;
        outputs[0].want_float  = 1;
        outputs[0].is_prealloc = 1;
        outputs[0].buf         = out_embd.data();
        outputs[0].size        = (uint32_t) (out_embd.size() * sizeof(float));

        ret = fn_outputs_get_(ctx_, 1, outputs, nullptr);
        if (ret != RKNN_SUCC) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: rknn_outputs_get failed (%d)\n", ret);
            return false;
        }
        fn_outputs_release_(ctx_, 1, outputs);

        auto t1 = std::chrono::steady_clock::now();
        double dt_s = std::chrono::duration<double>(t1 - t0).count();
        std::fprintf(stderr, "[MTMD_RKNN] RK3588 NPU encoded %dx%d -> %zu floats in %.2fs\n",
                     nx, ny, out_embd.size(), dt_s);
        std::fflush(stderr);
        return true;
    }

    ~Bridge() {
        if (inited_ && fn_destroy_) {
            fn_destroy_(ctx_);
        }
        if (dl_) {
            dlclose(dl_);
        }
    }

private:
    bool ensure_init() {
        if (inited_) {
            return true;
        }
        const char * model_path = std::getenv("MTMD_RKNN_MODEL");
        if (!model_path || !model_path[0]) {
            return false;
        }
        dl_ = dlopen("/usr/lib/librknnrt.so", RTLD_LAZY);
        if (!dl_) {
            dl_ = dlopen("librknnrt.so", RTLD_LAZY);
        }
        if (!dl_) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: dlopen librknnrt.so failed: %s\n", dlerror());
            return false;
        }
        fn_init_            = (pfn_init)            dlsym(dl_, "rknn_init");
        fn_destroy_         = (pfn_destroy)         dlsym(dl_, "rknn_destroy");
        fn_set_core_mask_   = (pfn_set_core_mask)   dlsym(dl_, "rknn_set_core_mask");
        fn_inputs_set_      = (pfn_inputs_set)      dlsym(dl_, "rknn_inputs_set");
        fn_run_             = (pfn_run)             dlsym(dl_, "rknn_run");
        fn_outputs_get_     = (pfn_outputs_get)     dlsym(dl_, "rknn_outputs_get");
        fn_outputs_release_ = (pfn_outputs_release) dlsym(dl_, "rknn_outputs_release");
        if (!fn_init_ || !fn_destroy_ || !fn_set_core_mask_ || !fn_inputs_set_ ||
            !fn_run_ || !fn_outputs_get_ || !fn_outputs_release_) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: missing RKNN symbols in librknnrt.so\n");
            return false;
        }

        auto t0 = std::chrono::steady_clock::now();
        int ret = fn_init_(&ctx_, (void *) model_path, 0, 0, nullptr);
        if (ret != RKNN_SUCC) {
            std::fprintf(stderr, "[MTMD_RKNN] ERR: rknn_init(%s) failed (%d)\n", model_path, ret);
            return false;
        }
        rknn_core_mask mask = RKNN_NPU_CORE_0_1_2;
        if (const char * cm = std::getenv("MTMD_RKNN_CORE_MASK")) {
            if (std::strcmp(cm, "0") == 0) mask = RKNN_NPU_CORE_0;
            else if (std::strcmp(cm, "12") == 0) mask = (rknn_core_mask)(RKNN_NPU_CORE_1 | RKNN_NPU_CORE_2);
        }
        ret = fn_set_core_mask_(ctx_, mask);
        if (ret != RKNN_SUCC) {
            std::fprintf(stderr, "[MTMD_RKNN] WARN: rknn_set_core_mask failed (%d)\n", ret);
        }
        auto t1 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[MTMD_RKNN] Loaded %s on RK3588 NPU (mask=%d) in %.2fs\n",
                     model_path, (int) mask, std::chrono::duration<double>(t1 - t0).count());
        std::fflush(stderr);
        inited_ = true;
        return true;
    }

    using pfn_init            = int (*)(rknn_context *, void *, uint32_t, uint32_t, void *);
    using pfn_destroy         = int (*)(rknn_context);
    using pfn_set_core_mask   = int (*)(rknn_context, rknn_core_mask);
    using pfn_inputs_set      = int (*)(rknn_context, uint32_t, rknn_input *);
    using pfn_run             = int (*)(rknn_context, void *);
    using pfn_outputs_get     = int (*)(rknn_context, uint32_t, rknn_output *, void *);
    using pfn_outputs_release = int (*)(rknn_context, uint32_t, rknn_output *);

    std::mutex mu_;
    void * dl_ = nullptr;
    rknn_context ctx_ = 0;
    bool inited_ = false;
    std::vector<uint8_t> u8_buf_;

    pfn_init            fn_init_ = nullptr;
    pfn_destroy         fn_destroy_ = nullptr;
    pfn_set_core_mask   fn_set_core_mask_ = nullptr;
    pfn_inputs_set      fn_inputs_set_ = nullptr;
    pfn_run             fn_run_ = nullptr;
    pfn_outputs_get     fn_outputs_get_ = nullptr;
    pfn_outputs_release fn_outputs_release_ = nullptr;
};

} // namespace mtmd_rknn
