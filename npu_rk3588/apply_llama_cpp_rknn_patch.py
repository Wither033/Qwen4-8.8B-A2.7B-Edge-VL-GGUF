#!/usr/bin/env python3
"""
Idempotently patch llama.cpp/tools/mtmd/ to support RK3588 NPU Vision offload via MTMD_RKNN_MODEL.
Usage:
    python3 apply_llama_cpp_rknn_patch.py --llama-cpp-dir /path/to/llama.cpp
"""
import argparse, os, shutil

def patch_file(path, check_marker, target, replacement):
    src = open(path, "r", encoding="utf-8").read()
    if check_marker in src:
        print(f"[SKIP] Already patched: {os.path.basename(path)} ({check_marker})")
        return
    assert target in src, f"Expected snippet not found in {path}:\n{target}"
    assert src.count(target) == 1, f"Snippet matched {src.count(target)} times in {path}"
    open(path, "w", encoding="utf-8", newline="\n").write(src.replace(target, replacement, 1))
    print(f"[OK] Patched {os.path.basename(path)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp-dir", required=True, help="Root directory of llama.cpp source tree")
    args = ap.parse_args()

    mtmd_dir = os.path.join(args.llama_cpp_dir, "tools", "mtmd")
    assert os.path.isdir(mtmd_dir), f"tools/mtmd not found under {args.llama_cpp_dir}"

    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy2(os.path.join(here, "mtmd-rknn.h"), os.path.join(mtmd_dir, "mtmd-rknn.h"))
    print("[OK] Copied mtmd-rknn.h -> tools/mtmd/")

    patch_file(
        os.path.join(mtmd_dir, "mtmd-image.cpp"),
        "mtmd-rknn.h",
        '#include "mtmd-image.h"',
        '#include "mtmd-image.h"\n#include "mtmd-rknn.h"',
    )
    patch_file(
        os.path.join(mtmd_dir, "mtmd-image.cpp"),
        "mtmd_rknn::is_enabled()",
        """mtmd_image_preproc_out mtmd_image_preprocessor_dyn_size::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_u8 resized_image;
    img_tool::resize(img, resized_image, target_size(img.get_size()),""",
        """mtmd_image_preproc_out mtmd_image_preprocessor_dyn_size::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_u8 resized_image;
    mtmd_image_size sz = mtmd_rknn::is_enabled()
        ? mtmd_image_size{mtmd_rknn::target_img_size(), mtmd_rknn::target_img_size()}
        : target_size(img.get_size());
    img_tool::resize(img, resized_image, sz,""",
    )

    patch_file(
        os.path.join(mtmd_dir, "mtmd-model.cpp"),
        "mtmd-rknn.h",
        '#include "mtmd-model.h"',
        '#include "mtmd-model.h"\n#include "mtmd-rknn.h"',
    )
    patch_file(
        os.path.join(mtmd_dir, "mtmd-model.cpp"),
        "rknn_skip_cpu_weights",
        """            // alloc memory and offload data
            model.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_data.get(), buft));
            ggml_backend_buffer_set_usage(model.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            // read the weight from file
            if (!no_alloc) {""",
        """            const bool rknn_skip_cpu_weights = mtmd_rknn::is_enabled() && (model.proj_type == PROJECTOR_TYPE_QWEN3VL);
            if (!rknn_skip_cpu_weights) {
                model.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_data.get(), buft));
                ggml_backend_buffer_set_usage(model.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            } else {
                LOG_INF("%s: MTMD_RKNN_MODEL active - skipping %.1f MiB CPU mmproj weights (using RK3588 NPU)\\n",
                        __func__, (double) total_data_size / (1024.0 * 1024.0));
            }
            // read the weight from file
            if (!no_alloc && !rknn_skip_cpu_weights) {""",
    )

    patch_file(
        os.path.join(mtmd_dir, "mtmd-subcontext.cpp"),
        "mtmd-rknn.h",
        '#include "mtmd-subcontext.h"',
        '#include "mtmd-subcontext.h"\n#include "mtmd-rknn.h"',
    )
    patch_file(
        os.path.join(mtmd_dir, "mtmd-subcontext.cpp"),
        "skipping CPU warmup & graph reserve",
        """void mtmd_subcontext::warmup(const mtmd_image_f32_batch & batch) {
    support_info_graph info;""",
        """void mtmd_subcontext::warmup(const mtmd_image_f32_batch & batch) {
    if (mtmd_rknn::is_enabled() && model.proj_type == PROJECTOR_TYPE_QWEN3VL) {
        is_allocated = true;
        LOG_INF("%s: MTMD_RKNN_MODEL active - skipping CPU warmup & graph reserve\\n", __func__);
        return;
    }
    support_info_graph info;""",
    )
    patch_file(
        os.path.join(mtmd_dir, "mtmd-subcontext.cpp"),
        "skipping CPU warmup_steps",
        """void mtmd_subcontext::warmup_steps() {
    // the graphs only read the sizes of the inputs, so they can be zeros""",
        """void mtmd_subcontext::warmup_steps() {
    if (mtmd_rknn::is_enabled() && model.proj_type == PROJECTOR_TYPE_QWEN3VL) {
        LOG_INF("%s: MTMD_RKNN_MODEL active - skipping CPU warmup_steps\\n", __func__);
        return;
    }
    // the graphs only read the sizes of the inputs, so they can be zeros""",
    )

    patch_file(
        os.path.join(mtmd_dir, "mtmd.cpp"),
        "mtmd-rknn.h",
        '#include "mtmd-image.h"',
        '#include "mtmd-image.h"\n#include "mtmd-rknn.h"',
    )
    patch_file(
        os.path.join(mtmd_dir, "mtmd.cpp"),
        "mtmd_rknn::Bridge::instance()",
        """    bool ok = sctx->encode_batch(ctx->n_threads,
        &image_tokens->batch_f32,
        out_embd);""",
        """    if (mtmd_rknn::is_enabled() &&
        sctx->model.proj_type == PROJECTOR_TYPE_QWEN3VL &&
        image_tokens->batch_f32.entries.size() == 1) {
        const auto & entry = image_tokens->batch_f32.entries[0];
        bool ok_rknn = mtmd_rknn::Bridge::instance().encode_rgb_f32(
            entry.get_ro_buf(), entry.nx(), entry.ny(), out_embd);
        return ok_rknn ? 0 : 1;
    }

    bool ok = sctx->encode_batch(ctx->n_threads,
        &image_tokens->batch_f32,
        out_embd);""",
    )
    print("\nDone! Rebuild llama-server with: cmake --build <build_dir> --target llama-server -j4")

if __name__ == "__main__":
    main()
