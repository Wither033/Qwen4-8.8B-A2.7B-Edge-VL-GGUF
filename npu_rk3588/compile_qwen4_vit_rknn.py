#!/usr/bin/env python3
"""
Compile static Qwen4-Edge-VL ViT ONNX (447M) into an RK3588 3-core FP16 .rknn model.
Requires x86_64 Linux with rknn-toolkit2==2.3.0, onnx==1.16.1, onnxruntime==1.18.1.
"""
import argparse, os, time
from rknn.api import RKNN

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="qwen4_vit_512.onnx", help="Input static ViT ONNX path")
    ap.add_argument("--img-size", type=int, default=512, help="Static square input size (e.g. 512 or 384)")
    ap.add_argument("--out-rknn", default="qwen4_vit_512_fp16.rknn", help="Output RK3588 .rknn path")
    ap.add_argument("--platform", default="rk3588", help="Target Rockchip NPU platform")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rknn = RKNN(verbose=False)
    ret = rknn.config(
        mean_values=[[127.5, 127.5, 127.5]],
        std_values=[[127.5, 127.5, 127.5]],
        target_platform=args.platform,
        float_dtype="float16",
        optimization_level=3,
        single_core_mode=False,
    )
    assert ret == 0, f"rknn.config failed: {ret}"

    ret = rknn.load_onnx(
        model=args.onnx,
        inputs=["pixel_values"],
        input_size_list=[[1, 3, args.img_size, args.img_size]],
    )
    assert ret == 0, f"rknn.load_onnx failed: {ret}"

    ret = rknn.build(do_quantization=False)
    assert ret == 0, f"rknn.build failed: {ret}"

    ret = rknn.export_rknn(args.out_rknn)
    assert ret == 0, f"rknn.export_rknn failed: {ret}"
    rknn.release()
    print(f"Built {args.out_rknn} ({os.path.getsize(args.out_rknn)/1024/1024:.1f} MiB) in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
