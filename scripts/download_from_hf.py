#!/usr/bin/env python3
"""Download model weights for Qwen4-8.8B-A2.7B-Edge-VL-GGUF from Hugging Face."""
import argparse
from huggingface_hub import hf_hub_download

REPO_ID = "pocis/Qwen4-8.8B-A2.7B-Edge-VL-GGUF"
CORE_FILES = [
    "Qwen4-8.8B-A2.7B-Edge-VL-Q40Mix.gguf",
    "mmproj-Qwen4-Edge-VL-F16.gguf",
    "engram-Qwen4-Edge-VL-Q4_0.gguf_file",
    "chat_template.jinja",
]
NPU_FILES = [
    "npu_rk3588/qwen4_vit_512_fp16.rknn",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./models/qwen4-8.8b-a2.7b-edge-vl", help="Target download directory")
    ap.add_argument("--with-rk3588-npu", action="store_true", help="Also download pre-compiled RK3588 NPU vision encoder (.rknn)")
    ap.add_argument("--text-only", action="store_true", help="Skip mmproj vision projector")
    args = ap.parse_args()

    files = list(CORE_FILES)
    if args.text_only:
        files.remove("mmproj-Qwen4-Edge-VL-F16.gguf")
    if args.with_rk3588_npu:
        files.extend(NPU_FILES)

    for fn in files:
        print(f"Downloading {REPO_ID}/{fn} -> {args.out_dir} ...")
        path = hf_hub_download(repo_id=REPO_ID, filename=fn, local_dir=args.out_dir)
        print(f"  OK: {path}")

if __name__ == "__main__":
    main()
