# RK3588 NPU Vision Tower Acceleration (`Qwen4-Edge-VL`)

Offload the 447M Qwen4 multimodal Vision Transformer (`mmproj-Qwen4-Edge-VL-F16.gguf`) from ARM64 CPU directly onto the **Rockchip RK3588 3-core 6-TOPS NPU (`librknnrt 2.3.0`)**, while keeping the Qwen4 MoE language backbone and 20B NVMe-mmap Engram table running seamlessly inside `llama-server`.

将 447M Qwen4 多模态视觉编码器（`mmproj`）从 ARM64 CPU 卸载至 **Rockchip RK3588 三核 6-TOPS NPU（`librknnrt 2.3.0`）**，同时在 `llama-server` 中完整保留 MoE 语言主干、OpenAI API 与 20B NVMe 懒加载 Engram 记忆表。

## Measured Results on RK3588 (16GB Edge Linux) / 实测效果

| Pipeline Stage | Vision Hardware | ViT Encode Time | End-to-End Multimodal Latency | Cosine vs FP32 | Dashboard OCR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| CPU Baseline (`--image-min-tokens 1024`) | 4× Cortex-A76 | ~210s | `285.6s` | 1.0000 | 100% |
| CPU Fast Budget (`128–384` tokens) | 4× Cortex-A76 | ~38s | `57.3s` | 1.0000 | 100% |
| **RK3588 NPU (`qwen4_vit_512_fp16.rknn`)** | **3-Core RK3588 NPU** | **`3.51s`** (`+1.27s` first-load) | **`31.6s` (`9.05×` faster)** | **`0.998974`** | **100%** |

- **Memory Savings**: When `MTMD_RKNN_MODEL` is active, the patch skips allocating the `858 MiB` CPU F16 `mmproj` weight buffer and CPU ViT warmup graph, keeping `llama-server` comfortable inside 16GB RAM.
- **Zero External Link Dependencies**: `mtmd-rknn.h` loads `/usr/lib/librknnrt.so` dynamically via `dlopen()`.

## Quickstart on RK3588 / 快速使用

### 1. Patch & Rebuild `llama-server`
```bash
python3 npu_rk3588/apply_llama_cpp_rknn_patch.py --llama-cpp-dir /path/to/llama.cpp
cmake --build /path/to/llama.cpp/build --target llama-server -j4
```

### 2. Run `llama-server` with RK3588 NPU Vision
Make sure your user belongs to the `render` group (access to `/dev/dri/renderD129`) and `/usr/lib/librknnrt.so` (`>= 2.3.0`, kernel `rknpu >= 0.9.8`) is installed:

```bash
export MTMD_RKNN_MODEL=/path/to/qwen4_vit_512_fp16.rknn
export MTMD_RKNN_IMG_SIZE=512
# Optional: set MTMD_RKNN_CORE_MASK=12 to reserve NPU Core 0 for a real-time YOLO detector

taskset -c 4-7 llama-server \
  -m Qwen4-18.9B-A3B-Edge-VL-Q40Mix.gguf \
  --ple engram-Qwen4-Edge-VL-Q4_0.gguf_file --load-mode mmap --lazy-mode on \
  --mmproj mmproj-Qwen4-Edge-VL-F16.gguf \
  --image-min-tokens 128 --image-max-tokens 384 \
  -t 4 -tb 4 -np 1 --fit off -c 16384 -fa on -ctk q8_0 -ctv q8_0 \
  --host 0.0.0.0 --port 8080 --reuse-port
```

> Note: `--mmproj mmproj-Qwen4-Edge-VL-F16.gguf` is still passed so `llama-server` reads the 24 GGUF vision metadata keys; its `858 MiB` CPU tensor weights are automatically skipped when `MTMD_RKNN_MODEL` is set.

### 3. Re-export Custom Resolutions (Optional, x86_64 Linux)
Want an even faster `384×384` (`144` vision tokens, ~18s end-to-end)? Run on any x86_64 Linux host with `torch`, `onnx==1.16.1`, `onnxruntime==1.18.1`, and `rknn-toolkit2==2.3.0`:

```bash
python3 npu_rk3588/export_qwen4_vit_onnx.py --gguf mmproj-Qwen4-Edge-VL-F16.gguf --img-size 384 --out-onnx qwen4_vit_384.onnx
python3 npu_rk3588/compile_qwen4_vit_rknn.py --onnx qwen4_vit_384.onnx --img-size 384 --out-rknn qwen4_vit_384_fp16.rknn
```
