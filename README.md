# Qwen4-8.8B-A2.7B-Edge-VL (GGUF, Experimental)

**Extreme-Compact Experimental (81.25% Progressive Expert Pruning, `top_k=6`)** / 极限压缩实验版（81.25% 渐进专家剪枝，`top_k=6`）

> [!NOTE]
> **Experimental Extreme-Compact Variant:** Retaining only 18.75% of routed experts (`256 -> 48`) with `top_k=6` causes significant general-knowledge degradation and is published primarily for ultra-constrained memory testing and compression research. For production quality on 16 GB edge devices, use **[Qwen4-18.9B-A3B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-18.9B-A3B-Edge-VL-GGUF)** or **[Qwen4-14.8B-A3B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-14.8B-A3B-Edge-VL-GGUF)**.

> **实验版说明**：仅保留 18.75% 路由专家（`256 → 48`）会导致通用知识显著退化，主要用于超低内存测试与极端剪枝对比研究。生产环境推荐使用 **[Qwen4-18.9B-A3B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-18.9B-A3B-Edge-VL-GGUF)** 或 **[Qwen4-14.8B-A3B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-14.8B-A3B-Edge-VL-GGUF)**。

> **Model Weights on Hugging Face**: **[`pocis/Qwen4-8.8B-A2.7B-Edge-VL-GGUF`](https://huggingface.co/pocis/Qwen4-8.8B-A2.7B-Edge-VL-GGUF)**  
> This GitHub repository contains the deployment scripts, RK3588 NPU Vision acceleration kit (`npu_rk3588/`), offline multimodal WebUI (`webui/`), and hybrid NPU+LLM edge agent examples (`examples/`).

## Overview / 简介

This repository provides a standalone, edge-oriented GGUF package derived from `Qwen/Qwen4-35B-A3B`, combining structured MoE expert pruning, KL-divergence recovery distillation, `Q4_0`-aligned mixed quantization (tuned for ARMv8.2-A `dotprod` and general CPU/GPU inference), retained native multimodal vision (`mmproj`), and an external memory-mapped (`mmap`) Per-Layer Embedding (PLE / Engram) table.

本仓库提供基于 `Qwen/Qwen4-35B-A3B` 压缩与量化得到的端侧独立多模态 GGUF 成品包，融合结构化 MoE 专家剪枝、KL 蒸馏恢复、面向 ARM64/CPU 友好的 `Q4_0` 混合量化，完整保留原生视觉识别能力（`mmproj`），并支持通过外置 NVMe `mmap` 懒加载 20B PLE / Engram 记忆表，以在 16GB 级内存端侧 Linux 设备上稳定运行。

## Model Specifications / 规格参数

- **Base Model**: `Qwen/Qwen4-35B-A3B`
- **Routed Experts**: `48 / 256 (18.75% retained)`
- **Active Experts (`top_k`)**: `6 (A2.7B active)`
- **Quantization Scheme**: Mixed `Q4_0` (middle layers, QAT-aligned) / `Q4_K` (boundary layers) / `Q6_K` & `Q8_0` (backbone)
- **Target Memory Footprint**: Smallest footprint (~6.5 GiB with vision); experimental extreme-pruning reference
- **Multimodal Vision**: Retained (`mmproj-Qwen4-Edge-VL-F16.gguf`, `0.84 GiB`)
- **External PLE / Engram Table**: `engram-Qwen4-Edge-VL-Q4_0.gguf_file` (`20.27 GiB`, lazy `mmap` from SSD)

## Files Included / 仓库文件清单

| File | Size | Purpose |
| :--- | :---: | :--- |
| `Qwen4-8.8B-A2.7B-Edge-VL-Q40Mix.gguf` | 5.61 GiB | Main pruned & mixed-quantized MoE backbone |
| `mmproj-Qwen4-Edge-VL-F16.gguf` | 0.84 GiB | Multimodal vision projector (image understanding / OCR) |
| `engram-Qwen4-Edge-VL-Q4_0.gguf_file` | 20.27 GiB | External PLE / Engram table (`--ple --load-mode mmap --lazy-mode on`) |
| `chat_template.jinja` | ~14 KB | Official Qwen4 chat template |
| `run_edge_server.sh` | ~1 KB | Generic Linux / ARM64 `llama-server` startup script |
| `npu_rk3588/qwen4_vit_512_fp16.rknn` | 0.88 GiB | Optional RK3588 3-core FP16 NPU vision encoder (`3.51s` ViT) |
| `npu_rk3588/*` | ~25 KB | ONNX/RKNN export scripts & `llama.cpp` `mtmd-rknn.h` NPU patch kit |

## Evaluation Summary / 实测评估

Evaluated natively in `llama.cpp` with both `--ple` and `--mmproj --image-min-tokens 1024` enabled:

| Metric | Value |
| :--- | :---: |
| WikiText-2 PPL (8-chunk check, ↓) | 23.93 |

## Repository Layout / 仓库结构

```text
Qwen4-8.8B-A2.7B-Edge-VL-GGUF/
├── scripts/
│   ├── download_from_hf.py           # Download GGUF + mmproj + Engram (+ optional RK3588 NPU .rknn)
│   └── run_edge_server.sh            # Production llama-server launcher (auto-enables NPU ViT & WebUI)
├── npu_rk3588/
│   ├── mtmd-rknn.h                   # Self-contained dlopen(librknnrt.so) NPU vision bridge
│   ├── apply_llama_cpp_rknn_patch.py # 1-command patcher for llama.cpp/tools/mtmd
│   ├── export_qwen4_vit_onnx.py      # Bit-exact GGUF -> static ONNX ViT exporter
│   ├── compile_qwen4_vit_rknn.py     # RKNN-Toolkit2 2.3.0 FP16 NPU compiler
│   └── README.md                     # RK3588 NPU Vision setup & benchmarks
├── webui/
│   └── index.html                    # Zero-dependency offline multimodal chat UI (streaming + image paste)
├── examples/
│   ├── client_example.py             # OpenAI-compatible text / thinking / image Python client
│   └── npu_vision_agent.py           # Hybrid RK3588 NPU YOLO11n (32+ FPS) + Qwen4 reasoning agent
└── chat_template.jinja               # Official Qwen4 chat template
```

### One-Command Download & Run / 一键拉取权重并运行

```bash
pip install huggingface_hub
python3 scripts/download_from_hf.py --with-rk3588-npu
bash scripts/run_edge_server.sh
# Open http://localhost:8080 for the built-in multimodal WebUI
```

## Quickstart (`llama.cpp`) / 快速运行

Build the latest `llama.cpp` (with Qwen4 PLE & multimodal support), download this repository, and launch `llama-server`:

```bash
llama-server \
  -m Qwen4-8.8B-A2.7B-Edge-VL-Q40Mix.gguf \
  --ple engram-Qwen4-Edge-VL-Q4_0.gguf_file --load-mode mmap --lazy-mode on \
  --mmproj mmproj-Qwen4-Edge-VL-F16.gguf --image-min-tokens 1024 \
  -c 16384 -fa on -np 1 --fit off -ctk q8_0 -ctv q8_0 \
  -t 4 -ngl 0 --host 0.0.0.0 --port 8080
```

- Set `-ngl 99` when running on CUDA / Metal / Vulkan GPUs.
- Set `-t <N>` (and optionally `taskset` on big.LITTLE ARM64 SoCs) to match performance CPU cores.
- Omit `--mmproj` if text-only inference is needed to save ~0.84 GiB RAM.

## Optional RK3588 NPU Vision Acceleration / 可选 RK3588 NPU 视觉加速

This repository includes a pre-compiled **RK3588 3-core NPU** vision encoder (`npu_rk3588/qwen4_vit_512_fp16.rknn`, `0.88 GiB`, `512×512 → 256` vision tokens, `cosine = 0.998974` vs FP32) along with bit-exact ONNX/RKNN export scripts and a minimal `llama.cpp/tools/mtmd` patch (`npu_rk3588/mtmd-rknn.h`):

本仓库已附带面向 **RK3588 三核 6-TOPS NPU** 预编译好的视觉编码器（`npu_rk3588/qwen4_vit_512_fp16.rknn`，`0.88 GiB`，`512×512 → 256` 视觉 token，对 FP32 余弦相似度 **`0.998974`**）以及无损导出脚本与 `llama.cpp` 最小化挂钩：

- **ViT Encoding Latency**: **`3.51s`** on RK3588 3-core NPU (vs `~38s`–`210s` on 4× Cortex-A76 CPU, **`11×–60×` faster ViT**, **`9.05×`** end-to-end multimodal speedup).
- **RAM Optimization**: Automatically skips allocating the `858 MiB` CPU `mmproj` tensor buffer when `MTMD_RKNN_MODEL` is active.
- See [`npu_rk3588/README.md`](npu_rk3588/README.md) for patch & launch instructions, and the companion GitHub repository **[Wither033/Qwen4-8.8B-A2.7B-Edge-VL-GGUF](https://github.com/Wither033/Qwen4-8.8B-A2.7B-Edge-VL-GGUF)** for offline WebUI, real-time NPU YOLO11n + LLM agent examples, and helper scripts.

## Model Family / 同系列版本

| Variant | Experts / `top_k` | GGUF Size | WikiText-2 PPL (↓) | Tier |
| :--- | :---: | :---: | :---: | :--- |
| **[Qwen4-18.9B-A3B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-18.9B-A3B-Edge-VL-GGUF)** | 128 / 8 | 10.60 GiB | **9.88** | Recommended Flagship |
| **[Qwen4-14.8B-A3B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-14.8B-A3B-Edge-VL-GGUF)** | 96 / 8 | 8.48 GiB | **11.37** | Recommended Balanced |
| **[Qwen4-10.8B-A2.7B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-10.8B-A2.7B-Edge-VL-GGUF)** | 64 / 6 | 6.67 GiB | 17.86 | Ultra-Compact (Experimental) |
| **[Qwen4-8.8B-A2.7B-Edge-VL-GGUF](https://huggingface.co/pocis/Qwen4-8.8B-A2.7B-Edge-VL-GGUF)** | 48 / 6 | 5.61 GiB | 23.93 | Extreme-Compact (Experimental) |

## License

Derived from `Qwen/Qwen4-35B-A3B` under the **Apache-2.0** license.
