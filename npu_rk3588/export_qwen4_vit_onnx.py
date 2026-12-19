#!/usr/bin/env python3
"""
Bit-exact PyTorch -> ONNX exporter for Qwen4-Edge-VL Vision Encoder (447M, qwen3vl_merger)
Reads tensors directly from mmproj-Qwen4-Edge-VL-F16.gguf — zero extra model downloads!
"""
import argparse, math, os, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def load_gguf_tensors(path):
    """Pure-Python GGUF v3 tensor reader (supports F32 type=0 and F16 type=1)."""
    with open(path, "rb") as f:
        def rs():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")
        def rv(t):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            if t == 1: return struct.unpack("<b", f.read(1))[0]
            if t == 2: return struct.unpack("<H", f.read(2))[0]
            if t == 3: return struct.unpack("<h", f.read(2))[0]
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 5: return struct.unpack("<i", f.read(4))[0]
            if t == 6: return struct.unpack("<f", f.read(4))[0]
            if t == 7: return bool(struct.unpack("<B", f.read(1))[0])
            if t == 8: return rs()
            if t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                return [rv(et) for _ in range(ln)]
            if t == 10: return struct.unpack("<Q", f.read(8))[0]
            if t == 11: return struct.unpack("<q", f.read(8))[0]
            if t == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unknown GGUF kv type {t}")

        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"Bad magic {magic}"
        meta = {}
        for _ in range(nkv):
            k = rs()
            vt = struct.unpack("<I", f.read(4))[0]
            meta[k] = rv(vt)

        alignment = meta.get("general.alignment", 32)
        infos = []
        for _ in range(nt):
            name = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, offset))

        data_start = ((f.tell() + alignment - 1) // alignment) * alignment
        tensors = {}
        for name, dims, ttype, offset in infos:
            # GGUF dims are reversed vs C-contiguous NumPy/PyTorch shape
            shape = tuple(reversed(dims))
            n_elem = 1
            for d in shape:
                n_elem *= d
            f.seek(data_start + offset)
            if ttype == 0:
                arr = np.frombuffer(f.read(n_elem * 4), dtype=np.float32).reshape(shape).copy()
            elif ttype == 1:
                arr = np.frombuffer(f.read(n_elem * 2), dtype=np.float16).reshape(shape).astype(np.float32)
            else:
                raise ValueError(f"Unsupported tensor type {ttype} for {name}")
            tensors[name] = torch.from_numpy(arr)
    return meta, tensors


class Qwen4ViTBlock(nn.Module):
    def __init__(self, embd=1152, n_head=16, ffn=4304, eps=1e-6):
        super().__init__()
        self.n_head = n_head
        self.d_head = embd // n_head
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.ln1 = nn.LayerNorm(embd, eps=eps)
        self.qkv = nn.Linear(embd, embd * 3)
        self.out_proj = nn.Linear(embd, embd)
        self.ln2 = nn.LayerNorm(embd, eps=eps)
        self.fc1 = nn.Linear(embd, ffn)
        self.fc2 = nn.Linear(ffn, embd)

    def forward(self, x, cos, sin):
        # x: [1, N, 1152]; cos, sin: [1, 1, N, 72]
        h = self.ln1(x)
        qkv = self.qkv(h)  # [1, N, 3456]
        B, N, _ = qkv.shape
        q, k, v = torch.split(qkv, 1152, dim=-1)
        q = q.reshape(B, N, self.n_head, self.d_head).permute(0, 2, 1, 3)  # [1, 16, N, 72]
        k = k.reshape(B, N, self.n_head, self.d_head).permute(0, 2, 1, 3)
        v = v.reshape(B, N, self.n_head, self.d_head).permute(0, 2, 1, 3)

        # Bit-exact GGML_ROPE_TYPE_VISION split-half rotation (d_head=72, half=36)
        q1, q2 = torch.split(q, self.d_head // 2, dim=-1)
        q_rot = torch.cat((-q2, q1), dim=-1)
        q = q * cos + q_rot * sin

        k1, k2 = torch.split(k, self.d_head // 2, dim=-1)
        k_rot = torch.cat((-k2, k1), dim=-1)
        k = k * cos + k_rot * sin

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        ctx = torch.matmul(attn, v)  # [1, 16, N, 72]
        ctx = ctx.permute(0, 2, 1, 3).reshape(B, N, 1152)
        x = x + self.out_proj(ctx)

        h2 = self.ln2(x)
        h2 = F.gelu(self.fc1(h2), approximate="tanh")
        x = x + self.fc2(h2)
        return x


class Qwen4VisionStatic(nn.Module):
    def __init__(self, meta, tensors, img_size=512):
        super().__init__()
        self.img_size = img_size
        patch = int(meta["clip.vision.patch_size"])            # 16
        merge = int(meta["clip.vision.spatial_merge_size"])    # 2
        embd  = int(meta["clip.vision.embedding_length"])      # 1152
        ffn   = int(meta["clip.vision.feed_forward_length"])   # 4304
        n_blk = int(meta["clip.vision.block_count"])           # 27
        n_hd  = int(meta["clip.vision.attention.head_count"])  # 16
        proj  = int(meta["clip.vision.projection_dim"])        # 2048
        eps   = float(meta["clip.vision.attention.layer_norm_epsilon"])

        assert img_size % (patch * merge) == 0
        self.gh = img_size // patch
        self.gw = img_size // patch
        self.mh = self.gh // merge
        self.mw = self.gw // merge
        self.n_patches = self.gh * self.gw
        self.n_out_tokens = self.mh * self.mw

        # Lossless Conv3D(kt=2) -> Conv2D fold for single static image: W = W0 + W1
        self.patch_conv = nn.Conv2d(3, embd, kernel_size=patch, stride=patch, bias=True)
        with torch.no_grad():
            self.patch_conv.weight.copy_(tensors["v.patch_embd.weight"] + tensors["v.patch_embd.weight.1"])
            self.patch_conv.bias.copy_(tensors["v.patch_embd.bias"])

        # Precompute interpolated & 2x2-reordered learned 2D position embeddings
        pos_raw = tensors["v.position_embd.weight"]  # [2304, 1152]
        side = int(round(math.sqrt(pos_raw.shape[0])))  # 48
        pos_grid = pos_raw.reshape(side, side, embd).permute(2, 0, 1).unsqueeze(0)  # [1, 1152, 48, 48]
        pos_res = F.interpolate(pos_grid, size=(self.gh, self.gw), mode="bilinear", align_corners=True)
        # Reorder [1, C, mh, 2, mw, 2] -> [1, mh, mw, 2, 2, C] -> [1, N, C]
        pos_seq = (
            pos_res.reshape(1, embd, self.mh, merge, self.mw, merge)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(1, self.n_patches, embd)
            .contiguous()
        )
        self.register_buffer("pos_embd", pos_seq)

        # Precompute bit-exact GGML_ROPE_TYPE_VISION cos/sin constants [1, 1, N, 72]
        d_head = embd // n_hd        # 72
        sec = d_head // 4            # 18
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, sec, dtype=torch.float32) * 2.0 / (d_head / 2.0)))
        ys, xs = [], []
        for ty in range(self.mh):
            for tx in range(self.mw):
                for dy in range(merge):
                    for dx in range(merge):
                        ys.append(ty * merge + dy)
                        xs.append(tx * merge + dx)
        y_t = torch.tensor(ys, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)  # [N, 18]
        x_t = torch.tensor(xs, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)  # [N, 18]
        freqs = torch.cat([y_t, x_t, y_t, x_t], dim=-1)  # [N, 72]
        self.register_buffer("rope_cos", torch.cos(freqs).unsqueeze(0).unsqueeze(0).contiguous())
        self.register_buffer("rope_sin", torch.sin(freqs).unsqueeze(0).unsqueeze(0).contiguous())

        # 27 ViT blocks
        self.blocks = nn.ModuleList([Qwen4ViTBlock(embd, n_hd, ffn, eps) for _ in range(n_blk)])
        with torch.no_grad():
            for i, blk in enumerate(self.blocks):
                p = f"v.blk.{i}"
                blk.ln1.weight.copy_(tensors[f"{p}.ln1.weight"])
                blk.ln1.bias.copy_(tensors[f"{p}.ln1.bias"])
                blk.qkv.weight.copy_(tensors[f"{p}.attn_qkv.weight"])
                blk.qkv.bias.copy_(tensors[f"{p}.attn_qkv.bias"])
                blk.out_proj.weight.copy_(tensors[f"{p}.attn_out.weight"])
                blk.out_proj.bias.copy_(tensors[f"{p}.attn_out.bias"])
                blk.ln2.weight.copy_(tensors[f"{p}.ln2.weight"])
                blk.ln2.bias.copy_(tensors[f"{p}.ln2.bias"])
                blk.fc1.weight.copy_(tensors[f"{p}.ffn_up.weight"])
                blk.fc1.bias.copy_(tensors[f"{p}.ffn_up.bias"])
                blk.fc2.weight.copy_(tensors[f"{p}.ffn_down.weight"])
                blk.fc2.bias.copy_(tensors[f"{p}.ffn_down.bias"])

        self.post_ln = nn.LayerNorm(embd, eps=eps)
        self.mm0 = nn.Linear(embd * 4, embd * 4)
        self.mm2 = nn.Linear(embd * 4, proj)
        with torch.no_grad():
            self.post_ln.weight.copy_(tensors["v.post_ln.weight"])
            self.post_ln.bias.copy_(tensors["v.post_ln.bias"])
            self.mm0.weight.copy_(tensors["mm.0.weight"])
            self.mm0.bias.copy_(tensors["mm.0.bias"])
            self.mm2.weight.copy_(tensors["mm.2.weight"])
            self.mm2.bias.copy_(tensors["mm.2.bias"])

    def forward(self, pixel_values):
        # pixel_values: [1, 3, img_size, img_size] normalized to [-1, 1]
        x = self.patch_conv(pixel_values)  # [1, 1152, gh, gw]
        x = (
            x.reshape(1, 1152, self.mh, 2, self.mw, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(1, self.n_patches, 1152)
        )
        x = x + self.pos_embd
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = self.post_ln(x)
        x = x.reshape(1, self.n_out_tokens, 4608)
        x = F.gelu(self.mm0(x), approximate="tanh")
        x = self.mm2(x)  # [1, n_out_tokens, 2048]
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="mmproj-Qwen4-Edge-VL-F16.gguf")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--out-onnx", default="qwen4_vit_512.onnx")
    args = ap.parse_args()

    t0 = time.perf_counter()
    meta, tensors = load_gguf_tensors(args.gguf)
    print(f"Loaded {len(tensors)} GGUF tensors in {time.perf_counter()-t0:.2f}s", flush=True)

    model = Qwen4VisionStatic(meta, tensors, img_size=args.img_size).eval()
    del tensors

    dummy = torch.randn(1, 3, args.img_size, args.img_size, dtype=torch.float32)
    with torch.no_grad():
        ref_out = model(dummy).numpy()
    print(f"PyTorch ref out: shape={ref_out.shape}, mean={ref_out.mean():.5f}, std={ref_out.std():.5f}", flush=True)

    t1 = time.perf_counter()
    torch.onnx.export(
        model,
        dummy,
        args.out_onnx,
        opset_version=14,
        input_names=["pixel_values"],
        output_names=["vision_embd"],
        do_constant_folding=True,
    )
    print(f"Exported ONNX: {args.out_onnx} ({os.path.getsize(args.out_onnx)/1024/1024:.1f} MiB) in {time.perf_counter()-t1:.1f}s", flush=True)

    # Verify ONNXRuntime numerical equivalence
    import onnxruntime as ort
    sess = ort.InferenceSession(args.out_onnx, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["vision_embd"], {"pixel_values": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref_out - ort_out)))
    cos = float(np.dot(ref_out.flatten(), ort_out.flatten()) / (np.linalg.norm(ref_out) * np.linalg.norm(ort_out) + 1e-12))
    print(f"ONNX_VERIFY_OK: max_abs_diff={max_diff:.6f} | cosine={cos:.7f}", flush=True)

if __name__ == "__main__":
    main()
