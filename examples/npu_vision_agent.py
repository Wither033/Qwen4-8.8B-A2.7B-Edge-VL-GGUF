#!/usr/bin/env python3
"""
Hybrid Edge Vision Agent (RK3588 NPU Real-Time YOLO11n + Local Qwen4-Edge-VL Brain)
- Runs lightweight INT8 YOLO11n on RK3588 NPU Core 0 (~30 ms / 32+ FPS, ~100 MiB RAM)
- Zero contention with Qwen4-Edge-VL running on performance CPU cores (e.g. taskset -c 4-7)
- Supports --image, --camera (/dev/video0 or RTSP), and --send-roi
"""
import argparse, base64, json, os, time, urllib.request
import cv2
import numpy as np
from rknnlite.api import RKNNLite

COCO_NAMES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard",
    "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase",
    "scissors","teddy bear","hair drier","toothbrush"
]

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape[1] - nw) / 2.0, (new_shape[0] - nh) / 2.0
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(
        resized, int(round(dh - 0.1)), int(round(dh + 0.1)),
        int(round(dw - 0.1)), int(round(dw + 0.1)),
        cv2.BORDER_CONSTANT, value=color,
    )
    return out, r, (dw, dh)

def decode_yolo11_outputs(outputs, orig_shape, ratio, pad, conf_thres=0.35, iou_thres=0.45):
    reg_max = 16
    dfl_proj = np.arange(reg_max, dtype=np.float32)
    all_boxes, all_scores, all_classes = [], [], []
    for s_idx in range(3):
        box_raw = outputs[s_idx * 2][0]
        cls_raw = outputs[s_idx * 2 + 1][0]
        _, gh, gw = cls_raw.shape
        stride = 640 // gh
        cls_scores = cls_raw.max(axis=0)
        cls_ids = cls_raw.argmax(axis=0)
        ys, xs = np.where(cls_scores >= conf_thres)
        if len(ys) == 0:
            continue
        b = box_raw[:, ys, xs].T.reshape(-1, 4, reg_max)
        b_exp = np.exp(b - b.max(axis=-1, keepdims=True))
        ltrb = ((b_exp / b_exp.sum(axis=-1, keepdims=True)) * dfl_proj).sum(axis=-1) * stride
        cx, cy = (xs + 0.5) * stride, (ys + 0.5) * stride
        H, W = orig_shape[:2]
        x1 = np.clip((cx - ltrb[:, 0] - pad[0]) / ratio, 0, W)
        y1 = np.clip((cy - ltrb[:, 1] - pad[1]) / ratio, 0, H)
        x2 = np.clip((cx + ltrb[:, 2] - pad[0]) / ratio, 0, W)
        y2 = np.clip((cy + ltrb[:, 3] - pad[1]) / ratio, 0, H)
        all_boxes.append(np.stack([x1, y1, x2 - x1, y2 - y1], axis=1))
        all_scores.append(cls_scores[ys, xs])
        all_classes.append(cls_ids[ys, xs])
    if not all_boxes:
        return []
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)
    dets = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        keep = cv2.dnn.NMSBoxes(boxes[idx].tolist(), scores[idx].tolist(), conf_thres, iou_thres)
        if len(keep) == 0:
            continue
        for k in np.array(keep).flatten():
            i = idx[k]
            x, y, w, h = boxes[i]
            dets.append({
                "class": COCO_NAMES[int(c)] if int(c) < len(COCO_NAMES) else str(int(c)),
                "conf": round(float(scores[i]), 3),
                "bbox_xyxy": [int(x), int(y), int(x + w), int(y + h)],
            })
    dets.sort(key=lambda d: d["conf"], reverse=True)
    return dets

class RKNNYolo11:
    def __init__(self, model_path, core_mask=RKNNLite.NPU_CORE_0):
        self.rknn = RKNNLite(verbose=False)
        assert self.rknn.load_rknn(model_path) == 0, f"Failed to load {model_path}"
        assert self.rknn.init_runtime(core_mask=core_mask) == 0, "NPU init_runtime failed"

    def detect(self, bgr_img, conf_thres=0.35):
        lb, ratio, pad = letterbox(bgr_img, (640, 640))
        inp = np.expand_dims(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB), axis=0)
        t0 = time.perf_counter()
        outs = self.rknn.inference(inputs=[inp])
        ms = (time.perf_counter() - t0) * 1000.0
        return decode_yolo11_outputs(outs, bgr_img.shape, ratio, pad, conf_thres=conf_thres), ms

    def close(self):
        self.rknn.release()

def ask_llm(dets, ms, shape, url, model, roi_bgr=None):
    payload_info = {"frame_size": [shape[1], shape[0]], "npu_latency_ms": round(ms, 2), "detections": dets}
    prompt = (
        "You are an edge vision reasoning controller. Given the real-time NPU detections below:\n"
        f"{json.dumps(payload_info, ensure_ascii=False)}\n"
        'Output ONLY a valid JSON object: {"scene_summary": string, "alert_level": "NORMAL"|"ATTENTION"|"ALERT", "recommended_action": string}.'
    )
    if roi_bgr is not None:
        _, buf = cv2.imencode(".jpg", roi_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}, {"type": "text", "text": prompt}]
    else:
        content = prompt
    req = urllib.request.Request(
        url,
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 384,
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rknn", required=True, help="Path to yolo11n_rk3588_int8.rknn")
    ap.add_argument("--image", default=None)
    ap.add_argument("--camera", default=None, help="Camera index/device or RTSP URL")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-8.8b-a2.7b-edge-vl")
    ap.add_argument("--ask-llm", action="store_true")
    ap.add_argument("--send-roi", action="store_true")
    args = ap.parse_args()

    eng = RKNNYolo11(args.rknn, core_mask=RKNNLite.NPU_CORE_0)
    try:
        if args.camera is not None:
            src = int(args.camera) if args.camera.isdigit() else args.camera
            cap = cv2.VideoCapture(src)
            assert cap.isOpened(), f"Cannot open {src}"
            last_t = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                dets, ms = eng.detect(frame)
                print(f"[NPU] {ms:.1f}ms ({1000/ms:.0f} FPS) | {[(d['class'], d['conf']) for d in dets]}")
                if args.ask_llm and dets and time.time() - last_t > 15.0:
                    print("[LLM]", ask_llm(dets, ms, frame.shape, args.llm_url, args.model))
                    last_t = time.time()
        elif args.image:
            img = cv2.imread(args.image)
            dets, ms = eng.detect(img)
            print(f"[NPU] {ms:.2f}ms ({1000/ms:.1f} FPS) | {dets}")
            if args.ask_llm:
                roi = None
                if args.send_roi and dets:
                    x1, y1, x2, y2 = dets[0]["bbox_xyxy"]
                    roi = img[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                print("[LLM]", ask_llm(dets, ms, img.shape, args.llm_url, args.model, roi_bgr=roi))
    finally:
        eng.close()

if __name__ == "__main__":
    main()
