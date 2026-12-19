#!/usr/bin/env python3
"""Minimal OpenAI-compatible Python client for Qwen4-Edge-VL (text, thinking, and vision)."""
import argparse, base64, json, mimetypes, urllib.request

def chat(base_url, model, prompt, image_path=None, thinking=False, max_tokens=512):
    if image_path:
        mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
        b64 = base64.b64encode(open(image_path, "rb").read()).decode("ascii")
        user_content = [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]
    else:
        user_content = prompt

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an accurate, concise embedded Linux and multimodal AI assistant."},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.6 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.8,
        "top_k": 20,
        "presence_penalty": 0.0 if thinking else 1.5,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        res = json.loads(r.read().decode("utf-8"))
    msg = res["choices"][0]["message"]
    tim = res.get("timings", {})
    if msg.get("reasoning_content"):
        print("[Thinking]\n" + msg["reasoning_content"] + "\n")
    print("[Response]\n" + (msg.get("content") or ""))
    if tim:
        print(f"\n[Timings] pp={tim.get('prompt_per_second',0):.2f} tok/s | tg={tim.get('predicted_per_second',0):.2f} tok/s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-8.8b-a2.7b-edge-vl")
    ap.add_argument("--prompt", default="Explain how to monitor Linux thermal zones in C.")
    ap.add_argument("--image", default=None)
    ap.add_argument("--thinking", action="store_true")
    args = ap.parse_args()
    chat(args.base_url, args.model, args.prompt, args.image, args.thinking)
