"""GGUF 모델들의 크기·VRAM·속도·perplexity·실제 답변을 비교해 마크다운 보고서로 남긴다.

    python -m ft.compare_gguf --llama-cpp ../llama.cpp --data data/sft/eval.jsonl \
        --models outputs/gguf/base-Q4_K_M.gguf outputs/gguf/tuned-F16.gguf outputs/gguf/tuned-Q4_K_M.gguf

GPU 에 다 안 올라가는 모델은 llama.cpp 가 알아서 일부 레이어를 CPU 에 둔다. (그만큼 느려진다)
"""
import argparse
import json
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from ft.common import read_jsonl
from ft.quantize_gguf import find_binary


def vram_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def wait_ready(proc, url, log, timeout=600):
    for _ in range(timeout):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server 가 종료됐습니다:\n{Path(log).read_text(errors='replace')[-2000:]}")
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    raise TimeoutError("llama-server 가 준비되지 않았습니다.")


def chat(url, messages, max_tokens, template_kwargs):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "cache_prompt": False,
            "chat_template_kwargs": template_kwargs}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        res = json.load(r)
    return res["choices"][0]["message"].get("content") or "", res["timings"]


def generate(args, model, prompts, tmp):
    url, log = f"http://127.0.0.1:{args.port}", f"{tmp}/server.log"
    before = vram_used_mb()
    with open(log, "w") as f:
        proc = subprocess.Popen([find_binary(args.llama_cpp, "llama-server"), "-m", model, "-c", str(args.ctx),
                                 "-np", "1", "--jinja", "--port", str(args.port), *gpu_args(args)],
                                stdout=f, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc, url, log)
            chat(url, prompts[0], 8, args.chat_template_kwargs)  # 워밍업
            results = [chat(url, p, args.max_tokens, args.chat_template_kwargs) for p in prompts]
            after = vram_used_mb()
        finally:
            proc.terminate()
            proc.wait()
    tokens = sum(t["predicted_n"] for _, t in results)
    speed = tokens / (sum(t["predicted_ms"] for _, t in results) / 1000)
    return [a for a, _ in results], speed, None if before is None else (after - before) / 1024


def gpu_args(args):
    return ["-ngl", str(args.ngl)] if args.ngl is not None else []


def perplexity(args, model, text_file):
    r = subprocess.run([find_binary(args.llama_cpp, "llama-perplexity"), "-m", model, "-f", text_file,
                        "-c", "512", *gpu_args(args)], capture_output=True, text=True, errors="replace")
    m = re.search(r"Final estimate: PPL = ([\d.]+)", r.stdout + r.stderr)
    if not m:
        print(f"  perplexity 를 재지 못했습니다: {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
    return float(m.group(1)) if m else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--data", required=True, help="학습에 쓰지 않은 SFT jsonl")
    p.add_argument("--llama-cpp", required=True)
    p.add_argument("--num-prompts", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--ngl", type=int, help="GPU 레이어 수를 직접 지정 (기본: 자동)")
    p.add_argument("--chat-template-kwargs", type=json.loads, default={"enable_thinking": False})
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--out", default="outputs/quant_report.md")
    args = p.parse_args()

    rows = read_jsonl(args.data)
    prompts, refs = [], []
    for r in rows[: args.num_prompts]:
        i = next(i for i, m in enumerate(r["messages"]) if m["role"] == "assistant")
        prompts.append(r["messages"][:i])
        refs.append(r["messages"][i]["content"])
    fmt = lambda v, spec: "-" if v is None else format(v, spec)
    table, answers = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        text = Path(tmp) / "eval.txt"
        text.write_text("\n\n".join(m["content"] for r in rows for m in r["messages"]), encoding="utf-8")
        for model in args.models:
            name = Path(model).stem
            print(f"== {name}", flush=True)
            answers[name], speed, vram = generate(args, model, prompts, tmp)
            ppl = perplexity(args, model, str(text))
            table.append(f"| {name} | {Path(model).stat().st_size / 1e9:.2f} | {fmt(vram, '.1f')} | {speed:.1f} | {fmt(ppl, '.3f')} |")
            print(table[-1], flush=True)
    lines = ["# 양자화 비교", "", "| 모델 | 파일(GB) | VRAM(GB) | 생성 tok/s | PPL(낮을수록 좋음) |", "|---|---|---|---|---|", *table]
    for i, prompt in enumerate(prompts):
        lines += ["", f"## 질문 {i + 1}", "", prompt[-1]["content"], "", "**정답 예시**", "", refs[i]]
        for name, outs in answers.items():
            lines += ["", f"**{name}**", "", outs[i]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"보고서: {args.out}")


if __name__ == "__main__":
    main()
