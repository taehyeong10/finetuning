"""LoRA/QLoRA 지시튜닝(SFT). 순수 PyTorch 학습 루프.

    python -m ft.train_sft --config configs/sft_gemma4_12b.yaml
"""
import inspect
import math
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ft.common import (
    DEVICE, add_lora, autocast, build_optimizer, enable_gradient_checkpointing, load_config,
    load_model, load_tokenizer, read_jsonl, save, seed_everything, split_train_eval, vram_peak_gb,
)

IGNORE = -100


def encode_turns(tok, messages, max_len, template_kwargs):
    """assistant 턴마다 (프롬프트, 답변) 예제 하나를 만들고, 답변 토큰에만 loss 를 건다.

    형식은 전부 토크나이저의 chat template 에서 얻는다. 프롬프트는 추론 때와 똑같이
    add_generation_prompt=True 로 렌더링하고, 턴 종료 표시는 전체 렌더링에서 답변 뒤에 붙는
    문자열로 알아낸다. (생성 프롬프트에만 빈 thinking 블록을 붙이는 템플릿이 있어서 전체
    대화를 한 번에 렌더링하면 추론 때와 다른 문자열을 학습하게 된다)
    """
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        answer = msg["content"].strip()
        prompt = tok.apply_chat_template(
            messages[:i], tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        full = tok.apply_chat_template(messages[: i + 1], tokenize=False, **template_kwargs)
        if answer not in full:
            raise ValueError("chat template 이 답변 내용을 바꿔서 라벨 위치를 정할 수 없습니다: " + answer[:80])
        end = full[full.rindex(answer) + len(answer):].rstrip() or tok.eos_token
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        a = tok(answer + end, add_special_tokens=False)["input_ids"]
        if answer and len(p) + len(a) <= max_len:
            yield {"input_ids": p + a, "labels": [IGNORE] * len(p) + a}
        else:
            yield None


def build_examples(tok, rows, cfg, name):
    max_len, kwargs = cfg["max_len"], cfg["chat_template_kwargs"]
    out = [ex for row in rows for ex in encode_turns(tok, row["messages"], max_len, kwargs)]
    kept = [ex for ex in out if ex]
    print(f"[{name}] {len(kept)}개 예제 (비었거나 {max_len} 토큰 초과로 제외: {len(out) - len(kept)}개)")
    if not kept:
        raise ValueError(f"{name} 예제가 없습니다. 데이터와 max_len 을 확인하세요.")
    return kept


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda seq, v: seq + [v] * (n - len(seq))
    return {
        "input_ids": torch.tensor([pad(b["input_ids"], pad_id) for b in batch]),
        "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
        "labels": torch.tensor([pad(b["labels"], IGNORE) for b in batch]),
    }


def loss_sum(model, batch):
    """답변 토큰 loss 의 합과 토큰 수.

    모델이 logits_to_keep 을 지원하면 답변을 예측하는 위치의 로짓만 만든다. vocab 이 26만이면
    전체 로짓이 1024 토큰에 약 1GB(float32)라서 차이가 크다.
    """
    batch = {k: v.to(DEVICE) for k, v in batch.items()}
    target = batch["labels"][:, 1:]
    keep = (target != IGNORE).any(0).nonzero().squeeze(1)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    partial_logits = "logits_to_keep" in inspect.signature(base.forward).parameters
    extra = {"logits_to_keep": keep} if partial_logits else {}
    with autocast():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                       use_cache=False, **extra).logits
    if not partial_logits:
        logits = logits[:, keep]
    target = target[:, keep]
    loss = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), ignore_index=IGNORE, reduction="sum")
    return loss, int((target != IGNORE).sum())


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        loss, n = loss_sum(model, batch)
        total, count = total + loss.item(), count + n
    model.train()
    return total / count


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    tok = load_tokenizer(cfg["model"])
    train_rows, eval_rows = split_train_eval(
        read_jsonl(cfg["train_file"]), cfg["eval_file"], cfg["eval_size"], cfg["seed"]
    )
    train = build_examples(tok, train_rows, cfg, "train")
    evals = build_examples(tok, eval_rows, cfg, "eval")
    fn = partial(collate, pad_id=tok.pad_token_id)
    loader = DataLoader(train, cfg["batch_size"], shuffle=True, collate_fn=fn)
    eval_loader = DataLoader(evals, cfg["batch_size"], collate_fn=fn)

    model = load_model(cfg["model"], "causal", four_bit=cfg["load_in_4bit"])
    model = add_lora(model, cfg["lora"], "causal")
    if cfg["gradient_checkpointing"]:
        enable_gradient_checkpointing(model)
    accum = cfg["grad_accum"]
    total_steps = math.ceil(len(loader) / accum) * cfg["epochs"]
    opt, sched, params = build_optimizer(model, cfg["lr"], cfg["weight_decay"], total_steps, cfg["warmup_ratio"])

    best = evaluate(model, eval_loader)
    print(f"학습 전 eval loss {best:.4f} (ppl {math.exp(best):.2f}) | 총 {total_steps} step")
    model.train()
    step, t0 = 0, time.time()
    for epoch in range(cfg["epochs"]):
        window = []
        for i, batch in enumerate(loader, 1):
            window.append(batch)
            if len(window) < accum and i < len(loader):
                continue
            # 누적 구간 전체의 답변 토큰 수로 나눠야 길이가 다른 배치가 같은 비중을 갖는다.
            n_tokens = sum(int((b["labels"][:, 1:] != IGNORE).sum()) for b in window)
            running = 0.0
            for b in window:
                loss, _ = loss_sum(model, b)
                (loss / n_tokens).backward()
                running += loss.item() / n_tokens
            window = []
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % cfg["log_every"] == 0:
                print(f"epoch {epoch + 1} step {step}/{total_steps} loss {running:.4f} "
                      f"grad {norm:.2f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / step:.2f}s/step VRAM {vram_peak_gb():.1f}GB", flush=True)
            if step % cfg["eval_every"] == 0 or step == total_steps:
                val = evaluate(model, eval_loader)
                print(f"  eval loss {val:.4f} (ppl {math.exp(val):.2f})", flush=True)
                save(model, tok, f"{cfg['output_dir']}/last")
                if val < best:
                    best = val
                    save(model, tok, f"{cfg['output_dir']}/best")
                    print("  -> best 저장")
    print(f"완료. best eval loss {best:.4f}, 저장 위치 {cfg['output_dir']}")


if __name__ == "__main__":
    main()
