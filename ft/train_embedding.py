"""RAG 검색용 임베딩 파인튜닝 (InfoNCE + in-batch/hard negative). 순수 PyTorch 학습 루프.

    python -m ft.train_embedding --config configs/embedding_qwen3_0.6b.yaml
"""
import random
import time

import torch
from torch.utils.data import DataLoader

from ft.common import (
    add_lora, build_optimizer, enable_gradient_checkpointing, load_config, load_model,
    load_tokenizer, read_jsonl, save, seed_everything, split_train_eval, vram_peak_gb,
)
from ft.embedding import cached_step, retrieval_metrics, show


def split_by_query(rows, cfg):
    """같은 질의가 train 과 eval 양쪽에 들어가지 않게 질의 단위로 나눈다."""
    if cfg["eval_file"]:
        return rows, read_jsonl(cfg["eval_file"])
    keys = [{"query": q} for q in dict.fromkeys(r["query"] for r in rows)]
    _, held = split_train_eval(keys, None, cfg["eval_size"], cfg["seed"])
    held = {k["query"] for k in held}
    return [r for r in rows if r["query"] not in held], [r for r in rows if r["query"] in held]


def disable_dropout(model):
    # GradCache 는 같은 입력을 두 번 인코딩하므로 결과가 결정적이어야 한다.
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    tok = load_tokenizer(cfg["model"])
    train, evals = split_by_query(read_jsonl(cfg["train_file"]), cfg)
    print(f"train {len(train)}개, eval {len(evals)}개")
    positives = {}
    for r in train:
        positives.setdefault(r["query"], set()).add(cfg["doc_prefix"] + r["positive"])

    lora = cfg["lora"]
    # 전체 학습은 가중치를 float32 로 두고 autocast 로 계산해야 작은 lr 업데이트가 사라지지 않는다.
    model = load_model(cfg["model"], "encoder", four_bit=cfg["load_in_4bit"],
                       dtype=torch.bfloat16 if lora else torch.float32)
    if lora:
        model = add_lora(model, lora, "encoder")
    elif cfg["load_in_4bit"]:
        raise ValueError("load_in_4bit 은 lora 설정과 함께 써야 합니다.")
    if cfg["gradient_checkpointing"]:
        enable_gradient_checkpointing(model)
    disable_dropout(model)

    loader = DataLoader(train, cfg["batch_size"], shuffle=True, collate_fn=list,
                        drop_last=len(train) >= cfg["batch_size"])
    total_steps = len(loader) * cfg["epochs"]
    opt, sched, params = build_optimizer(model, cfg["lr"], cfg["weight_decay"], total_steps, cfg["warmup_ratio"])

    metrics = retrieval_metrics(model, tok, evals, cfg)
    best = metrics["ndcg@10"]
    print(f"학습 전  {show(metrics)}")
    model.train()
    step, t0 = 0, time.time()
    for epoch in range(cfg["epochs"]):
        for rows in loader:
            queries = [cfg["query_prefix"] + r["query"] for r in rows]
            docs = [r["positive"] for r in rows]
            for r in rows:
                negs = r.get("negatives", [])
                docs += random.sample(negs, min(cfg["num_negatives"], len(negs)))
            docs = [cfg["doc_prefix"] + t for t in docs]
            loss = cached_step(model, tok, queries, docs, [positives[r["query"]] for r in rows], cfg)
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % cfg["log_every"] == 0:
                print(f"epoch {epoch + 1} step {step}/{total_steps} loss {loss:.4f} grad {norm:.2f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.2f}s/step "
                      f"VRAM {vram_peak_gb():.1f}GB", flush=True)
            if step % cfg["eval_every"] == 0 or step == total_steps:
                metrics = retrieval_metrics(model, tok, evals, cfg)
                print(f"  {show(metrics)}", flush=True)
                save(model, tok, f"{cfg['output_dir']}/last")
                if metrics["ndcg@10"] > best:
                    best = metrics["ndcg@10"]
                    save(model, tok, f"{cfg['output_dir']}/best")
                    print("  -> best 저장")
    print(f"완료. best ndcg@10 {best:.4f}, 저장 위치 {cfg['output_dir']}")


if __name__ == "__main__":
    main()
