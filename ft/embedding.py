"""임베딩 인코딩(풀링)과 대조학습 loss."""
import torch
import torch.nn.functional as F

from ft.common import DEVICE, autocast


def pool(hidden, mask, how):
    if how == "cls":  # BGE-M3, KURE
        return hidden[:, 0]
    if how == "last":  # Qwen3-Embedding (오른쪽 패딩 기준)
        return hidden[torch.arange(len(hidden), device=hidden.device), mask.sum(1) - 1]
    if how == "mean":
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1)
    raise ValueError(f"알 수 없는 pooling: {how}")


def encode(model, tok, texts, max_len, pooling):
    b = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
    with autocast():
        hidden = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
    return F.normalize(pool(hidden.float(), b["attention_mask"], pooling), dim=-1)


def info_nce(q, d, doc_texts, positives, temperature):
    """q[i] 의 정답은 d[i]. 나머지 문서(다른 질의의 정답 + hard negative)는 모두 오답이다.

    positives[i] 는 i 번 질의의 정답으로 알려진 텍스트 집합. 배치 안에 같은 텍스트가 또 있으면
    오답으로 밀어내지 않도록 가린다.
    """
    scores = q @ d.T / temperature
    mask = torch.tensor(
        [[j != i and text in positives[i] for j, text in enumerate(doc_texts)] for i in range(len(q))],
        device=scores.device,
    )
    return F.cross_entropy(scores.masked_fill(mask, float("-inf")), torch.arange(len(q), device=q.device))


def cached_step(model, tok, queries, docs, positives, cfg):
    """GradCache: 배치 크기(=in-batch 오답 수)를 VRAM 과 분리한다.

    1) 그래프 없이 전부 인코딩 2) 임베딩에 대한 gradient 계산 3) 조금씩 다시 인코딩하며 역전파.
    결과는 한 번에 역전파한 것과 같다. (dropout 은 꺼져 있어야 한다)
    """
    size, texts = cfg["mini_batch_size"], queries + docs
    lens = [cfg["max_query_len"]] * len(queries) + [cfg["max_doc_len"]] * len(docs)
    chunks = []
    for start, stop in ((0, len(queries)), (len(queries), len(texts))):
        chunks += [(s, min(s + size, stop)) for s in range(start, stop, size)]
    run = lambda s, e: encode(model, tok, texts[s:e], lens[s], cfg["pooling"])
    with torch.no_grad():
        emb = torch.cat([run(s, e) for s, e in chunks])
    emb.requires_grad_()
    loss = info_nce(emb[: len(queries)], emb[len(queries):], docs, positives, cfg["temperature"])
    loss.backward()
    for s, e in chunks:
        run(s, e).backward(emb.grad[s:e])
    return loss.item()


@torch.no_grad()
def encode_all(model, tok, texts, max_len, pooling, batch_size):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # 패딩 낭비 줄이기
    parts = [
        encode(model, tok, [texts[i] for i in order[s : s + batch_size]], max_len, pooling).cpu()
        for s in range(0, len(order), batch_size)
    ]
    out = torch.cat(parts)
    return out[torch.argsort(torch.tensor(order))]


def retrieval_metrics(model, tok, rows, cfg):
    """eval 의 모든 positive/negative 를 말뭉치로 놓고 질의별 정답 순위를 잰다."""
    was_training = model.training
    model.eval()
    relevant = {}
    for r in rows:
        relevant.setdefault(r["query"], set()).add(r["positive"])
    corpus = sorted({t for r in rows for t in [r["positive"], *r.get("negatives", [])]})
    queries = list(relevant)
    q = encode_all(model, tok, [cfg["query_prefix"] + t for t in queries], cfg["max_query_len"], cfg["pooling"], cfg["eval_batch_size"])
    d = encode_all(model, tok, [cfg["doc_prefix"] + t for t in corpus], cfg["max_doc_len"], cfg["pooling"], cfg["eval_batch_size"])
    index = {t: i for i, t in enumerate(corpus)}
    out = {"recall@1": 0.0, "recall@5": 0.0, "recall@10": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}
    for s in range(0, len(queries), 256):
        top = (q[s : s + 256] @ d.T).topk(min(10, len(corpus))).indices.tolist()
        for query, ranked in zip(queries[s : s + 256], top):
            gold = {index[t] for t in relevant[query]}
            hits = [rank for rank, doc in enumerate(ranked) if doc in gold]
            for k in (1, 5, 10):
                out[f"recall@{k}"] += sum(h < k for h in hits) / len(gold)
            out["mrr@10"] += 1 / (hits[0] + 1) if hits else 0
            gain = lambda ranks: sum(1 / torch.log2(torch.tensor(r + 2.0)).item() for r in ranks)
            out["ndcg@10"] += gain(hits) / gain(range(min(10, len(gold))))
    model.train(was_training)
    return {k: v / len(queries) for k, v in out.items()} | {"queries": len(queries), "corpus": len(corpus)}


def show(metrics):
    return "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items())
