"""허깅페이스의 실제 한국어 데이터셋을 받아 임베딩 학습용 jsonl 을 만든다.

    python -m rag.load_data
    python -m rag.load_data --sources klue_mrc=3000 miracl_ko=1000   # 출처=최대 개수

| 출처        | 라이선스     | 내용                                          |
|-------------|--------------|-----------------------------------------------|
| klue_mrc    | CC-BY-SA-4.0 | 뉴스·위키 문서와 사람이 만든 질문 (klue/klue) |
| miracl_ko   | Apache-2.0   | 위키 검색 질의 (한국어 번역본)                |
| ko_triplet  | 표기 없음    | 한국어 triplet 74만 개, 직접 지정할 때만 사용 |

평가셋은 KLUE 공식 validation 에서 만든다.
"""
import argparse
import random
import re

from datasets import load_dataset

from .common import write_jsonl

CHUNK_CHARS = 400  # max_doc_len 512 토큰 안에 들어오는 길이
DEFAULTS = {"klue_mrc": 20000, "miracl_ko": 3000}


def split_chunks(text, size=CHUNK_CHARS):
    """문장 경계에서 끊어 size 자 안팎의 조각으로 나눈다. [(시작 위치, 조각)]"""
    chunks, start = [], 0
    ends = [m.end() for m in re.finditer(r"[.!?。]['\"”’)]*\s*|\n+", text)] + [len(text)]
    prev = 0
    for end in ends:
        if end - start > size and prev > start:
            chunks.append((start, text[start:prev]))
            start = prev
        while end - start > size * 1.5:  # 문장 부호 없이 긴 구간
            chunks.append((start, text[start : start + size]))
            start += size
        prev = end
    if text[start:].strip():
        chunks.append((start, text[start:]))
    return [(s, c.strip()) for s, c in chunks if c.strip()]


def klue_items(split):
    """질문마다 정답 조각과, 같은 문서에서 답이 없는 조각들을 돌려준다.

    KLUE 는 답이 없는 질문(is_impossible)의 answers 에도 그럴듯한 오답을 채워 두었다.
    그 값은 절대 정답으로 쓰면 안 된다.
    """
    for row in load_dataset("klue/klue", "mrc", split=split):
        chunks = split_chunks(row["context"])
        item = {"question": row["question"].strip(), "title": row["title"], "answer": None, "gold": None}
        if row["is_impossible"]:
            yield item | {"others": [c for _, c in chunks]}
            continue
        texts = [t.strip() for t in row["answers"]["text"]]
        start = row["answers"]["answer_start"][0]
        gold = next((c for s, c in reversed(chunks) if s <= start), None)
        answer = min(texts, key=len)
        if not answer or gold is None or answer not in gold:
            continue  # 답이 조각 경계에 걸린 경우
        yield item | {"answer": texts[0], "gold": gold, "others": [c for _, c in chunks if answer not in c]}


def with_title(title, chunk):
    return f"{title}\n{chunk}"


def klue_embedding(split, limit, rng):
    # 같은 문서의 다른 조각은 주제가 같지만 답이 없어서 좋은 hard negative 다.
    rows = [
        {"query": it["question"], "positive": with_title(it["title"], it["gold"]),
         "negatives": [with_title(it["title"], c) for c in it["others"]]}
        for it in klue_items(split) if it["answer"]
    ]
    rng.shuffle(rows)
    return rows[:limit]


def triplets(dataset, config, cols, limit, rng):
    ds = load_dataset(dataset, config, split="train")
    ds = ds.shuffle(seed=rng.randrange(2**31)).select(range(min(limit, len(ds))))
    q, p, n = cols
    return [{"query": r[q], "positive": r[p], "negatives": [r[n]] if r[n] else []}
            for r in ds if r[q] and r[p] and r[p] != r[n]]


def build(sources, eval_size, rng):
    train, evals = [], klue_embedding("validation", eval_size, rng)
    for name, limit in sources.items():
        if name == "klue_mrc":
            rows = klue_embedding("train", limit, rng)
        elif name == "miracl_ko":
            rows = triplets("nlpai-lab/miracl-multilingual-triplets", "ko", ("query", "positive", "negative"), limit, rng)
        elif name == "ko_triplet":
            rows = triplets("nlpai-lab/ko-triplet-v1.0", None, ("query", "document", "hard_negative"), limit, rng)
        else:
            raise ValueError(f"쓸 수 없는 출처: {name}")
        print(f"  {name}: {len(rows)}개")
        train += rows
    # 평가 문서나 질문이 학습에 섞이면 점수가 부풀려진다.
    seen = {r["query"] for r in evals} | {r["positive"] for r in evals}
    return [r for r in train if r["query"] not in seen and r["positive"] not in seen], evals


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", metavar="출처=개수")
    p.add_argument("--eval-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/rag")
    args = p.parse_args()
    sources = {k: int(v) for k, v in (s.split("=") for s in args.sources)} if args.sources else DEFAULTS
    rng = random.Random(args.seed)
    train, evals = build(sources, args.eval_size, rng)
    rng.shuffle(train)
    write_jsonl(f"{args.out}/train.jsonl", train)
    write_jsonl(f"{args.out}/eval.jsonl", evals)
    print(f"{args.out}: train {len(train)}개, eval {len(evals)}개")


if __name__ == "__main__":
    main()
