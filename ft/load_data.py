"""허깅페이스의 실제 한국어 데이터셋을 받아 학습용 jsonl 을 만든다.

    python -m ft.load_data embedding
    python -m ft.load_data sft
    python -m ft.load_data sft --sources klue_mrc=3000 kullm_v2=1000   # 출처=최대 개수

| 출처        | 용도           | 라이선스     | 내용                                          |
|-------------|----------------|--------------|-----------------------------------------------|
| klue_mrc    | embedding, sft | CC-BY-SA-4.0 | 뉴스·위키 문서와 사람이 만든 질문 (klue/klue) |
| miracl_ko   | embedding      | Apache-2.0   | 위키 검색 질의 (한국어 번역본)                |
| ko_triplet  | embedding      | 표기 없음    | 한국어 triplet 74만 개, 직접 지정할 때만 사용 |
| kullm_v2    | sft            | Apache-2.0   | 일반 지시문 (GPT4ALL·Dolly·Vicuna 번역)       |

평가셋은 KLUE 공식 validation 에서 만든다. SFT 는 여기에 kullm 일부를 떼어 섞는다.
"""
import argparse
import random
import re
from collections import Counter

from datasets import load_dataset

from ft.common import write_jsonl

CHUNK_CHARS = 400  # 문서 3개를 넣어도 대부분 1024 토큰 안에 들어오는 길이
NO_ANSWER = "제공된 문서에서 답을 찾을 수 없습니다."
RAG_SYSTEM = (
    "주어진 문서만 근거로 질문에 짧고 정확하게 답하세요. "
    f"문서에 답이 없으면 \"{NO_ANSWER}\"라고 답하세요."
)
DEFAULTS = {
    "embedding": {"klue_mrc": 20000, "miracl_ko": 3000},
    "sft": {"klue_mrc": 10000, "kullm_v2": 5000},
}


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


def klue_sft(split, limit, rng, no_answer_ratio=0.2, num_docs=3):
    """문서 num_docs 개 이하 + 질문 -> 답. 일부는 답이 없는 질문이라 모른다고 답해야 한다."""
    items = list(klue_items(split))
    rng.shuffle(items)
    pool = [with_title(it["title"], c) for it in items for c in it["others"]]
    yes, no = [it for it in items if it["answer"]], [it for it in items if not it["answer"]]
    n_no = min(int(limit * no_answer_ratio), len(no))
    rows = []
    for it in yes[: limit - n_no] + no[:n_no]:
        docs = [with_title(it["title"], c) for c in ([it["gold"]] if it["gold"] else [])]
        near = [with_title(it["title"], c) for c in it["others"]]
        docs += rng.sample(near, min(num_docs - len(docs), len(near)))
        if len(docs) < num_docs:
            # 다른 기사로 채운다. 우연히 답이 들어 있으면 문서 구성이 모호해지므로 뺀다.
            extra = rng.choice(pool)
            if extra not in docs and not (it["answer"] and it["answer"] in extra):
                docs.append(extra)
        rng.shuffle(docs)
        body = "\n\n".join(f"[문서 {i}]\n{d}" for i, d in enumerate(docs, 1))
        rows.append({"messages": [
            {"role": "system", "content": RAG_SYSTEM},
            {"role": "user", "content": f"{body}\n\n질문: {it['question']}"},
            {"role": "assistant", "content": it["answer"] or NO_ANSWER},
        ], "source": "klue_mrc"})
    return rows


def kullm(limit, rng):
    ds = load_dataset("nlpai-lab/kullm-v2", split="train").shuffle(seed=rng.randrange(2**31))
    rows, seen = [], set()
    for r in ds:
        question = "\n\n".join(t.strip() for t in (r["instruction"], r["input"]) if t and t.strip())
        answer = (r["output"] or "").strip()
        if not question or len(answer) < 2 or question in seen:
            continue
        if re.search(r"청크 ?\d", question + answer):  # 원본 전처리에서 남은 "(청크 3/3)" 류 찌꺼기
            continue
        seen.add(question)
        rows.append({"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
                     "source": "kullm_v2"})
        if len(rows) == limit:
            break
    return rows


def build_embedding(sources, eval_size, rng):
    train, evals = [], klue_embedding("validation", eval_size, rng)
    for name, limit in sources.items():
        if name == "klue_mrc":
            rows = klue_embedding("train", limit, rng)
        elif name == "miracl_ko":
            rows = triplets("nlpai-lab/miracl-multilingual-triplets", "ko", ("query", "positive", "negative"), limit, rng)
        elif name == "ko_triplet":
            rows = triplets("nlpai-lab/ko-triplet-v1.0", None, ("query", "document", "hard_negative"), limit, rng)
        else:
            raise ValueError(f"embedding 에 쓸 수 없는 출처: {name}")
        print(f"  {name}: {len(rows)}개")
        train += rows
    # 평가 문서나 질문이 학습에 섞이면 점수가 부풀려진다.
    seen = {r["query"] for r in evals} | {r["positive"] for r in evals}
    return [r for r in train if r["query"] not in seen and r["positive"] not in seen], evals


def build_sft(sources, eval_size, rng):
    train, evals = [], []
    share = eval_size // len(sources)
    for name, limit in sources.items():
        if name == "klue_mrc":
            rows, held = klue_sft("train", limit, rng), klue_sft("validation", share, rng)
        elif name == "kullm_v2":
            rows = kullm(limit + share, rng)
            rows, held = rows[share:], rows[:share]
        else:
            raise ValueError(f"sft 에 쓸 수 없는 출처: {name}")
        print(f"  {name}: {len(rows)}개")
        train += rows
        evals += held
    rng.shuffle(evals)
    return train, evals


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=list(DEFAULTS))
    p.add_argument("--sources", nargs="+", metavar="출처=개수")
    p.add_argument("--eval-size", type=int, help="기본: embedding 1000, sft 200")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", help="기본: data/<task>")
    args = p.parse_args()
    sources = DEFAULTS[args.task]
    if args.sources:
        sources = {k: int(v) for k, v in (s.split("=") for s in args.sources)}
    rng = random.Random(args.seed)
    build = build_embedding if args.task == "embedding" else build_sft
    train, evals = build(sources, args.eval_size or {"embedding": 1000, "sft": 200}[args.task], rng)
    rng.shuffle(train)
    out = args.out or f"data/{args.task}"
    write_jsonl(f"{out}/train.jsonl", train)
    write_jsonl(f"{out}/eval.jsonl", evals)
    print(f"{out}: train {len(train)}개, eval {len(evals)}개")
    if args.task == "sft":
        count = Counter(r["messages"][-1]["content"] == NO_ANSWER for r in train)
        print(f"  '문서에 없음' 답변: {count[True]}개")


if __name__ == "__main__":
    main()
