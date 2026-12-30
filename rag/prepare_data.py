"""허브 데이터셋(또는 로컬 json/jsonl/csv/parquet)을 학습 형식의 jsonl 로 바꾼다.

    python -m rag.prepare_data --dataset nlpai-lab/ko-triplet-v1.0 --limit 50000

컬럼 이름이 다르면 --query/--positive/--negative 로 지정한다.
"""
import argparse
from pathlib import Path

from datasets import load_dataset

from .common import write_jsonl


def convert(row, args):
    neg = row.get(args.negative) or []
    return {"query": row[args.query], "positive": row[args.positive],
            "negatives": [neg] if isinstance(neg, str) else list(neg)}


def question(row):
    return row["query"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int)
    p.add_argument("--eval-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/rag")
    p.add_argument("--query", default="query")
    p.add_argument("--positive", default="document")
    p.add_argument("--negative", default="hard_negative")
    args = p.parse_args()

    if Path(args.dataset).is_file():
        suffix = Path(args.dataset).suffix[1:]
        ds = load_dataset("json" if suffix == "jsonl" else suffix, data_files=args.dataset, split="train")
    else:
        ds = load_dataset(args.dataset, split=args.split)
    ds = ds.shuffle(seed=args.seed)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    rows = [convert(r, args) for r in ds]
    # 같은 질문이 train/eval 양쪽에 들어가면 점수가 부풀려지므로 질문 단위로 나눈다.
    n = min(args.eval_size, max(1, len(rows) // 10))
    held = set(list(dict.fromkeys(question(r) for r in rows))[:n])
    train, evals = [r for r in rows if question(r) not in held], [r for r in rows if question(r) in held]
    write_jsonl(f"{args.out}/train.jsonl", train)
    write_jsonl(f"{args.out}/eval.jsonl", evals)
    print(f"{args.out}: train {len(train)}개, eval {len(evals)}개")


if __name__ == "__main__":
    main()
