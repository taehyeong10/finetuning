"""허브 데이터셋(또는 로컬 json/jsonl/csv/parquet)을 학습 형식의 jsonl 로 바꾼다.

    python -m ft.prepare_data sft --dataset beomi/KoAlpaca-v1.1a --limit 10000
    python -m ft.prepare_data embedding --dataset nlpai-lab/ko-triplet-v1.0 --limit 50000

컬럼 이름이 다르면 --instruction/--input/--output, --query/--positive/--negative 로 지정한다.
"""
import argparse
from pathlib import Path

from datasets import load_dataset

from ft.common import write_jsonl


def to_sft(row, args):
    question = "\n\n".join(t for t in (row[args.instruction], row.get(args.input)) if t)
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": row[args.output]}]}


def to_embedding(row, args):
    neg = row.get(args.negative) or []
    return {"query": row[args.query], "positive": row[args.positive],
            "negatives": [neg] if isinstance(neg, str) else list(neg)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["sft", "embedding"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int)
    p.add_argument("--eval-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", help="기본: data/<task>")
    for name, default in dict(instruction="instruction", input="input", output="output",
                              query="query", positive="document", negative="hard_negative").items():
        p.add_argument(f"--{name}", default=default)
    args = p.parse_args()

    if Path(args.dataset).is_file():
        kind = {".jsonl": "json"}.get(Path(args.dataset).suffix, Path(args.dataset).suffix[1:])
        ds = load_dataset(kind, data_files=args.dataset, split="train")
    else:
        ds = load_dataset(args.dataset, split=args.split)
    ds = ds.shuffle(seed=args.seed)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    convert = to_sft if args.task == "sft" else to_embedding
    rows = [convert(r, args) for r in ds]
    # 같은 질문이 train/eval 양쪽에 들어가면 점수가 부풀려지므로 질문 단위로 나눈다.
    key = (lambda r: r["messages"][0]["content"]) if args.task == "sft" else (lambda r: r["query"])
    n = min(args.eval_size, max(1, len(rows) // 10))
    held = set(list(dict.fromkeys(key(r) for r in rows))[:n])
    out = args.out or f"data/{args.task}"
    train, evals = [r for r in rows if key(r) not in held], [r for r in rows if key(r) in held]
    write_jsonl(f"{out}/train.jsonl", train)
    write_jsonl(f"{out}/eval.jsonl", evals)
    print(f"{out}: train {len(train)}개, eval {len(evals)}개")


if __name__ == "__main__":
    main()
