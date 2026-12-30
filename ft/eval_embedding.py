"""여러 임베딩 모델을 같은 평가셋에서 비교. 이름 뒤에 :4bit 를 붙이면 nf4 로 양자화해서 잰다.

    python -m ft.eval_embedding --config configs/embedding_qwen3_0.6b.yaml --data data/embedding/eval.jsonl \
        --models Qwen/Qwen3-Embedding-0.6B outputs/embedding-qwen3-0.6b/best outputs/embedding-qwen3-0.6b/best:4bit

풀링·접두어는 config 를 따르므로 같은 계열 모델끼리 비교해야 한다.
"""
import argparse

import torch

from ft.common import load_model, load_tokenizer, read_config, read_jsonl
from ft.embedding import retrieval_metrics, show


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    cfg = read_config(args.config)
    rows = read_jsonl(args.data)
    for spec in args.models:
        path = spec.removesuffix(":4bit")
        model = load_model(path, "encoder", four_bit=spec != path)
        size = model.get_memory_footprint() / 1e9
        print(f"{spec}\n  {size:.2f}GB  {show(retrieval_metrics(model, load_tokenizer(path), rows, cfg))}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
