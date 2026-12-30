"""LoRA 어댑터를 16비트 원본 가중치에 합친다. (CPU RAM 사용, 12B 약 24GB / 14B 약 30GB)

    python -m ft.merge_lora --adapter outputs/sft-gemma4-12b/best --out outputs/sft-gemma4-12b/merged
"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from ft.common import load_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    base = json.loads((Path(args.adapter) / "adapter_config.json").read_text())["base_model_name_or_path"]
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out)
    load_tokenizer(args.adapter).save_pretrained(args.out)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
