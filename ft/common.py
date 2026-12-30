"""두 학습 스크립트가 함께 쓰는 설정·모델 로딩·스케줄러 유틸."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
import yaml
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_config(path):
    """`base: 파일명` 이 있으면 그 설정 위에 덮어쓴다. 모델별 파일에는 차이만 적으면 된다."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "base" not in cfg:
        return cfg
    merged = read_config(path.parent / cfg.pop("base"))
    unknown = cfg.keys() - merged.keys()
    if unknown:
        raise KeyError(f"{path}: 공통 설정에 없는 키입니다: {sorted(unknown)}")
    return merged | cfg


def load_config():
    """--config 파일을 읽고 --set key=value 로 덮어쓴다. (중첩 키는 lora.r=8 처럼 점으로)"""
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    cfg = read_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for name in parents:
            node = node[name]
        if leaf not in node:
            raise KeyError(f"설정에 없는 키입니다: {key}")
        node[leaf] = yaml.safe_load(value)
    return cfg


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_train_eval(rows, eval_file, eval_size, seed):
    """eval_file 이 있으면 그걸 쓰고, 없으면 train 에서 떼어낸다."""
    if eval_file:
        return rows, read_jsonl(eval_file)
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n = min(eval_size, max(1, len(rows) // 10))
    return rows[n:], rows[:n]


def autocast():
    return torch.autocast(DEVICE, dtype=torch.bfloat16)


def load_tokenizer(path):
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path, kind, four_bit=False, dtype=torch.bfloat16):
    """kind: 'causal' | 'encoder'. path 가 LoRA 어댑터 폴더면 베이스에 얹어서 돌려준다."""
    adapter = Path(path) / "adapter_config.json"
    base = json.loads(adapter.read_text())["base_model_name_or_path"] if adapter.exists() else path
    kwargs = {"dtype": dtype}
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": DEVICE}
    cls = AutoModelForCausalLM if kind == "causal" else AutoModel
    model = cls.from_pretrained(base, **kwargs)
    if not four_bit:
        model.to(DEVICE)
    if adapter.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, path)
    return model


def add_lora(model, lora, kind):
    from peft import LoraConfig, get_peft_model

    # peft 의 prepare_model_for_kbit_training 은 양자화되지 않은 임베딩까지 float32 로
    # 올려서 VRAM 을 몇 GB 더 쓴다. 16GB 카드에서는 치명적이라 필요한 일만 직접 한다.
    model.requires_grad_(False)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
            task_type="CAUSAL_LM" if kind == "causal" else "FEATURE_EXTRACTION",
        ),
    )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # 옵티마이저 업데이트는 float32 로
    model.print_trainable_parameters()
    return model


def enable_gradient_checkpointing(model):
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def build_optimizer(model, lr, weight_decay, total_steps, warmup_ratio):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr)
    warmup = max(1, int(total_steps * warmup_ratio))

    def scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, scale), params


def vram_peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0.0


def save(model, tok, out_dir):
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
