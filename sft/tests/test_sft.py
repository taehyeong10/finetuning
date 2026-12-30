"""랜덤 가중치의 초소형 모델로 핵심 로직을 확인한다. (다운로드·GPU 불필요)"""
import pytest
import torch
from transformers import AutoModelForCausalLM
from transformers import Gemma4UnifiedTextConfig, LlamaConfig, Qwen3Config

from .. import common, train

SMALL = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)
CAUSAL = {
    "qwen3": Qwen3Config(**SMALL, num_key_value_heads=2, head_dim=8),
    "llama": LlamaConfig(**SMALL, num_key_value_heads=2),
    "gemma4": Gemma4UnifiedTextConfig(**SMALL, num_key_value_heads=2, head_dim=8),
}
CHATML = "{% for m in messages %}<{{m.role}}>{{m.content}}<end>\n{% endfor %}{% if add_generation_prompt %}<assistant>{{extra}}{% endif %}"


class CharTok:
    """글자 하나가 토큰 하나인 가짜 토크나이저."""
    eos_token, pad_token_id = "$", 0

    def __init__(self, extra=""):
        self.extra = extra

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False, **kw):
        from jinja2 import Template
        return Template(CHATML).render(messages=messages, add_generation_prompt=add_generation_prompt, extra=self.extra)

    def __call__(self, text, add_special_tokens=True, **kw):
        return {"input_ids": [ord(c) for c in text]}


@pytest.mark.parametrize("extra", ["", "<think></think>"])
def test_only_answers_are_labelled(extra):
    msgs = [{"role": r, "content": c} for r, c in
            [("user", "a"), ("assistant", "one"), ("user", "b"), ("assistant", "two")]]
    got = list(train.encode_turns(CharTok(extra), msgs, 1000, {}))
    text = lambda ids: "".join(map(chr, ids))
    assert [text(t for t in g["labels"] if t != -100) for g in got] == ["one<end>", "two<end>"]
    assert text(got[1]["input_ids"]) == f"<user>a<end>\n<assistant>one<end>\n<user>b<end>\n<assistant>{extra}two<end>"
    assert list(train.encode_turns(CharTok(), msgs, 5, {})) == [None, None]


@pytest.mark.parametrize("name", CAUSAL)
def test_sft_loss_matches_full_logits_and_learns(name):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(CAUSAL[name], dtype=torch.float32).to(common.DEVICE)
    with torch.no_grad():  # 랜덤 초기화된 고정 출력층은 로짓이 너무 작아 loss 가 내려갈 수 없다
        model.get_output_embeddings().weight.mul_(20)
    lora = dict(r=4, alpha=8, dropout=0.0, target_modules="all-linear")
    model = common.add_lora(model, lora)
    common.enable_gradient_checkpointing(model)
    batch = train.collate([
        {"input_ids": [5, 6, 7, 8, 9], "labels": [-100, -100, 7, 8, 9]},
        {"input_ids": [5, 9, 3], "labels": [-100, 9, 3]}], 0)
    loss, n = train.loss_sum(model, batch)
    assert n == 5
    with common.autocast():
        logits = model(input_ids=batch["input_ids"].to(common.DEVICE),
                       attention_mask=batch["attention_mask"].to(common.DEVICE)).logits.float()
    full = torch.nn.functional.cross_entropy(
        logits[:, :-1].flatten(0, 1), batch["labels"][:, 1:].flatten().to(common.DEVICE), reduction="sum")
    assert loss.item() == pytest.approx(full.item(), rel=1e-2)
    opt, sched, params = common.build_optimizer(model, 1e-2, 0.0, 40, 0.1)
    for _ in range(40):
        cur, _ = train.loss_sum(model, batch)
        cur.backward(); opt.step(); sched.step(); opt.zero_grad()
    assert cur.item() < loss.item() * 0.5
