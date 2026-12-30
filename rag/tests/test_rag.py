"""랜덤 가중치의 초소형 모델로 핵심 로직을 확인한다. (다운로드·GPU 불필요)"""
import contextlib

import pytest
import torch
from transformers import AutoModel, LlamaConfig, Qwen3Config, XLMRobertaConfig

from .. import common, embedding

SMALL = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)


class Batch(dict):
    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


def char_tok(texts, **kw):
    """글자 하나가 토큰 하나인 가짜 토크나이저."""
    ids = [[ord(c) % 127 + 1 for c in t] for t in texts]
    n = max(map(len, ids))
    return Batch(input_ids=torch.tensor([i + [0] * (n - len(i)) for i in ids]),
                 attention_mask=torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids]))


@pytest.mark.parametrize("config, pooling", [
    (Qwen3Config(**SMALL, num_key_value_heads=2, head_dim=8), "last"),
    (XLMRobertaConfig(**SMALL, max_position_embeddings=64, pad_token_id=0,
                      hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0), "cls"),
    (LlamaConfig(**SMALL, num_key_value_heads=2), "mean"),
])
def test_gradcache_equals_plain_backward(config, pooling, monkeypatch):
    monkeypatch.setattr(embedding, "autocast", contextlib.nullcontext)  # 수치 비교라 float32 로
    torch.manual_seed(0)
    model = AutoModel.from_config(config, dtype=torch.float32).to(common.DEVICE).train()
    tok, queries, docs = char_tok, ["ab", "cde", "f"], ["abx", "cdey", "fz", "neg"]
    positives = [{"abx"}, {"cdey"}, {"fz", "neg"}]
    cfg = dict(mini_batch_size=2, max_query_len=16, max_doc_len=16, pooling=pooling, temperature=0.1)
    q = embedding.encode(model, tok, queries, 16, pooling)
    d = embedding.encode(model, tok, docs, 16, pooling)
    loss = embedding.info_nce(q, d, docs, positives, 0.1)
    loss.backward()
    want = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    assert embedding.cached_step(model, tok, queries, docs, positives, cfg) == pytest.approx(loss.item(), rel=1e-4)
    for n, p in model.named_parameters():
        if n in want:
            torch.testing.assert_close(p.grad, want[n], atol=1e-4, rtol=1e-2)


def test_known_positives_are_not_negatives():
    q, d = torch.eye(2), torch.tensor([[1.0, 0], [0, 1], [1, 0]])
    masked = embedding.info_nce(q, d, ["a", "b", "a2"], [{"a", "a2"}, {"b"}], 0.1)
    plain = embedding.info_nce(q, d, ["a", "b", "a2"], [{"a"}, {"b"}], 0.1)
    assert masked < 0.01 < plain
