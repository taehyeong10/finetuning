import random

from ft import load_data


def test_split_chunks_keeps_all_text_and_positions():
    text = "첫 문장이다. " * 80 + "가" * 1500 + "\n끝."
    chunks = load_data.split_chunks(text, 400)
    assert "".join("".join(c for _, c in chunks).split()) == "".join(text.split())
    assert all(len(c) <= 600 for _, c in chunks)
    assert all(text[s:].lstrip().startswith(c) for s, c in chunks)


def fake_klue(*args, **kw):
    body = "서울 사무소는 1999년에 열었다. " + "다른 이야기가 이어진다. " * 60 + "부산 지점장은 김철수다."
    row = {"title": "제목", "context": body}
    return [
        row | {"question": "언제 열었나?", "is_impossible": False,
               "answers": {"text": ["1999년"], "answer_start": [body.index("1999년")]}},
        # KLUE 는 답이 없는 질문에도 가짜 답을 채워 둔다.
        row | {"question": "대구 지점장은?", "is_impossible": True,
               "answers": {"text": ["김철수"], "answer_start": [body.index("김철수")]}},
    ]


def test_impossible_questions_never_use_the_decoy_answer(monkeypatch):
    monkeypatch.setattr(load_data, "load_dataset", fake_klue)
    rows = load_data.klue_sft("train", 10, random.Random(0), no_answer_ratio=0.5)
    answers = {r["messages"][1]["content"].split("질문: ")[1]: r["messages"][2]["content"] for r in rows}
    assert answers == {"언제 열었나?": "1999년", "대구 지점장은?": load_data.NO_ANSWER}
    [emb] = load_data.klue_embedding("train", 10, random.Random(0))
    assert "1999년" in emb["positive"] and emb["negatives"]
    assert not any("1999년" in n for n in emb["negatives"])
