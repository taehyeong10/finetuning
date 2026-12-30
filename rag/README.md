# rag: 검색용 임베딩 파인튜닝

이 폴더만으로 동작합니다. 명령은 모두 `rag/` 가 들어 있는 상위 폴더에서 실행합니다.

Qwen3-Embedding-0.6B 가 기본이고, BGE-M3 와 Qwen3-Embedding-8B(QLoRA) 설정도 있습니다.

## 설치

RTX 50 시리즈는 CUDA 12.8 이상으로 빌드된 PyTorch 가 필요합니다. Windows 라면 WSL2 를 권합니다.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r rag/requirements.txt
```

## 학습과 평가

데이터는 한 줄에 `{"query": "...", "positive": "...", "negatives": ["..."]}` 형식입니다. `negatives` 는 없어도 됩니다.

```bash
python -m rag.load_data
```

KLUE-MRC(질문 → 답이 든 문서 조각, 같은 문서의 나머지 조각은 hard negative)와 MIRACL 한국어 질의를 받습니다. 평가는 KLUE validation 질문 1,000개입니다.

출처별 개수는 `--sources klue_mrc=3000` 처럼 바꿀 수 있습니다. 라이선스는 `rag/load_data.py` 위쪽 표에 있습니다. KLUE-MRC 는 CC-BY-SA-4.0 이라 데이터를 재배포할 때 출처 표시와 동일 라이선스가 필요합니다.

```bash
python -m rag.train --config rag/configs/qwen3_0.6b.yaml
```

```bash
python -m rag.evaluate --config rag/configs/qwen3_0.6b.yaml --data data/rag/eval.jsonl --models Qwen/Qwen3-Embedding-0.6B outputs/rag-qwen3-0.6b/best outputs/rag-qwen3-0.6b/best:4bit
```

RAG 에 넣을 때는 학습 때와 같은 `pooling`, `query_prefix`, `doc_prefix` 를 써야 합니다. `best` 폴더는 학습 전보다 점수가 오른 적이 있을 때만 생깁니다.

## 다른 모델 쓰기

코드에는 모델 이름이나 레이어 이름이 없습니다. `rag/configs/base.yaml` 에서 다른 값만 적은 파일을 만들거나 명령줄에서 바꿉니다.

```bash
python -m rag.train --config rag/configs/base.yaml --set model=조직/모델 output_dir=outputs/my-run
```

`AutoModel` 로 열리는 모델이면 되고, `pooling` 과 접두어는 모델 카드를 보고 맞춰야 합니다.

## VRAM 이 부족할 때

`mini_batch_size` 를 줄입니다. 학습 결과는 바뀌지 않습니다.

## 테스트

다운로드나 GPU 없이 돌아갑니다.

```bash
python -m pytest rag
```
