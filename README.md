# 파인튜닝

순수 PyTorch 학습 루프로 만든 두 개의 독립 모듈입니다. 서로 import 하지 않으므로 한쪽 폴더만 떼어 써도 됩니다. RTX 5080(16GB) 한 장을 기준으로 설정했습니다.

| 모듈 | 하는 일 | 기본 모델 |
|---|---|---|
| [`rag/`](rag/README.md) | 검색용 임베딩 파인튜닝과 검색 성능 평가 | Qwen3-Embedding-0.6B |
| [`sft/`](sft/README.md) | LLM 지시튜닝(QLoRA), GGUF 양자화, 비트별 비교 | Gemma 4 12B |

각 모듈에 설정(`configs/`), 데이터 로더(`load_data.py`), `requirements.txt`, 테스트가 따로 있습니다. 두 모듈에 비슷한 유틸 코드가 있는 것은 독립성을 위해 일부러 나눈 것입니다.
