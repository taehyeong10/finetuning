# sft: LLM 지시튜닝과 양자화 비교

이 폴더만으로 동작합니다. 명령은 모두 `sft/` 가 들어 있는 상위 폴더에서 실행합니다.

## 모델 선택

아래 용량은 파라미터 수로 계산한 어림값이며, KV 캐시(1~2GB)는 뺀 가중치 크기입니다.

| LLM | F16 | Q8 | Q4 | 16GB 에서 |
|---|---|---|---|---|
| **Gemma 4 12B** (기본) | 약 24GB | 약 13GB | 약 7GB | Q8 까지 GPU 에 올라감 |
| Qwen3 14B | 약 30GB | 약 16GB | 약 9GB | Q8 부터 일부 CPU 로 넘어감 |
| Qwen3 8B | 약 16GB | 약 9GB | 약 5GB | 학습·추론 모두 여유 |

## 설치

RTX 50 시리즈는 CUDA 12.8 이상으로 빌드된 PyTorch 가 필요합니다. Windows 라면 WSL2 를 권합니다.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r sft/requirements.txt
```

양자화와 비교 단계에는 llama.cpp 도 필요합니다.

```bash
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp && cmake -S ../llama.cpp -B ../llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build ../llama.cpp/build -j --target llama-quantize llama-server llama-perplexity
```

## 학습 → 양자화 → 비교

데이터는 한 줄에 `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` 형식입니다. RAG 답변용이라면 검색된 문서를 system 이나 user 메시지에 넣습니다(`sft/sample/sample.jsonl` 참고).

```bash
python -m sft.load_data
```

KLUE-MRC 1만 개(문서 3개를 주고 질문에 답하기, 20%는 "문서에 없음"이 정답)와 KULLM-v2 일반 지시문 5천 개를 받아 `data/sft/` 에 train/eval 로 저장합니다. 출처별 개수는 `--sources klue_mrc=3000 kullm_v2=1000` 처럼 바꿀 수 있습니다.

라이선스는 `sft/load_data.py` 위쪽 표에 있습니다. KLUE-MRC 는 CC-BY-SA-4.0 이라 데이터를 재배포할 때 출처 표시와 동일 라이선스가 필요합니다. KULLM-v2 는 ChatGPT 계열 출력의 번역이 섞여 있으니 상업적으로 쓰려면 원 출처의 약관도 확인하세요.

다른 데이터셋이나 직접 만든 파일은 이렇게 변환합니다.

```bash
python -m sft.prepare_data --dataset beomi/KoAlpaca-v1.1a --limit 10000
```

```bash
python -m sft.train --config sft/configs/gemma4_12b.yaml
```

```bash
python -m sft.merge_lora --adapter outputs/sft-gemma4-12b/best --out outputs/sft-gemma4-12b/merged
```

```bash
python -m sft.quantize_gguf --model outputs/sft-gemma4-12b/merged --out outputs/gguf --name tuned --llama-cpp ../llama.cpp --types Q8_0 Q4_K_M Q3_K_M
```

파인튜닝 전 모델도 같은 방법으로 변환해 두면 튜닝 효과와 양자화 손실을 나눠서 볼 수 있습니다.

```bash
python -m sft.quantize_gguf --model google/gemma-4-12B-it --out outputs/gguf --name base --llama-cpp ../llama.cpp --types Q4_K_M
```

```bash
python -m sft.compare_gguf --llama-cpp ../llama.cpp --data data/sft/eval.jsonl --models outputs/gguf/base-Q4_K_M.gguf outputs/gguf/tuned-F16.gguf outputs/gguf/tuned-Q8_0.gguf outputs/gguf/tuned-Q4_K_M.gguf outputs/gguf/tuned-Q3_K_M.gguf
```

`outputs/quant_report.md` 에 크기, VRAM, 속도, perplexity 와 같은 질문에 대한 답변이 나란히 남습니다. F16 은 16GB 를 넘어 일부가 CPU 에서 돌기 때문에 느린 것이 정상입니다. 속도 비교는 GPU 에 전부 올라가는 것끼리 하세요. perplexity 는 같은 모델의 비트 수끼리만 비교할 수 있습니다.

병합은 16비트 가중치를 CPU RAM 에 올리므로 모델 크기만큼의 RAM(12B 약 24GB)이 필요하고, 병합본과 GGUF 를 합쳐 디스크도 100GB 정도 여유가 있어야 합니다.

## 다른 모델 쓰기

코드에는 모델 이름이나 레이어 이름이 없습니다. `sft/configs/base.yaml` 에서 다른 값만 적은 파일을 만들거나 명령줄에서 바꿉니다.

```bash
python -m sft.train --config sft/configs/base.yaml --set model=조직/모델 output_dir=outputs/my-run
```

chat template 이 있는 `AutoModelForCausalLM` 모델이면 됩니다. LoRA 는 출력층을 뺀 모든 Linear 에 붙습니다. GGUF 단계는 llama.cpp 가 지원하는 구조여야 합니다.

## VRAM 이 부족할 때

`max_len` 을 줄입니다. 그래도 안 되면 Qwen3 8B 로 바꿉니다.

## 테스트

다운로드나 GPU 없이 돌아갑니다.

```bash
python -m pytest sft
```
