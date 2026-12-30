"""HF 모델(로컬 폴더 또는 허브 이름)을 GGUF F16 으로 바꾸고 여러 비트로 양자화한다.

    python -m sft.quantize_gguf --model outputs/sft-gemma4-12b/merged --out outputs/gguf --name tuned \
        --llama-cpp ../llama.cpp --types Q8_0 Q4_K_M Q3_K_M
"""
import argparse
import subprocess
import sys
from pathlib import Path


def find_binary(root, name):
    for d in ("build/bin", "build/bin/Release", "."):
        for suffix in ("", ".exe"):
            path = Path(root) / d / (name + suffix)
            if path.is_file():
                return str(path.resolve())
    raise FileNotFoundError(f"{root} 에 {name} 이 없습니다. llama.cpp 를 먼저 빌드하세요. (README 참고)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--llama-cpp", required=True)
    p.add_argument("--types", nargs="+", default=["Q8_0", "Q4_K_M", "Q3_K_M"])
    args = p.parse_args()
    quantizer = find_binary(args.llama_cpp, "llama-quantize")
    model = args.model
    if not Path(model).is_dir():
        from huggingface_hub import snapshot_download

        model = snapshot_download(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f16 = out / f"{args.name}-F16.gguf"
    subprocess.run([sys.executable, str(Path(args.llama_cpp) / "convert_hf_to_gguf.py"), model,
                    "--outfile", str(f16), "--outtype", "f16"], check=True)
    for t in args.types:
        subprocess.run([quantizer, str(f16), str(out / f"{args.name}-{t}.gguf"), t], check=True)
    for path in sorted(out.glob(f"{args.name}-*.gguf")):
        print(f"{path}  {path.stat().st_size / 1e9:.2f}GB")


if __name__ == "__main__":
    main()
