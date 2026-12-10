"""Tải model từ Hugging Face Hub về models/pretrained/.

    .venv/Scripts/python.exe scripts/download_model.py
    .venv/Scripts/python.exe scripts/download_model.py --extra facebook/mms-tts-vie
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tts  # noqa: F401,E402  (nạp .env, đặt HF cache vào .cache/)

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

from tts.config import ROOT, load_config, local_model_dir

IGNORE = ["*.h5", "*.msgpack", "*.onnx", "*.tflite", "*.ot", "flax_model*", "tf_model*"]


def ensure_safetensors(dest):
    """Đổi pytorch_model.bin -> model.safetensors.

    transformers >= 4.50 từ chối torch.load file .bin khi torch < 2.6 (CVE-2025-32434),
    mà .venv-dml bị giữ ở torch 2.4.1 cho DirectML. File .safetensors không bị chặn.
    """
    dest = Path(dest)
    src, out = dest / "pytorch_model.bin", dest / "model.safetensors"
    if not src.is_file() or out.is_file():
        return
    import torch
    from safetensors.torch import save_file

    sd = torch.load(src, map_location="cpu", weights_only=True)
    # clone: safetensors không lưu được tensor dùng chung bộ nhớ (weight bị tie)
    save_file({k: v.contiguous().clone() for k, v in sd.items()}, str(out), metadata={"format": "pt"})
    print(f"    đã tạo {out.name} từ {src.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="repo id khác muốn tải thêm")
    ap.add_argument("--convert-only", action="store_true", help="chỉ đổi .bin -> .safetensors, không tải")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    token = os.getenv("HF_TOKEN") or None
    cfg = load_config(args.config)

    repos = [cfg["model"]["pretrained"], cfg["model"]["vocoder"], cfg["model"]["speaker_encoder"], *args.extra]
    for repo in repos:
        dest = local_model_dir(cfg, repo)
        print(f"==> {repo}  ->  {dest}")
        if not args.convert_only:
            snapshot_download(repo_id=repo, local_dir=dest, token=token, ignore_patterns=IGNORE)
        ensure_safetensors(dest)
    print("Xong.")


if __name__ == "__main__":
    main()
