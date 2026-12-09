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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="repo id khác muốn tải thêm")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    token = os.getenv("HF_TOKEN") or None
    cfg = load_config(args.config)

    repos = [cfg["model"]["pretrained"], cfg["model"]["vocoder"], cfg["model"]["speaker_encoder"], *args.extra]
    for repo in repos:
        dest = local_model_dir(cfg, repo)
        print(f"==> {repo}  ->  {dest}")
        snapshot_download(repo_id=repo, local_dir=dest, token=token, ignore_patterns=IGNORE)
    print("Xong.")


if __name__ == "__main__":
    main()
