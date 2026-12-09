"""Kiểm tra môi trường: .venv/Scripts/python.exe scripts/check_env.py"""
import importlib
import platform

print(f"Python       {platform.python_version()}")
for name in ["torch", "torchaudio", "transformers", "datasets", "accelerate",
             "huggingface_hub", "speechbrain", "librosa", "soundfile", "sentencepiece"]:
    try:
        m = importlib.import_module(name)
        print(f"{name:<14}{getattr(m, '__version__', 'ok')}")
    except Exception as e:  # noqa: BLE001
        print(f"{name:<14}THIẾU / LỖI: {e}")

import torch

print(f"CUDA         {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " -> train trên CPU (chậm)"))
