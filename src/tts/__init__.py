"""Text-to-Speech fine-tuning helpers (SpeechT5 + Hugging Face).

Importing this package loads .env and points the Hugging Face cache at <project>/.cache,
so it must be imported before `datasets` / `transformers` / `huggingface_hub`.
"""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

os.environ.setdefault("HF_HOME", str(_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# default 10 s timeouts are too short on slow connections
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
