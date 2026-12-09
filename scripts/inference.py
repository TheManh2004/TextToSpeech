"""Sinh giọng nói từ văn bản.

    .venv/Scripts/python.exe scripts/inference.py --text "Xin chào, đây là giọng nói tổng hợp."
    .venv/Scripts/python.exe scripts/inference.py --text "..." --speaker-wav data/raw/wavs/0001.wav
    .venv/Scripts/python.exe scripts/inference.py --text "Hello world" --model microsoft/speecht5_tts --speaker-wav ref.wav
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tts  # noqa: F401,E402  (nạp .env, đặt HF cache vào .cache/)

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

from tts.config import abspath, finetuned_run_dir, get_device, load_config, local_model_dir, resolve_model
from tts.text import normalize_text, split_sentences

SR = 16000


def pick_model_dir(cfg, cli_model):
    if cli_model:
        return resolve_model(cfg, cli_model) if not Path(cli_model).exists() else cli_model
    if cfg["inference"].get("model_dir"):
        return str(abspath(cfg["inference"]["model_dir"]))
    final = finetuned_run_dir(cfg) / "final"
    if final.exists():
        return str(final)
    sys.exit(f"Chưa có model fine-tune tại {final}. Hãy train trước hoặc truyền --model.")


def pick_speaker(cfg, model_dir, speaker_wav, device):
    if speaker_wav:
        from tts.speaker import SpeakerEncoder

        repo = cfg["model"]["speaker_encoder"]
        enc = SpeakerEncoder(
            resolve_model(cfg, repo),
            local_model_dir(cfg, repo).parent / "_speechbrain" / repo.replace("/", "__"),
            device,
        )
        wav, _ = librosa.load(speaker_wav, sr=SR, mono=True)
        return enc(wav)
    for p in (Path(model_dir) / "speaker_embedding.npy",
              abspath(cfg["data"]["processed_dir"]) / "speaker_embedding.npy"):
        if p.exists():
            return np.load(p)
    sys.exit("Không có speaker embedding: truyền --speaker-wav <file.wav>.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="thư mục model hoặc repo id")
    ap.add_argument("--speaker-wav", default=None, help="file giọng mẫu để lấy speaker embedding")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    model_dir = pick_model_dir(cfg, args.model)
    print(f"Model: {model_dir} | thiết bị: {device}")

    processor = SpeechT5Processor.from_pretrained(model_dir)
    model = SpeechT5ForTextToSpeech.from_pretrained(model_dir).to(device).eval()
    vocoder = SpeechT5HifiGan.from_pretrained(resolve_model(cfg, cfg["model"]["vocoder"])).to(device).eval()
    spk = torch.tensor(pick_speaker(cfg, model_dir, args.speaker_wav, device), device=device).unsqueeze(0)

    text = normalize_text(args.text, cfg["data"]["lowercase"])
    pause = np.zeros(int(SR * cfg["inference"]["pause_seconds"]), dtype=np.float32)
    chunks = []
    with torch.no_grad():
        for sent in split_sentences(text):
            ids = processor(text=sent, return_tensors="pt")["input_ids"].to(device)
            speech = model.generate_speech(ids, spk, vocoder=vocoder)
            chunks += [speech.cpu().numpy(), pause]
    audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)

    out = Path(args.out) if args.out else abspath(cfg["paths"]["outputs_dir"]) / f"tts_{datetime.now():%Y%m%d_%H%M%S}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, audio, SR)
    print(f"Đã lưu: {out}  ({len(audio) / SR:.1f}s)")


if __name__ == "__main__":
    main()
