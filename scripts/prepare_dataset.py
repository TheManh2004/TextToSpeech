"""Chuẩn bị dữ liệu: đọc audio + text, mở rộng tokenizer cho ký tự tiếng Việt,
tính log-mel + speaker embedding, lưu vào data/processed/.

    .venv/Scripts/python.exe scripts/prepare_dataset.py
"""
import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tts  # noqa: F401,E402  (nạp .env, đặt HF cache vào .cache/)

import librosa
import numpy as np
import soundfile as sf
from datasets import Dataset
from transformers import SpeechT5Processor

from tts.config import (
    abspath,
    finetuned_run_dir,
    get_device,
    load_config,
    local_model_dir,
    resolve_init_model,
    resolve_model,
)
from tts.manual_trainer import latest_checkpoint
from tts.speaker import SpeakerEncoder
from tts.text import find_missing_chars, normalize_text


def load_records(cfg):
    """Return (records, loader): records hold the text, loader(record) -> (wav, sr)."""
    d = cfg["data"]
    if d["source"] == "local":
        root = abspath(d["local_dir"])
        records = []
        with open(root / d["metadata_file"], encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line or (i == 0 and line.lower().startswith("file_name|")):
                    continue
                parts = line.split("|")
                if len(parts) < 2:
                    print(f"  [bỏ qua] dòng {i + 1} sai định dạng: {line[:60]}")
                    continue
                name = parts[0] if Path(parts[0]).suffix else parts[0] + ".wav"
                path = root / "wavs" / name
                if not path.exists():
                    path = root / name
                if not path.exists():
                    print(f"  [bỏ qua] không thấy file audio: {name}")
                    continue
                records.append({"path": str(path), "text": parts[-1]})

        def loader(r):
            return librosa.load(r["path"], sr=None, mono=True)

        return records, loader

    if d["source"] == "hub":
        from datasets import Audio, load_dataset

        n = d.get("max_samples")
        if n:  # streaming: only fetch the first n rows instead of the whole dataset
            ds = load_dataset(d["hub_dataset"], d.get("hub_config"), split=d["hub_split"], streaming=True)
            ds = ds.cast_column(d["audio_column"], Audio(decode=False))
            rows = list(ds.take(int(n)))
            print(f"Đã tải {len(rows)} mẫu (streaming)")
            records = [{"idx": i, "text": row[d["text_column"]]} for i, row in enumerate(rows)]
            get_audio = lambda i: rows[i][d["audio_column"]]  # noqa: E731
        else:
            ds = load_dataset(d["hub_dataset"], d.get("hub_config"), split=d["hub_split"])
            ds = ds.cast_column(d["audio_column"], Audio(decode=False))
            records = [{"idx": i, "text": t} for i, t in enumerate(ds[d["text_column"]])]
            get_audio = lambda i: ds[i][d["audio_column"]]  # noqa: E731

        def loader(r):
            a = get_audio(r["idx"])
            wav, sr = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return wav, sr

        return records, loader

    raise ValueError(f"data.source không hợp lệ: {d['source']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    sr_target = d["sampling_rate"]
    out_dir = abspath(d["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    records, loader = load_records(cfg)
    for r in records:
        r["text"] = normalize_text(r["text"], d["lowercase"])
    records = [r for r in records if r["text"]]
    if d.get("max_samples"):
        records = records[: int(d["max_samples"])]
    print(f"Số mẫu: {len(records)}")
    if not records:
        sys.exit("Không có dữ liệu. Xem data/raw/README.md")

    # 1) Tokenizer: thêm các ký tự chưa có (ă, â, ê, ô, ơ, ư, đ, dấu thanh...)
    # Reuse an existing fine-tuned tokenizer so token ids stay the same. A checkpoint of this
    # run comes first: it may have been trained on another machine and copied here to resume.
    ck = latest_checkpoint(finetuned_run_dir(cfg))
    src = str(ck) if ck else resolve_init_model(cfg)
    print(f"Tokenizer từ: {src}")
    processor = SpeechT5Processor.from_pretrained(src)
    missing = find_missing_chars(processor.tokenizer, (r["text"] for r in records))
    if missing:
        processor.tokenizer.add_tokens(missing)
        print(f"Đã thêm {len(missing)} ký tự vào tokenizer: {''.join(missing)}")
    processor.save_pretrained(out_dir / "processor")

    # 2) Speaker encoder
    device = get_device()
    spk_repo = cfg["model"]["speaker_encoder"]
    encoder = SpeakerEncoder(
        resolve_model(cfg, spk_repo),
        local_model_dir(cfg, spk_repo).parent / "_speechbrain" / spk_repo.replace("/", "__"),
        device,
    )

    stats = {"kept": 0, "too_long_text": 0, "bad_duration": 0, "error": 0}
    spk_sum = np.zeros(512, dtype=np.float64)

    def gen():
        for i, r in enumerate(records):
            try:
                wav, sr = loader(r)
                if sr != sr_target:
                    wav = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=sr_target)
                wav = np.asarray(wav, dtype=np.float32)
            except Exception as e:  # noqa: BLE001
                print(f"  [lỗi] {r.get('path', r.get('idx'))}: {e}")
                stats["error"] += 1
                continue

            dur = len(wav) / sr_target
            if not d["min_audio_seconds"] <= dur <= d["max_audio_seconds"]:
                stats["bad_duration"] += 1
                continue
            input_ids = processor(text=r["text"])["input_ids"]
            if len(input_ids) > d["max_input_tokens"]:
                stats["too_long_text"] += 1
                continue

            feats = processor(audio_target=wav, sampling_rate=sr_target)
            labels = (feats["labels"] if "labels" in feats else feats["input_values"])[0]  # log-mel (T, 80)
            spk = encoder(wav)
            spk_sum[:] += spk
            stats["kept"] += 1
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(records)}")
            yield {
                "text": r["text"],
                "input_ids": input_ids,
                "labels": np.asarray(labels, dtype=np.float32),
                "speaker_embeddings": spk,
            }

    ds = Dataset.from_generator(gen)
    print(f"Thống kê: {stats}")
    if len(ds) < 2:
        sys.exit("Quá ít mẫu hợp lệ sau khi lọc.")

    ds = ds.train_test_split(test_size=d["test_size"], seed=d["seed"])
    ds.save_to_disk(str(out_dir / "dataset"))
    np.save(out_dir / "speaker_embedding.npy", (spk_sum / stats["kept"]).astype(np.float32))
    print(f"Đã lưu: {out_dir}  (train={len(ds['train'])}, test={len(ds['test'])})")


if __name__ == "__main__":
    main()
