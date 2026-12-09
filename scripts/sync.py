"""Đồng bộ run hiện tại (training.run_name) với repo private trên Hugging Face Hub.

    .venv/Scripts/python.exe scripts/sync.py status    # so sánh checkpoint trên máy này và trên Hub
    .venv/Scripts/python.exe scripts/sync.py push      # đẩy checkpoint mới nhất + best + final + data/processed
    .venv/Scripts/python.exe scripts/sync.py pull      # tải về (vd để inference bằng final, hoặc trước khi train tiếp)

train.py đã tự làm việc này (tải khi --resume, đẩy khi dừng). Script này dùng khi cần làm tay,
vd đẩy checkpoint có sẵn từ trước, hoặc khi lần đẩy tự động bị lỗi mạng.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tts  # noqa: F401,E402  (nạp .env)

from tts.config import load_config, py_cmd
from tts.hub_sync import HubSync
from tts.manual_trainer import checkpoint_step, latest_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["status", "push", "pull"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sync = HubSync(cfg)

    local = checkpoint_step(latest_checkpoint(sync.run_dir))
    files = sync._files()
    remote = sync.remote_step(files)
    print(f"Checkpoint mới nhất: máy này {local if local >= 0 else '-'} | Hub {remote if remote >= 0 else '-'}"
          f" | data/processed trên Hub: {'có' if sync.has_processed(files) else 'chưa'}")

    if args.action == "push":
        sync.push(f"{sync.run}: step {local} (sync.py push)")
    elif args.action == "pull":
        if local > remote:
            print(f"Máy này có checkpoint mới hơn Hub: không tải đè. Muốn đẩy lên thì chạy: {py_cmd()} scripts/sync.py push")
            return
        sync.pull()


if __name__ == "__main__":
    main()
