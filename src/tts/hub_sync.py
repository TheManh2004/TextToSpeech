"""Sync a training run with a private Hugging Face Hub repo, so it can be resumed on another machine.

Repo layout (one folder per run_name, so runs never overwrite each other):

    <run_name>/checkpoint-<latest>/   full state: weights + optimizer + data position
    <run_name>/checkpoint-<best>/     lowest eval loss (if different from latest)
    <run_name>/best.json
    <run_name>/final/                 model to use for inference (= best)
    <run_name>/processed/             data/processed of this run: dataset, tokenizer, speaker embedding

Only the latest and best checkpoints are kept on the Hub (about 1.7 GB each).
Unchanged files are not uploaded again.
"""
import json
import re
import shutil
from pathlib import Path

from .config import ROOT, abspath, finetuned_run_dir, py_cmd
from .manual_trainer import STATE_FILE, checkpoint_step, latest_checkpoint

_CK = re.compile(r"^checkpoint-(\d+)$")


class HubSync:
    def __init__(self, cfg: dict):
        from huggingface_hub import HfApi

        self.api = HfApi()
        try:
            user = self.api.whoami()["name"]
        except Exception as e:  # noqa: BLE001
            raise SystemExit(
                "Đồng bộ Hub cần HF_TOKEN có quyền WRITE trong .env "
                "(https://huggingface.co/settings/tokens), hoặc tắt sync.enabled trong config.\n"
                f"Lỗi: {e}"
            )
        s = cfg.get("sync") or {}
        self.repo = s.get("repo_id") or f"{user}/tts-train-sync"
        self.api.create_repo(self.repo, private=True, exist_ok=True)
        self.run = cfg["training"]["run_name"]
        self.run_dir = finetuned_run_dir(cfg)
        self.processed = abspath(cfg["data"]["processed_dir"])
        self.staging = ROOT / ".cache" / "hub_sync" / self.repo.replace("/", "__")
        print(f"Đồng bộ Hub: {self.repo} (private) / {self.run}")

    # ---------- remote state ----------
    def _files(self) -> list[str]:
        return self.api.list_repo_files(self.repo)

    def _remote_ck_names(self, files) -> set[str]:
        return {f.split("/")[1] for f in files
                if f.startswith(f"{self.run}/") and f.count("/") >= 2 and _CK.match(f.split("/")[1])}

    def remote_step(self, files=None) -> int:
        """Step of the latest complete checkpoint on the Hub, -1 if none."""
        files = self._files() if files is None else files
        steps = [int(_CK.match(f.split("/")[1])[1]) for f in files
                 if f.startswith(f"{self.run}/") and f.count("/") == 2
                 and _CK.match(f.split("/")[1]) and f.endswith("/" + STATE_FILE)]
        return max(steps, default=-1)

    def has_processed(self, files=None) -> bool:
        files = self._files() if files is None else files
        return any(f.startswith(f"{self.run}/processed/") for f in files)

    # ---------- pull ----------
    def pull(self, checkpoints: bool = True, processed: bool = True):
        from huggingface_hub import snapshot_download

        files = self._files()
        if checkpoints and self._remote_ck_names(files):
            # Hub folder <run_name>/... lands exactly on models/finetuned/<run_name>/...
            print("Tải checkpoint từ Hub...")
            snapshot_download(self.repo, local_dir=str(self.run_dir.parent),
                              allow_patterns=[f"{self.run}/checkpoint-*", f"{self.run}/final/*",
                                              f"{self.run}/best.json"])
        if processed and self.has_processed(files):
            print("Tải data/processed của run từ Hub...")
            snapshot_download(self.repo, local_dir=str(self.staging), allow_patterns=[f"{self.run}/processed/*"])
            src = self.staging / self.run / "processed"
            if self.processed.exists():
                shutil.rmtree(self.processed)
            shutil.copytree(src, self.processed, ignore=shutil.ignore_patterns(".cache"))
            (self.processed / ".gitkeep").touch()
        print("Đã tải xong.")

    # ---------- push ----------
    def _best_name(self, best_json: Path, latest: Path | None) -> str | None:
        if best_json.exists():
            best = json.loads(best_json.read_text(encoding="utf-8"))
            name = best.get("checkpoint") or Path(best.get("path") or "").name
            if name:
                return name
        if latest:  # older code wrote best.json only at the very end: read it from the checkpoint
            import torch

            best = torch.load(latest / STATE_FILE, map_location="cpu", weights_only=False).get("best") or {}
            if best.get("path"):
                name = Path(best["path"]).name
                best_json.write_text(json.dumps({"loss": best["loss"], "checkpoint": name}, indent=2),
                                     encoding="utf-8")
                return name
        return None

    def push(self, message: str):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        latest = latest_checkpoint(self.run_dir)
        files = self._files()
        remote = self.remote_step(files)
        if remote > checkpoint_step(latest):
            raise SystemExit(
                f"Hub đã có checkpoint-{remote}, mới hơn máy này ({latest.name if latest else 'chưa có'}).\n"
                f"Không đẩy để tránh ghi đè. Chạy: {py_cmd()} scripts/train.py --resume  (tự tải về rồi train tiếp)"
            )

        keep = {latest.name} if latest else set()
        best_json = self.run_dir / "best.json"
        name = self._best_name(best_json, latest)
        if name and (self.run_dir / name / STATE_FILE).exists():
            keep.add(name)

        ops = []

        def add_dir(local: Path, remote_dir: str):
            for f in sorted(local.rglob("*")):
                rel = f.relative_to(local).as_posix()
                if f.is_file() and not rel.startswith(".cache/") and f.name != ".gitkeep":
                    ops.append(CommitOperationAdd(f"{remote_dir}/{rel}", str(f)))

        for name in sorted(keep):
            add_dir(self.run_dir / name, f"{self.run}/{name}")
        if (self.run_dir / "final").is_dir():
            add_dir(self.run_dir / "final", f"{self.run}/final")
        if best_json.exists():
            ops.append(CommitOperationAdd(f"{self.run}/best.json", str(best_json)))
        if (self.processed / "dataset").is_dir():
            add_dir(self.processed, f"{self.run}/processed")
        ops += [CommitOperationDelete(f"{self.run}/{n}/", is_folder=True)
                for n in sorted(self._remote_ck_names(files) - keep)]
        if not ops:
            print("Không có gì để đẩy.")
            return
        parts = sorted(keep) + [n for n, ok in (("final", (self.run_dir / "final").is_dir()),
                                                ("processed", (self.processed / "dataset").is_dir())) if ok]
        print(f"Đẩy lên Hub: {', '.join(parts) or '-'} (file không đổi sẽ không upload lại)...")
        self.api.create_commit(self.repo, ops, commit_message=message)
        print(f"Đã đồng bộ: https://huggingface.co/{self.repo}/tree/main/{self.run}")


def sync_enabled(cfg: dict) -> bool:
    return bool((cfg.get("sync") or {}).get("enabled"))
