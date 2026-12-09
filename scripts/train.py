"""Fine-tune SpeechT5.

    .venv/Scripts/python.exe scripts/train.py                      # thiết bị theo training.device trong config
    .venv/Scripts/python.exe scripts/train.py --resume             # tiếp tục từ checkpoint gần nhất (của máy nào cũng được)
    .venv/Scripts/python.exe scripts/train.py --no-sync            # không tải/đẩy Hugging Face Hub lần này
    python scripts/train.py --resume --push-every 1000             # Colab/Kaggle: đẩy lên Hub mỗi ~1000 bước
    .venv/Scripts/python.exe scripts/train.py --device cpu         # ép chạy CPU
    .venv-dml/Scripts/python.exe scripts/train.py --device dml       # GPU AMD qua DirectML

    # Đo tốc độ: chạy N bước, không eval/không lưu, in số giây/bước
    .venv/Scripts/python.exe scripts/train.py --device cpu --bench 10
    .venv-dml/Scripts/python.exe scripts/train.py --device dml --bench 10

Mọi thiết bị dùng chung một vòng train (src/tts/manual_trainer.py), nên checkpoint train
dở trên máy này (vd PC, DirectML) resume được trên máy khác (vd laptop, CUDA).

sync.enabled: true -> khi --resume, tự tải checkpoint mới hơn + data/processed từ Hub;
khi train dừng (xong hoặc Ctrl+C), tự đẩy checkpoint + final + data/processed lên Hub.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tts  # noqa: F401,E402  (nạp .env, đặt HF cache vào .cache/)

import torch
from datasets import load_from_disk
from transformers import SpeechT5ForTextToSpeech, SpeechT5Processor

from tts.collator import TTSDataCollatorWithPadding
from tts.config import (
    abspath,
    finetuned_run_dir,
    load_config,
    py_cmd,
    resolve_batch_sizes,
    resolve_init_model,
    resolve_train_device,
)
from tts.hub_sync import HubSync, sync_enabled
from tts.manual_trainer import STATE_FILE, ManualTrainer, checkpoint_step, latest_checkpoint
from tts.model_utils import extend_text_embeddings


def check_tokenizer_matches(processor, ck: Path):
    """Resuming with a tokenizer that differs from the checkpoint's would silently map
    characters to the wrong embeddings, so refuse."""
    saved = SpeechT5Processor.from_pretrained(ck).tokenizer.get_vocab()
    if saved != processor.tokenizer.get_vocab():
        raise SystemExit(
            f"Tokenizer trong data/processed khác tokenizer của {ck.name}.\n"
            f"Chạy lại: {py_cmd()} scripts/prepare_dataset.py  (nó sẽ lấy tokenizer từ checkpoint của run này)."
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "dml"], default=None,
                    help="ghi đè training.device trong config")
    ap.add_argument("--bench", type=int, default=0, metavar="N",
                    help="chỉ đo tốc độ: chạy N bước rồi dừng, không eval/không lưu")
    ap.add_argument("--no-sync", action="store_true", help="không đồng bộ Hugging Face Hub lần này")
    ap.add_argument("--push-every", type=int, default=None, metavar="N",
                    help="đẩy checkpoint lên Hub cả trong lúc train, mỗi khi đã train thêm >= N bước "
                         "(cho Colab/Kaggle: phiên có thể bị ngắt bất cứ lúc nào). Mặc định: sync.push_every_steps, 0 = tắt")
    args = ap.parse_args()
    cfg = load_config(args.config)

    kind, device = resolve_train_device(args.device or cfg["training"].get("device", "auto"))
    print(f"Thiết bị: {kind} ({device}) | torch {torch.__version__} | CPU threads {torch.get_num_threads()}")
    cfg["training"] = t = resolve_batch_sizes(cfg["training"], kind)
    fp16 = kind == "cuda" if str(t["fp16"]).lower() == "auto" else bool(t["fp16"]) and kind == "cuda"
    print(f"fp16={fp16}")

    processed = abspath(cfg["data"]["processed_dir"])
    out_dir = finetuned_run_dir(cfg)
    sync = HubSync(cfg) if sync_enabled(cfg) and not args.no_sync and not args.bench else None
    if not args.bench:
        local_step = checkpoint_step(latest_checkpoint(out_dir))
        files = sync._files() if sync else []
        remote_step = sync.remote_step(files) if sync else -1
        if not args.resume and max(local_step, remote_step) >= 0:
            raise SystemExit(f"Run '{t['run_name']}' đã có checkpoint (máy này: {local_step}, Hub: {remote_step}).\n"
                             "Train tiếp: thêm --resume.  Train run mới: đổi training.run_name trong config.")
        if sync and remote_step > local_step:
            print(f"Hub có checkpoint-{remote_step}, mới hơn máy này ({local_step}) -> tải về")
            sync.pull()
        elif sync and not (processed / "dataset").is_dir() and sync.has_processed(files):
            sync.pull(checkpoints=False)

    if not (processed / "dataset").is_dir():
        cfg_arg = f" --config {args.config}" if args.config else ""
        raise SystemExit(f"Chưa có {cfg['data']['processed_dir']}. Chạy: {py_cmd()} scripts/prepare_dataset.py{cfg_arg}\n"
                         "(prepare_dataset và train phải dùng cùng --config)")
    processor = SpeechT5Processor.from_pretrained(processed / "processor")
    ds = load_from_disk(str(processed / "dataset"))
    print(f"Dữ liệu: train={len(ds['train'])}, test={len(ds['test'])}")

    ck = latest_checkpoint(out_dir) if args.resume else None
    if ck:
        check_tokenizer_matches(processor, ck)

    src = resolve_init_model(cfg)
    print(f"Model khởi tạo từ: {src}")
    model = SpeechT5ForTextToSpeech.from_pretrained(src)
    added = extend_text_embeddings(model, processor.tokenizer)
    if added:
        print(f"Mở rộng embedding thêm {added} token")
    model.config.use_cache = False
    collator = TTSDataCollatorWithPadding(processor, model.config.reduction_factor)

    push_every = args.push_every if args.push_every is not None else int((cfg.get("sync") or {}).get("push_every_steps") or 0)
    on_save = None
    if sync and push_every > 0:
        from tqdm import tqdm

        last_push = [checkpoint_step(latest_checkpoint(out_dir)) if args.resume else 0]

        def on_save(step):
            if step - last_push[0] < push_every:
                return
            try:
                sync.push(f"{t['run_name']}: step {step} (đẩy định kỳ)")
                last_push[0] = step
            except (Exception, SystemExit) as e:  # noqa: BLE001  keep training; the checkpoint is on disk
                tqdm.write(f"LỖI khi đẩy định kỳ lên Hub (vẫn train tiếp): {e}")

        print(f"Đẩy định kỳ lên Hub: mỗi >= {push_every} bước (ở lần lưu checkpoint kế tiếp)")

    trainer = ManualTrainer(model, processor, ds["train"], ds["test"], collator, t, out_dir,
                            abspath(cfg["paths"]["logs_dir"]) / t["run_name"], device, fp16=fp16, on_save=on_save)
    if args.bench:
        trainer.train(args.bench, bench=True)
        return

    best = trainer.train(t["max_steps"], resume=args.resume)
    if best:
        final = out_dir / "final"
        shutil.copytree(best, final, ignore=shutil.ignore_patterns(STATE_FILE), dirs_exist_ok=True)
        shutil.copy(processed / "speaker_embedding.npy", final / "speaker_embedding.npy")
        print(f"Đã lưu model: {final}")
    if trainer.stopped:
        print(f"Đã dừng ở step {trainer.step}. Train tiếp (máy nào cũng được): {py_cmd()} scripts/train.py --resume")

    if sync:
        try:
            sync.push(f"{t['run_name']}: step {trainer.step}" + (" (dừng giữa chừng)" if trainer.stopped else ""))
        except Exception as e:  # noqa: BLE001  (network etc.: the checkpoint is safe on disk)
            print(f"LỖI khi đẩy lên Hub: {e}\nThử lại sau bằng: {py_cmd()} scripts/sync.py push")

    if t["push_to_hub"]:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(t["hub_model_id"], exist_ok=True)
        api.upload_folder(repo_id=t["hub_model_id"], folder_path=str(final))
        print(f"Đã push lên Hub: {t['hub_model_id']}")


if __name__ == "__main__":
    main()
