"""Fine-tune SpeechT5.

    python scripts/train.py                      # thiết bị theo training.device trong config
    python scripts/train.py --resume             # tiếp tục từ checkpoint gần nhất
    python scripts/train.py --device cpu         # ép chạy CPU  (HF Seq2SeqTrainer)
    .\\.venv-dml\\Scripts\\python.exe scripts/train.py --device dml   # GPU AMD qua DirectML

    # Đo tốc độ: chạy N bước, không eval/không lưu, in số giây/bước
    python scripts/train.py --device cpu --bench 10
    .\\.venv-dml\\Scripts\\python.exe scripts/train.py --device dml --bench 10
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tts  # noqa: F401,E402  (nạp .env, đặt HF cache vào .cache/)

import torch
from datasets import load_from_disk
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    SpeechT5ForTextToSpeech,
    SpeechT5Processor,
)

from tts.collator import TTSDataCollatorWithPadding
from tts.config import abspath, finetuned_run_dir, load_config, resolve_model, resolve_train_device
from tts.manual_trainer import STATE_FILE, ManualTrainer
from tts.model_utils import extend_text_embeddings


def train_with_hf_trainer(cfg, model, processor, ds, collator, out_dir, kind, resume_flag):
    """CPU / CUDA: Hugging Face Seq2SeqTrainer."""
    t = cfg["training"]
    fp16 = kind == "cuda" if t["fp16"] == "auto" else bool(t["fp16"])
    print(f"fp16={fp16}")
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        run_name=t["run_name"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=float(t["learning_rate"]),
        warmup_steps=t["warmup_steps"],
        max_steps=t["max_steps"],
        gradient_checkpointing=t["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},  # reentrant lỗi với SpeechT5
        fp16=fp16,
        use_cpu=kind == "cpu",
        eval_strategy="steps",
        eval_steps=t["eval_steps"],
        save_steps=t["save_steps"],
        logging_steps=t["logging_steps"],
        save_total_limit=t["save_total_limit"],
        load_best_model_at_end=True,
        greater_is_better=False,
        label_names=["labels"],
        report_to=["tensorboard"],
        logging_dir=str(abspath(cfg["paths"]["logs_dir"]) / t["run_name"]),
        dataloader_num_workers=0,  # an toàn trên Windows
        seed=t["seed"],
        push_to_hub=t["push_to_hub"],
        hub_model_id=t["hub_model_id"],
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=collator,
        processing_class=processor,
    )
    resume = None
    if resume_flag:
        from transformers.trainer_utils import get_last_checkpoint

        resume = get_last_checkpoint(str(out_dir)) if out_dir.is_dir() else None
        print(f"Tiếp tục từ: {resume}" if resume else "Chưa có checkpoint nào -> train từ đầu")
    trainer.train(resume_from_checkpoint=resume)

    final = out_dir / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    if t["push_to_hub"]:
        trainer.push_to_hub()
    return final


def train_with_manual_loop(cfg, model, processor, ds, collator, out_dir, device, resume_flag):
    """DirectML: vòng train PyTorch thuần (HF Trainer không hỗ trợ thiết bị DirectML)."""
    t = cfg["training"]
    trainer = ManualTrainer(model, processor, ds["train"], ds["test"], collator, t, out_dir,
                            abspath(cfg["paths"]["logs_dir"]) / t["run_name"], device)
    best = trainer.train(t["max_steps"], resume=resume_flag)
    final = out_dir / "final"
    shutil.copytree(best, final, ignore=shutil.ignore_patterns(STATE_FILE), dirs_exist_ok=True)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "dml"], default=None,
                    help="ghi đè training.device trong config")
    ap.add_argument("--bench", type=int, default=0, metavar="N",
                    help="chỉ đo tốc độ: chạy N bước rồi dừng, không eval/không lưu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg["training"]

    kind, device = resolve_train_device(args.device or t.get("device", "auto"))
    print(f"Thiết bị: {kind} ({device}) | torch {torch.__version__} | CPU threads {torch.get_num_threads()}")

    processed = abspath(cfg["data"]["processed_dir"])
    processor = SpeechT5Processor.from_pretrained(processed / "processor")
    ds = load_from_disk(str(processed / "dataset"))
    print(f"Dữ liệu: train={len(ds['train'])}, test={len(ds['test'])}")

    init_from = cfg["model"].get("init_from")
    src = str(abspath(init_from)) if init_from else resolve_model(cfg, cfg["model"]["pretrained"])
    print(f"Model khởi tạo từ: {src}")
    model = SpeechT5ForTextToSpeech.from_pretrained(src)
    added = extend_text_embeddings(model, processor.tokenizer)
    if added:
        print(f"Mở rộng embedding thêm {added} token")
    model.config.use_cache = False
    collator = TTSDataCollatorWithPadding(processor, model.config.reduction_factor)
    out_dir = finetuned_run_dir(cfg)

    if args.bench:
        # same plain loop on every device -> fair speed comparison
        ManualTrainer(model, processor, ds["train"], ds["test"], collator, t, out_dir, out_dir, device) \
            .train(args.bench, bench=True)
        return

    # ---- chọn cách train theo thiết bị ----
    if kind == "dml":
        final = train_with_manual_loop(cfg, model, processor, ds, collator, out_dir, device, args.resume)
    else:  # cpu / cuda
        final = train_with_hf_trainer(cfg, model, processor, ds, collator, out_dir, kind, args.resume)

    shutil.copy(processed / "speaker_embedding.npy", final / "speaker_embedding.npy")
    print(f"Đã lưu model: {final}")


if __name__ == "__main__":
    main()
