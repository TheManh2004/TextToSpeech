"""Plain PyTorch training loop, used on every device (CPU, CUDA, DirectML).

One loop everywhere means one checkpoint format: a run started on one machine can be
resumed on another (e.g. PC with DirectML -> laptop with CUDA), even when the batch size
differs, as long as the effective batch size is the same.

AdamW, linear warmup/decay, gradient accumulation, grad-norm clipping at 1.0, fp16 autocast
on CUDA, periodic eval/save, keep the best checkpoint (lowest eval loss) as `final`,
TensorBoard tags train/loss, train/grad_norm, train/learning_rate, train/epoch, eval/loss.

Data order depends only on the seed and the epoch (one permutation of the samples per
epoch), and checkpoints store how many samples were consumed, so a resume continues at the
exact sample where the previous run stopped, whatever the batch size.

Ctrl+C stops after the current step and saves a checkpoint there (press again to abort).
"""
import json
import math
import shutil
import signal
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

STATE_FILE = "manual_state.pt"


class _GracefulStop:
    """First Ctrl+C: ask the loop to stop at the next step boundary. Second: abort now."""

    def __init__(self):
        self.requested = False

    def _handle(self, sig, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        tqdm.write("\nCtrl+C: dừng sau bước hiện tại, lưu checkpoint rồi đồng bộ... (nhấn lần nữa để dừng ngay)")

    def __enter__(self):
        self._prev = signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *exc):
        signal.signal(signal.SIGINT, self._prev)


def checkpoint_step(ck: Path | None) -> int:
    return int(ck.name.split("-")[1]) if ck else -1


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _checkpoints(out_dir: Path) -> list[Path]:
    cks = [p for p in out_dir.glob("checkpoint-*") if (p / STATE_FILE).exists()]
    return sorted(cks, key=lambda p: int(p.name.split("-")[1]))


def latest_checkpoint(out_dir: Path) -> Path | None:
    cks = _checkpoints(Path(out_dir)) if Path(out_dir).is_dir() else []
    return cks[-1] if cks else None


class ManualTrainer:
    def __init__(self, model, processor, train_ds, eval_ds, collator, t: dict, out_dir: Path, log_dir: Path, device,
                 fp16: bool = False, on_save=None):
        self.on_save = on_save  # called with the step after each periodic checkpoint (e.g. push to the Hub)
        self.model, self.processor, self.collator = model, processor, collator
        self.t, self.out_dir, self.log_dir, self.device = t, Path(out_dir), Path(log_dir), device
        self.train_ds = train_ds
        self.eval_dl = DataLoader(eval_ds, batch_size=t["per_device_eval_batch_size"], shuffle=False,
                                  collate_fn=collator, num_workers=0)
        self.n_train = len(train_ds)
        self.fp16 = fp16  # CUDA only: autocast + GradScaler, like the HF Trainer's fp16
        self.scaler = torch.amp.GradScaler("cuda") if fp16 else None
        self.step, self.stopped, self._saved_step = 0, False, -1

    def _train_loader(self, samples_seen: int) -> DataLoader:
        """Batches of the current epoch, starting after the samples already consumed in it."""
        epoch, offset = divmod(samples_seen, self.n_train)
        g = torch.Generator().manual_seed(self.t["seed"] + epoch)
        order = torch.randperm(self.n_train, generator=g).tolist()[offset:]
        return DataLoader(self.train_ds, batch_size=self.t["per_device_train_batch_size"], sampler=order,
                          collate_fn=self.collator, num_workers=0)

    def _forward(self, batch):
        if not self.fp16:  # CPU / DirectML: no autocast at all (autocast("cuda") warns without CUDA)
            return self.model(**_to_device(batch, self.device)).loss
        with torch.autocast("cuda", dtype=torch.float16):
            return self.model(**_to_device(batch, self.device)).loss

    def _make_optim(self, max_steps):
        # foreach=False: the fused multi-tensor kernels are not implemented on DirectML
        opt = torch.optim.AdamW(self.model.parameters(), lr=float(self.t["learning_rate"]),
                                weight_decay=0.0, foreach=False)
        sched = get_linear_schedule_with_warmup(opt, self.t["warmup_steps"], max_steps)
        return opt, sched

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        total, n = 0.0, 0
        for batch in tqdm(self.eval_dl, desc="eval", leave=False, dynamic_ncols=True):
            loss = self._forward(batch)
            total += loss.item() * batch["input_ids"].shape[0]
            n += batch["input_ids"].shape[0]
        self.model.train()
        return total / max(n, 1)

    def _save(self, step, samples_seen, opt, sched, best):
        ck = self.out_dir / f"checkpoint-{step}"
        ck.mkdir(parents=True, exist_ok=True)
        # safetensors needs CPU tensors. Save a CPU copy: never move the model itself, since on
        # DirectML .to() replaces the Parameter objects and the optimizer would lose them.
        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        self.model.save_pretrained(str(ck), state_dict=cpu_state)
        self.processor.save_pretrained(str(ck))
        torch.save({"step": step, "samples_seen": samples_seen, "optimizer": _to_cpu(opt.state_dict()),
                    "scheduler": sched.state_dict(), "best": best,
                    "scaler": self.scaler.state_dict() if self.scaler else None}, ck / STATE_FILE)
        self._saved_step = step
        if best.get("path"):  # kept current so a sync after an interrupted run knows the best checkpoint
            (self.out_dir / "best.json").write_text(
                json.dumps({"loss": best["loss"], "checkpoint": Path(best["path"]).name}, indent=2), encoding="utf-8")
        tqdm.write(f"Saving model checkpoint to {ck}")
        # rotate, never deleting the best checkpoint
        limit = self.t.get("save_total_limit")
        if limit:
            cks = _checkpoints(self.out_dir)
            keep_best = Path(best["path"]) if best.get("path") else None
            extra = len(cks) - limit
            for p in cks:
                if extra <= 0:
                    break
                if keep_best and p.resolve() == keep_best.resolve():
                    continue
                shutil.rmtree(p, ignore_errors=True)
                extra -= 1

    def train(self, max_steps: int, resume: bool = False, bench: bool = False) -> Path | None:
        """Train for max_steps optimizer steps. bench=True: no eval/save/logs, just timing."""
        t, model, device = self.t, self.model, self.device
        accum = t["gradient_accumulation_steps"]
        if t.get("gradient_checkpointing"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.to(device).train()
        opt, sched = self._make_optim(max_steps)

        batch_size = t["per_device_train_batch_size"]
        step, samples_seen, best = 0, 0, {"loss": math.inf, "path": None}
        if resume:
            cks = _checkpoints(self.out_dir)
            if cks:
                ck = cks[-1]
                state = torch.load(ck / STATE_FILE, map_location="cpu", weights_only=False)
                from safetensors.torch import load_file

                model.load_state_dict(load_file(str(ck / "model.safetensors")), strict=False)
                model.to(device)
                opt.load_state_dict(state["optimizer"])
                sched.load_state_dict(state["scheduler"])
                if self.scaler and state.get("scaler"):
                    self.scaler.load_state_dict(state["scaler"])
                step, best = state["step"], state["best"]
                # older checkpoints have no samples_seen: same effective batch -> step x effective batch
                samples_seen = state.get("samples_seen", step * accum * batch_size)
                # best path was stored absolute: re-anchor it, the project may sit elsewhere on this machine
                if best.get("path"):
                    best["path"] = str(self.out_dir / Path(best["path"]).name)
                print(f"Tiếp tục từ: {ck} (step {step}, epoch {samples_seen / self.n_train:.2f})")
            else:
                print("Chưa có checkpoint nào -> train từ đầu")

        writer = None
        if not bench:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(str(self.log_dir))

        params = [p for p in model.parameters() if p.requires_grad]
        log_loss, log_n, micro = 0.0, 0, 0
        t_log = time.perf_counter()
        step_times = []
        opt.zero_grad(set_to_none=True)
        t_step = time.perf_counter()
        # print() would break the bar line: everything inside the loop goes through tqdm.write
        bar = tqdm(total=max_steps, initial=step, desc="train", unit="step", dynamic_ncols=True)
        scaler = self.scaler
        step_samples = samples_seen  # samples consumed as of the last optimizer step
        with _GracefulStop() as stop:
            while step < max_steps and not stop.requested:
                for batch in self._train_loader(samples_seen):
                    loss = self._forward(batch) / accum
                    (scaler.scale(loss) if scaler else loss).backward()
                    log_loss += loss.item()
                    samples_seen += batch["input_ids"].shape[0]
                    micro += 1
                    if micro % accum:
                        continue

                    if scaler:
                        scaler.unscale_(opt)
                    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=False).item()
                    if scaler:
                        scaler.step(opt)  # skips the step on inf/nan gradients
                        scaler.update()
                    else:
                        opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    step_samples = samples_seen
                    log_n += 1
                    now = time.perf_counter()
                    step_times.append(now - t_step)
                    t_step = now
                    epoch = samples_seen / self.n_train
                    bar.update(1)
                    bar.set_postfix(loss=f"{log_loss / log_n:.4f}", epoch=f"{epoch:.2f}")

                    if bench:
                        tqdm.write(f"  step {step}/{max_steps}: {step_times[-1]:.2f} s  loss={log_loss / log_n:.4f}")
                    elif step % t["logging_steps"] == 0 or step == max_steps:
                        avg = log_loss / log_n
                        lr = sched.get_last_lr()[0]
                        sps = (now - t_log) / log_n
                        tqdm.write(f"{{'loss': {avg:.4f}, 'grad_norm': {grad_norm:.4f}, 'learning_rate': {lr:.3e}, "
                              f"'epoch': {epoch:.2f}}}  step {step}/{max_steps}  {sps:.2f} s/step")
                        for k, v in (("loss", avg), ("grad_norm", grad_norm), ("learning_rate", lr), ("epoch", epoch)):
                            writer.add_scalar(f"train/{k}", v, step)
                        log_loss, log_n, t_log = 0.0, 0, time.perf_counter()

                    if not bench and (step % t["eval_steps"] == 0 or step == max_steps):
                        ev = self.evaluate()
                        tqdm.write(f"{{'eval_loss': {ev:.4f}, 'epoch': {epoch:.2f}}}  step {step}")
                        writer.add_scalar("eval/loss", ev, step)
                        if ev < best["loss"]:
                            best = {"loss": ev, "path": str(self.out_dir / f"checkpoint-{step}")}
                            self._save(step, samples_seen, opt, sched, best)  # best is always saved
                        elif step % t["save_steps"] == 0 or step == max_steps:
                            self._save(step, samples_seen, opt, sched, best)
                    elif not bench and step % t["save_steps"] == 0:
                        self._save(step, samples_seen, opt, sched, best)
                    if self.on_save and self._saved_step == step and step < max_steps:
                        self.on_save(step)  # the final save is pushed by the caller after train()

                    if step >= max_steps or stop.requested:
                        break
        bar.close()
        self.step, self.stopped = step, stop.requested
        if stop.requested and not bench and step > self._saved_step and step > 0:
            # weights/optimizer are exactly as after `step`: the half-accumulated batch is dropped
            opt.zero_grad(set_to_none=True)
            self._save(step, step_samples, opt, sched, best)

        if bench:
            timed = step_times[1:] or step_times  # first step includes warm-up / kernel compilation
            print(f"\nTrung bình: {sum(timed) / len(timed):.2f} s/step "
                  f"(batch {batch_size} x accum {accum}, bỏ step đầu)")
            return None

        writer.close()
        best_path = Path(best["path"]) if best.get("path") else None
        if best_path and best_path.exists():
            (self.out_dir / "best.json").write_text(
                json.dumps({"loss": best["loss"], "checkpoint": best_path.name}, indent=2), encoding="utf-8")
            print(f"Best: {best_path.name} (eval_loss={best['loss']:.4f})")
        return best_path
