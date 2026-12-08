"""Plain PyTorch training loop for devices the HF Trainer cannot drive (DirectML).

Mirrors the Trainer setup used in scripts/train.py: AdamW, linear warmup/decay,
gradient accumulation, grad-norm clipping at 1.0, periodic eval/save, keep the best
checkpoint (lowest eval loss) as `final`, TensorBoard tags train/loss, train/grad_norm,
train/learning_rate, train/epoch, eval/loss.
"""
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

STATE_FILE = "manual_state.pt"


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


class ManualTrainer:
    def __init__(self, model, processor, train_ds, eval_ds, collator, t: dict, out_dir: Path, log_dir: Path, device):
        self.model, self.processor, self.collator = model, processor, collator
        self.t, self.out_dir, self.log_dir, self.device = t, Path(out_dir), Path(log_dir), device
        g = torch.Generator().manual_seed(t["seed"])
        self.train_dl = DataLoader(train_ds, batch_size=t["per_device_train_batch_size"], shuffle=True,
                                   collate_fn=collator, generator=g, num_workers=0)
        self.eval_dl = DataLoader(eval_ds, batch_size=t["per_device_eval_batch_size"], shuffle=False,
                                  collate_fn=collator, num_workers=0)
        self.n_train = len(train_ds)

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
            loss = self.model(**_to_device(batch, self.device)).loss
            total += loss.item() * batch["input_ids"].shape[0]
            n += batch["input_ids"].shape[0]
        self.model.train()
        return total / max(n, 1)

    def _save(self, step, opt, sched, best):
        ck = self.out_dir / f"checkpoint-{step}"
        ck.mkdir(parents=True, exist_ok=True)
        # safetensors needs CPU tensors. Save a CPU copy: never move the model itself, since on
        # DirectML .to() replaces the Parameter objects and the optimizer would lose them.
        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        self.model.save_pretrained(str(ck), state_dict=cpu_state)
        self.processor.save_pretrained(str(ck))
        torch.save({"step": step, "optimizer": _to_cpu(opt.state_dict()),
                    "scheduler": sched.state_dict(), "best": best}, ck / STATE_FILE)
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

        step, best = 0, {"loss": math.inf, "path": None}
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
                step, best = state["step"], state["best"]
                print(f"Tiếp tục từ: {ck} (step {step})")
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
        while step < max_steps:
            for batch in self.train_dl:
                loss = model(**_to_device(batch, device)).loss / accum
                loss.backward()
                log_loss += loss.item()
                micro += 1
                if micro % accum:
                    continue

                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=False).item()
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log_n += 1
                now = time.perf_counter()
                step_times.append(now - t_step)
                t_step = now
                epoch = step * accum * t["per_device_train_batch_size"] / self.n_train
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
                        self._save(step, opt, sched, best)  # best is always saved
                    elif step % t["save_steps"] == 0 or step == max_steps:
                        self._save(step, opt, sched, best)
                elif not bench and step % t["save_steps"] == 0:
                    self._save(step, opt, sched, best)

                if step >= max_steps:
                    break
        bar.close()

        if bench:
            timed = step_times[1:] or step_times  # first step includes warm-up / kernel compilation
            print(f"\nTrung bình: {sum(timed) / len(timed):.2f} s/step "
                  f"(batch {t['per_device_train_batch_size']} x accum {accum}, bỏ step đầu)")
            return None

        writer.close()
        best_path = Path(best["path"]) if best.get("path") else None
        if best_path and best_path.exists():
            (self.out_dir / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
            print(f"Best: {best_path.name} (eval_loss={best['loss']:.4f})")
        return best_path
