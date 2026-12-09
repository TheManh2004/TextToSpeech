from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "train_config.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path=None) -> dict:
    """Load a YAML config. `extends: other.yaml` (relative to this file) loads that one first and
    overrides only the keys given here."""
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    return _merge(load_config(path.parent / parent), cfg) if parent else cfg


def py_cmd() -> str:
    """The interpreter running now, as a Git Bash command (e.g. .venv-dml/Scripts/python.exe),
    so the hints printed by the scripts can be pasted as they are."""
    import sys

    exe = Path(sys.executable)
    try:
        return exe.relative_to(ROOT).as_posix()
    except ValueError:
        return ".venv/Scripts/python.exe" if sys.platform == "win32" else "python"  # Colab/Kaggle: python


def abspath(p) -> Path:
    """Resolve a path from the config relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def local_model_dir(cfg: dict, repo_id: str) -> Path:
    return abspath(cfg["paths"]["pretrained_dir"]) / repo_id.replace("/", "__")


def resolve_model(cfg: dict, repo_id: str) -> str:
    """Use the local copy from scripts/download_model.py if present, else the Hub id."""
    d = local_model_dir(cfg, repo_id)
    if d.is_dir() and any(d.iterdir()):
        return str(d)
    return repo_id


def finetuned_run_dir(cfg: dict) -> Path:
    return abspath(cfg["paths"]["finetuned_dir"]) / cfg["training"]["run_name"]


def get_device() -> str:
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"  # SpeechBrain wants an index: "cuda" warns


def has_directml() -> bool:
    try:
        import torch_directml  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_train_device(name: str | None) -> tuple[str, object]:
    """Map 'auto' | 'cpu' | 'cuda' | 'dml' to (kind, torch device).

    auto: cuda if available, else dml if torch-directml is installed (.venv-dml), else cpu.
    """
    import torch

    name = (name or "auto").lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "dml" if has_directml() else "cpu"
    if name == "dml":
        if not has_directml():
            raise SystemExit(
                "Chưa cài torch-directml. Chạy bằng môi trường .venv-dml:\n"
                "  .venv-dml/Scripts/python.exe scripts/train.py --device dml"
            )
        import torch_directml

        return "dml", torch_directml.device()
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Không có CUDA trên máy này. Dùng --device cpu hoặc dml.")
    if name not in ("cpu", "cuda"):
        raise SystemExit(f"device không hợp lệ: {name} (auto | cpu | cuda | dml)")
    return name, torch.device(name)


# CUDA batch size by VRAM (GB), measured for SpeechT5 with gradient checkpointing and
# audio <= 15 s. Halved when gradient checkpointing is off.
_CUDA_BATCH_BY_VRAM = ((6, 2), (10, 4), (20, 8), (40, 16))
_DEFAULT_BATCH = {"cpu": 4, "dml": 4}  # DirectML does not report VRAM; 4 fits an 8 GB RX 580


def _auto_batch(kind: str, gradient_checkpointing: bool) -> tuple[int, str]:
    if kind != "cuda":
        return _DEFAULT_BATCH[kind], kind
    import torch

    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / 1024**3
    batch = next((b for limit, b in _CUDA_BATCH_BY_VRAM if gb < limit), 32)
    if not gradient_checkpointing:
        batch = max(1, batch // 2)
    return batch, f"{props.name}, {gb:.1f} GB VRAM"


def resolve_batch_sizes(t: dict, kind: str) -> dict:
    """Replace 'auto' batch settings in the training config with numbers for this machine.

    per_device_train_batch_size: auto -> picked from the device (VRAM on CUDA), capped at
        effective_batch_size so the effective batch stays the same on every machine.
    gradient_accumulation_steps: auto -> effective_batch_size // batch size.
    per_device_eval_batch_size: auto -> same as the train batch size.
    Numbers given in the config are kept as they are.
    """
    t = dict(t)
    effective = int(t.get("effective_batch_size") or 8)
    note = "config"
    if str(t["per_device_train_batch_size"]).lower() == "auto":
        batch, source = _auto_batch(kind, bool(t.get("gradient_checkpointing")))
        t["per_device_train_batch_size"] = max(1, min(batch, effective))
        note = f"auto theo {source}"
    batch = int(t["per_device_train_batch_size"])
    if str(t["gradient_accumulation_steps"]).lower() == "auto":
        t["gradient_accumulation_steps"] = max(1, effective // batch)
    if str(t["per_device_eval_batch_size"]).lower() == "auto":
        t["per_device_eval_batch_size"] = batch
    t["per_device_train_batch_size"] = batch
    t["gradient_accumulation_steps"] = int(t["gradient_accumulation_steps"])
    t["per_device_eval_batch_size"] = int(t["per_device_eval_batch_size"])
    print(f"Batch: {batch} x accum {t['gradient_accumulation_steps']} "
          f"= {batch * t['gradient_accumulation_steps']} (eval batch {t['per_device_eval_batch_size']}) [{note}]")
    return t


def resolve_init_model(cfg: dict) -> str:
    """Model to start training from: model.init_from if that folder exists, else the pretrained model.

    models/finetuned/ is not in git, so a fresh clone falls back to the pretrained model
    instead of crashing.
    """
    init_from = cfg["model"].get("init_from")
    if init_from:
        p = abspath(init_from)
        if p.is_dir() and any(p.iterdir()):
            return str(p)
        print(f"CẢNH BÁO: không thấy model.init_from = {init_from} (thư mục models/finetuned không có trong git).\n"
              f"          Train từ model gốc {cfg['model']['pretrained']} thay thế.")
    return resolve_model(cfg, cfg["model"]["pretrained"])
