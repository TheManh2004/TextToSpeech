from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "train_config.yaml"


def load_config(path=None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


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

    return "cuda" if torch.cuda.is_available() else "cpu"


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
                "  .\\.venv-dml\\Scripts\\python.exe scripts\\train.py --device dml"
            )
        import torch_directml

        return "dml", torch_directml.device()
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Không có CUDA trên máy này. Dùng --device cpu hoặc dml.")
    if name not in ("cpu", "cuda"):
        raise SystemExit(f"device không hợp lệ: {name} (auto | cpu | cuda | dml)")
    return name, torch.device(name)
