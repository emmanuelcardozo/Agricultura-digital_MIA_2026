import hashlib
import json
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def data_path(root, relative):
    # Accept manifests transported from Windows, but never absolute/traversing paths.
    p = Path(str(relative).replace("\\", "/"))
    base = Path(root).resolve()
    target = (base / p).resolve()
    if p.is_absolute() or ":" in str(p) or not target.is_relative_to(base):
        raise ValueError(f"Ruta no relativa o fuera de data-root: {relative}")
    return target


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_for(name="auto"):
    import torch
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)
