"""Outils communs : configuration YAML, graine, appareil, journal CSV, mémoire GPU."""
from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Charge un YAML ; `base:` permet d'hériter d'un autre fichier ; overrides 'a.b=valeur'."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = deep_update(base, cfg)
    for o in overrides or []:
        k, v = o.split("=", 1)
        d = cfg
        keys = k.split(".")
        for kk in keys[:-1]:
            d = d.setdefault(kk, {})
        d[keys[-1]] = yaml.safe_load(v)
    return cfg


def deep_update(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def vram_gb() -> float:
    """Pic de mémoire GPU allouée par PyTorch depuis le dernier reset (Go)."""
    return torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0


def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class CSVLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f, self.w = None, None

    def log(self, **row):
        if self.w is None:
            new = not self.path.exists()
            self.f = self.path.open("a", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=list(row))
            if new:
                self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()


class Timer:
    def __enter__(self):
        sync()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync()
        self.s = time.perf_counter() - self.t


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
