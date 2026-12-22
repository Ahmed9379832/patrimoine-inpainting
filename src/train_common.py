"""Préparation commune des données pour les scripts d'entraînement."""
from __future__ import annotations

import argparse

from torch.utils.data import DataLoader

from .data import InpaintDataset, make_splits, worker_init_fn
from .utils import load_config, resolve, seed_everything


def parse_args(default_cfg: str):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=default_cfg)
    ap.add_argument("--set", nargs="*", default=[], help="surcharges, ex. train.epochs=5 data.size=64")
    a = ap.parse_args()
    cfg = load_config(resolve(a.config), a.set)
    seed_everything(cfg.get("seed", 42))
    return cfg


def ensure_splits(cfg) -> str:
    d = cfg["data"]
    sp = resolve(d["splits"])
    if not sp.exists():
        s = make_splits(resolve(d["image_dir"]), sp, tuple(d["split_ratios"]), cfg.get("seed", 42), d.get("max_images"))
        print(f"découpage créé : {len(s['train'])} train / {len(s['val'])} val / {len(s['test'])} test")
    return str(sp)


def loaders(cfg, with_mask=True):
    d, t = cfg["data"], cfg["train"]
    sp = ensure_splits(cfg)
    root = resolve(d["image_dir"])
    tr = InpaintDataset(sp, "train", d["size"], True, root, with_mask, seed=cfg.get("seed", 42))
    va = InpaintDataset(sp, "val", d["size"], True, root, with_mask, seed=123)  # masques aléatoires mais graine fixe
    kw = dict(num_workers=d.get("num_workers", 2), worker_init_fn=worker_init_fn, pin_memory=True)
    return (DataLoader(tr, t["batch_size"], shuffle=True, drop_last=True, persistent_workers=kw["num_workers"] > 0, **kw),
            DataLoader(va, t["batch_size"], shuffle=False, **kw))
