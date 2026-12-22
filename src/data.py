"""Chargement des images, découpage 70/15/15 et Dataset PyTorch."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .masks import random_train_mask

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def make_splits(image_dir: str | Path, out_json: str | Path, ratios=(0.70, 0.15, 0.15), seed: int = 42,
                max_images: int | None = None) -> dict:
    """Découpage reproductible entraînement / validation / test, sauvegardé en JSON
    (le fichier JSON est versionné dans Git : tout le monde évalue sur les mêmes images)."""
    paths = [str(p.relative_to(image_dir)) for p in list_images(image_dir)]
    rnd = random.Random(seed)
    rnd.shuffle(paths)
    if max_images:
        paths = paths[:max_images]
    n = len(paths)
    n_tr, n_va = int(ratios[0] * n), int(ratios[1] * n)
    splits = {"root": str(image_dir), "seed": seed,
              "train": sorted(paths[:n_tr]),
              "val": sorted(paths[n_tr:n_tr + n_va]),
              "test": sorted(paths[n_tr + n_va:])}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(splits, indent=1))
    return splits


def load_rgb(path: str | Path, size: int) -> np.ndarray:
    """Lecture + recadrage carré central + redimensionnement -> uint8 RGB (size, size, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    img = img[top:top + s, left:left + s]
    interp = cv2.INTER_AREA if s > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HWC [0,255] -> float CHW [-1,1]"""
    return torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0


def to_uint8(t: torch.Tensor) -> np.ndarray:
    """float CHW [-1,1] -> uint8 HWC"""
    return ((t.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()


class InpaintDataset(Dataset):
    """Renvoie (image, masque). Les images sont mises en cache en mémoire (petit jeu : ~1 500 images).

    - train=True  : augmentation (flip / rotation 90°, symétries naturelles du zellige)
                    + crop aléatoire léger + masque aléatoire (type et taille tirés au hasard).
    - train=False : pas d'augmentation, masque fourni par l'évaluation (masque nul ici).
    """

    def __init__(self, splits_json: str | Path, split: str, size: int = 128, train: bool = True,
                 image_root: str | Path | None = None, with_mask: bool = True, seed: int = 0):
        sp = json.loads(Path(splits_json).read_text())
        root = Path(image_root or sp["root"])
        self.ids = sp[split]
        self.size, self.train, self.with_mask = size, train, with_mask
        load_size = int(size * 1.125) if train else size
        self.cache = [load_rgb(root / p, load_size) for p in self.ids]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = self.cache[i]
        if self.train:
            s = self.size
            top = int(self.rng.integers(0, img.shape[0] - s + 1))
            left = int(self.rng.integers(0, img.shape[1] - s + 1))
            img = img[top:top + s, left:left + s]
            if self.rng.random() < 0.5:
                img = img[:, ::-1]
            img = np.rot90(img, int(self.rng.integers(0, 4)))
            img = np.ascontiguousarray(img)
        x = to_tensor(img)
        if not self.with_mask:
            return x
        m = random_train_mask(self.size, self.size, self.rng) if self.train else np.zeros((self.size, self.size), np.float32)
        return x, torch.from_numpy(m)[None]


def worker_init_fn(worker_id):
    """Chaque worker du DataLoader a sa propre graine (sinon masques identiques entre workers)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)
