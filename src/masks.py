"""Génération automatique de masques (zones manquantes).

Convention : un masque est un tableau float32 (H, W) où 1 = pixel MANQUANT, 0 = pixel connu.

Trois familles demandées par le sujet :
  - "square"    : carré placé aléatoirement dans l'image ;
  - "central"   : carré centré (cas le plus difficile : aucun bord de l'image proche) ;
  - "irregular" : traits de pinceau aléatoires (fissures, écaillures, taches).
Trois tailles cibles : environ 10 %, 20 % et 40 % de la surface de l'image.
"""
from __future__ import annotations

import math
import zlib

import cv2
import numpy as np

MASK_TYPES = ("square", "central", "irregular")
MASK_RATIOS = (0.10, 0.20, 0.40)


def _square(h: int, w: int, ratio: float, rng: np.random.Generator, central: bool) -> np.ndarray:
    side = int(round(math.sqrt(ratio * h * w)))
    side = max(1, min(side, h, w))
    if central:
        top, left = (h - side) // 2, (w - side) // 2
    else:
        top = int(rng.integers(0, h - side + 1))
        left = int(rng.integers(0, w - side + 1))
    m = np.zeros((h, w), np.float32)
    m[top:top + side, left:left + side] = 1.0
    return m


def _irregular(h: int, w: int, ratio: float, rng: np.random.Generator, tol: float = 0.015) -> np.ndarray:
    """Traits épais aléatoires ajoutés jusqu'à atteindre la couverture cible (± tol)."""
    m = np.zeros((h, w), np.uint8)
    target = ratio * h * w
    base_width = max(3, int(min(h, w) * (0.05 + 0.10 * ratio)))
    for _ in range(400):
        cov = m.sum()
        if cov >= target * (1 - tol):
            break
        remaining = (target - cov) / (h * w)
        width = max(2, int(base_width * min(1.0, 0.4 + remaining / max(ratio, 1e-6))))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        n_vertex = int(rng.integers(2, 6))
        trial = m.copy()
        for _ in range(n_vertex):
            angle = rng.uniform(0, 2 * math.pi)
            length = rng.uniform(0.1, 0.35) * min(h, w)
            nx = int(np.clip(x + length * math.cos(angle), 0, w - 1))
            ny = int(np.clip(y + length * math.sin(angle), 0, h - 1))
            cv2.line(trial, (x, y), (nx, ny), 1, width)
            cv2.circle(trial, (nx, ny), width // 2, 1, -1)
            x, y = nx, ny
        # on refuse un trait qui ferait trop dépasser la cible
        if trial.sum() <= target * (1 + tol) or cov == 0:
            m = trial
        else:
            # on retente avec un trait plus fin au prochain tour
            base_width = max(2, base_width - 1)
    return m.astype(np.float32)


def make_mask(h: int, w: int, mask_type: str, ratio: float, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng()
    if mask_type == "square":
        return _square(h, w, ratio, rng, central=False)
    if mask_type == "central":
        return _square(h, w, ratio, rng, central=True)
    if mask_type == "irregular":
        return _irregular(h, w, ratio, rng)
    raise ValueError(f"type de masque inconnu : {mask_type}")


def random_train_mask(h: int, w: int, rng: np.random.Generator, ratio_range=(0.05, 0.45)) -> np.ndarray:
    """Masque aléatoire pour l'entraînement : type et taille tirés au hasard."""
    mask_type = MASK_TYPES[int(rng.integers(0, len(MASK_TYPES)))]
    ratio = float(rng.uniform(*ratio_range))
    return make_mask(h, w, mask_type, ratio, rng)


def fixed_eval_mask(h: int, w: int, image_id: str, mask_type: str, ratio: float) -> np.ndarray:
    """Masque déterministe pour l'évaluation : même image + même config => même masque,
    pour toutes les méthodes et tous les membres de l'équipe (reproductibilité)."""
    seed = zlib.crc32(f"{image_id}|{mask_type}|{ratio:.2f}".encode())
    return make_mask(h, w, mask_type, ratio, np.random.default_rng(seed))


def coverage(mask: np.ndarray) -> float:
    return float(mask.mean())
