"""Zelliges procéduraux (synthétiques).

Sert UNIQUEMENT à :
  1. tester le pipeline de bout en bout sans GPU ni téléchargement (smoke test) ;
  2. éventuellement, compléter le jeu réel (toujours étiqueté "synthetic" dans la fiche des données).
Ces images ne remplacent pas le jeu Kaggle : les résultats du rapport doivent venir des vraies images.

Motif : étoiles à 8 branches (deux carrés tournés de 45°) sur une grille, + croix intercalaires,
joints (lignes de ciment) et légère texture d'émail.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

PALETTES = [
    [(30, 110, 60), (240, 240, 235), (20, 20, 20), (40, 70, 150)],     # vert / blanc / noir / bleu
    [(25, 60, 140), (235, 235, 225), (200, 150, 40), (20, 20, 20)],    # bleu / blanc / ocre / noir
    [(150, 40, 35), (240, 230, 210), (30, 100, 70), (20, 20, 20)],     # rouge / crème / vert / noir
    [(20, 120, 130), (245, 245, 240), (60, 40, 30), (210, 170, 60)],   # turquoise / blanc / brun / or
    [(60, 60, 60), (230, 225, 215), (40, 110, 60), (170, 50, 40)],     # gris / crème / vert / rouge
]


def _star_points(cx, cy, r, rot):
    pts = []
    for k in range(16):
        ang = rot + k * math.pi / 8
        rad = r if k % 2 == 0 else r * 0.62
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    return np.array(pts, np.int32)


def _cross_points(cx, cy, r, rot):
    pts = []
    for k in range(8):
        ang = rot + k * math.pi / 4 + math.pi / 8
        rad = r if k % 2 == 0 else r * 0.45
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    return np.array(pts, np.int32)


def make_zellige(size: int = 128, rng: np.random.Generator | None = None, supersample: int = 4) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng()
    S = size * supersample
    pal = [np.array(c) for c in PALETTES[int(rng.integers(len(PALETTES)))]]
    rng.shuffle(pal)
    bg, star_c, cross_c, center_c = [tuple(int(v) for v in c) for c in pal]
    img = np.full((S, S, 3), bg, np.uint8)
    period = S / rng.uniform(2.0, 4.5)
    rot = rng.choice([0.0, math.pi / 8, math.pi / 4])
    off_x, off_y = rng.uniform(0, period, 2)
    grout = (int(rng.integers(15, 60)),) * 3
    lw = max(1, int(S * 0.006))
    n = int(S / period) + 3
    for i in range(-1, n):
        for j in range(-1, n):
            cx, cy = off_x + i * period, off_y + j * period
            r = period * 0.42
            star = _star_points(cx, cy, r, rot)
            cv2.fillPoly(img, [star], star_c)
            cv2.polylines(img, [star], True, grout, lw)
            inner = _star_points(cx, cy, r * 0.45, rot + math.pi / 8)
            cv2.fillPoly(img, [inner], center_c)
            cv2.polylines(img, [inner], True, grout, lw)
            cr = _cross_points(cx + period / 2, cy + period / 2, period * 0.30, rot)
            cv2.fillPoly(img, [cr], cross_c)
            cv2.polylines(img, [cr], True, grout, lw)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    # texture d'émail : variation douce de luminosité + bruit fin
    low = cv2.resize(rng.normal(0, 1, (6, 6)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    img *= (1 + 0.06 * low)[..., None]
    img += rng.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)  # RGB


def generate_folder(out_dir: str | Path, n: int = 400, size: int = 128, seed: int = 0) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for k in range(n):
        p = out_dir / f"procedural_{k:04d}.png"
        cv2.imwrite(str(p), cv2.cvtColor(make_zellige(size, rng), cv2.COLOR_RGB2BGR))
        paths.append(p)
    return paths


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/procedural")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    print(len(generate_folder(a.out, a.n, a.size)), "images écrites dans", a.out)
