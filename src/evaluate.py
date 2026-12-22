"""Évaluation chiffrée + étude de l'effet de la taille du masque + figures qualitatives.

    python -m src.evaluate --config configs/eval.yaml

Pour chaque image de test × type de masque (carré, central, irrégulier) × taille (10/20/40 %)
× méthode, on produit N propositions et on mesure :
  - psnr / psnr_hole / ssim / l1_hole : fidélité à l'image d'origine (moyenne sur les N propositions)
  - lpips : distance perçue (plus bas = plus proche visuellement), si le paquet lpips est installé
  - psnr_best : meilleure des N propositions (intéressant pour les méthodes multi-propositions)
  - div_l1 / div_lpips : diversité moyenne entre les N propositions (0 = toutes identiques)
  - time_s : temps pour produire les N propositions ; vram_gb : pic mémoire GPU
Sorties : results/tables/*.csv et results/figures/*.png
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity

from .data import load_rgb, to_tensor
from .inpaint import METHOD_LABELS, Inpainter
from .masks import fixed_eval_mask
from .train_common import ensure_splits
from .utils import Timer, count_params, get_device, load_config, reset_vram, resolve, vram_gb

# palette catégorielle validée (daltonisme) + marqueurs distincts : la couleur n'est jamais seule
COLORS = {"telea": "#257de0", "ns": "#f47230", "gan": "#00b894", "vqvae_pixelcnn": "#f2a600"}
MARKERS = {"telea": "o", "ns": "s", "gan": "^", "vqvae_pixelcnn": "D"}
TYPE_FR = {"square": "carré aléatoire", "central": "carré central", "irregular": "irrégulier"}


def psnr(a, b, mask=None):
    a, b = a.astype(np.float64), b.astype(np.float64)
    se = (a - b) ** 2
    mse = se[mask > 0.5].mean() if mask is not None else se.mean()
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


class LPIPS:
    def __init__(self, dev):
        import lpips  # pip install lpips
        self.net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, a, b):
        return float(self.net(to_tensor(a)[None].to(self.dev), to_tensor(b)[None].to(self.dev)))


def evaluate(cfg):
    dev = get_device()
    out = resolve(cfg["out_dir"])
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    sp = json.loads(Path(ensure_splits(cfg)).read_text())
    ids = sp[cfg.get("split", "test")][: cfg.get("max_images") or None]
    root, size = resolve(cfg["data"]["image_dir"]), cfg["data"]["size"]
    inp = Inpainter.from_config(cfg)
    methods = [m for m in cfg["methods"] if m in inp.available()]
    missing = set(cfg["methods"]) - set(methods)
    if missing:
        print("checkpoints absents, méthodes ignorées :", missing)
    lp = None
    if cfg.get("lpips", True):
        try:
            lp = LPIPS(dev)
        except Exception as e:
            print("LPIPS indisponible (", e, ") -> colonnes lpips vides")
    n = cfg["n_proposals"]
    rows = []
    for k, image_id in enumerate(ids):
        gt = load_rgb(root / image_id, size)
        for mtype, ratio in itertools.product(cfg["mask_types"], cfg["mask_ratios"]):
            mask = fixed_eval_mask(size, size, image_id, mtype, ratio)
            for meth in methods:
                reset_vram()
                with Timer() as tm:
                    props = inp.run(meth, gt, mask, n=n, seed=k)
                r = {"image_id": image_id, "method": meth, "mask_type": mtype, "ratio": ratio,
                     "coverage": float(mask.mean()), "time_s": tm.s, "vram_gb": vram_gb()}
                r["psnr"] = np.mean([psnr(p, gt) for p in props])
                r["psnr_hole"] = np.mean([psnr(p, gt, mask) for p in props])
                r["psnr_best"] = np.max([psnr(p, gt) for p in props])
                r["ssim"] = np.mean([structural_similarity(p, gt, channel_axis=2, data_range=255) for p in props])
                r["l1_hole"] = np.mean([np.abs(p.astype(float) - gt)[mask > 0.5].mean() / 255 for p in props])
                pairs = list(itertools.combinations(range(len(props)), 2))
                r["div_l1"] = np.mean([np.abs(props[i].astype(float) - props[j])[mask > 0.5].mean() / 255
                                       for i, j in pairs]) if pairs else 0.0
                if lp is not None:
                    r["lpips"] = np.mean([lp(p, gt) for p in props])
                    r["div_lpips"] = (np.mean([lp(props[i], props[j]) for i, j in pairs])
                                      if meth in ("gan", "vqvae_pixelcnn") else 0.0)
                rows.append(r)
        print(f"[{k+1}/{len(ids)}] {image_id}")
    df = pd.DataFrame(rows)
    info = {"image_dir": cfg["data"]["image_dir"], "size": size, "n_test_images": len(ids),
            "n_proposals": n, "methods": methods, "lpips": lp is not None,
            "device": str(dev), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "synthetic_data": "procedural" in str(cfg["data"]["image_dir"]),
            "params_M": {"telea": 0, "ns": 0,
                         "gan": round(count_params(inp.G) / 1e6, 2) if inp.G is not None else None,
                         "vqvae_pixelcnn": round((count_params(inp.vq) + count_params(inp.pcnn)) / 1e6, 2)
                         if inp.pcnn is not None else None}}
    (out / "tables" / "run_info.json").write_text(json.dumps(info, indent=1))
    df.to_csv(out / "tables" / "metrics_raw.csv", index=False)
    summarize(df, out)
    qualitative(inp, methods, ids[: cfg.get("n_qualitative", 6)], root, size, out, n)
    return df


def summarize(df: pd.DataFrame, out: Path):
    cols = [c for c in ["psnr", "psnr_hole", "ssim", "l1_hole", "lpips", "psnr_best", "div_l1", "div_lpips",
                        "time_s", "vram_gb"] if c in df]
    by_m = df.groupby("method")[cols].mean().round(4)
    by_m.to_csv(out / "tables" / "summary_by_method.csv")
    by_mr = df.groupby(["method", "ratio"])[cols].mean().round(4)
    by_mr.to_csv(out / "tables" / "mask_size_study.csv")
    by_mtr = df.groupby(["method", "mask_type", "ratio"])[cols].mean().round(4)
    by_mtr.to_csv(out / "tables" / "mask_type_size_study.csv")
    print("\n=== Résumé par méthode ===\n", by_m.to_string())
    print("\n=== Effet de la taille du masque ===\n", by_mr[[c for c in ("psnr_hole", "ssim", "lpips") if c in cols]].to_string())
    # Figures de l'étude de taille : une figure par métrique, un panneau par type de masque (petits multiples)
    for metric, label, better in [("psnr_hole", "PSNR dans le trou (dB)", "plus haut = mieux"),
                                  ("ssim", "SSIM image entière", "plus haut = mieux"),
                                  ("lpips", "LPIPS", "plus bas = mieux"),
                                  ("div_l1", "Diversité entre propositions (L1)", "0 = propositions identiques")]:
        if metric not in df:
            continue
        types = list(dict.fromkeys(df["mask_type"]))
        fig, axes = plt.subplots(1, len(types), figsize=(4.2 * len(types), 3.4), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, t in zip(axes, types):
            sub = df[df.mask_type == t].groupby(["method", "ratio"])[metric].mean().reset_index()
            for meth in dict.fromkeys(df["method"]):
                s = sub[sub.method == meth]
                ax.plot(s.ratio * 100, s[metric], color=COLORS.get(meth), marker=MARKERS.get(meth),
                        markersize=7, linewidth=2, label=METHOD_LABELS.get(meth, meth))
            ax.set_title(f"Masque {TYPE_FR.get(t, t)}", fontsize=11)
            ax.set_xlabel("Taille de la zone manquante (%)")
            ax.set_xticks(sorted(df.ratio.unique() * 100))
            ax.grid(alpha=0.25, linewidth=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0].set_ylabel(f"{label}\n({better})")
        axes[-1].legend(frameon=False, fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(out / "figures" / f"mask_size_{metric}.png", dpi=160)
        plt.close(fig)


def qualitative(inp, methods, ids, root, size, out: Path, n):
    """Figure 1 : comparaison des méthodes ; Figure 2 : 4 propositions par méthode stochastique."""
    configs = [("square", 0.2), ("central", 0.4), ("irregular", 0.2)]
    cols = ["Image abîmée"] + [METHOD_LABELS[m].split(":")[-1].strip() for m in methods] + ["Original"]
    fig, axes = plt.subplots(len(ids[:2]) * len(configs), len(cols), figsize=(1.9 * len(cols), 1.9 * len(ids[:2]) * len(configs)))
    axes = np.atleast_2d(axes)
    r = 0
    for k, image_id in enumerate(ids[:2]):
        gt = load_rgb(root / image_id, size)
        for mtype, ratio in configs:
            mask = fixed_eval_mask(size, size, image_id, mtype, ratio)
            damaged = gt.copy(); damaged[mask > 0.5] = 255
            row = [damaged] + [inp.run(m, gt, mask, n=1, seed=k)[0] for m in methods] + [gt]
            for c, im in enumerate(row):
                axes[r, c].imshow(im); axes[r, c].axis("off")
                if r == 0:
                    axes[r, c].set_title(cols[c], fontsize=9)
            axes[r, 0].text(-8, size / 2, f"{TYPE_FR[mtype]}\n{int(ratio*100)} %", fontsize=7, ha="right", va="center")
            r += 1
    fig.tight_layout(); fig.savefig(out / "figures" / "qualitative_comparison.png", dpi=150); plt.close(fig)

    stoch = [m for m in methods if m in ("gan", "vqvae_pixelcnn")]
    if not stoch:
        return
    fig, axes = plt.subplots(len(stoch) * 2, n + 2, figsize=(1.9 * (n + 2), 1.9 * 2 * len(stoch)))
    axes = np.atleast_2d(axes)
    r = 0
    for k, image_id in enumerate(ids[:2]):
        gt = load_rgb(root / image_id, size)
        mask = fixed_eval_mask(size, size, image_id, "central", 0.2)
        damaged = gt.copy(); damaged[mask > 0.5] = 255
        for meth in stoch:
            props = inp.run(meth, gt, mask, n=n, seed=k)
            row = [damaged] + props + [gt]
            for c, im in enumerate(row):
                axes[r, c].imshow(im); axes[r, c].axis("off")
            axes[r, 1].set_title(f"{METHOD_LABELS[meth]} : {n} propositions", fontsize=9, loc="left")
            r += 1
    fig.tight_layout(); fig.savefig(out / "figures" / "multiple_proposals.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(resolve(a.config), a.set)
    evaluate(cfg)
