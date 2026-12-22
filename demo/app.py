"""Démo interactive : charger une image, peindre la zone abîmée, obtenir 4 propositions.

    python demo/app.py                       # utilise configs/eval.yaml (checkpoints entraînés)
    python demo/app.py --share               # lien public temporaire (pratique sur Colab)

Sur Colab : lancer le notebook 06_demo.ipynb (il appelle ce fichier avec --share).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inpaint import METHOD_LABELS, Inpainter  # noqa: E402
from src.masks import make_mask  # noqa: E402


def build(inp: Inpainter, size: int):
    choices = [(METHOD_LABELS[m], m) for m in inp.available()]

    def prepare(editor):
        """Récupère l'image et le masque peint dans l'éditeur, puis les met à la taille du modèle."""
        if editor is None or editor.get("background") is None:
            raise gr.Error("Chargez d'abord une image.")
        bg = editor["background"]
        img = bg[..., :3] if bg.ndim == 3 else np.stack([bg] * 3, -1)
        paint = np.zeros(img.shape[:2], np.float32)
        for layer in editor.get("layers") or []:
            if layer is not None and layer.ndim == 3 and layer.shape[2] == 4:
                paint = np.maximum(paint, (layer[..., 3] > 0).astype(np.float32))
        h, w = img.shape[:2]
        s = min(h, w)
        t, l = (h - s) // 2, (w - s) // 2
        img = cv2.resize(img[t:t + s, l:l + s].astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(paint[t:t + s, l:l + s], (size, size), interpolation=cv2.INTER_NEAREST)
        return img, mask

    def run(editor, method, auto_type, auto_ratio, seed):
        img, mask = prepare(editor)
        if mask.sum() == 0:  # aucun trait peint => masque automatique
            mask = make_mask(size, size, auto_type, auto_ratio / 100, np.random.default_rng(int(seed)))
        damaged = img.copy()
        damaged[mask > 0.5] = 255
        t0 = time.perf_counter()
        props = inp.run(method, img, mask, n=4, seed=int(seed))
        dt = time.perf_counter() - t0
        up = lambda a: cv2.resize(a, (256, 256), interpolation=cv2.INTER_NEAREST)  # noqa: E731
        info = (f"**{METHOD_LABELS[method]}** : 4 propositions en {dt:.2f} s - zone manquante : "
                f"{100 * mask.mean():.1f} % de l'image ({size}×{size} px).")
        if method in ("telea", "ns"):
            info += " Méthode déterministe : les 4 propositions sont identiques."
        return up(damaged), [(up(p), f"Proposition {i + 1}") for i, p in enumerate(props)], info

    with gr.Blocks(title="Restaurer le patrimoine par inpainting") as app:
        gr.Markdown("# Restaurer le patrimoine par inpainting\n"
                    "1. Chargez une image de zellige, motif ou manuscrit. "
                    "2. **Peignez la zone abîmée** avec le pinceau (ou laissez vide pour un masque automatique). "
                    "3. Choisissez une méthode et cliquez sur *Restaurer*.")
        with gr.Row():
            with gr.Column(scale=1):
                editor = gr.ImageEditor(label="Image + zone à restaurer", type="numpy",
                                        brush=gr.Brush(colors=["#ff00ff"], default_size=12),
                                        eraser=gr.Eraser(default_size=12), height=420)
                method = gr.Radio(choices, value=choices[-1][1], label="Méthode")
                with gr.Accordion("Masque automatique (si rien n'est peint)", open=False):
                    auto_type = gr.Dropdown(["square", "central", "irregular"], value="central", label="Type")
                    auto_ratio = gr.Slider(5, 50, 20, step=5, label="Taille (%)")
                seed = gr.Number(0, label="Graine (changez-la pour d'autres propositions)", precision=0)
                btn = gr.Button("Restaurer", variant="primary")
            with gr.Column(scale=1):
                damaged = gr.Image(label="Image abîmée (zone manquante en blanc)", height=256)
                gallery = gr.Gallery(label="4 propositions", columns=2, height=540)
                info = gr.Markdown()
        btn.click(run, [editor, method, auto_type, auto_ratio, seed], [damaged, gallery, info])
        ex = sorted((ROOT / "demo" / "examples").glob("*.png"))
        if ex:
            gr.Examples([[str(p)] for p in ex], [editor])
        gr.Markdown("_Les propositions sont des hypothèses plausibles générées par un modèle, "
                    "pas une reconstitution historique certifiée : à valider par un spécialiste._")
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    from src.utils import load_config, resolve
    cfg = load_config(resolve(a.config))
    inp = Inpainter.from_config(cfg)
    print("méthodes disponibles :", inp.available())
    build(inp, cfg["data"]["size"]).launch(share=a.share, server_port=a.port)
