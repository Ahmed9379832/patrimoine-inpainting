"""Génère les notebooks numérotés (données, baseline, modèles, évaluation, démo).
Les notebooks restent courts : la logique est dans src/ (réutilisable, testée)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Ahmed9379832/patrimoine-inpainting.git"

SETUP = f"""# --- Installation (Colab / Kaggle) : à exécuter une fois par session ---
import os, sys
if not os.path.exists("patrimoine-inpainting") and not os.path.exists("src"):
    !git clone {REPO}
if os.path.exists("patrimoine-inpainting"):
    %cd patrimoine-inpainting
!pip install -q -r requirements.txt
import torch; print("GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun (CPU)")"""

DRIVE = """# (Colab) sauvegarder les checkpoints sur Google Drive pour ne pas les perdre
USE_DRIVE = False
if USE_DRIVE:
    from google.colab import drive; drive.mount("/content/drive")
    !mkdir -p /content/drive/MyDrive/patrimoine-inpainting/checkpoints
    !ln -sfn /content/drive/MyDrive/patrimoine-inpainting/checkpoints checkpoints"""


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


NB = {
    "01_donnees.ipynb": [
        md("# 01 · Données\nTéléchargement du jeu **Moroccan Zellige (Kaggle)**, complément Wikimedia facultatif, "
           "découpage **70/15/15** et visualisation des **masques** (carré, central, irrégulier × 10/20/40 %)."),
        code(SETUP),
        md("## 1. Jeu principal : Kaggle\nSur Colab : déposez votre `kaggle.json` (compte Kaggle → Settings → API). "
           "Sur Kaggle : ajoutez le jeu `zelligproject/moroccan-zellige` au notebook (bouton *Add data*)."),
        code("""# Colab uniquement : jeton Kaggle
# from google.colab import files; files.upload()  # choisir kaggle.json
# !mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!python data/download.py kaggle --out data/raw/zellige"""),
        md("## 2. Complément facultatif : Wikimedia Commons (licences libres, CSV auteur / URL / licence)"),
        code("# !python data/download.py wikimedia --out data/raw/zellige/wikimedia --max-files 300 --patches-per-image 4"),
        md("## 3. Découpage 70 / 15 / 15 (versionné dans Git : `data/splits.json`)"),
        code("""from src.utils import load_config, resolve
from src.data import make_splits, list_images
cfg = load_config("configs/data.yaml")
print(len(list_images(resolve(cfg["data"]["image_dir"]))), "images trouvées")
s = make_splits(resolve(cfg["data"]["image_dir"]), resolve(cfg["data"]["splits"]), cfg["data"]["split_ratios"],
                cfg["seed"], cfg["data"]["max_images"])
print({k: len(v) for k, v in s.items() if isinstance(v, list)})"""),
        md("## 4. Aperçu des images et des masques"),
        code("""import matplotlib.pyplot as plt, numpy as np
from src.data import load_rgb
from src.masks import fixed_eval_mask, MASK_TYPES, MASK_RATIOS
root, size = resolve(cfg["data"]["image_dir"]), cfg["data"]["size"]
img_id = s["test"][0]; img = load_rgb(root / img_id, size)
fig, ax = plt.subplots(3, 3, figsize=(7, 7))
for i, t in enumerate(MASK_TYPES):
    for j, r in enumerate(MASK_RATIOS):
        m = fixed_eval_mask(size, size, img_id, t, r); d = img.copy(); d[m > 0.5] = 255
        ax[i, j].imshow(d); ax[i, j].set_title(f"{t} {int(r*100)} % (réel {100*m.mean():.1f} %)", fontsize=8); ax[i, j].axis("off")
plt.tight_layout(); plt.savefig("results/figures/masks_overview.png", dpi=150); plt.show()"""),
        code("!head -5 data/sources.csv   # traçabilité des licences"),
    ],
    "02_baseline.ipynb": [
        md("# 02 · Méthode simple (baseline)\nInpainting classique OpenCV : **Telea** (propagation depuis le bord) "
           "et **Navier-Stokes**. Aucun apprentissage : c'est le point de comparaison minimal."),
        code(SETUP),
        code("""import matplotlib.pyplot as plt, json
from src.utils import load_config, resolve
from src.data import load_rgb
from src.masks import fixed_eval_mask
from src.models.baseline import inpaint_opencv
cfg = load_config("configs/data.yaml"); s = json.loads(open(cfg["data"]["splits"]).read())
root, size = resolve(cfg["data"]["image_dir"]), cfg["data"]["size"]
fig, ax = plt.subplots(3, 4, figsize=(9, 7))
for i, (t, r) in enumerate([("square", .1), ("central", .2), ("irregular", .4)]):
    img = load_rgb(root / s["test"][i], size); m = fixed_eval_mask(size, size, s["test"][i], t, r)
    d = img.copy(); d[m > .5] = 255
    for j, (im, title) in enumerate([(d, f"abîmée {t} {int(r*100)}%"), (inpaint_opencv(img, m, "telea"), "Telea"),
                                     (inpaint_opencv(img, m, "ns"), "Navier-Stokes"), (img, "original")]):
        ax[i, j].imshow(im); ax[i, j].set_title(title, fontsize=8); ax[i, j].axis("off")
plt.tight_layout(); plt.show()"""),
        md("**À observer** : les méthodes simples lissent le trou (flou) ; elles fonctionnent pour les petits trous "
           "mais ne peuvent pas « inventer » le motif géométrique d'un grand trou central."),
    ],
    "03_gan.ipynb": [
        md("# 03 · GAN d'inpainting (U-Net + PatchGAN + bruit z)\nDurée indicative sur T4 : ~25-40 min pour 80 époques en 128×128. "
           "Pic VRAM attendu : bien en dessous de 12 Go (affiché à chaque époque)."),
        code(SETUP), code(DRIVE),
        code("!python -m src.train_gan --config configs/gan.yaml\n# essai rapide : !python -m src.train_gan --set train.epochs=3"),
        code("""import pandas as pd, matplotlib.pyplot as plt
log = pd.read_csv("checkpoints/gan/log.csv"); print(log.tail())
log.plot(x="epoch", y=["val_l1_hole"], figsize=(5, 3)); plt.title("L1 validation dans le trou"); plt.show()"""),
        code("""from IPython.display import Image, display
import glob; display(Image(sorted(glob.glob("checkpoints/gan/samples_ep*.png"))[-1]))  # ligne 1 : abîmée, 2 : GAN, 3 : original"""),
    ],
    "04_vqvae_pixelcnn.ipynb": [
        md("# 04 · VQ-VAE + PixelCNN\n**Étape 1** : le VQ-VAE apprend un dictionnaire de codes visuels (image 128×128 → grille 32×32).  \n"
           "**Étape 2** : le PixelCNN conditionnel apprend à deviner les codes manquants à partir des codes connus.  \n"
           "**Inférence** : on tire les codes manquants au sort, case par case → plusieurs complétions différentes."),
        code(SETUP), code(DRIVE),
        code("!python -m src.train_vqvae --config configs/vqvae.yaml"),
        code("""import pandas as pd; log = pd.read_csv("checkpoints/vqvae/log.csv"); print(log.tail())
# vérifier : val_psnr qui monte et perplexity élevée (= beaucoup de codes utilisés, pas d'effondrement)"""),
        code("""from IPython.display import Image, display; import glob
display(Image(sorted(glob.glob("checkpoints/vqvae/recon_ep*.png"))[-1]))  # haut : original, bas : reconstruction"""),
        code("!python -m src.train_pixelcnn --config configs/pixelcnn.yaml"),
        code("""import pandas as pd; print(pd.read_csv("checkpoints/pixelcnn/log.csv").tail())"""),
    ],
    "05_evaluation.ipynb": [
        md("# 05 · Évaluation et étude de la taille du masque\n9 configurations de masque (3 types × 3 tailles) × 4 méthodes, "
           "4 propositions par méthode. Sorties : `results/tables/*.csv`, `results/figures/*.png`."),
        code(SETUP),
        code("!python -m src.evaluate --config configs/eval.yaml\n# essai rapide : --set max_images=20"),
        code("""import pandas as pd
print(pd.read_csv("results/tables/summary_by_method.csv").to_markdown(index=False))
print(pd.read_csv("results/tables/mask_size_study.csv").to_markdown(index=False))"""),
        code("""from IPython.display import Image, display
for f in ["mask_size_psnr_hole", "mask_size_lpips", "mask_size_div_l1", "qualitative_comparison", "multiple_proposals"]:
    try: display(Image(f"results/figures/{f}.png"))
    except FileNotFoundError: pass"""),
        md("**Questions à traiter dans le rapport** : à partir de quelle taille la méthode simple décroche-t-elle ? "
           "Le GAN est-il plus fidèle (PSNR) ou plus réaliste (LPIPS) ? Le VQ-VAE + PixelCNN est-il plus diversifié ? "
           "Quel type de masque est le plus difficile (central) et pourquoi ?"),
    ],
    "06_demo.ipynb": [
        md("# 06 · Démonstration interactive\nCharger une image, peindre une zone, obtenir **4 propositions**. "
           "Enregistrer une courte vidéo (30-60 s) de l'utilisation → `demo/demo.mp4`."),
        code(SETUP),
        code("!python demo/app.py --share"),
    ],
}


def main():
    for name, cells in NB.items():
        nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                           "kernelspec": {"display_name": "Python 3", "name": "python3"}},
              "nbformat": 4, "nbformat_minor": 5}
        for c in nb["cells"]:
            c["source"] = c["source"].splitlines(keepends=True)
        (ROOT / "notebooks" / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("notebooks écrits :", list(NB))


if __name__ == "__main__":
    main()
