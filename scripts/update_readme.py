"""Insère le tableau de résultats (results/tables/summary_by_method.csv) dans le README."""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"telea": "OpenCV Telea", "ns": "OpenCV Navier-Stokes", "gan": "GAN", "vqvae_pixelcnn": "VQ-VAE + PixelCNN"}
df = pd.read_csv(ROOT / "results/tables/summary_by_method.csv")
info = json.loads((ROOT / "results/tables/run_info.json").read_text())
cols = [c for c in ["psnr_hole", "ssim", "lpips", "psnr_best", "div_l1", "time_s"] if c in df]
df["method"] = df["method"].map(LABEL)
table = df[["method"] + cols].round(3).to_markdown(index=False)
note = (f"_{info['n_test_images']} images de test, {info['size']}×{info['size']}, {info['n_proposals']} propositions, "
        f"moyenne sur 3 types × 3 tailles de masque."
        + (" ⚠️ Données procédurales : validation du pipeline, pas résultats finaux._" if info.get("synthetic_data") else "_"))
readme = (ROOT / "README.md").read_text()
readme = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                f"<!-- RESULTS:START -->\n{table}\n\n{note}\n<!-- RESULTS:END -->", readme, flags=re.S)
(ROOT / "README.md").write_text(readme)
print(table)
