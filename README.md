# Restaurer le patrimoine par inpainting

**Projet 1 · IA générative visuelle · EMSI Rabat (5IIR IADATA)**
Binôme : **Ahmed Slimi** · **Abderrahman Amaoulouden**

> **En une phrase** : le modèle reçoit une image abîmée (zellige, motif, manuscrit) et propose **plusieurs façons cohérentes** de compléter la zone manquante.

| Ce que demande le sujet | Où le trouver |
|---|---|
| Petit jeu de zelliges libres de droits | `data/download.py`, `data/FICHE_DONNEES.md`, `data/sources.csv` |
| Zones manquantes artificielles (carré, central, irrégulier · 10/20/40 %) | `src/masks.py`, notebook `01_donnees` |
| Méthode simple vs GAN vs VQ-VAE + PixelCNN | `src/models/`, notebooks `02`, `03`, `04` |
| Effet de la taille de la zone manquante | `src/evaluate.py`, notebook `05`, `results/` |
| Démo : charger, marquer une zone, 4 propositions | `demo/app.py`, notebook `06` |
| Rapport 6-8 pages | `report/rapport.docx` (généré par `report/build_report.js`) |
| Soutenance (10 min, avec notes d'orateur) | `report/presentation/Soutenance_Projet1_Inpainting_Slimi_Amaoulouden.pptx` |
| Explication des modèles, architectures et entraînement | `docs/Explication_Projet1_Inpainting_Modeles_Architecture_Entrainement.pdf` |
| Licences, fiche du modèle, éthique | `docs/` |

## Installation
```bash
git clone https://github.com/Ahmed9379832/patrimoine-inpainting.git
cd patrimoine-inpainting
pip install -r requirements.txt
```
Matériel visé : **Google Colab ou Kaggle, GPU T4/P100, ≤ 12 Go de VRAM** (pic journalisé à chaque époque).

## Lancement (dans l'ordre)
```bash
python data/download.py kaggle --out data/raw/zellige        # 1. données (jeton Kaggle requis)
python -m src.train_gan      --config configs/gan.yaml       # 2. GAN
python -m src.train_vqvae    --config configs/vqvae.yaml     # 3a. VQ-VAE
python -m src.train_pixelcnn --config configs/pixelcnn.yaml  # 3b. PixelCNN (après le VQ-VAE)
python -m src.evaluate       --config configs/eval.yaml      # 4. évaluation + figures
python scripts/update_readme.py && node report/build_report.js  # 5. README + rapport à jour
python demo/app.py --share                                   # 6. démo
```
Essai rapide sans GPU ni téléchargement : `bash scripts/smoke_test.sh` (Linux/Mac) ou double-clic sur `LANCER_PROJET.bat` (Windows, environnement `vision_env`), sur des zelliges procéduraux 64 × 64.
Toute option se surcharge en ligne de commande : `--set train.epochs=5 data.size=64`.

## Arborescence
```
README.md        présentation, installation, lancement, résultats
notebooks/       01_donnees · 02_baseline · 03_gan · 04_vqvae_pixelcnn · 05_evaluation · 06_demo
src/             code réutilisable (masques, données, modèles, entraînement, évaluation)
configs/         paramètres des expériences (YAML)
data/            script de téléchargement + fiche des données (pas d'images dans Git)
results/         figures, tableaux et exemples générés
demo/            application Gradio + courte vidéo
report/          rapport final
docs/            licences, fiche du modèle, éthique, répartition des tâches, journal
tests/           tests automatiques (masques, formes, causalité du PixelCNN)
```

## Méthodes
| Méthode | Idée | Propositions |
|---|---|---|
| **OpenCV Telea / Navier-Stokes** | propage les pixels du bord vers l'intérieur | 1 |
| **GAN** | U-Net + bruit z + PatchGAN ; pertes L1 + hinge + *mode seeking* (diversité) | N |
| **VQ-VAE + PixelCNN** | image → grille 32 × 32 de codes visuels ; un PixelCNN conditionnel tire au sort les codes manquants | N |

## Résultats principaux
<!-- RESULTS:START -->
| method               |   psnr_hole |   ssim |   psnr_best |   div_l1 |   time_s |
|:---------------------|------------:|-------:|------------:|---------:|---------:|
| GAN                  |      13.982 |  0.861 |      21.32  |    0.058 |    0.086 |
| OpenCV Navier-Stokes |      11.871 |  0.801 |      18.878 |    0     |    0.011 |
| OpenCV Telea         |      11.882 |  0.797 |      18.889 |    0     |    0.01  |
| VQ-VAE + PixelCNN    |       9.53  |  0.748 |      17.33  |    0.242 |    7.761 |

_20 images de test, 64×64, 4 propositions, moyenne sur 3 types × 3 tailles de masque. ⚠️ Données procédurales : validation du pipeline, pas résultats finaux._
<!-- RESULTS:END -->

![Effet de la taille du masque](results/figures/mask_size_psnr_hole.png)
![Quatre propositions](results/figures/multiple_proposals.png)

## Équipe et contributions
Voir `docs/REPARTITION_TACHES.md` (issues) et `docs/JOURNAL.md` (suivi hebdomadaire).

## Licence
Code sous licence MIT. Les images gardent leur licence d'origine (`docs/LICENCES.md`).
