# Fiche du modèle (model card)

## Description
Trois approches d'**inpainting** (complétion de zone manquante) pour des images de patrimoine (zellige, motifs, manuscrits), en 128 × 128 :

| Méthode | Principe | Propositions | Paramètres (config par défaut) |
|---|---|---|---|
| OpenCV Telea / Navier-Stokes | Propagation des pixels du bord | 1 (déterministe) | 0 |
| GAN | U-Net + bruit z + PatchGAN, pertes L1 + hinge + *mode seeking* | N (bruit z) | voir `results/tables/` |
| VQ-VAE + PixelCNN | Codes visuels 32 × 32 + prédiction autorégressive conditionnelle des codes manquants | N (tirage aléatoire) | voir `results/tables/` |

## Usage prévu
Outil **d'aide à l'exploration** : proposer plusieurs hypothèses visuelles de complétion d'un motif abîmé, pour un restaurateur, un étudiant ou un musée.

## Usages hors périmètre
- Restauration réelle d'une œuvre **sans** validation d'un spécialiste.
- Présenter une complétion comme l'état historique authentique.
- Textes de manuscrits : le modèle invente des formes, **pas** un texte fiable.

## Données d'entraînement
Voir `data/FICHE_DONNEES.md`.

## Évaluation
Jeu de test (15 %), 9 configurations de masque (3 types × 3 tailles), 4 propositions par image :
PSNR (image et trou), SSIM, L1 dans le trou, LPIPS, meilleure des 4, diversité, temps, VRAM.
Résultats : `results/tables/summary_by_method.csv`, `results/tables/mask_size_study.csv`.

## Limites connues
- Petite résolution (128 × 128) et petit jeu : les grands trous centraux (40 %) restent difficiles.
- Le VQ-VAE limite la netteté (reconstruction avec perte) ; le PixelCNN est lent (un passage par code manquant).
- Le GAN peut produire des artefacts de texture ; sa diversité dépend de la perte *mode seeking*.
- Biais de domaine : zelliges marocains photographiés, couleurs et styles du jeu Kaggle.

## Matériel
Entraînement et inférence sur Google Colab / Kaggle (GPU T4 ou P100), **≤ 12 Go de VRAM** (pic mesuré et journalisé dans `checkpoints/*/log.csv`).
