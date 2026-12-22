# Répartition des tâches (issues GitHub)

Binôme : **Ahmed Slimi** (AS) et **Abderrahman Amaoulouden** (AA). Chaque ligne = une *issue* GitHub, assignée et fermée par un commit (`closes #n`).

| # | Issue | Responsable | Semaine |
|---|---|---|---|
| 1 | Créer le dépôt, l'arborescence et le README | AS | S1 |
| 2 | Télécharger le jeu Kaggle + fiche des données + `sources.csv` | AA | S1 |
| 3 | Générateur de masques (carré, central, irrégulier × 10/20/40 %) + tests | AS | S1 |
| 4 | Découpage 70/15/15 + notebook 01 | AA | S1 |
| 5 | Baseline OpenCV (Telea, Navier-Stokes) + notebook 02 | AA | S2 |
| 6 | GAN : générateur U-Net + discriminateur PatchGAN | AS | S2 |
| 7 | GAN : entraînement Colab, suivi VRAM, choix des poids des pertes | AS | S2-S3 |
| 8 | VQ-VAE : entraînement + vérification de la perplexité | AA | S2-S3 |
| 9 | PixelCNN conditionnel + échantillonnage multi-propositions | AA | S3 |
| 10 | Script d'évaluation (PSNR, SSIM, LPIPS, diversité, temps, VRAM) | AS | S3 |
| 11 | Étude de la taille du masque : figures et analyse | AA | S4 |
| 12 | Démo Gradio + courte vidéo | AS | S4 |
| 13 | Complément Wikimedia (facultatif) | AA | S4 |
| 14 | Fiche modèle, licences, réflexion éthique | AA | S4 |
| 15 | Rapport (6-8 pages) | AS + AA | S5 |
| 16 | Soutenance (10 min) : diapositives + répétition | AS + AA | S5 |

## Règles de travail
- Une branche par issue (`feat/gan`, `feat/masks`…), *pull request* relue par l'autre membre.
- Messages de commit précis : `feat(gan): ajoute la perte mode seeking`, `fix(vqvae): relance des codes morts`, `docs: résultats S3`.
- Mise à jour hebdomadaire de `docs/JOURNAL.md`.
