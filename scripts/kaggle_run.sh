#!/usr/bin/env bash
# Entraînement complet sur un notebook Kaggle (GPU T4/P100, jeu "anassiguedmi/moroccan-zellige" attaché).
# Dans le notebook, une seule cellule suffit :
#   !git clone -q https://github.com/Ahmed9379832/patrimoine-inpainting.git && cd patrimoine-inpainting && bash scripts/kaggle_run.sh
# Sorties : /kaggle/working/resultats.zip (tableaux, figures, journaux) + /kaggle/working/modeles/*.pt
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

python -c "import torch, sys; print('GPU :', torch.cuda.get_device_name(0)) if torch.cuda.is_available() else sys.exit('PAS DE GPU : Settings > Accelerator > GPU')"
pip install -q lpips

echo "=== 1/5 Données"
python data/download.py kaggle --out data/raw/zellige --classe true --abimes data/raw/zellige_abimes
echo "=== 2/5 GAN"
python -m src.train_gan --config configs/gan.yaml
echo "=== 3/5 VQ-VAE"
python -m src.train_vqvae --config configs/vqvae.yaml
echo "=== 4/5 PixelCNN"
python -m src.train_pixelcnn --config configs/pixelcnn.yaml
echo "=== 5/5 Évaluation"
python -m src.evaluate --config configs/eval.yaml --set max_images=${EVAL_IMAGES:-60}

OUT=/kaggle/working
mkdir -p $OUT/sortie/journaux $OUT/modeles
cp -r results $OUT/sortie/
cp data/splits.json data/sources.csv $OUT/sortie/ 2>/dev/null || true
mkdir -p $OUT/sortie/exemples_abimes && ls data/raw/zellige_abimes | head -12 | xargs -I{} cp "data/raw/zellige_abimes/{}" $OUT/sortie/exemples_abimes/ 2>/dev/null || true
for m in gan vqvae pixelcnn; do
  mkdir -p $OUT/sortie/journaux/$m
  cp checkpoints/$m/log.csv $OUT/sortie/journaux/$m/
  cp checkpoints/$m/*.png $OUT/sortie/journaux/$m/ 2>/dev/null || true
  cp checkpoints/$m/best.pt $OUT/modeles/$m.pt
done
cd $OUT && zip -qr resultats.zip sortie && ls -la $OUT
echo "=== TERMINÉ"
