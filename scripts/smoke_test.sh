#!/usr/bin/env bash
# Test de bout en bout SANS GPU ni téléchargement : zelliges procéduraux 64x64, entraînements très courts.
# Les résultats prouvent que le pipeline fonctionne ; ce ne sont PAS des résultats à présenter.
set -e
cd "$(dirname "$0")/.."
python tests/test_models.py
python data/download.py procedural --out data/raw/procedural --n 300 --size 64
S="data.image_dir=data/raw/procedural data.splits=data/splits_smoke.json data.size=64 data.num_workers=0"
python -m src.train_vqvae    --set $S train.epochs=150 train.batch_size=16 model.hidden=96 model.n_codes=256 out_dir=checkpoints/smoke/vqvae
python -m src.train_pixelcnn --set $S vqvae_ckpt=checkpoints/smoke/vqvae/best.pt train.epochs=25 model.dim=64 model.n_layers=8 model.cond_dim=64 out_dir=checkpoints/smoke/pixelcnn
python -m src.train_gan      --set $S train.epochs=40 train.batch_size=16 model.base=24 model.d_base=32 out_dir=checkpoints/smoke/gan
python -m src.evaluate --set $S max_images=20 checkpoints.gan=checkpoints/smoke/gan/best.pt \
  checkpoints.vqvae=checkpoints/smoke/vqvae/best.pt checkpoints.pixelcnn=checkpoints/smoke/pixelcnn/best.pt
