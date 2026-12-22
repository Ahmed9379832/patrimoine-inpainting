@echo off
REM ==========================================================================
REM  Lancement du projet "Restaurer le patrimoine par inpainting" (CPU, Windows)
REM  Utilise l'environnement existant %USERPROFILE%\envs\vision_env
REM  Les paquets manquants sont installés dans .deps\ (vision_env n'est pas modifié)
REM  Version rapide : zelliges procéduraux 64x64 (validation du pipeline, ~30-40 min)
REM ==========================================================================
setlocal
cd /d "%~dp0"
set PY=%USERPROFILE%\envs\vision_env\Scripts\python.exe
set PYTHONUTF8=1
set PYTHONPATH=%~dp0.deps
set LOG=%~dp0logs\run_windows.log
if not exist logs mkdir logs
echo ===== Debut %date% %time% ===== > "%LOG%"

echo [1/7] Installation des paquets manquants (pandas, scikit-image, tabulate)...
"%PY%" -m pip install -q --target .deps pandas scikit-image tabulate >> "%LOG%" 2>&1 || goto erreur

echo [2/7] Tests automatiques (masques, formes, causalite du PixelCNN)...
"%PY%" tests\test_models.py >> "%LOG%" 2>&1 || goto erreur

echo [3/7] Generation de 300 zelliges proceduraux 64x64...
"%PY%" data\download.py procedural --out data/raw/procedural --n 300 --size 64 >> "%LOG%" 2>&1 || goto erreur

set S=data.image_dir=data/raw/procedural data.splits=data/splits_smoke.json data.size=64 data.num_workers=0
echo [4/7] Entrainement du VQ-VAE (150 epoques)...
"%PY%" -m src.train_vqvae --set %S% train.epochs=150 train.batch_size=16 model.hidden=96 model.n_codes=256 out_dir=checkpoints/smoke/vqvae >> "%LOG%" 2>&1 || goto erreur

echo [5/7] Entrainement du PixelCNN (25 epoques)...
"%PY%" -m src.train_pixelcnn --set %S% vqvae_ckpt=checkpoints/smoke/vqvae/best.pt train.epochs=25 model.dim=64 model.n_layers=8 model.cond_dim=64 out_dir=checkpoints/smoke/pixelcnn >> "%LOG%" 2>&1 || goto erreur

echo [6/7] Entrainement du GAN (40 epoques)...
"%PY%" -m src.train_gan --set %S% train.epochs=40 train.batch_size=16 model.base=24 model.d_base=32 out_dir=checkpoints/smoke/gan >> "%LOG%" 2>&1 || goto erreur

echo [7/7] Evaluation (20 images x 9 masques x 4 methodes) + figures...
"%PY%" -m src.evaluate --set %S% max_images=20 lpips=false checkpoints.gan=checkpoints/smoke/gan/best.pt checkpoints.vqvae=checkpoints/smoke/vqvae/best.pt checkpoints.pixelcnn=checkpoints/smoke/pixelcnn/best.pt >> "%LOG%" 2>&1 || goto erreur

echo ===== TERMINE %date% %time% ===== >> "%LOG%"
echo.
echo TERMINE. Resultats : results\tables et results\figures  -  Journal : logs\run_windows.log
start "" "%~dp0results\figures"
pause
exit /b 0

:erreur
echo ===== ERREUR %date% %time% ===== >> "%LOG%"
echo.
echo ERREUR : voir logs\run_windows.log
pause
exit /b 1
