"""Étape 2 de la méthode VQ-VAE + PixelCNN : apprendre à prédire les codes manquants.

On encode d'abord toutes les images d'entraînement en grilles de codes (VQ-VAE gelé),
puis le PixelCNN conditionnel apprend p(codes manquants | codes connus).

    python -m src.train_pixelcnn --config configs/pixelcnn.yaml
"""
from __future__ import annotations

import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from .models.pixelcnn import ConditionalPixelCNN, random_code_mask
from .models.vqvae import VQVAE
from .train_common import ensure_splits, parse_args
from .data import InpaintDataset
from .utils import CSVLogger, count_params, get_device, reset_vram, resolve, vram_gb


@torch.no_grad()
def encode_split(vq, cfg, split, dev, n_aug=1):
    d = cfg["data"]
    ds = InpaintDataset(ensure_splits(cfg), split, d["size"], train=(n_aug > 1 or split == "train"),
                        image_root=resolve(d["image_dir"]), with_mask=False, seed=7)
    codes = []
    for _ in range(n_aug):  # plusieurs passes avec augmentation = plus de grilles différentes
        for x in DataLoader(ds, 64):
            codes.append(vq.encode(x.to(dev)).cpu())
    return torch.cat(codes)


def main():
    cfg = parse_args("configs/pixelcnn.yaml")
    dev = get_device()
    m, t = cfg["model"], cfg["train"]
    out = resolve(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(resolve(cfg["vqvae_ckpt"]), map_location=dev, weights_only=False)
    vq = VQVAE(**ck["cfg"]["model"]).to(dev).eval(); vq.load_state_dict(ck["model"])
    n_codes = ck["cfg"]["model"]["n_codes"]
    tr_codes = encode_split(vq, cfg, "train", dev, n_aug=t.get("n_aug", 4))
    va_codes = encode_split(vq, cfg, "val", dev, n_aug=1)
    print(f"grilles de codes : train {tuple(tr_codes.shape)}, val {tuple(va_codes.shape)}")
    used = torch.unique(tr_codes).numel()
    print(f"codes réellement utilisés : {used}/{n_codes}")
    model = ConditionalPixelCNN(n_codes, m["dim"], m["n_layers"], m["kernel"], m["cond_dim"]).to(dev)
    print(f"PixelCNN: {count_params(model)/1e6:.2f} M paramètres")
    opt = torch.optim.Adam(model.parameters(), t["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["epochs"])
    amp = t.get("amp", True) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    tr = DataLoader(TensorDataset(tr_codes), t["batch_size"], shuffle=True, drop_last=True)
    va = DataLoader(TensorDataset(va_codes), t["batch_size"])
    log, best = CSVLogger(out / "log.csv"), float("inf")
    g_val = torch.Generator().manual_seed(0)
    va_masks = [random_code_mask(c.size(0), c.size(1), c.size(2), "cpu", g_val) for (c,) in va]
    reset_vram()
    for ep in range(1, t["epochs"] + 1):
        model.train(); t0 = time.time(); tl = 0.0
        for (c,) in tr:
            c = c.to(dev)
            unk = random_code_mask(c.size(0), c.size(1), c.size(2), "cpu").to(dev)
            with torch.autocast(dev.type, enabled=amp):
                loss = model.loss(c, unk)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() / len(tr)
        sched.step()
        model.eval(); vl = 0.0
        with torch.no_grad():
            for (c,), unk in zip(va, va_masks):
                vl += float(model.loss(c.to(dev), unk.to(dev))) / len(va)
        log.log(epoch=ep, train_nll=round(tl, 4), val_nll=round(vl, 4), sec=round(time.time() - t0, 1),
                vram_gb=round(vram_gb(), 2))
        print(f"[PixelCNN] ep {ep:3d} nll={tl:.3f} val_nll={vl:.3f} ({time.time()-t0:.0f}s, {vram_gb():.2f} Go)")
        state = {"model": model.state_dict(), "cfg": cfg, "epoch": ep, "n_codes": n_codes}
        torch.save(state, out / "last.pt")
        if vl < best:
            best = vl; torch.save(state, out / "best.pt")


if __name__ == "__main__":
    main()
