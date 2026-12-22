"""Étape 1 de la méthode VQ-VAE + PixelCNN : apprendre le dictionnaire de codes visuels.

    python -m src.train_vqvae --config configs/vqvae.yaml
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from .models.vqvae import VQVAE
from .train_common import loaders, parse_args
from .utils import CSVLogger, count_params, get_device, reset_vram, resolve, vram_gb


def main():
    cfg = parse_args("configs/vqvae.yaml")
    dev = get_device()
    m, t = cfg["model"], cfg["train"]
    out = resolve(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    tr, va = loaders(cfg, with_mask=False)  # le VQ-VAE apprend sur des images complètes
    model = VQVAE(**m).to(dev)
    print(f"VQ-VAE: {count_params(model)/1e6:.2f} M paramètres")
    opt = torch.optim.Adam(model.parameters(), t["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["epochs"])
    log, best = CSVLogger(out / "log.csv"), float("inf")
    reset_vram()
    for ep in range(1, t["epochs"] + 1):
        model.train(); t0 = time.time(); rec_sum = ppl_sum = 0.0
        for x in tr:
            x = x.to(dev, non_blocking=True)
            xr, commit, _, ppl = model(x)
            rec = F.mse_loss(xr, x)
            loss = rec + commit
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            rec_sum += rec.item() / len(tr); ppl_sum += ppl.item() / len(tr)
        sched.step()
        model.eval(); val = 0.0
        with torch.no_grad():
            for x in va:
                x = x.to(dev); xr = model(x)[0]
                val += float(F.mse_loss(xr, x)) / len(va)
        psnr = 10 * torch.log10(torch.tensor(4.0 / max(val, 1e-10))).item()  # plage [-1,1] => max²=4
        log.log(epoch=ep, rec=round(rec_sum, 5), perplexity=round(ppl_sum, 1), val_mse=round(val, 5),
                val_psnr=round(psnr, 2), sec=round(time.time() - t0, 1), vram_gb=round(vram_gb(), 2))
        print(f"[VQ-VAE] ep {ep:3d} rec={rec_sum:.4f} ppl={ppl_sum:.0f} val_psnr={psnr:.2f} dB "
              f"({time.time()-t0:.0f}s, {vram_gb():.2f} Go)")
        state = {"model": model.state_dict(), "cfg": cfg, "epoch": ep}
        torch.save(state, out / "last.pt")
        if val < best:
            best = val; torch.save(state, out / "best.pt")
        if ep % t.get("sample_every", 10) == 0 or ep == t["epochs"]:
            with torch.no_grad():
                x = next(iter(va))[:8].to(dev)
                save_image(torch.cat([x, model(x)[0]]) * 0.5 + 0.5, out / f"recon_ep{ep:03d}.png", nrow=8)


if __name__ == "__main__":
    main()
