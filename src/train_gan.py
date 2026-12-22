"""Entraînement du GAN d'inpainting.

    python -m src.train_gan --config configs/gan.yaml
    python -m src.train_gan --set train.epochs=5 data.size=64   # essai rapide
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from .models.gan import Generator, PatchDiscriminator, composite
from .train_common import loaders, parse_args
from .utils import CSVLogger, count_params, get_device, reset_vram, resolve, vram_gb


def main():
    cfg = parse_args("configs/gan.yaml")
    dev = get_device()
    m, t = cfg["model"], cfg["train"]
    out = resolve(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    tr, va = loaders(cfg)
    G = Generator(m["base"], m["z_dim"], m["n_down"]).to(dev)
    D = PatchDiscriminator(m["d_base"]).to(dev)
    print(f"G: {count_params(G)/1e6:.2f} M paramètres | D: {count_params(D)/1e6:.2f} M")
    oG = torch.optim.Adam(G.parameters(), t["lr_g"], betas=tuple(t["betas"]))
    oD = torch.optim.Adam(D.parameters(), t["lr_d"], betas=tuple(t["betas"]))
    amp = t.get("amp", True) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log = CSVLogger(out / "log.csv")
    best = float("inf")
    reset_vram()
    for ep in range(1, t["epochs"] + 1):
        G.train(); D.train(); t0 = time.time()
        agg = {"d": 0.0, "g_adv": 0.0, "l1": 0.0, "ms": 0.0}
        for x, mask in tr:
            x, mask = x.to(dev, non_blocking=True), mask.to(dev, non_blocking=True)
            xin = x * (1 - mask)
            z1 = torch.randn(x.size(0), m["z_dim"], device=dev)
            z2 = torch.randn(x.size(0), m["z_dim"], device=dev)
            # ---- Discriminateur : vraies images vs complétions
            with torch.autocast(dev.type, enabled=amp):
                with torch.no_grad():
                    fake = composite(x, G(xin, mask, z1), mask)
                d_loss = F.relu(1 - D(x, mask)).mean() + F.relu(1 + D(fake, mask)).mean()
            oD.zero_grad(set_to_none=True)
            scaler.scale(d_loss).backward(); scaler.step(oD)
            # ---- Générateur
            with torch.autocast(dev.type, enabled=amp):
                p1, p2 = G(xin, mask, z1), G(xin, mask, z2)
                c1, c2 = composite(x, p1, mask), composite(x, p2, mask)
                adv = -(D(c1, mask).mean() + D(c2, mask).mean()) / 2
                # fidélité : seulement sur la 1re proposition, pour laisser de la liberté à la 2e
                hole = (mask * (p1 - x).abs()).sum() / (3 * mask.sum()).clamp(min=1)
                valid = ((1 - mask) * (p1 - x).abs()).sum() / (3 * (1 - mask).sum()).clamp(min=1)
                l1 = t["w_hole"] * hole + t["w_valid"] * valid
                # mode seeking : distance(images) / distance(z) doit être grande
                ms = (mask * (p1 - p2).abs()).sum((1, 2, 3)) / (3 * mask.sum((1, 2, 3))).clamp(min=1)
                ms = 1.0 / (ms / (z1 - z2).abs().mean(1) + 1e-5)
                g_loss = t["w_adv"] * adv + l1 + t["w_ms"] * ms.mean() * 1e-2
            oG.zero_grad(set_to_none=True)
            scaler.scale(g_loss).backward(); scaler.step(oG); scaler.update()
            for k, v in zip(agg, (d_loss, adv, l1, ms.mean())):
                agg[k] += v.item() / len(tr)
        # ---- validation : L1 dans le trou (1 proposition, z fixé)
        G.eval(); val = 0.0
        with torch.no_grad():
            gz = torch.Generator(device=dev).manual_seed(0)
            for x, mask in va:
                x, mask = x.to(dev), mask.to(dev)
                z = torch.randn(x.size(0), m["z_dim"], device=dev, generator=gz)
                p = G(x * (1 - mask), mask, z)
                val += float((mask * (p - x).abs()).sum() / (3 * mask.sum()).clamp(min=1)) / len(va)
        log.log(epoch=ep, **{k: round(v, 5) for k, v in agg.items()}, val_l1_hole=round(val, 5),
                sec=round(time.time() - t0, 1), vram_gb=round(vram_gb(), 2))
        print(f"[GAN] ep {ep:3d} d={agg['d']:.3f} adv={agg['g_adv']:.3f} l1={agg['l1']:.3f} val_l1={val:.4f} "
              f"({time.time()-t0:.0f}s, {vram_gb():.2f} Go)")
        state = {"G": G.state_dict(), "D": D.state_dict(), "cfg": cfg, "epoch": ep}
        torch.save(state, out / "last.pt")
        if val < best:
            best = val
            torch.save(state, out / "best.pt")
        if ep % t.get("sample_every", 5) == 0 or ep == t["epochs"]:
            with torch.no_grad():
                x, mask = next(iter(va)); x, mask = x[:8].to(dev), mask[:8].to(dev)
                c = composite(x, G(x * (1 - mask), mask), mask)
                save_image(torch.cat([x * (1 - mask), c, x]) * 0.5 + 0.5, out / f"samples_ep{ep:03d}.png", nrow=8)


if __name__ == "__main__":
    main()
