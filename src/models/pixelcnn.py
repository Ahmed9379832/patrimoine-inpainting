"""PixelCNN conditionnel sur la grille de codes du VQ-VAE.

Idée simple : on remplit les codes manquants UN PAR UN, dans l'ordre de lecture
(gauche -> droite, haut -> bas). À chaque case, le modèle donne une probabilité pour chacun
des K codes possibles, et on TIRE AU SORT selon ces probabilités : deux tirages différents
=> deux complétions différentes mais cohérentes (=> « plusieurs propositions »).

Architecture :
  - Gated PixelCNN (van den Oord et al., 2016) : piles verticale + horizontale masquées,
    sans « angle mort » ; chaque case ne voit que les cases déjà générées.
  - Réseau de conditionnement NON causal : il voit TOUS les codes connus autour du trou
    (y compris en dessous et à droite) + la carte des cases manquantes.
    Sans lui, le bas du trou ignorerait le motif situé sous le trou.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedMaskedConv(nn.Module):
    def __init__(self, mask_type: str, dim: int, kernel: int, cond_dim: int, residual: bool = True):
        super().__init__()
        assert kernel % 2 == 1
        self.mask_type, self.residual = mask_type, residual
        k2 = kernel // 2
        self.v = nn.Conv2d(dim, 2 * dim, (k2 + 1, kernel), padding=(k2, k2))
        self.v2h = nn.Conv2d(2 * dim, 2 * dim, 1)
        self.h = nn.Conv2d(dim, 2 * dim, (1, k2 + 1), padding=(0, k2))
        self.h_res = nn.Conv2d(dim, dim, 1)
        self.cond_v = nn.Conv2d(cond_dim, 2 * dim, 1)
        self.cond_h = nn.Conv2d(cond_dim, 2 * dim, 1)

    @staticmethod
    def gate(x):
        a, b = x.chunk(2, 1)
        return torch.tanh(a) * torch.sigmoid(b)

    def forward(self, xv, xh, cond):
        if self.mask_type == "A":  # première couche : la case courante ne se voit pas elle-même
            self.v.weight.data[:, :, -1].zero_()
            self.h.weight.data[:, :, :, -1].zero_()
        H, W = xv.shape[-2:]
        hv = self.v(xv)[:, :, :H, :]
        out_v = self.gate(hv + self.cond_v(cond))
        hh = self.h(xh)[:, :, :, :W]
        out = self.gate(self.v2h(hv) + hh + self.cond_h(cond))
        out_h = self.h_res(out) + (xh if self.residual else 0)
        return out_v, out_h


class CondNet(nn.Module):
    """Voit l'ensemble des codes connus (non causal)."""

    def __init__(self, n_codes, dim, n_layers=4):
        super().__init__()
        self.emb = nn.Embedding(n_codes + 1, dim)  # +1 = jeton « inconnu »
        layers = [nn.Conv2d(dim + 1, dim, 3, padding=1)]
        for i in range(n_layers):
            d = 2 ** (i % 3)
            layers += [nn.SiLU(), nn.Conv2d(dim, dim, 3, padding=d, dilation=d)]
        self.net = nn.Sequential(*layers)
        self.unk = n_codes

    def forward(self, codes, unknown):
        tok = codes.masked_fill(unknown.bool(), self.unk)
        h = self.emb(tok).permute(0, 3, 1, 2)
        return self.net(torch.cat([h, unknown[:, None].float()], 1))


class ConditionalPixelCNN(nn.Module):
    def __init__(self, n_codes=512, dim=128, n_layers=12, kernel=5, cond_dim=128):
        super().__init__()
        self.n_codes = n_codes
        self.emb = nn.Embedding(n_codes, dim)
        self.cond = CondNet(n_codes, cond_dim)
        self.layers = nn.ModuleList(
            [GatedMaskedConv("A" if i == 0 else "B", dim, kernel if i else 7, cond_dim, residual=i > 0)
             for i in range(n_layers)])
        self.head = nn.Sequential(nn.Conv2d(dim, 512, 1), nn.SiLU(), nn.Conv2d(512, n_codes, 1))

    def forward(self, codes, unknown, cond=None):
        """codes (B,H,W) long, unknown (B,H,W) bool -> logits (B,K,H,W)"""
        if cond is None:
            cond = self.cond(codes, unknown)
        x = self.emb(codes).permute(0, 3, 1, 2)
        xv, xh = x, x
        for layer in self.layers:
            xv, xh = layer(xv, xh, cond)
        return self.head(xh)

    def loss(self, codes, unknown):
        logits = self(codes, unknown)
        ce = F.cross_entropy(logits, codes, reduction="none")
        return (ce * unknown).sum() / unknown.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, codes, unknown, temperature: float = 1.0, top_k: int | None = None, generator=None):
        """Remplit les cases inconnues dans l'ordre de lecture. codes/unknown: (B,H,W).
        Accélérations exactes : (1) le conditionnement ne dépend que des codes connus => calculé une fois ;
        (2) le réseau est causal => pour la ligne i, seules les lignes 0..i sont nécessaires."""
        codes = codes.clone()
        unknown = unknown.bool()
        cond = self.cond(codes, unknown)
        any_unk = unknown.any(0)
        rows = torch.nonzero(any_unk.any(1)).flatten().tolist()
        for i in rows:
            cols = torch.nonzero(any_unk[i]).flatten().tolist()
            for j in cols:
                logits = self(codes[:, :i + 1], unknown[:, :i + 1], cond[:, :, :i + 1])[:, :, i, j]
                logits = logits / max(temperature, 1e-4)
                if top_k:
                    v, _ = logits.topk(top_k, dim=1)
                    logits = logits.masked_fill(logits < v[:, -1:], -float("inf"))
                nxt = torch.multinomial(F.softmax(logits, 1), 1, generator=generator).squeeze(1)
                codes[:, i, j] = torch.where(unknown[:, i, j], nxt, codes[:, i, j])
        return codes


def random_code_mask(B, H, W, device, rng: torch.Generator | None = None):
    """Masques d'entraînement au niveau des codes : rectangles et « blobs », 5 % à 50 % de la grille."""
    m = torch.zeros(B, H, W, dtype=torch.bool, device=device)
    for b in range(B):
        n_rect = int(torch.randint(1, 4, (1,), generator=rng))
        for _ in range(n_rect):
            h = int(torch.randint(2, max(3, int(H * 0.7)), (1,), generator=rng))
            w = int(torch.randint(2, max(3, int(W * 0.7)), (1,), generator=rng))
            t = int(torch.randint(0, H - h + 1, (1,), generator=rng))
            l = int(torch.randint(0, W - w + 1, (1,), generator=rng))
            m[b, t:t + h, l:l + w] = True
    return m


def pixel_mask_to_code_mask(mask, downsample: int, dilate: int = 1):
    """Masque pixels (B,1,H,W) -> masque codes (B,h,w) : une case est inconnue si son champ
    touche le trou ; dilatation d'une case car l'encodeur « déborde » sur les voisins."""
    m = F.max_pool2d(mask.float(), downsample)
    if dilate:
        m = F.max_pool2d(m, 2 * dilate + 1, stride=1, padding=dilate)
    return m[:, 0] > 0.5
