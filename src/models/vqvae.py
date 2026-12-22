"""VQ-VAE (van den Oord et al., 2017).

Idée simple : l'encodeur transforme l'image 128x128 en une grille 32x32 de « codes visuels »
(chaque case = l'indice du vecteur le plus proche dans un dictionnaire de K vecteurs, le codebook).
Le décodeur reconstruit l'image à partir de cette grille.
=> Pour l'inpainting, on n'a plus qu'à « deviner les codes manquants » (rôle du PixelCNN).

Codebook mis à jour par moyenne mobile (EMA) + relance des codes morts : plus stable sur petit jeu.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.SiLU(), nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    def __init__(self, hidden=128, n_res=2, emb_dim=64, downsample=4):
        super().__init__()
        layers, c = [], 3
        n = {2: 1, 4: 2, 8: 3}[downsample]
        for i in range(n):
            cout = hidden // 2 if i < n - 1 else hidden
            layers += [nn.Conv2d(c, cout, 4, 2, 1), nn.SiLU()]
            c = cout
        layers += [nn.Conv2d(c, hidden, 3, padding=1)] + [ResBlock(hidden) for _ in range(n_res)]
        layers += [nn.SiLU(), nn.Conv2d(hidden, emb_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, hidden=128, n_res=2, emb_dim=64, downsample=4):
        super().__init__()
        n = {2: 1, 4: 2, 8: 3}[downsample]
        layers = [nn.Conv2d(emb_dim, hidden, 3, padding=1)] + [ResBlock(hidden) for _ in range(n_res)]
        c = hidden
        for i in range(n):
            cout = hidden // 2 if i < n - 1 else 3
            layers += [nn.SiLU(), nn.ConvTranspose2d(c, cout, 4, 2, 1)]
            c = cout
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return torch.tanh(self.net(z))


class VectorQuantizerEMA(nn.Module):
    def __init__(self, n_codes=512, dim=64, beta=0.25, decay=0.99, eps=1e-5):
        super().__init__()
        self.n_codes, self.dim, self.beta, self.decay, self.eps = n_codes, dim, beta, decay, eps
        embed = torch.randn(n_codes, dim) * 0.1
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.zeros(n_codes))
        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer("initted", torch.tensor(False))
        self.dead_threshold = 1.0  # un code utilisé < 1 fois (en moyenne mobile) est relancé

    def codes_to_vectors(self, idx):  # (B,H,W) -> (B,dim,H,W)
        return F.embedding(idx, self.embed).permute(0, 3, 1, 2)

    def forward(self, z):
        B, C, H, W = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, C)
        if self.training and not bool(self.initted):  # init du dictionnaire sur de vraies sorties d'encodeur
            with torch.no_grad():
                sel = flat[torch.randint(0, flat.size(0), (self.n_codes,), device=flat.device)]
                self.embed.copy_(sel); self.embed_avg.copy_(sel); self.cluster_size.fill_(1.0)
                self.initted.fill_(True)
        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t() + self.embed.pow(2).sum(1)[None]
        idx = dist.argmin(1)
        q = F.embedding(idx, self.embed).view(B, H, W, C).permute(0, 3, 1, 2)
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.n_codes).type(flat.dtype)
                self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                size = (self.cluster_size + self.eps) / (n + self.n_codes * self.eps) * n
                self.embed.copy_(self.embed_avg / size[:, None])
                # relance des codes « morts » sur des vecteurs d'encodeur aléatoires
                dead = self.cluster_size < self.dead_threshold
                if dead.any():
                    rand = flat[torch.randint(0, flat.size(0), (int(dead.sum()),), device=flat.device)]
                    rand = rand + 0.01 * torch.randn_like(rand)
                    self.embed[dead] = rand
                    self.embed_avg[dead] = rand * self.dead_threshold
                    self.cluster_size[dead] = self.dead_threshold
        commit = F.mse_loss(z, q.detach())
        q = z + (q - z).detach()  # straight-through estimator
        probs = torch.bincount(idx, minlength=self.n_codes).float() / idx.numel()
        perplexity = torch.exp(-(probs * (probs + 1e-10).log()).sum())
        return q, self.beta * commit, idx.view(B, H, W), perplexity


class VQVAE(nn.Module):
    def __init__(self, hidden=128, n_res=2, emb_dim=64, n_codes=512, downsample=4, beta=0.25, decay=0.99):
        super().__init__()
        self.downsample = downsample
        self.enc = Encoder(hidden, n_res, emb_dim, downsample)
        self.vq = VectorQuantizerEMA(n_codes, emb_dim, beta, decay)
        self.dec = Decoder(hidden, n_res, emb_dim, downsample)

    def forward(self, x):
        q, commit, idx, ppl = self.vq(self.enc(x))
        return self.dec(q), commit, idx, ppl

    @torch.no_grad()
    def encode(self, x):
        return self.vq(self.enc(x))[2]

    @torch.no_grad()
    def decode_codes(self, idx):
        return self.dec(self.vq.codes_to_vectors(idx))
