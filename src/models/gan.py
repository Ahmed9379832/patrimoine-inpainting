"""GAN d'inpainting à propositions multiples.

Générateur G(image_trouée, masque, z) :
  U-Net (encodeur-décodeur avec connexions de saut) + bloc central à convolutions dilatées
  (grand champ réceptif pour « voir » le motif autour du trou) + bruit z injecté au centre
  => des z différents donnent des complétions différentes (plusieurs propositions).

Discriminateur D(image, masque) : PatchGAN avec normalisation spectrale
  => juge le réalisme de chaque petite zone de l'image (texture du zellige).

Pertes (voir train_gan.py) : adversariale (hinge) + L1 pondérée sur le trou
  + perte « mode seeking » (Mao et al., CVPR 2019) qui pousse deux z différents
  à donner deux images différentes (évite que le GAN ignore z).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def conv_block(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
    )


class Generator(nn.Module):
    def __init__(self, base: int = 32, z_dim: int = 64, n_down: int = 3):
        super().__init__()
        self.z_dim = z_dim
        chs = [base * 2 ** i for i in range(n_down + 1)]  # ex. 32, 64, 128, 256
        self.inp = conv_block(4, chs[0])
        self.downs = nn.ModuleList([conv_block(chs[i], chs[i + 1], stride=2) for i in range(n_down)])
        c = chs[-1]
        self.z_proj = nn.Linear(z_dim, c)
        self.middle = nn.Sequential(*[conv_block(c, c, dilation=d) for d in (2, 4, 8, 1)])
        self.ups = nn.ModuleList()
        for i in reversed(range(n_down)):
            self.ups.append(nn.ModuleDict({
                "up": nn.Upsample(scale_factor=2, mode="nearest"),
                "conv": nn.Sequential(conv_block(chs[i + 1] + chs[i], chs[i]), conv_block(chs[i], chs[i])),
            }))
        self.out = nn.Conv2d(chs[0], 3, 3, padding=1)

    def forward(self, x_masked, mask, z=None):
        if z is None:
            z = torch.randn(x_masked.size(0), self.z_dim, device=x_masked.device)
        h = self.inp(torch.cat([x_masked, mask], 1))
        skips = [h]
        for d in self.downs:
            h = d(h)
            skips.append(h)
        h = h + self.z_proj(z)[:, :, None, None]
        h = self.middle(h)
        skips.pop()
        for u in self.ups:
            h = u["up"](h)
            h = u["conv"](torch.cat([h, skips.pop()], 1))
        return torch.tanh(self.out(h))


class PatchDiscriminator(nn.Module):
    def __init__(self, base: int = 64, n_layers: int = 4):
        super().__init__()
        layers, c = [], 4
        for i in range(n_layers):
            cout = base * min(2 ** i, 8)
            layers += [spectral_norm(nn.Conv2d(c, cout, 4, 2 if i < n_layers - 1 else 1, 1)), nn.LeakyReLU(0.2)]
            c = cout
        layers.append(spectral_norm(nn.Conv2d(c, 1, 4, 1, 1)))
        self.net = nn.Sequential(*layers)

    def forward(self, x, mask):
        return self.net(torch.cat([x, mask], 1))


def composite(x, pred, mask):
    """Garde les pixels connus, ne remplace que le trou."""
    return x * (1 - mask) + pred * mask


@torch.no_grad()
def gan_inpaint(G: Generator, x, mask, n_proposals: int = 4, seed: int | None = None):
    """x: (1,3,H,W) [-1,1], mask: (1,1,H,W) -> (n,3,H,W) propositions composées."""
    g = torch.Generator(device=x.device)
    if seed is not None:
        g.manual_seed(seed)
    xs, ms = x.expand(n_proposals, -1, -1, -1), mask.expand(n_proposals, -1, -1, -1)
    z = torch.randn(n_proposals, G.z_dim, device=x.device, generator=g)
    pred = G(xs * (1 - ms), ms, z)
    return composite(xs, pred, ms)
