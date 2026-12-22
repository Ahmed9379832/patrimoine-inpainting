"""Tests rapides (CPU, < 1 min) : python -m pytest tests -q   ou   python tests/test_models.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.masks import MASK_RATIOS, MASK_TYPES, coverage, fixed_eval_mask  # noqa: E402
from src.models.gan import Generator, PatchDiscriminator  # noqa: E402
from src.models.pixelcnn import ConditionalPixelCNN  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402


def test_mask_coverage():
    for t in MASK_TYPES:
        for r in MASK_RATIOS:
            c = coverage(fixed_eval_mask(128, 128, "img", t, r))
            assert abs(c - r) < 0.02, (t, r, c)


def test_masks_deterministic():
    a = fixed_eval_mask(64, 64, "x", "irregular", 0.2)
    b = fixed_eval_mask(64, 64, "x", "irregular", 0.2)
    assert np.array_equal(a, b)


def test_shapes():
    x, m = torch.randn(2, 3, 64, 64), torch.zeros(2, 1, 64, 64)
    assert Generator(16, 8)(x, m).shape == x.shape
    assert PatchDiscriminator(16)(x, m).dim() == 4
    vq = VQVAE(32, 1, 16, 64, 4)
    xr, _, idx, _ = vq(x)
    assert xr.shape == x.shape and idx.shape == (2, 16, 16)


def test_pixelcnn_causal():
    """La sortie en (i,j) ne doit dépendre d'AUCUN code d'entrée en position >= (i,j) (ordre de lecture)."""
    torch.manual_seed(0)
    net = ConditionalPixelCNN(n_codes=16, dim=16, n_layers=5, kernel=5, cond_dim=8)
    H = W = 8
    codes = torch.randint(0, 16, (1, H, W))
    unk = torch.zeros(1, H, W, dtype=torch.bool)
    emb_out = {}

    def hook(mod, inp, out):
        out.retain_grad()
        emb_out["e"] = out

    h = net.emb.register_forward_hook(hook)
    i, j = 4, 3
    logits = net(codes, unk)
    logits[0, :, i, j].sum().backward()
    h.remove()
    g = emb_out["e"].grad[0].abs().sum(-1)  # (H, W)
    order = torch.arange(H * W).view(H, W)
    future = order >= order[i, j]
    assert g[future].max() == 0, "fuite : la case voit le futur"
    assert g[~future].sum() > 0, "la case ne voit rien du passé"


if __name__ == "__main__":
    for f in [test_mask_coverage, test_masks_deterministic, test_shapes, test_pixelcnn_causal]:
        f(); print("OK", f.__name__)
