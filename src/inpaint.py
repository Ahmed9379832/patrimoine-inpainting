"""Interface unique pour les trois familles de méthodes (utilisée par l'évaluation et la démo).

    inp = Inpainter.from_config("configs/eval.yaml")
    props = inp.run("gan", img_uint8, mask, n=4)        # liste de 4 images uint8
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import to_tensor, to_uint8
from .models.baseline import inpaint_opencv
from .models.gan import Generator, gan_inpaint
from .models.pixelcnn import ConditionalPixelCNN, pixel_mask_to_code_mask
from .models.vqvae import VQVAE
from .utils import get_device, load_config, resolve

METHOD_LABELS = {
    "telea": "Simple : OpenCV Telea",
    "ns": "Simple : OpenCV Navier-Stokes",
    "gan": "GAN (U-Net + PatchGAN)",
    "vqvae_pixelcnn": "VQ-VAE + PixelCNN",
}
STOCHASTIC = {"gan", "vqvae_pixelcnn"}


class Inpainter:
    def __init__(self, gan_ckpt=None, vqvae_ckpt=None, pixelcnn_ckpt=None, device=None,
                 temperature=1.0, top_k=None):
        self.dev = device or get_device()
        self.temperature, self.top_k = temperature, top_k
        self.G = self.vq = self.pcnn = None
        if gan_ckpt and Path(gan_ckpt).exists():
            ck = torch.load(gan_ckpt, map_location=self.dev, weights_only=False)
            m = ck["cfg"]["model"]
            self.G = Generator(m["base"], m["z_dim"], m["n_down"]).to(self.dev).eval()
            self.G.load_state_dict(ck["G"])
        if vqvae_ckpt and Path(vqvae_ckpt).exists() and pixelcnn_ckpt and Path(pixelcnn_ckpt).exists():
            ck = torch.load(vqvae_ckpt, map_location=self.dev, weights_only=False)
            self.vq = VQVAE(**ck["cfg"]["model"]).to(self.dev).eval()
            self.vq.load_state_dict(ck["model"])
            ck = torch.load(pixelcnn_ckpt, map_location=self.dev, weights_only=False)
            m = ck["cfg"]["model"]
            self.pcnn = ConditionalPixelCNN(ck["n_codes"], m["dim"], m["n_layers"], m["kernel"], m["cond_dim"])
            self.pcnn.load_state_dict(ck["model"])
            self.pcnn.to(self.dev).eval()

    @classmethod
    def from_config(cls, path_or_cfg="configs/eval.yaml", **kw):
        cfg = path_or_cfg if isinstance(path_or_cfg, dict) else load_config(resolve(path_or_cfg))
        c = cfg["checkpoints"]
        return cls(resolve(c["gan"]), resolve(c["vqvae"]), resolve(c["pixelcnn"]),
                   temperature=cfg["pixelcnn"]["temperature"], top_k=cfg["pixelcnn"]["top_k"], **kw)

    def available(self) -> list[str]:
        out = ["telea", "ns"]
        if self.G is not None:
            out.append("gan")
        if self.pcnn is not None:
            out.append("vqvae_pixelcnn")
        return out

    @torch.no_grad()
    def run(self, method: str, img: np.ndarray, mask: np.ndarray, n: int = 4, seed: int | None = 0) -> list[np.ndarray]:
        """img uint8 (H,W,3) RGB ; mask (H,W) 1 = manquant. Renvoie n propositions uint8."""
        if method in ("telea", "ns"):
            out = inpaint_opencv(img, mask, method)
            return [out] * n
        x = to_tensor(img)[None].to(self.dev)
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(self.dev)
        if method == "gan":
            res = gan_inpaint(self.G, x, m, n, seed)
        elif method == "vqvae_pixelcnn":
            res = self._vq_inpaint(x, m, n, seed)
        else:
            raise ValueError(method)
        return [to_uint8(r) for r in res]

    def _vq_inpaint(self, x, m, n, seed):
        g = torch.Generator(device=self.dev)
        if seed is not None:
            g.manual_seed(seed)
        codes = self.vq.encode(x * (1 - m))                         # codes de l'image trouée
        unk = pixel_mask_to_code_mask(m, self.vq.downsample)         # cases à deviner
        codes, unk = codes.expand(n, -1, -1).clone(), unk.expand(n, -1, -1)
        filled = self.pcnn.sample(codes, unk, self.temperature, self.top_k, generator=g)
        dec = self.vq.decode_codes(filled)
        xs, ms = x.expand(n, -1, -1, -1), m.expand(n, -1, -1, -1)
        return xs * (1 - ms) + dec * ms
