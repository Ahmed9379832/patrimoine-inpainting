"""Méthode simple (sans apprentissage) : inpainting classique d'OpenCV.

- TELEA (Telea, 2004) : propage les pixels du bord vers l'intérieur (fast marching).
- NS (Navier-Stokes, Bertalmio 2001) : prolonge les lignes de niveau comme un fluide.
Déterministes => une seule proposition (on la répète pour l'interface « 4 propositions »).
"""
from __future__ import annotations

import cv2
import numpy as np

METHODS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


def inpaint_opencv(img_rgb: np.ndarray, mask: np.ndarray, method: str = "telea", radius: int = 5) -> np.ndarray:
    """img_rgb uint8 HWC, mask float/uint8 HW (1 = manquant) -> uint8 HWC"""
    m = (mask > 0.5).astype(np.uint8) * 255
    return cv2.inpaint(img_rgb, m, radius, METHODS[method])
