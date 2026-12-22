"""
unet_seg.py : segmentation des poumons par U-Net (modèle entraîné sur Colab).

Le fichier models/unet_lungs.pt est créé par le notebook unet_colab_drive.ipynb.
PyTorch (version CPU) suffit pour l'utiliser : python -m pip install torch

    from unet_seg import segment_any
    mask, steps = segment_any(img, "unet")      # ou "otsu" / "body_otsu"
"""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from segmentation import BASE, preprocess, segment_lungs

UNET_PATH = BASE / "models" / "unet_lungs.pt"
IN_SIZE = 256          # taille utilisée à l'entraînement
_cache = {}


def unet_available(path=UNET_PATH):
    """True si PyTorch est installé et si le modèle entraîné existe."""
    return importlib.util.find_spec("torch") is not None and Path(path).exists()


def load_unet(path=UNET_PATH):
    """Charge le U-Net (même architecture que dans le notebook)."""
    key = str(path)
    if key in _cache:
        return _cache[key]
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        raise RuntimeError("PyTorch manquant : python -m pip install torch")
    if not Path(path).exists():
        raise RuntimeError(f"Modèle U-Net introuvable : {path}")

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

    class UNet(nn.Module):
        def __init__(self, c=(32, 64, 128, 256, 512)):
            super().__init__()
            self.down = nn.ModuleList([block(i, o) for i, o in zip((1,) + c[:-1], c)])
            self.up = nn.ModuleList([nn.ConvTranspose2d(o, i, 2, 2) for i, o in zip(c[:-1], c[1:])])
            self.dec = nn.ModuleList([block(2 * i, i) for i in c[:-1]])
            self.out = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            skips = []
            for k, b in enumerate(self.down):
                x = b(x if k == 0 else nn.functional.max_pool2d(x, 2))
                skips.append(x)
            for k in reversed(range(len(self.up))):
                x = self.dec[k](torch.cat([self.up[k](x), skips[k]], 1))
            return self.out(x)

    model = UNet()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    _cache[key] = (torch, model)
    return _cache[key]


def unet_probability(img, path=UNET_PATH):
    """Carte de probabilité « poumon » (même taille que img)."""
    torch, model = load_unet(path)
    small = cv2.resize(img, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).float().div(255.0)[None, None]
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, 0].numpy()
    return cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def keep_two_largest(mask, min_area_frac=0.005):
    """Garde les 2 plus grandes régions et remplit les trous."""
    lab = measure.label(mask)
    props = [p for p in measure.regionprops(lab) if p.area >= min_area_frac * mask.size]
    props = sorted(props, key=lambda p: p.area, reverse=True)[:2]
    out = np.zeros(mask.shape, dtype=bool)
    for p in props:
        out |= lab == p.label
    return ndi.binary_fill_holes(out)


def segment_lungs_unet(img, path=UNET_PATH):
    """Retourne (masque, étapes), même format que segment_lungs."""
    cand = unet_probability(img, path) > 0.5
    mask = keep_two_largest(cand)
    return mask, {"original": img, "clahe": preprocess(img), "seuil": cand,
                  "masque": mask, "t": 0.5, "erosion": 0}


def segment_any(img, method="otsu"):
    """Point d'entrée unique : "unet", "otsu" ou "body_otsu"."""
    if method == "unet":
        return segment_lungs_unet(img)
    return segment_lungs(img, method)
