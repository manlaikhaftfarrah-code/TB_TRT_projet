"""
gradcam_cnn.py : CNN ResNet18 + Grad-CAM sur N'IMPORTE QUELLE radiographie.

Le fichier models/cnn_resnet18.pt est créé par le notebook cnn_gradcam_colab.ipynb
(copier tb_outputs/cnn_resnet18.pt depuis Google Drive vers le dossier models/).
Il faut torch et torchvision :  python -m pip install torch torchvision

Usage dans le code :
    from gradcam_cnn import cnn_available, cnn_gradcam, gradcam_overlay
    proba, cam = cnn_gradcam(img)            # img : uint8 SIZE x SIZE

Usage en ligne de commande (toutes les images du jeu de données) :
    python gradcam_cnn.py --all              # results/gradcam_all/<id>.png + gradcam_all.csv
    python gradcam_cnn.py --all --n 50       # seulement 50 images
"""
import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np

from segmentation import BASE, DEFAULT_ROOT, image_dir, load_gray, load_mask, likely_inverted, mask_dir

CNN_PATH = BASE / "models" / "cnn_resnet18.pt"
IN_SIZE = 256                      # taille utilisée à l'entraînement
MEAN, STD = 0.449, 0.226           # mêmes statistiques qu'au notebook
_cache = {}


def cnn_available(path=CNN_PATH):
    """True si torch, torchvision et le modèle entraîné sont présents."""
    return (importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("torchvision") is not None
            and Path(path).exists())


def cnn_status(path=CNN_PATH):
    """Texte qui explique pourquoi le Grad-CAM n'est pas disponible (None si tout est prêt)."""
    manque = [n for n in ("torch", "torchvision") if importlib.util.find_spec(n) is None]
    if manque:
        return "Module(s) manquant(s) : " + ", ".join(manque) + "  ->  python -m pip install " + " ".join(manque)
    if not Path(path).exists():
        return f"Modèle introuvable : {path}  ->  copier cnn_resnet18.pt (Google Drive, dossier tb_outputs) dans models/"
    return None


def load_cnn(path=CNN_PATH):
    if "model" not in _cache:
        import torch
        import torch.nn as nn
        from torchvision import models
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        _cache["model"] = m
    return _cache["model"]


def cnn_gradcam(img, path=CNN_PATH):
    """Retourne (probabilité de TB, carte Grad-CAM [IN_SIZE, IN_SIZE] dans [0, 1])."""
    import torch
    import torch.nn as nn
    model = load_cnn(path)
    small = cv2.resize(img, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).float().div(255).unsqueeze(0).unsqueeze(0)
    x = ((x - MEAN) / STD).repeat(1, 3, 1, 1)

    feats, grads = [], []

    def fwd(_m, _i, o):
        feats.append(o)
        o.register_hook(lambda g: grads.append(g))

    h = model.layer4.register_forward_hook(fwd)
    try:
        with torch.enable_grad():
            model.zero_grad()
            logit = model(x).sum()
            logit.backward()
    finally:
        h.remove()
    w = grads[0].mean((2, 3), keepdim=True)
    cam = torch.relu((w * feats[0]).sum(1, keepdim=True))
    cam = nn.functional.interpolate(cam, size=(IN_SIZE, IN_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return float(torch.sigmoid(logit).item()), cam


def gradcam_overlay(base_gray, cam, mask=None, alpha=0.45):
    """Image RGB : radiographie + carte de chaleur (nette, interpolation bicubique) + contour des poumons."""
    h, w = base_gray.shape
    rgb = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)
    c = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    weight = (alpha * np.clip(c * 1.6, 0, 1))[..., None]      # le bleu (zones sans effet) reste transparent
    out = (rgb * (1 - weight) + heat * weight).astype(np.uint8)
    if mask is not None and mask.any():
        f = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        f = (cv2.GaussianBlur(f, (0, 0), max(w / 512, 1.0)) > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2 if w <= 800 else 3, cv2.LINE_AA)
    return out


def part_dans_poumons(cam, mask):
    """Part (0-1) de la carte Grad-CAM qui tombe dans les poumons."""
    m = cv2.resize(mask.astype(np.float32), cam.shape[::-1], interpolation=cv2.INTER_AREA)
    s = cam.sum()
    return float((cam * m).sum() / s) if s > 0 else float("nan")


def make_figure(root, out_path):
    """Figure 2 x 4 nette (512 px, dpi 200) : TB détectée, normal reconnu, faux négatifs, faux positifs.

    Utilise les images du jeu de test (results/test_predictions.csv) et le CNN local.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    test = pd.read_csv(BASE / "results" / "test_predictions.csv")
    rows = []
    for _, r in test.iterrows():
        i = int(r["id"])
        ip, mp = image_dir(root) / f"{i}.png", mask_dir(root) / f"{i}.png"
        if not ip.exists():
            continue
        img = load_gray(ip)
        if likely_inverted(img):
            img = 255 - img
        p, cam = cnn_gradcam(img)
        rows.append((i, int(r["ptb"]), p, img, cam, load_mask(mp) if mp.exists() else None))
    groups = [("TB détectée", lambda y, p: y == 1 and p >= .5, True), ("normal reconnu", lambda y, p: y == 0 and p < .5, False),
              ("faux négatif", lambda y, p: y == 1 and p < .5, False), ("faux positif", lambda y, p: y == 0 and p >= .5, True)]
    picks = []
    for name, f, desc in groups:
        sel = sorted([r for r in rows if f(r[1], r[2])], key=lambda r: -r[2] if desc else r[2])[:2]
        picks += [(name, r) for r in sel]
    fig, axes = plt.subplots(2, 4, figsize=(20, 11.5), gridspec_kw={"hspace": 0.18, "wspace": 0.04})
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, (i, y, p, img, cam, gt)) in zip(axes.ravel(), picks):
        ax.imshow(gradcam_overlay(img, cam, gt), interpolation="lanczos")
        ax.set_title(f"{name} | id {i}\nscore {p:.0%}", fontsize=13)
    fig.suptitle("Grad-CAM : rouge = zones qui poussent vers « TB » ; contour blanc = poumons", fontsize=16)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("Figure enregistrée :", out_path)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description="Grad-CAM du CNN sur toutes les images")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--figure", action="store_true", help="refaire results/gradcam_examples.png (8 exemples nets)")
    ap.add_argument("--n", type=int, default=None, help="limiter le nombre d'images")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    a = ap.parse_args()
    if not cnn_available():
        raise SystemExit(f"Modèle introuvable ou torch/torchvision manquants : {CNN_PATH}")
    if a.figure:
        make_figure(a.root, BASE / "results" / "gradcam_examples.png")
        if not a.all:
            return
    elif not a.all:
        raise SystemExit("Utiliser --all et/ou --figure")
    out = BASE / "results" / "gradcam_all"
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(Path(a.root) / "MetaData.csv")
    if a.n:
        meta = meta.head(a.n)
    rows = []
    for k, (_, r) in enumerate(meta.iterrows(), 1):
        i = int(r["id"])
        ip, mp = image_dir(a.root) / f"{i}.png", mask_dir(a.root) / f"{i}.png"
        if not ip.exists():
            continue
        img = load_gray(ip)
        if likely_inverted(img):
            img = 255 - img
        proba, cam = cnn_gradcam(img)
        gt = load_mask(mp) if mp.exists() else None
        cv2.imwrite(str(out / f"{i}.png"), gradcam_overlay(img, cam, gt)[:, :, ::-1])
        rows.append({"id": i, "county": r.get("county", ""), "ptb": int(r["ptb"]), "proba_cnn": proba,
                     "cam_dans_poumons": part_dans_poumons(cam, gt) if gt is not None else np.nan,
                     "poumons_part_image": float(gt.mean()) if gt is not None else np.nan})
        if k % 25 == 0:
            print(f"  {k}/{len(meta)}")
    pd.DataFrame(rows).to_csv(BASE / "results" / "gradcam_all.csv", index=False)
    print(f"Terminé : {len(rows)} images dans {out}")


if __name__ == "__main__":
    main()
