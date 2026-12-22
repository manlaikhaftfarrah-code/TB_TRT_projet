"""
error_analysis.py : analyse des erreurs de classification (faux négatifs / faux positifs).

Utilise results/test_predictions.csv (créé par classifier.py) et results/features.csv.
Pour les erreurs, il montre l'image avec la segmentation (vert) et la référence (rouge),
le score du modèle et des indices automatiques (segmentation imprécise, image atypique).
L'interprétation médicale (clavicules, opacités, qualité...) reste à écrire dans le rapport.

Utilisation (après python classifier.py) :
    python error_analysis.py
    python error_analysis.py --thr 0.26 --n 4        # autre seuil, 4 images par type d'erreur
Fichiers : results/classification_errors.csv et results/classification_errors.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from segmentation import (BASE, DEFAULT_ROOT, dice, image_dir, likely_inverted, load_gray,
                          load_mask, mask_dir, overlay)
from unet_seg import segment_any, unet_available


def kind_of(ptb, p, thr):
    """VP / VN / FP / FN (TB = classe positive)."""
    pred = p >= thr
    if pred and ptb == 1:
        return "VP"
    if not pred and ptb == 0:
        return "VN"
    return "FP" if pred else "FN"


def hints(row, ref):
    """Indices automatiques sur la cause possible de l'erreur."""
    out = []
    if row["dice_seg"] < 0.80:
        out.append("segmentation imprécise")
    for col, low, high in (("int_mean", "image sombre", "image claire"),
                           ("area_frac", "poumons petits", "poumons grands")):
        z = (row[col] - ref[col].mean()) / max(ref[col].std(), 1e-9)
        if z > 1.5:
            out.append(high)
        elif z < -1.5:
            out.append(low)
    return ", ".join(out) if out else "aucun indice net"


def main():
    ap = argparse.ArgumentParser(description="Analyse des erreurs de classification")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(BASE / "results"))
    ap.add_argument("--thr", type=float, default=0.5, help="seuil de décision")
    ap.add_argument("--n", type=int, default=4, help="images par type d'erreur dans la galerie")
    ap.add_argument("--method", default="auto", choices=("auto", "unet", "otsu", "body_otsu"),
                    help="segmentation utilisée pour l'affichage (la même que features.py)")
    args = ap.parse_args()
    out, root = Path(args.out), Path(args.root)
    method = ("unet" if unet_available() else "otsu") if args.method == "auto" else args.method

    pred = pd.read_csv(out / "test_predictions.csv")
    feats = pd.read_csv(out / "features.csv")
    df = pred.merge(feats[["id", "dice_seg", "erosion", "int_mean", "area_frac"]], on="id")
    df["type"] = [kind_of(r.ptb, r.proba, args.thr) for r in df.itertuples()]
    df["indices"] = [hints(r, feats) for _, r in df.iterrows()]
    df["erreur"] = df["type"].isin(["FP", "FN"])
    df.sort_values("proba").to_csv(out / "classification_errors.csv", index=False)

    n = df["type"].value_counts()
    print(f"Seuil {args.thr:.2f} | test : {len(df)} images | VP={n.get('VP', 0)} VN={n.get('VN', 0)} "
          f"FP={n.get('FP', 0)} FN={n.get('FN', 0)}")
    print("\nTaux d'erreur par hôpital :")
    print(df.groupby("county")["erreur"].agg(["mean", "sum", "count"]).round(3)
          .rename(columns={"mean": "taux", "sum": "erreurs", "count": "n"}).to_string())
    print("\nQualité de segmentation (Dice moyen) : bien classées vs erreurs :")
    print(df.groupby("erreur")[["dice_seg", "int_mean", "area_frac"]].mean().round(3)
          .rename(index={False: "bien classées", True: "erreurs"}).to_string())
    low = df["dice_seg"] < 0.80
    if low.any():
        print(f"\nImages à segmentation imprécise (Dice < 0,80) : {int(low.sum())}, "
              f"dont mal classées : {int((low & df['erreur']).sum())}")

    picks = []
    for kind, asc in (("FN", True), ("FP", False)):   # les erreurs les plus « sûres » d'elles-mêmes
        sub = df[df["type"] == kind].sort_values("proba", ascending=asc).head(args.n)
        picks += [(kind, r) for _, r in sub.iterrows()]
    if not picks:
        print("\nAucune erreur à afficher à ce seuil.")
        return
    ncol = 4
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.8 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (kind, r) in zip(axes.ravel(), picks):
        i = int(r["id"])
        img = load_gray(image_dir(root) / f"{i}.png")
        if likely_inverted(img):
            img = 255 - img
        mask, _ = segment_any(img, method)
        mp = mask_dir(root) / f"{i}.png"
        ax.imshow(overlay(img, mask, load_mask(mp) if mp.exists() else None))
        lab = {"FN": "faux négatif (TB manquée)", "FP": "faux positif"}[kind]
        ax.set_title(f"{lab} | id {i} ({r['county']})\nscore {r['proba']:.0%} | Dice {r['dice_seg']:.2f}\n"
                     f"{r['indices']}", fontsize=8.5, color="#b00020")
    fig.suptitle(f"Erreurs de classification (seuil {args.thr:.2f}) : vert = segmentation, rouge = référence",
                 fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out / "classification_errors.png", dpi=110)
    plt.close(fig)
    print(f"\nFichiers : {out / 'classification_errors.csv'}, {out / 'classification_errors.png'}")


if __name__ == "__main__":
    main()
