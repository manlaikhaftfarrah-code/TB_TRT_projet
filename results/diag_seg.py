"""
diag_seg.py : diagnostic d'une segmentation ratée, étape par étape.

Pour chaque id, montre où les poumons de référence "disparaissent" dans le pipeline :
    CLAHE -> seuillage -> morphologie -> suppression des régions touchant le bord -> résultat
et affiche 2 chiffres qui disent QUELLE étape est responsable :
    - % du poumon de référence qui passe le seuil  (faible  => problème de SEUIL)
    - % du poumon de référence supprimé par clear_border (élevé => poumons collés au bord / au fond)

Utilisation (depuis le dossier du projet, environnement activé) :
    python diag_seg.py 1695 1613 1693 1694
    python diag_seg.py 1695 1322 --method body_otsu
Résultat : results/diag.png
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import segmentation

from segmentation import (BASE, DEFAULT_ROOT, _ellipse, dice, image_dir, load_gray,
                          load_mask, lung_threshold, mask_dir, overlay, preprocess,
                          segment_lungs)


def contour_on(gray_or_bin, gt):
    """Image RGB (binaire ou gris) avec le contour de référence en rouge."""
    g = gray_or_bin.astype(np.uint8) * (255 if gray_or_bin.dtype == bool else 1)
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, cnts, -1, (255, 0, 0), 2)
    return rgb


def diagnose(root, ids, method, out_path):
    fig, axes = plt.subplots(len(ids), 5, figsize=(17, 3.5 * len(ids)), squeeze=False)
    for row, i in enumerate(ids):
        img, gt = load_gray(image_dir(root) / f"{i}.png"), load_mask(mask_dir(root) / f"{i}.png")
        enh = preprocess(img)
        t = lung_threshold(enh, method)
        cand = enh < t
        m = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(5))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(9)).astype(bool)
        cleared = segmentation.clear_border(m)
        pred, st = segment_lungs(img, method)

        n_gt = max(int(gt.sum()), 1)
        pass_thr = (cand & gt).sum() / n_gt
        lost_border = (m & gt & ~cleared).sum() / n_gt
        print(f"id {i}: seuil={t:.0f} | poumon ref sous le seuil : {pass_thr:.0%} | "
              f"supprimé par clear_border : {lost_border:.0%} | érosion finale : {st['erosion']} | "
              f"Dice={dice(pred, gt):.2f}")

        panels = [("CLAHE", enh, "gray"),
                  (f"seuil t={t:.0f} ({pass_thr:.0%} du poumon ref passe)", contour_on(cand, gt), None),
                  ("après morphologie", contour_on(m, gt), None),
                  (f"après clear_border ({lost_border:.0%} perdu)", contour_on(cleared, gt), None),
                  (f"résultat final (érosion {st['erosion']})", overlay(img, pred, gt), None)]
        axes[row, 0].set_ylabel(f"id {i}", fontsize=11)
        for ax, (title, im, cmap) in zip(axes[row], panels):
            ax.imshow(im, cmap=cmap) if cmap else ax.imshow(im)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle("Diagnostic : rouge = poumons de référence", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Diagnostic de segmentation")
    ap.add_argument("ids", nargs="+", type=int, help="ids des images à diagnostiquer")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--method", default="otsu", choices=("otsu", "body_otsu"))
    ap.add_argument("--out", default=str(BASE / "results" / "diag.png"))
    args = ap.parse_args()
    diagnose(Path(args.root), args.ids, args.method, Path(args.out))
    print(f"\nFigure : {args.out}")


if __name__ == "__main__":
    main()