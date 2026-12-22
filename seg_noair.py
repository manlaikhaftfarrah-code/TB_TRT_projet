"""
seg_noair.py : segmentation avec suppression EXPLICITE de l'air extérieur.

Utilisation :
    python seg_noair.py --ids 1695 1613 1693 1694 1665 1322    # effet sur les cas ratés
    python seg_noair.py                                       # toutes les images : avant / après
    python seg_noair.py --air-thr 30 --grow 8                 # régler les paramètres
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure

from evaluate_seg import hausdorff
from segmentation import (BASE, DEFAULT_ROOT, _ellipse, _plausible, dice, image_dir, iou,
                          load_gray, load_mask, lung_threshold, mask_dir, overlay,
                          preprocess, segment_lungs)


def outside_air(img, air_thr=20, grow=12):
    """Masque de l'air extérieur : pixels très sombres reliés au bord de l'image, élargis."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    lab = measure.label(blur < air_thr, connectivity=1)
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    ids = np.unique(edge[edge > 0])
    air = np.isin(lab, ids)
    if grow > 0:
        air = cv2.dilate(air.astype(np.uint8), _ellipse(2 * grow + 1)).astype(bool)
    return air


def clean_mask_noair(cand, erode=0, n_keep=2, min_area_frac=0.01, x_range=(0.12, 0.88)):
    """Comme clean_mask, mais sans clear_border ; contrainte de position à la place."""
    m = cand.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(9))
    k = _ellipse(2 * erode + 1) if erode > 0 else None
    core = cv2.erode(m, k) if erode > 0 else m
    lab = measure.label(core.astype(bool))
    w = core.shape[1]
    min_area = min_area_frac * core.size * (0.3 if erode > 0 else 1.0)
    props = [p for p in measure.regionprops(lab)
             if p.area >= min_area and x_range[0] * w <= p.centroid[1] <= x_range[1] * w]
    props = sorted(props, key=lambda p: p.area, reverse=True)[:n_keep]
    out = np.zeros(core.shape, dtype=bool)
    for p in props:
        out |= lab == p.label
    if erode > 0:
        out = cv2.dilate(out.astype(np.uint8), k).astype(bool) & m.astype(bool)
    return ndi.binary_fill_holes(out)


def segment_lungs_noair(img, air_thr=20, grow=12):
    """Retourne (masque, étapes), même format que segment_lungs."""
    enh = preprocess(img)
    t = lung_threshold(enh, "otsu")
    air = outside_air(img, air_thr, grow)
    cand = (enh < t) & ~air
    tried = []
    for r in (0, 6, 12, 18, 24):
        mask = clean_mask_noair(cand, erode=r)
        tried.append((r, mask))
        if _plausible(mask):
            break
    else:
        ok = [(r, m) for r, m in tried if m.mean() <= 0.45 and m.any()]
        r, mask = max(ok, key=lambda x: x[1].sum()) if ok else tried[-1]
    return mask, {"original": img, "clahe": enh, "seuil": cand, "air": air,
                  "masque": mask, "t": t, "erosion": r}


def main():
    ap = argparse.ArgumentParser(description="Segmentation avec suppression de l'air extérieur")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--ids", type=int, nargs="*", default=None, help="ids à montrer (sinon toutes)")
    ap.add_argument("--air-thr", type=int, default=20, help="seuil de 'noir' pour l'air extérieur")
    ap.add_argument("--grow", type=int, default=12, help="élargissement de l'air (px)")
    ap.add_argument("--out", default=str(BASE / "results"))
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(root / "MetaData.csv")
    if args.ids:
        meta = meta[meta["id"].isin(args.ids)]
    rows, shown = [], []
    for k, (_, r) in enumerate(meta.iterrows(), 1):
        i = int(r["id"])
        ip, mp = image_dir(root) / f"{i}.png", mask_dir(root) / f"{i}.png"
        if not (ip.exists() and mp.exists()):
            continue
        img, gt = load_gray(ip), load_mask(mp)
        old, _ = segment_lungs(img, "otsu")
        new, st = segment_lungs_noair(img, args.air_thr, args.grow)
        hd_new = hausdorff(new, gt)
        rows.append({"id": i, "county": r.get("county", ""), "ptb": int(r["ptb"]),
                     "dice_otsu": dice(old, gt), "dice_noair": dice(new, gt),
                     "iou_noair": iou(new, gt), "hd95_noair": hd_new[1],
                     "erosion_noair": st["erosion"]})
        if args.ids:
            shown.append((i, img, gt, old, new))
        elif k % 50 == 0:
            print(f"  {k}/{len(meta)} images traitées")
    df = pd.DataFrame(rows)
    # avec --ids : fichier séparé, pour ne pas écraser les résultats complets
    name = "segmentation_fix_ids.csv" if args.ids else "segmentation_fix.csv"
    df.to_csv(out / name, index=False)

    def line(name, d):
        return (f"{name:22s} Dice={d.mean():.3f} ± {d.std():.3f} | "
                f"Dice<0.80 : {(d < 0.8).sum():3d} | masques vides (Dice<0.05) : {(d < 0.05).sum()}")

    print(f"\nImages : {len(df)}  (air_thr={args.air_thr}, grow={args.grow})")
    print(line("otsu (avant)", df["dice_otsu"]))
    print(line("otsu_noair (après)", df["dice_noair"]))
    if not args.ids:
        for c in sorted(df["county"].dropna().unique()):
            s = df[df.county == c]
            print(f"  {c:12s} avant {s.dice_otsu.mean():.3f} -> après {s.dice_noair.mean():.3f}")
        worse = df[df.dice_noair < df.dice_otsu - 0.10]
        print(f"\nImages dégradées de plus de 0.10 de Dice : {len(worse)}")
        if len(worse):
            print(worse.sort_values("dice_noair")[["id", "county", "dice_otsu", "dice_noair"]]
                  .head(10).round(3).to_string(index=False))
    else:
        print(df[["id", "county", "ptb", "dice_otsu", "dice_noair"]].round(3).to_string(index=False))
        fig, axes = plt.subplots(len(shown), 2, figsize=(8, 4 * len(shown)), squeeze=False)
        for row, (i, img, gt, old, new) in zip(axes, shown):
            row[0].imshow(overlay(img, old, gt))
            row[0].set_title(f"id {i} avant : Dice={dice(old, gt):.2f}", fontsize=9)
            row[1].imshow(overlay(img, new, gt))
            row[1].set_title(f"id {i} après (noair) : Dice={dice(new, gt):.2f}", fontsize=9)
            for a in row:
                a.axis("off")
        plt.tight_layout()
        plt.savefig(out / "fix_demo.png", dpi=100)
        plt.close(fig)
        print(f"\nFigure : {out / 'fix_demo.png'}")
    print(f"Tableau : {out / name}")


if __name__ == "__main__":
    main()