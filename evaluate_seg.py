"""
evaluate_seg.py : évaluation complète de la segmentation classique.

Ce que fait ce script (étape 1 du plan) :
  1. calcule Dice, IoU, distance de Hausdorff (HD) et HD95 pour les 2 méthodes
     (otsu, body_otsu) sur toutes les images qui ont un masque de référence,
  2. résume les résultats par hôpital (county) et par classe (normal / TB),
     en moyenne ± écart-type,
  3. fait une galerie des PIRES cas (et de quelques meilleurs) pour l'analyse
     des échecs du rapport.

Les distances de Hausdorff sont en pixels (images 512 x 512), car la taille
réelle d'un pixel n'est pas fournie par le dataset.

Utilisation (depuis le dossier du projet, environnement activé) :
    python evaluate_seg.py --n 30        # test rapide
    python evaluate_seg.py               # toutes les images
    python evaluate_seg.py --worst 8     # 8 pires cas dans la galerie

Fichiers créés dans results/ :
    segmentation_full.csv       une ligne par image (toutes les métriques)
    segmentation_summary.csv    moyennes ± écart-type par méthode / hôpital / classe
    segmentation_failures.png   galerie des pires et meilleurs cas
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from segmentation import (BASE, DEFAULT_ROOT, METHODS, dice, image_dir, iou,
                          load_gray, load_mask, mask_dir, overlay, segment_lungs)


# --------------------------------------------------------------------------
# Distance de Hausdorff
# --------------------------------------------------------------------------
def boundary(m):
    """Pixels du contour d'un masque binaire."""
    m = m.astype(bool)
    return m & ~ndi.binary_erosion(m, border_value=0)


def hausdorff(a, b):
    """Distance de Hausdorff et HD95 entre les contours de a et b (en pixels).

    HD   = erreur maximale entre les deux contours (sensible à un seul pixel aberrant).
    HD95 = même chose avec le 95e percentile (plus robuste, souvent préférée).
    Retourne (nan, nan) si un des deux masques est vide.
    """
    a, b = a.astype(bool), b.astype(bool)
    if not a.any() or not b.any():
        return np.nan, np.nan
    ba, bb = boundary(a), boundary(b)
    da = ndi.distance_transform_edt(~bb)[ba]   # contour de a -> contour de b
    db = ndi.distance_transform_edt(~ba)[bb]   # contour de b -> contour de a
    hd = float(max(da.max(), db.max()))
    hd95 = float(max(np.percentile(da, 95), np.percentile(db, 95)))
    return hd, hd95


# --------------------------------------------------------------------------
# Évaluation
# --------------------------------------------------------------------------
def evaluate_all(root, n=None, seed=0):
    meta = pd.read_csv(Path(root) / "MetaData.csv")
    if n:
        meta = meta.sample(min(n, len(meta)), random_state=seed)
    rows, total = [], len(meta)
    for k, (_, r) in enumerate(meta.iterrows(), 1):
        img_id = int(r["id"])
        ip, mp = image_dir(root) / f"{img_id}.png", mask_dir(root) / f"{img_id}.png"
        if not (ip.exists() and mp.exists()):
            continue
        img, gt = load_gray(ip), load_mask(mp)
        row = {"id": img_id, "ptb": int(r["ptb"]), "county": r.get("county", "")}
        for m in METHODS:
            pred, st = segment_lungs(img, m)
            hd, hd95 = hausdorff(pred, gt)
            row.update({f"dice_{m}": dice(pred, gt), f"iou_{m}": iou(pred, gt),
                        f"hd_{m}": hd, f"hd95_{m}": hd95, f"erosion_{m}": st["erosion"]})
        rows.append(row)
        if k % 25 == 0 or k == total:
            print(f"  {k}/{total} images traitées")
    return pd.DataFrame(rows)


def mean_std(x):
    x = x.dropna()
    return f"{x.mean():.3f} ± {x.std():.3f}" if len(x) else "n/a"


def summarize(df):
    """Tableau : une ligne par (méthode, groupe) avec moyenne ± écart-type."""
    groups = [("tous", df)]
    for c in sorted(df["county"].dropna().unique()):
        groups.append((f"hôpital {c}", df[df.county == c]))
    for p, name in ((0, "normales"), (1, "TB")):
        groups.append((f"classe {name}", df[df.ptb == p]))
    rows = []
    for m in METHODS:
        for gname, sub in groups:
            rows.append({"méthode": m, "groupe": gname, "n": len(sub),
                         "Dice": mean_std(sub[f"dice_{m}"]), "IoU": mean_std(sub[f"iou_{m}"]),
                         "HD (px)": mean_std(sub[f"hd_{m}"]),
                         "HD95 (px)": mean_std(sub[f"hd95_{m}"])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Galerie des échecs
# --------------------------------------------------------------------------
def failure_gallery(root, df, method, n_worst, n_best, out_path):
    ordered = df.sort_values(f"dice_{method}")
    picks = [("pire", r) for _, r in ordered.head(n_worst).iterrows()]
    picks += [("meilleur", r) for _, r in ordered.tail(n_best).iloc[::-1].iterrows()]
    ncol = 4
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4.3 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (kind, r) in zip(axes.ravel(), picks):
        i = int(r["id"])
        img, gt = load_gray(image_dir(root) / f"{i}.png"), load_mask(mask_dir(root) / f"{i}.png")
        pred, _ = segment_lungs(img, method)
        ax.imshow(overlay(img, pred, gt))
        lab = "TB" if int(r["ptb"]) == 1 else "normal"
        ax.set_title(f"{kind} | id {i} ({r['county']}, {lab})\n"
                     f"Dice={r[f'dice_{method}']:.2f}  HD95={r[f'hd95_{method}']:.0f} px",
                     fontsize=9, color="#b00020" if kind == "pire" else "#1b5e20")
    fig.suptitle(f"Méthode « {method} » : vert = prédiction, rouge = référence", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Évaluation complète de la segmentation")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="dossier tb_dataset")
    ap.add_argument("--n", type=int, default=0, help="nombre d'images (0 = toutes)")
    ap.add_argument("--worst", type=int, default=8, help="nombre de pires cas dans la galerie")
    ap.add_argument("--best", type=int, default=4, help="nombre de meilleurs cas dans la galerie")
    ap.add_argument("--out", default=str(BASE / "results"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = evaluate_all(Path(args.root), args.n or None)
    if df.empty:
        raise SystemExit("Aucune image évaluée : vérifie le chemin --root.")
    df.to_csv(out / "segmentation_full.csv", index=False)

    summ = summarize(df)
    summ.to_csv(out / "segmentation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\nImages évaluées : {len(df)}\n")
    print(summ.to_string(index=False))

    best = max(METHODS, key=lambda m: df[f"dice_{m}"].mean())
    print(f"\nMeilleure méthode (Dice moyen) : {best}")
    bad = df[df[f"dice_{best}"] < 0.8]
    print(f"Images avec Dice < 0.80 : {len(bad)} / {len(df)} ({len(bad) / len(df):.0%})")
    print("\nPires cas :")
    cols = ["id", "county", "ptb", f"dice_{best}", f"hd95_{best}", f"erosion_{best}"]
    print(df.sort_values(f"dice_{best}").head(args.worst)[cols].round(3).to_string(index=False))

    failure_gallery(Path(args.root), df, best, args.worst, args.best,
                    out / "segmentation_failures.png")
    print(f"\nFichiers dans {out} : segmentation_full.csv, segmentation_summary.csv, "
          f"segmentation_failures.png")


if __name__ == "__main__":
    main()