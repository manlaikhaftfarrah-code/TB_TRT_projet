"""
hybrid_eval.py : combiner otsu et otsu_noair SANS connaître le masque de référence.
Règle : on garde otsu ; si otsu a eu besoin d'une forte érosion, on bascule sur otsu_noair.
Utilisation :  python hybrid_eval.py
"""
import argparse
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent


def row(name, d):
    return {"stratégie": name, "Dice moyen": round(d.mean(), 3), "Dice<0.80": int((d < 0.8).sum()),
            "vides (<0.05)": int((d < 0.05).sum()), "n": len(d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(BASE / "results"))
    a = ap.parse_args()
    d = Path(a.dir)
    full = pd.read_csv(d / "segmentation_full.csv")[["id", "dice_otsu", "erosion_otsu"]]
    fix = pd.read_csv(d / "segmentation_fix.csv")[["id", "county", "ptb", "dice_noair"]]
    df = full.merge(fix, on="id")

    rows = [row("otsu seul", df.dice_otsu), row("otsu_noair seul", df.dice_noair)]
    for r in (6, 12, 18, 24):
        use_new = df.erosion_otsu >= r
        hyb = df.dice_otsu.where(~use_new, df.dice_noair)
        df[f"hyb{r}"] = hyb
        rows.append(row(f"hybride : noair si érosion otsu >= {r} ({int(use_new.sum())} images)", hyb))
    oracle = df[["dice_otsu", "dice_noair"]].max(axis=1)
    rows.append(row("meilleur des deux (utilise la référence : impossible en pratique)", oracle))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPar hôpital (Dice moyen) :")
    cols = ["dice_otsu", "dice_noair"] + [f"hyb{r}" for r in (6, 12, 18, 24)]
    print(df.groupby("county")[cols].mean().round(3).to_string())
    df.to_csv(d / "hybrid_eval.csv", index=False)


if __name__ == "__main__":
    main()