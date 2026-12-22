"""
prepare_colab_data.py : crée UN petit fichier (images + masques réduits) à envoyer sur Google Colab.

Le dataset complet fait plusieurs Go ; pour entraîner le U-Net on n'a besoin que des
images et des masques en 256 x 256.

Utilisation (depuis le dossier du projet, environnement activé) :
    python prepare_colab_data.py
Résultat : colab_data.npz  (quelques dizaines de Mo)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from segmentation import BASE, DEFAULT_ROOT, image_dir, load_gray, load_mask, mask_dir

OUT_SIZE = 256


def main():
    ap = argparse.ArgumentParser(description="Prépare les données pour Colab")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="dossier tb_dataset")
    ap.add_argument("--out", default=str(BASE / "colab_data.npz"))
    args = ap.parse_args()

    root = Path(args.root)
    meta = pd.read_csv(root / "MetaData.csv")
    images, masks, ids, ptb, county = [], [], [], [], []
    skipped = 0
    for k, (_, r) in enumerate(meta.iterrows(), 1):
        i = int(r["id"])
        ip, mp = image_dir(root) / f"{i}.png", mask_dir(root) / f"{i}.png"
        if not ip.exists() or not mp.exists():
            skipped += 1
            continue
        img = cv2.resize(load_gray(ip), (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
        m = cv2.resize(load_mask(mp).astype(np.float32), (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA) > 0.5
        images.append(img)
        masks.append(m.astype(np.uint8))
        ids.append(i)
        ptb.append(int(r["ptb"]))
        county.append(str(r.get("county", "")))
        if k % 100 == 0:
            print(f"  {k}/{len(meta)}")
    if not images:
        raise SystemExit("Aucune paire image/masque trouvée : vérifie --root.")
    np.savez_compressed(args.out, images=np.stack(images), masks=np.stack(masks),
                        ids=np.array(ids), ptb=np.array(ptb), county=np.array(county))
    size_mb = Path(args.out).stat().st_size / 1e6
    print(f"\nPaires : {len(images)} (ignorées : {skipped}) | taille {OUT_SIZE}x{OUT_SIZE}")
    print(f"Hôpitaux (county) : {sorted(set(county))}")
    print(f"Fichier : {args.out}  ({size_mb:.0f} Mo)")


if __name__ == "__main__":
    main()