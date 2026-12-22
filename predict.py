"""
predict.py : analyse d'une radiographie avec le modèle entraîné (sans interface).

    lecture (PNG/JPG/DICOM) -> segmentation -> caractéristiques -> score
    + explication du score + contrôle qualité de l'image + rendu pour la visionneuse

Utilisé par app.py et report.py ; peut aussi s'utiliser seul :
    from predict import load_bundle, analyse
"""
import io

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from features import extract_features
from unet_seg import segment_any
from segmentation import BASE, SIZE, _plausible, likely_inverted, segment_lungs

MODEL_PATH = BASE / "models" / "tb_classifier.joblib"

# Noms lisibles (affichés dans l'interface et le rapport)
FEATURE_LABELS = {
    "n_regions": "Nombre de régions pulmonaires",
    "area_frac": "Surface des poumons (part de l'image)",
    "area_asym": "Différence de surface gauche/droite",
    "bbox_aspect": "Rapport hauteur/largeur des poumons",
    "solidity": "Compacité de la forme (solidité)",
    "int_mean": "Intensité moyenne",
    "int_std": "Variation d'intensité",
    "int_skew": "Asymétrie de la distribution d'intensité",
    "int_kurt": "Aplatissement de la distribution d'intensité",
    "int_p10": "Intensité des zones sombres (10e percentile)",
    "int_p50": "Intensité médiane",
    "int_p90": "Intensité des zones claires (90e percentile)",
    "lung_vs_body": "Poumons par rapport au reste du corps",
    "frac_bright": "Part de pixels clairs dans les poumons",
    "zone_up_mean": "Intensité moyenne, zone haute",
    "zone_up_std": "Variation d'intensité, zone haute",
    "zone_mid_mean": "Intensité moyenne, zone moyenne",
    "zone_mid_std": "Variation d'intensité, zone moyenne",
    "zone_low_mean": "Intensité moyenne, zone basse",
    "zone_low_std": "Variation d'intensité, zone basse",
    "zone_up_minus_low": "Contraste haut - bas",
    "lr_mean_diff": "Différence d'intensité gauche/droite",
    "glcm_contrast": "Texture : contraste",
    "glcm_dissimilarity": "Texture : dissimilarité",
    "glcm_homogeneity": "Texture : homogénéité",
    "glcm_energy": "Texture : énergie",
    "glcm_correlation": "Texture : corrélation",
}
for _i in range(10):
    FEATURE_LABELS[f"lbp_{_i}"] = f"Texture locale (motif {_i})"


def label_of(name):
    return FEATURE_LABELS.get(name, name)


# ------------------------------------------------------------------ lecture
def load_bundle(path=MODEL_PATH):
    """Charge le modèle sauvegardé par classifier.py."""
    return joblib.load(path)


def read_image_bytes(data, with_shape=False):
    """Décode une image (octets d'un PNG/JPG) en niveaux de gris SIZE x SIZE.

    Retourne None si illisible (ou (None, None) avec with_shape=True).
    Avec with_shape=True : (image, (hauteur, largeur) d'origine).
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    raw = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return (None, None) if with_shape else None
    img = cv2.resize(raw, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return (img, raw.shape) if with_shape else img


def read_dicom_bytes(data):
    """Lit un fichier DICOM (radiographie) et retourne (image SIZE x SIZE, infos) .

    Nécessite le paquet pydicom (pip install pydicom). Les données du patient
    (nom, date de naissance...) ne sont jamais lues ni conservées.
    En cas de problème : (None, "message d'erreur").
    """
    try:
        import pydicom
    except ImportError:
        return None, "Lecture DICOM indisponible : installe pydicom (python -m pip install pydicom)."
    try:
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        px = ds.pixel_array.astype(np.float64)
    except Exception as e:  # fichier corrompu, compression non gérée...
        return None, f"Fichier DICOM illisible : {e}"
    if px.ndim == 3 and px.shape[-1] in (3, 4):   # image couleur
        px = px[..., :3].mean(axis=-1)
    elif px.ndim == 3:                              # plusieurs images : on prend la première
        px = px[0]
    if px.ndim != 2:
        return None, "Format d'image DICOM non pris en charge."

    px = px * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)

    def first(v):
        return float(v[0]) if hasattr(v, "__len__") and not isinstance(v, str) else float(v)

    try:
        c, w = first(ds.WindowCenter), first(ds.WindowWidth)
        lo, hi = c - w / 2, c + w / 2
    except Exception:
        lo, hi = np.percentile(px, [1, 99])
    if hi <= lo:
        lo, hi = float(px.min()), float(px.max())
    out = np.clip((px - lo) / max(hi - lo, 1e-9), 0, 1) * 255
    if str(getattr(ds, "PhotometricInterpretation", "")).strip() == "MONOCHROME1":
        out = 255 - out                             # MONOCHROME1 : 0 = blanc
    img = cv2.resize(out.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    info = {"modalité": str(getattr(ds, "Modality", "?")),
            "vue": str(getattr(ds, "ViewPosition", "?")),
            "taille d'origine": f"{px.shape[1]} x {px.shape[0]}"}
    return img, info


# ------------------------------------------------------------------ analyse
def explain(bundle, X):
    """Contribution de chaque caractéristique au score (modèle linéaire uniquement).

    Pour une régression logistique : contribution = coefficient x valeur standardisée.
    logit = intercept + somme des contributions ; score = sigmoïde(logit).
    Retourne (DataFrame trié par |contribution|, intercept, max |z|) ou (None, None, None).
    """
    model = bundle["model"]
    try:
        lr = model.steps[-1][1]
        if not isinstance(lr, LogisticRegression):
            return None, None, None
        z = model[:-1].transform(X)[0]
    except Exception:
        return None, None, None
    coef = lr.coef_[0]
    cols = list(bundle["features"])
    df = pd.DataFrame({"caractéristique": cols,
                       "nom": [label_of(c) for c in cols],
                       "valeur": X.iloc[0].to_numpy(dtype=float),
                       "z": z, "contribution": coef * z})
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df, float(lr.intercept_[0]), float(np.max(np.abs(z)))


def analyse(img, bundle, method="otsu", auto_invert=True):
    """Segmente les poumons et calcule le score de suspicion TB.

    Retourne un dictionnaire :
        image     image réellement analysée (peut être inversée)
        inverted  True si l'image a été inversée automatiquement
        mask, steps, plausible
        features  DataFrame d'une ligne ou None
        proba     probabilité TB estimée (0 à 1) ou None si la segmentation a échoué
        contrib   DataFrame des contributions (voir explain) ou None
        intercept, max_z
    """
    inverted = bool(auto_invert and likely_inverted(img))
    if inverted:
        img = 255 - img
    mask, steps = segment_any(img, method)
    out = {"image": img, "inverted": inverted, "mask": mask, "steps": steps,
           "plausible": _plausible(mask), "features": None, "proba": None,
           "contrib": None, "intercept": None, "max_z": None}
    if not mask.any():
        return out
    feats = extract_features(steps["clahe"], mask)
    X = pd.DataFrame([feats]).reindex(columns=bundle["features"])
    out["features"] = X
    out["proba"] = float(bundle["model"].predict_proba(X)[0, 1])
    out["contrib"], out["intercept"], out["max_z"] = explain(bundle, X)
    return out


def quality_check(res, orig_shape=None):
    """Contrôle qualité : liste de (niveau, message).

    niveau : "erreur" (pas de score), "avertissement" (score peu fiable), "info".
    """
    img, msgs = res["image"], []
    if not res["mask"].any():
        msgs.append(("erreur", "Aucun poumon trouvé : l'image n'est probablement pas une radiographie "
                               "thoracique de face, ou son contraste est trop faible."))
        return msgs
    if res["inverted"]:
        msgs.append(("info", "Image en négatif détectée : elle a été inversée automatiquement."))
    if orig_shape is not None:
        h, w = orig_shape
        if min(h, w) < 256:
            msgs.append(("avertissement", f"Résolution faible ({w} x {h}) : les détails fins sont perdus."))
        if not 0.75 <= h / w <= 1.33:
            msgs.append(("avertissement", "Format d'image inhabituel pour une radiographie de face : "
                                          "l'image a été déformée pour être analysée."))
    if float(img.std()) < 25:
        msgs.append(("avertissement", "Image très peu contrastée."))
    m = float(img.mean())
    if m < 40:
        msgs.append(("avertissement", "Image très sombre (sous-exposée)."))
    elif m > 215:
        msgs.append(("avertissement", "Image très claire (surexposée)."))
    if not res["plausible"]:
        msgs.append(("avertissement", "Segmentation douteuse (nombre de régions ou surface inhabituels)."))
    if res["steps"]["erosion"] > 0:
        msgs.append(("info", f"Une érosion de {res['steps']['erosion']} px a été nécessaire "
                             "pour séparer les poumons du fond."))
    if res["features"] is not None and int(res["features"].isna().sum().sum()) > 0:
        msgs.append(("avertissement", "Certaines caractéristiques n'ont pas pu être calculées "
                                      "(valeurs manquantes remplacées par la médiane)."))
    if res["max_z"] is not None and res["max_z"] > 5:
        msgs.append(("avertissement", "Valeurs très éloignées de celles vues à l'entraînement : "
                                      "cette image est peut-être hors du domaine du modèle."))
    return msgs


# ------------------------------------------------------------------ visionneuse
SKY = (86, 180, 233)      # prédiction (palette Okabe-Ito, lisible par les daltoniens)
ORANGE = (230, 159, 0)    # référence


def zone_edges(mask):
    """Limites (en lignes) des zones haute / moyenne / basse, comme dans features.py."""
    ys = np.nonzero(mask)[0]
    return np.linspace(ys.min(), ys.max() + 1, 4).astype(int)


def _smooth_up(m, big):
    """Agrandit un masque booléen sans escaliers : interpolation lisse puis seuil à 0,5."""
    f = cv2.resize(m.astype(np.float32), (big, big), interpolation=cv2.INTER_LINEAR)
    return (cv2.GaussianBlur(f, (0, 0), max(big / SIZE, 1.0)) > 0.5).astype(np.uint8)


def render_viewer(img, mask, brightness=0, contrast=1.0, alpha=0.25, gt=None,
                  show_zones=False, scale=1.5, hires=None):
    """Image RGB (uint8) : radiographie réglable + contours des poumons (+ zones, référence).

    hires : version haute définition (carrée) de la même radiographie, pour l'affichage
    seulement ; l'analyse reste faite sur `img` (SIZE x SIZE). Les contours sont alors
    dessinés à la résolution de `hires`, lissés, pour une image nette.
    """
    if hires is not None:
        src, big = hires, int(hires.shape[0])
        scale = big / SIZE
    else:
        src, big = img, int(SIZE * scale)
    th = 2 if big <= 800 else 3          # épaisseur des contours
    base = (src.astype(np.float32) - 128) * contrast + 128 + brightness
    base = np.clip(base, 0, 255).astype(np.uint8)
    interp = cv2.INTER_CUBIC if src.shape[0] != big else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(base, (big, big), interpolation=interp), cv2.COLOR_GRAY2RGB)

    def paint(m, color, fill):
        mm = _smooth_up(m, big)
        if fill > 0:
            tint = rgb.copy()
            tint[mm > 0] = color
            return cv2.addWeighted(tint, fill, rgb, 1 - fill, 0), mm
        return rgb, mm

    if mask is not None and mask.any():
        rgb, mm = paint(mask, SKY, alpha)
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, SKY, th, cv2.LINE_AA)
        if show_zones:
            xs = np.nonzero(mask)[1]
            x0, x1 = int(xs.min() * scale), int(xs.max() * scale)
            for y in zone_edges(mask)[1:3]:
                for x in range(x0, x1, 14):
                    cv2.line(rgb, (x, int(y * scale)), (min(x + 7, x1), int(y * scale)), (255, 255, 255), 1)
    if gt is not None:
        g = _smooth_up(gt, big)
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, ORANGE, th, cv2.LINE_AA)
    return rgb