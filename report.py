"""
report.py : rapport PDF d'une analyse (une page A4), généré avec matplotlib.

    from report import make_report_pdf
    pdf_bytes = make_report_pdf(res, proba, thr, qc, contrib, bundle)
"""
import io
import textwrap
from datetime import datetime

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from predict import SKY, ORANGE, render_viewer

BLUE = tuple(c / 255 for c in SKY)
VERMILLION = (213 / 255, 94 / 255, 0)
GREY = "#555555"


def _wrap(text, width):
    return "\n".join(textwrap.wrap(text, width))


def make_report_pdf(res, proba, thr, qc, contrib, bundle, truth=None):
    """Retourne le PDF (octets). `thr` = seuil de décision utilisé (0-1)."""
    fig = Figure(figsize=(8.27, 11.69))          # A4
    fig.patch.set_facecolor("white")

    fig.text(0.07, 0.955, "Aide au dépistage de la tuberculose", fontsize=18, weight="bold")
    fig.text(0.07, 0.932, "Rapport d'analyse d'une radiographie thoracique (outil pédagogique)",
             fontsize=10, color=GREY)
    fig.text(0.93, 0.955, datetime.now().strftime("%d/%m/%Y %H:%M"), fontsize=9, color=GREY, ha="right")
    ax_line = fig.add_axes([0.07, 0.922, 0.86, 0.001])
    ax_line.set_facecolor("black")
    ax_line.set_xticks([])
    ax_line.set_yticks([])

    # images
    img, mask = res["image"], res["mask"]
    ax1 = fig.add_axes([0.07, 0.60, 0.40, 0.30])
    ax1.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax1.set_title("Radiographie analysée", fontsize=10)
    ax2 = fig.add_axes([0.53, 0.60, 0.40, 0.30])
    ax2.imshow(render_viewer(img, mask, alpha=0.2, scale=1.0))
    ax2.set_title("Poumons segmentés (contour bleu)", fontsize=10)
    for a in (ax1, ax2):
        a.axis("off")

    # score
    suspect = proba is not None and proba >= thr
    fig.text(0.07, 0.565, "Résultat", fontsize=13, weight="bold")
    if proba is None:
        fig.text(0.07, 0.535, "Aucun score : l'analyse n'a pas pu être menée.", fontsize=11, color=VERMILLION)
    else:
        fig.text(0.07, 0.535, f"Score de suspicion : {proba:.0%}", fontsize=15, weight="bold",
                 color=VERMILLION if suspect else BLUE)
        fig.text(0.07, 0.512, f"Seuil de décision : {thr:.0%}  →  "
                 + ("SUSPECT : à faire examiner par un médecin" if suspect
                    else "non suspect selon le modèle (n'exclut pas la maladie)"),
                 fontsize=10)
    if truth is not None:
        fig.text(0.07, 0.492, f"Vérité terrain du dataset : {'TB' if truth == 1 else 'normal'}",
                 fontsize=9, color=GREY)

    # contributions
    if contrib is not None and proba is not None:
        top = contrib.head(8).iloc[::-1]
        ax = fig.add_axes([0.45, 0.31, 0.48, 0.14])
        cols = [VERMILLION if v > 0 else BLUE for v in top["contribution"]]
        ax.barh([n[:38] for n in top["nom"]], top["contribution"], color=cols)
        ax.axvline(0, color="black", lw=0.8)
        ax.tick_params(labelsize=7)
        ax.set_title("Ce qui pousse le score (orange = vers TB, bleu = vers normal)", fontsize=8.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # contrôle qualité
    y = 0.285
    fig.text(0.07, y, "Contrôle qualité", fontsize=11, weight="bold")
    y -= 0.022
    if not qc:
        fig.text(0.07, y, "Aucun problème détecté.", fontsize=9)
        y -= 0.02
    for level, msg in qc[:4]:
        mark = {"erreur": "[!]", "avertissement": "[!]", "info": "[i]"}.get(level, "-")
        fig.text(0.07, y, f"{mark} " + _wrap(msg, 120), fontsize=7.5, va="top")
        y -= 0.016 * (1 + len(_wrap(msg, 120).split("\n")) - 1) + 0.004

    # modèle
    fig.text(0.07, 0.205, "Modèle", fontsize=11, weight="bold")
    lines = [f"Algorithme : {bundle.get('name', '?')}",
             f"Entraîné le : {bundle.get('created', 'date inconnue')}",
             f"Images d'entraînement : {bundle.get('n_images', '?')}"]
    tm = bundle.get("test_metrics")
    if tm:
        lines.append(f"Test : sensibilité {tm['sensibilité']:.2f}, spécificité {tm['spécificité']:.2f}, "
                     f"AUC {tm['AUC']:.2f}")
    fig.text(0.07, 0.185, "\n".join(lines), fontsize=8.5, va="top", linespacing=1.3)

    fig.text(0.07, 0.105, "Limites", fontsize=11, weight="bold")
    lim = ("Segmentation par traitement d'image classique ; modèle entraîné sur 2 hôpitaux seulement ; "
           "performances insuffisantes pour un usage clinique ; un score faible n'exclut pas la maladie.")
    fig.text(0.07, 0.085, _wrap(lim, 105), fontsize=8, va="top", linespacing=1.5)

    box = fig.add_axes([0.07, 0.015, 0.86, 0.04], facecolor="#fdecea")
    box.set_xticks([])
    box.set_yticks([])
    for s in box.spines.values():
        s.set_edgecolor(VERMILLION)
    box.text(0.02, 0.5, _wrap("Outil pédagogique. Ce document ne constitue PAS un diagnostic et ne remplace "
                              "pas l'avis d'un médecin.", 110),
             fontsize=8.5, va="center", weight="bold", color=VERMILLION)

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(fig)
    return buf.getvalue()