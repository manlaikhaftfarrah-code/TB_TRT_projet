"""
app.py : interface Streamlit (français / arabe), style site d'hôpital.

Lancer (depuis le dossier du projet, environnement activé) :
    python -m streamlit run app.py

Prérequis : python features.py puis python classifier.py (crée le modèle).
Optionnel : python -m pip install pydicom   (lire les fichiers .dcm)
            python -m pip install torch     (segmentation U-Net, avec models/unet_lungs.pt)
"""
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from predict import (MODEL_PATH, analyse, load_bundle, quality_check, read_dicom_bytes,
                     read_image_bytes, render_viewer)
from report import make_report_pdf
from segmentation import DEFAULT_ROOT, dice, image_dir, load_gray, load_mask, mask_dir
from gradcam_cnn import cnn_available, cnn_gradcam, cnn_status, gradcam_overlay
from unet_seg import unet_available

# (les variables d'environnement servent uniquement aux tests automatiques)
ROOT = Path(os.environ.get("TB_DATA_ROOT", DEFAULT_ROOT))
MODEL = Path(os.environ.get("TB_MODEL", MODEL_PATH))
RESULTS = MODEL.parent.parent / "results"

st.set_page_config(page_title="Dépistage TB | radiographie thoracique", page_icon="🫁",
                   layout="wide", initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- textes (FR / AR)
TXT = {
    "fr": {
        "brand": "Dépistage TB", "brand_sub": "Aide à l'analyse de radiographies thoraciques",
        "title": "Analyse de radiographie thoracique",
        "subtitle": "Importez une radiographie de face : les poumons sont détectés automatiquement et un score "
                    "de suspicion de tuberculose est calculé, expliqué et accompagné d'un contrôle qualité.",
        "disclaimer": "Outil pédagogique. Il ne pose AUCUN diagnostic et ne remplace pas l'avis d'un médecin. "
                      "Les résultats ne sont pas fiables pour un usage clinique.",
        "no_model": "Modèle introuvable. Lancez d'abord : python features.py, puis python classifier.py",
        "tab_analysis": "Analyse", "tab_about": "Performances et limites",
        "source": "Source de l'image", "src_up": "Importer une radiographie", "src_ex": "Exemple du dataset",
        "advanced": "Paramètres avancés", "method": "Méthode de segmentation", "preset": "Réglage du seuil",
        "custom": "Personnalisé", "thr_slider": "Seuil de décision (score ≥ seuil : suspect)",
        "thr_help": "Baisser le seuil détecte plus de cas de TB (meilleure sensibilité) mais donne plus de "
                    "fausses alertes (spécificité plus faible). Les seuils prédéfinis viennent de l'entraînement.",
        "uploader": "Radiographie thoracique de face (PNG, JPG ou DICOM)",
        "unreadable": "Fichier illisible : choisissez une image PNG, JPG ou DICOM.",
        "no_dataset": "Dataset introuvable : ", "pick_id": "Image du dataset (id)",
        "how1_t": "1. Importer", "how1": "Chargez une radiographie de face (PNG, JPG ou DICOM).",
        "how2_t": "2. Analyser", "how2": "Les poumons sont détectés et la qualité de l'image est vérifiée.",
        "how3_t": "3. Comprendre", "how3": "Le score est expliqué et un rapport PDF est disponible.",
        "train_note": "Cette image faisait partie des données d'entraînement du modèle final : "
                      "le score est plus optimiste que sur une image inconnue.",
        "res_title": "Résultat de l'analyse", "kpi_score": "Score de suspicion",
        "verdict_s": "Suspect", "verdict_n": "Non suspect",
        "suspect": "Score {p:.0%} ≥ seuil {t:.0%}. À faire examiner par un médecin.",
        "normal": "Score {p:.0%} < seuil {t:.0%}. Cela n'exclut pas la maladie.",
        "gauge_score": "Score", "gauge_thr": "Seuil",
        "truth": "Vérité terrain du dataset : ", "tb": "TB", "norm": "normal",
        "dice": " | Dice de la segmentation : ",
        "q_ok": "Contrôle qualité : aucun problème", "q_n": "Contrôle qualité : {n} alerte(s)",
        "q_info": "Contrôle qualité : informations",
        "qc_blocked": "Aucun score n'est calculé tant que le problème ci-dessus n'est pas réglé.",
        "s_orig": "Radiographie (redimensionnée)",
        "viewer_settings": "Réglages de l'image", "bright": "Luminosité", "contrast": "Contraste",
        "alpha": "Opacité du masque", "zones": "Afficher les 3 zones (haute / moyenne / basse)",
        "ref": "Afficher la référence (orange)",
        "legend": "Contour bleu : poumons détectés.", "legend_ref": " Contour orange : segmentation de référence.",
        "why_title": "Pourquoi ce score ?",
        "why_intro": "Le score est la somme des contributions de chaque caractéristique. "
                     "Orange : pousse vers « TB ». Bleu : pousse vers « normal ».",
        "why_none": "L'explication n'est disponible que pour le modèle de régression logistique.",
        "pdf": "Télécharger le rapport PDF", "pdf_err": "Le rapport PDF n'a pas pu être créé : ",
        "about_title": "Performances et limites",
        "perf_note": "Mesurées sur un jeu de test mis de côté (images jamais vues à l'entraînement).",
        "m_sens": "Sensibilité", "m_spec": "Spécificité", "m_dice": "Dice U-Net",
        "m_test": "jeu de test", "m_dice_sub": "segmentation, jeu de test",
        "cmp_title": "Comparaison : méthode classique et intelligence artificielle",
        "cmp_task": "Tâche", "cmp_classic": "Méthode classique", "cmp_ai": "Intelligence artificielle",
        "cmp_seg": "Segmentation (Dice)", "cmp_auc": "Classification (AUC)", "cmp_mcc": "Classification (MCC)",
        "cmp_meth_seg": "Otsu / U-Net", "cmp_meth_cls": "Descripteurs + régression logistique / CNN ResNet18",
        "cmp_note": "Segmentation : Otsu sur toutes les images, U-Net sur son jeu de test. "
                    "Classification : même jeu de test pour les deux méthodes.",
        "cross_title": "Généralisation inter-hôpitaux (entraînement sur l'un, test sur l'autre)",
        "cross_train": "entraînement", "cross_test": "test",
        "gc_title": "Grad-CAM : où regarde le réseau ?",
        "gc_live": "Grad-CAM de cette image (réseau ResNet18)",
        "gc_live_cap": "Score du réseau : {p:.0%}. Rouge : zones qui poussent vers « TB » ; contour blanc : poumons.",
        "gc_need": "Pour voir le Grad-CAM de chaque image : copier cnn_resnet18.pt dans models/ et installer torch et torchvision.",
        "gc_note": "Rouge : zones qui poussent le score vers « TB ». Part de la carte située dans les poumons : "
                   "{a:.0%} (les poumons occupent {b:.0%} de l'image).",
        "limits": "Limites de cet outil",
        "limits_body": "- Ces performances sont trop faibles pour un usage médical réel.\n"
                       "- Le modèle a été entraîné sur 2 hôpitaux seulement ; testé sur un autre hôpital, "
                       "il se trompe davantage et son seuil de décision n'est plus adapté.\n"
                       "- La segmentation peut échouer sur certaines radiographies "
                       "(mauvaise exposition, poumons très opacifiés).\n"
                       "- Un score élevé n'est pas un diagnostic et un score faible n'exclut pas la maladie.",
        "model_info": "Modèle : {name}, entraîné le {date} sur {n} images.",
        "dicom_info": "DICOM : modalité {m}, vue {v}, taille {s}.",
        "footer": "Projet de traitement d'images médicales · outil pédagogique, sans valeur diagnostique.",
    },
    "ar": {
        "brand": "الكشف عن السل", "brand_sub": "مساعدة في تحليل أشعة الصدر",
        "title": "تحليل صورة أشعة الصدر",
        "subtitle": "ارفع صورة أشعة للصدر من الأمام: يتم كشف الرئتين تلقائياً وتُحسب درجة اشتباه بالسل، "
                    "مع شرح للنتيجة ومراقبة لجودة الصورة.",
        "disclaimer": "أداة تعليمية. لا تُقدّم أي تشخيص ولا تغني عن رأي الطبيب. "
                      "النتائج غير موثوقة للاستعمال السريري.",
        "no_model": "النموذج غير موجود. شغّل أولاً: python features.py ثم python classifier.py",
        "tab_analysis": "التحليل", "tab_about": "الأداء والحدود",
        "source": "مصدر الصورة", "src_up": "رفع صورة أشعة", "src_ex": "مثال من قاعدة البيانات",
        "advanced": "إعدادات متقدمة", "method": "طريقة التقسيم", "preset": "ضبط العتبة",
        "custom": "مخصص", "thr_slider": "عتبة القرار (إذا بلغت الدرجة العتبة: مشتبه به)",
        "thr_help": "خفض العتبة يكشف حالات سل أكثر (حساسية أعلى) لكنه يعطي إنذارات كاذبة أكثر "
                    "(نوعية أقل). العتبات الجاهزة مأخوذة من التدريب.",
        "uploader": "صورة أشعة للصدر من الأمام (PNG أو JPG أو DICOM)",
        "unreadable": "الملف غير قابل للقراءة: اختر صورة PNG أو JPG أو DICOM.",
        "no_dataset": "قاعدة البيانات غير موجودة: ", "pick_id": "صورة من قاعدة البيانات (المعرّف)",
        "how1_t": "١. الرفع", "how1": "ارفع صورة أشعة للصدر من الأمام (PNG أو JPG أو DICOM).",
        "how2_t": "٢. التحليل", "how2": "يتم كشف الرئتين والتحقق من جودة الصورة.",
        "how3_t": "٣. الفهم", "how3": "تُشرح الدرجة ويتوفر تقرير PDF.",
        "train_note": "هذه الصورة كانت ضمن بيانات تدريب النموذج النهائي: "
                      "النتيجة أكثر تفاؤلاً مما ستكون على صورة جديدة.",
        "res_title": "نتيجة التحليل", "kpi_score": "درجة الاشتباه",
        "verdict_s": "مشتبه به", "verdict_n": "غير مشتبه به",
        "suspect": "الدرجة {p:.0%} تساوي العتبة {t:.0%} أو تفوقها. يجب عرضه على طبيب.",
        "normal": "الدرجة {p:.0%} أقل من العتبة {t:.0%}. هذا لا ينفي وجود المرض.",
        "gauge_score": "الدرجة", "gauge_thr": "العتبة",
        "truth": "الحقيقة المرجعية في قاعدة البيانات: ", "tb": "سل", "norm": "سليم",
        "dice": " | معامل Dice للتقسيم: ",
        "q_ok": "مراقبة الجودة: لا توجد مشاكل", "q_n": "مراقبة الجودة: {n} تنبيه",
        "q_info": "مراقبة الجودة: معلومات",
        "qc_blocked": "لا تُحسب أي نتيجة قبل حلّ المشكلة المذكورة أعلاه.",
        "s_orig": "الأشعة (بعد تغيير الحجم)",
        "viewer_settings": "إعدادات الصورة", "bright": "السطوع", "contrast": "التباين",
        "alpha": "شفافية القناع", "zones": "إظهار المناطق الثلاث (علوية / وسطى / سفلية)",
        "ref": "إظهار المرجع (برتقالي)",
        "legend": "الخط الأزرق: الرئتان المكتشفتان.", "legend_ref": " الخط البرتقالي: التقسيم المرجعي.",
        "why_title": "لماذا هذه النتيجة؟",
        "why_intro": "الدرجة هي مجموع مساهمات كل خاصية. البرتقالي: يدفع نحو «سل». الأزرق: يدفع نحو «سليم».",
        "why_none": "الشرح متوفر فقط لنموذج الانحدار اللوجستي.",
        "pdf": "تحميل التقرير بصيغة PDF", "pdf_err": "تعذّر إنشاء تقرير PDF: ",
        "about_title": "الأداء والحدود",
        "perf_note": "مقاسة على مجموعة اختبار محجوزة (صور لم يرها النموذج أثناء التدريب).",
        "m_sens": "الحساسية", "m_spec": "النوعية", "m_dice": "Dice U-Net",
        "m_test": "مجموعة الاختبار", "m_dice_sub": "التقسيم، مجموعة الاختبار",
        "cmp_title": "مقارنة: الطريقة الكلاسيكية والذكاء الاصطناعي",
        "cmp_task": "المهمة", "cmp_classic": "الطريقة الكلاسيكية", "cmp_ai": "الذكاء الاصطناعي",
        "cmp_seg": "التقسيم (Dice)", "cmp_auc": "التصنيف (AUC)", "cmp_mcc": "التصنيف (MCC)",
        "cmp_meth_seg": "Otsu / U-Net", "cmp_meth_cls": "خصائص + انحدار لوجستي / شبكة ResNet18",
        "cmp_note": "التقسيم: Otsu على كل الصور وU-Net على مجموعة اختباره. "
                    "التصنيف: نفس مجموعة الاختبار للطريقتين.",
        "cross_title": "التعميم بين المستشفيات (تدريب على أحدهما واختبار على الآخر)",
        "cross_train": "التدريب", "cross_test": "الاختبار",
        "gc_title": "أين تنظر الشبكة؟ (Grad-CAM)",
        "gc_live": "Grad-CAM لهذه الصورة (شبكة ResNet18)",
        "gc_live_cap": "درجة الشبكة: {p:.0%}. الأحمر: المناطق التي تدفع نحو «سل»؛ الخط الأبيض: الرئتان.",
        "gc_need": "لعرض Grad-CAM لكل صورة: انسخ cnn_resnet18.pt إلى مجلد models وثبّت torch وtorchvision.",
        "gc_note": "الأحمر: المناطق التي تدفع الدرجة نحو «سل». نسبة الخريطة الواقعة داخل الرئتين: "
                   "{a:.0%} (الرئتان تشغلان {b:.0%} من الصورة).",
        "limits": "حدود هذه الأداة",
        "limits_body": "- هذا الأداء ضعيف جداً للاستعمال الطبي الحقيقي.\n"
                       "- تم تدريب النموذج على مستشفيين فقط؛ عند اختباره على مستشفى آخر يخطئ أكثر "
                       "ولا تعود عتبة القرار مناسبة.\n"
                       "- قد يفشل التقسيم في بعض الصور (تعرّض سيئ للأشعة، رئتان معتمتان جداً).\n"
                       "- الدرجة العالية ليست تشخيصاً، والدرجة المنخفضة لا تنفي المرض.",
        "model_info": "النموذج: {name}، تم تدريبه في {date} على {n} صورة.",
        "dicom_info": "DICOM: الطريقة {m}، الوضعية {v}، الحجم {s}.",
        "footer": "مشروع في معالجة الصور الطبية · أداة تعليمية بلا قيمة تشخيصية.",
    },
}

PRESET_LABELS = {
    "fr": {"default": "Par défaut (0,5)", "sens90": "Dépistage : sensibilité ≥ 90 %",
           "sens80": "Sensibilité ≥ 80 %", "spec70": "Spécificité ≥ 70 %",
           "spec90": "Confirmation : spécificité ≥ 90 %"},
    "ar": {"default": "افتراضي (0٫5)", "sens90": "كشف: حساسية ≥ 90٪",
           "sens80": "حساسية ≥ 80٪", "spec70": "نوعية ≥ 70٪", "spec90": "تأكيد: نوعية ≥ 90٪"},
}
METHOD_LABELS = {"unet": "U-Net (deep learning)", "otsu": "Otsu (classique)",
                 "body_otsu": "Otsu restreint au corps"}

# ---------------------------------------------------------------- style (sobre, bleu médical)
CSS = """
#MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
.block-container {padding-top: 1.2rem; max-width: 1150px;}
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {background: #07090f; color: #e6eaf2;}
.topbar {display: flex; justify-content: space-between; align-items: center; padding: .5rem 0 .8rem 0;
         border-bottom: 1px solid #1e2638;}
.b-name {font-size: 1.05rem; font-weight: 800; color: #fff; letter-spacing: .04em;}
.b-name:before {content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                background: #ef4444; margin-right: 10px; box-shadow: 0 0 10px #ef4444;}
.b-sub {font-size: .8rem; color: #8b95a9;}
.page-title {font-size: 2.1rem; font-weight: 800; color: #fff; margin: 1.5rem 0 .3rem 0; line-height: 1.2;}
.page-title span {color: #3b82f6;}
.page-sub {font-size: 1rem; color: #aab3c5; margin: 0 0 .5rem 0; max-width: 46rem;}
.note {font-size: .8rem; color: #8b95a9; margin: 0 0 1.4rem 0; padding-left: .7rem; border-left: 3px solid #ef4444;}
.card {background: #0f1420; border: 1px solid #1e2638; border-top: 3px solid #3b82f6; border-radius: 12px;
       padding: .8rem 1rem .6rem 1rem;}
.card .lbl {font-size: .78rem; color: #8b95a9; margin-bottom: .1rem;}
.card .val {font-size: 2rem; font-weight: 800; color: #fff; line-height: 1.15;}
.card .sub {font-size: .78rem; color: #8b95a9; margin-top: .1rem;}
.card.step .val {font-size: 1.05rem;}
h3 {color: #fff; font-size: 1.15rem;}
[data-testid="stImage"] img {border-radius: 12px; border: 1px solid #1e2638;}
[data-testid="stExpander"] {background: #0f1420; border: 1px solid #1e2638; border-radius: 12px;}
button[data-baseweb="tab"] {font-weight: 700;}
div.stDownloadButton button {background: #1d4ed8; color: #fff; border: 0; border-radius: 10px; font-weight: 700;}
div.stDownloadButton button:hover {background: #3b82f6; color: #fff;}
"""
RTL_CSS = ("[data-testid='stAppViewContainer'] {direction: rtl; text-align: right;} "
           ".gauge-wrap {direction: ltr;}")


def card(label, value, sub="", extra_cls=""):
    """Carte d'indicateur (texte fixe : jamais de contenu venant de l'utilisateur)."""
    st.markdown(f'<div class="card {extra_cls}"><div class="lbl">{label}</div>'
                f'<div class="val">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def result_card(T, p, thr, suspect, lang="fr"):
    """Carte de résultat en HTML + Bootstrap + JavaScript (animation du score et de la jauge).

    Affichée dans un iframe (st.components) : seules des valeurs numériques et des textes
    fixes de l'application y sont insérés, jamais de texte venant de l'utilisateur.
    """
    p, thr = min(max(p, 0.0), 1.0), min(max(thr, 0.0), 1.0)
    msg = (T["suspect"] if suspect else T["normal"]).format(p=p, t=thr)
    col = "#ef4444" if suspect else "#3b82f6"
    verdict = T["verdict_s"] if suspect else T["verdict_n"]
    page = f"""<!doctype html><html dir="{'rtl' if lang == 'ar' else 'ltr'}"><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/bootstrap/5.3.3/css/bootstrap.min.css">
<style>
 html,body{{background:transparent;color:#e6eaf2;font-family:'Source Sans Pro',Arial,sans-serif;margin:0}}
 .rc{{background:#0f1420;border:1px solid #1e2638;border-top:4px solid {col};border-radius:14px;padding:20px 22px}}
 .lbl{{color:#8b95a9;font-size:.8rem}}
 .verdict{{font-size:1.9rem;font-weight:800;color:{col};line-height:1.15}}
 .score{{font-size:3.4rem;font-weight:800;color:#fff;line-height:1.05;direction:ltr;display:inline-block}}
 .bar{{position:relative;height:12px;background:#1e2638;border-radius:99px;margin:18px 2px 22px 2px;direction:ltr;overflow:visible}}
 .fill{{height:100%;width:0;border-radius:99px;background:{col};box-shadow:0 0 14px {col}88;transition:width 1.1s ease-out}}
 .thr{{position:absolute;top:-6px;width:3px;height:24px;background:#fff;border-radius:2px}}
 .thr small{{position:absolute;top:26px;left:50%;transform:translateX(-50%);font-size:.7rem;color:#aab3c5;white-space:nowrap}}
 .msg{{color:#c4ccdb;font-size:.95rem;margin:0}}
</style></head><body>
<div class="rc card border-0" data-bs-theme="dark">
  <div class="d-flex justify-content-between align-items-center">
    <span class="lbl">{T["res_title"]}</span>
  </div>
  <div class="verdict mt-1">{verdict}</div>
  <div class="lbl mt-2">{T["kpi_score"]}</div>
  <div class="score" id="sc">0%</div>
  <div class="bar"><div class="fill" id="fl"></div>
    <div class="thr" style="left:{thr * 100:.1f}%"><small>{T["gauge_thr"]} {thr:.0%}</small></div></div>
  <p class="msg">{msg}</p>
</div>
<script>
 const target = {p * 100:.2f}, el = document.getElementById("sc"), fl = document.getElementById("fl");
 setTimeout(() => fl.style.width = target + "%", 60);
 let t0 = null;
 function tick(ts) {{
   if (!t0) t0 = ts;
   const k = Math.min((ts - t0) / 1000, 1), e = 1 - Math.pow(1 - k, 3);
   el.textContent = Math.round(target * e) + "%";
   if (k < 1) requestAnimationFrame(tick);
 }}
 requestAnimationFrame(tick);
</script></body></html>"""
    st.components.v1.html(page, height=330)


@st.cache_resource
def get_bundle(path):
    return load_bundle(path)


@st.cache_data
def get_meta(root):
    p = Path(root) / "MetaData.csv"
    return pd.read_csv(p) if p.exists() else None


HIRES = 1024


def load_hires(data):
    """Version haute définition (HIRES x HIRES) pour l'affichage uniquement."""
    raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return None
    interp = cv2.INTER_AREA if raw.shape[0] > HIRES else cv2.INTER_CUBIC
    return cv2.resize(raw, (HIRES, HIRES), interpolation=interp)


@st.cache_data
def run_analysis(img, method, model_path, orig_shape):
    """Analyse mise en cache : déplacer un curseur ne relance pas la segmentation."""
    res = analyse(img, get_bundle(model_path), method)
    return res, quality_check(res, orig_shape)


QC_AR = [  # (début du message français, traduction arabe)
    ("Aucun poumon trouvé", "لم يتم العثور على رئتين: الصورة ليست على الأرجح أشعة صدر من الأمام، أو أن تباينها ضعيف جداً."),
    ("Image en négatif", "تم اكتشاف صورة معكوسة (نيغاتيف) وتم قلبها تلقائياً."),
    ("Résolution faible", "دقة الصورة منخفضة: تضيع التفاصيل الدقيقة."),
    ("Format d'image inhabituel", "أبعاد الصورة غير معتادة لأشعة صدر من الأمام: تم تشويه الصورة لتحليلها."),
    ("Image très peu contrastée", "الصورة ضعيفة التباين جداً."),
    ("Image très sombre", "الصورة داكنة جداً (تعرّض ناقص للأشعة)."),
    ("Image très claire", "الصورة فاتحة جداً (تعرّض زائد للأشعة)."),
    ("Segmentation douteuse", "التقسيم مشكوك فيه (عدد المناطق أو المساحة غير معتادين)."),
    ("Une érosion de", "كان من الضروري تطبيق تآكل (erosion) لفصل الرئتين عن الخلفية."),
    ("Certaines caractéristiques", "تعذّر حساب بعض الخصائص (عُوّضت القيم الناقصة بالوسيط)."),
    ("Valeurs très éloignées", "قيم بعيدة جداً عن التي رآها النموذج أثناء التدريب: ربما الصورة خارج مجال النموذج."),
]


def translate_qc(msg, lang):
    """Traduit un message de contrôle qualité (ceux de predict.quality_check) en arabe."""
    if lang != "ar":
        return msg
    for start, ar in QC_AR:
        if msg.startswith(start):
            return ar
    return msg


def show_messages(qc, lang="fr"):
    for level, msg in qc:
        {"erreur": st.error, "avertissement": st.warning, "info": st.info}[level](translate_qc(msg, lang))


# ---------------------------------------------------------------- pages
def render_analysis(T, lang, bundle):
    source = st.radio(T["source"], ["up", "ex"], horizontal=True,
                      format_func=lambda k: T["src_up"] if k == "up" else T["src_ex"])
    with st.expander(T["advanced"]):
        methods = (["unet"] if unet_available() else []) + ["otsu", "body_otsu"]
        method = st.selectbox(T["method"], methods, format_func=lambda m: METHOD_LABELS.get(m, m))
        presets = {"default": 0.5}
        presets.update({k: v for k, v in bundle.get("thresholds", {}).items() if k != "default"})
        choice = st.selectbox(T["preset"], list(presets) + ["custom"],
                              format_func=lambda k: T["custom"] if k == "custom" else
                              f"{PRESET_LABELS[lang].get(k, k)} - {presets[k]:.2f}")
        if choice == "custom":
            thr = st.slider(T["thr_slider"], 0.05, 0.95, 0.50, 0.01)
        else:
            thr = float(min(max(presets[choice], 0.0), 1.0))
        st.caption(T["thr_help"])

    img = gt = truth = orig_shape = dicom_info = hires_raw = None
    from_dataset = False
    if source == "up":
        up = st.file_uploader(T["uploader"], type=["png", "jpg", "jpeg", "dcm"])
        if up is not None:
            data = up.getvalue()
            if up.name.lower().endswith(".dcm"):
                img, info = read_dicom_bytes(data)
                if img is None:
                    st.error(info)
                    return
                dicom_info = info
                orig_shape = tuple(int(x) for x in reversed(info["taille d'origine"].split(" x ")))
            else:
                img, orig_shape = read_image_bytes(data, with_shape=True)
                hires_raw = load_hires(data)
                if img is None:
                    st.error(T["unreadable"])
                    return
    else:
        meta = get_meta(str(ROOT))
        if meta is None:
            st.error(T["no_dataset"] + str(ROOT))
            return
        chosen = st.selectbox(T["pick_id"], meta["id"].astype(int).tolist())
        ip, mp = image_dir(ROOT) / f"{chosen}.png", mask_dir(ROOT) / f"{chosen}.png"
        if not ip.exists():
            st.error(f"Image introuvable : {ip}")
            return
        img = load_gray(ip)
        hires_raw = load_hires(ip.read_bytes())
        gt = load_mask(mp) if mp.exists() else None
        truth = int(meta.loc[meta["id"].astype(int) == chosen, "ptb"].iloc[0])
        from_dataset = True

    if img is None:   # page d'accueil : 3 étapes
        for col, k in zip(st.columns(3), ("how1", "how2", "how3")):
            with col:
                card(T[k + "_t"], "", T[k], extra_cls="step")
        return

    # ---- analyse et contrôle qualité
    res, qc = run_analysis(img, method, str(MODEL), orig_shape)
    mask = res["mask"]
    if res["proba"] is None or any(level == "erreur" for level, _ in qc):
        show_messages(qc, lang)
        st.caption(T["qc_blocked"])
        st.image(res["image"], caption=T["s_orig"])
        return
    p = res["proba"]
    suspect = p >= thr
    if dicom_info:
        st.caption(T["dicom_info"].format(m=dicom_info["modalité"], v=dicom_info["vue"],
                                          s=dicom_info["taille d'origine"]))
    if from_dataset:
        st.caption(T["train_note"])

    # ---- image à gauche, résultat à droite
    c_img, c_res = st.columns([3, 2])
    with c_img:
        hires = None
        if hires_raw is not None:   # affichage en haute définition (l'analyse reste à 512 px)
            hires = 255 - hires_raw if res.get("inverted") else hires_raw
        st.image(render_viewer(res["image"], mask, 0, 1.0, 0.15, gt, False, scale=1.4, hires=hires))
        st.caption(T["legend"] + (T["legend_ref"] if gt is not None else ""))
    with c_res:
        result_card(T, p, thr, suspect, lang)
        if truth is not None:
            txt = T["truth"] + (T["tb"] if truth == 1 else T["norm"])
            if gt is not None:
                txt += T["dice"] + f"{dice(mask, gt):.2f}"
            st.caption(txt)
        n_alert = sum(1 for level, _ in qc if level != "info")
        head = T["q_ok"] if not qc else (T["q_n"].format(n=n_alert) if n_alert else T["q_info"])
        if not qc:
            st.success(T["q_ok"])
        else:
            with st.expander(head, expanded=n_alert > 0):
                show_messages(qc, lang)
        try:
            pdf = make_report_pdf(res, p, thr, qc, res["contrib"], bundle, truth)
            st.download_button(T["pdf"], data=pdf, file_name="rapport_analyse_tb.pdf", mime="application/pdf")
        except Exception as e:  # le rapport ne doit jamais bloquer l'analyse
            st.caption(T["pdf_err"] + str(e))

    # ---- Grad-CAM du CNN pour cette image
    st.markdown(f"### {T['gc_live']}")
    if True:
        if cnn_available():
            try:
                base = 255 - hires_raw if (hires_raw is not None and res.get("inverted")) else hires_raw
                if base is None:
                    base = res["image"]
                gp, cam = cnn_gradcam(res["image"])
                st.image(gradcam_overlay(base, cam, mask))
                st.caption(T["gc_live_cap"].format(p=gp))
            except Exception as e:
                st.caption(f"Grad-CAM indisponible : {e}")
        else:
            st.warning(T["gc_need"] + "\n\n" + str(cnn_status()))

    # ---- explication du score
    contrib = res["contrib"]
    if contrib is not None:
      with st.expander(T["why_title"]):
        st.caption(T["why_intro"])
        top = contrib.head(8).iloc[::-1]
        fig = Figure(figsize=(8, 3.2), facecolor="#0f1420")
        ax = fig.subplots()
        ax.set_facecolor("#0f1420")
        ax.tick_params(colors="#e6eaf2")
        ax.barh([n[:46] for n in top["nom"]], top["contribution"],
                color=["#ef4444" if v > 0 else "#3b82f6" for v in top["contribution"]])
        ax.axvline(0, color="#e6eaf2", lw=0.8)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)


def _read(name):
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def render_comparison(T):
    """Tableau classique vs IA, généralisation inter-hôpitaux et Grad-CAM (si les fichiers existent)."""
    seg, unet = _read("segmentation_full.csv"), _read("unet_test.csv")
    clf, cnn = _read("classification_test.csv"), _read("cnn_summary.csv")
    rows = []
    if seg is not None or unet is not None:
        rows.append({T["cmp_task"]: T["cmp_seg"],
                     T["cmp_classic"]: f"{seg['dice_otsu'].mean():.3f}" if seg is not None else "-",
                     T["cmp_ai"]: f"{unet['dice_unet'].mean():.3f}" if unet is not None else "-"})
    for label, key in ((T["cmp_auc"], "AUC"), (T["cmp_mcc"], "MCC")):
        if clf is not None or cnn is not None:
            rows.append({T["cmp_task"]: label,
                         T["cmp_classic"]: f"{clf.iloc[0][key]:.3f}" if clf is not None and key in clf else "-",
                         T["cmp_ai"]: f"{cnn.iloc[0][key]:.3f}" if cnn is not None and key in cnn else "-"})
    if rows:
        st.markdown(f"### {T['cmp_title']}")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(T["cmp_note"])
    cross_c, cross_n = _read("classification_inter_county.csv"), _read("cnn_cross.csv")
    if cross_c is not None:
        st.markdown(f"### {T['cross_title']}")
        t = cross_c[["train", "test", "AUC", "MCC"]].rename(columns={"AUC": "AUC " + T["cmp_classic"],
                                                                    "MCC": "MCC " + T["cmp_classic"]})
        if cross_n is not None:
            n = cross_n[["train", "test", "AUC", "MCC"]].rename(columns={"AUC": "AUC " + T["cmp_ai"],
                                                                        "MCC": "MCC " + T["cmp_ai"]})
            t = t.merge(n, on=["train", "test"], how="left")
        st.dataframe(t.round(3).rename(columns={"train": T["cross_train"], "test": T["cross_test"]}),
                     hide_index=True)
    gc = RESULTS / "gradcam_examples.png"
    if not gc.exists():
        st.caption(f"Figure Grad-CAM absente ({gc}). La refaire : python gradcam_cnn.py --figure")
    if gc.exists():
        st.markdown(f"### {T['gc_title']}")
        st.image(str(gc))
        if cnn is not None and "cam_dans_poumons" in cnn:
            st.caption(T["gc_note"].format(a=float(cnn.iloc[0]["cam_dans_poumons"]),
                                           b=float(cnn.iloc[0]["part_poumons"])))


def render_about(T, bundle):
    st.markdown(f"### {T['about_title']}")
    st.caption(T["perf_note"])
    cards = []
    test_csv = RESULTS / "classification_test.csv"
    tm = None
    if test_csv.exists():
        t = pd.read_csv(test_csv).iloc[0]
        tm = {"AUC": t["AUC"], "sensibilité": t["sensibilité"], "spécificité": t["spécificité"]}
    elif bundle.get("test_metrics"):
        tm = bundle["test_metrics"]
    if tm:
        cards += [("AUC", f"{float(tm['AUC']):.2f}", T["m_test"]),
                  (T["m_sens"], f"{float(tm['sensibilité']):.2f}", T["m_test"]),
                  (T["m_spec"], f"{float(tm['spécificité']):.2f}", T["m_test"])]
    unet_csv = RESULTS / "unet_test.csv"
    if unet_csv.exists():
        cards.append((T["m_dice"], f"{pd.read_csv(unet_csv)['dice_unet'].mean():.3f}", T["m_dice_sub"]))
    if cards:
        for col, (lab, val, sub) in zip(st.columns(len(cards)), cards):
            with col:
                card(lab, val, sub)
    render_comparison(T)
    st.markdown(f"### {T['limits']}")
    st.markdown(T["limits_body"])
    st.caption(T["model_info"].format(name=bundle.get("name", "?"), date=bundle.get("created", "?"),
                                       n=bundle.get("n_images", "?")))


# ---------------------------------------------------------------- page
c_brand, c_lang = st.columns([5, 2])
with c_lang:
    lang = st.radio("Langue / اللغة", ["fr", "ar"], horizontal=True, label_visibility="collapsed",
                    format_func=lambda k: {"fr": "Français", "ar": "العربية"}[k])
T = TXT[lang]
st.markdown("<style>" + CSS + (RTL_CSS if lang == "ar" else "") + "</style>", unsafe_allow_html=True)
with c_brand:
    st.markdown(f'<div class="topbar"><div class="b-name">{T["brand"]}</div>'
                f'<div class="b-sub">{T["brand_sub"]}</div></div>', unsafe_allow_html=True)
st.markdown(f'<div class="page-title">{T["title"]}</div><div class="page-sub">{T["subtitle"]}</div>'
            f'<div class="note">{T["disclaimer"]}</div>', unsafe_allow_html=True)

if not MODEL.exists():
    st.error(T["no_model"])
    st.stop()
bundle = get_bundle(str(MODEL))

tab_an, tab_about = st.tabs([T["tab_analysis"], T["tab_about"]])
with tab_an:
    render_analysis(T, lang, bundle)
with tab_about:
    render_about(T, bundle)
st.caption(T["footer"])
