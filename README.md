# Segmentation des poumons et aide au dépistage de la tuberculose

Mini-projet (sujet R1), module Traitement et Analyse des Images Médicales,
SUPTECH Santé Essaouira, 2026-2027.

**Réalisé par :** Tfarrah Manlaikhaf
**Encadré par :** Hamza Sanbouli

> Prototype pédagogique : ce n'est pas un dispositif médical et il ne pose aucun diagnostic.

## Contenu
- Segmentation classique (Otsu, morphologie) et U-Net
- Descripteurs (intensité, asymétrie, texture GLCM et LBP)
- Classification normal / tuberculose (régression logistique, SVM, forêt aléatoire, ResNet18)
- Grad-CAM, test entre hôpitaux, application Streamlit

## Installation (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Lancer l'application
```powershell
python -m streamlit run app.py
```

## Données (non incluses dans le dépôt)
- Montgomery County et Shenzhen (U.S. National Library of Medicine).
  Description : https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233
  Copie avec les masques sur Kaggle : https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels
- Les masques de Shenzhen (566 images) sont des masques réalisés par la communauté.

## Résultats principaux (test, 141 images)
| Méthode | Résultat |
|---|---|
| Otsu + morphologie | Dice 0,852 |
| U-Net | Dice 0,964 |
| Régression logistique | AUC 0,893 |
| ResNet18 | AUC 0,932 |

## Référence
Jaeger S. et al., Two public chest X-ray datasets for computer-aided screening of
pulmonary diseases, Quant. Imaging Med. Surg., 2014, 4(6), 475-477.

## Usage d'IA générative
Un assistant IA (Claude, Anthropic) a aidé à la programmation, à la mise en forme et à la rédaction.