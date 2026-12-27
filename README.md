# Projet Machine Learning — Apprentissage supervisé en santé

Application **Streamlit** couvrant les 6 étapes du module d'apprentissage supervisé (GISIBA, UIASS).

> **Outil pédagogique** : ne remplace pas un avis médical.

## Installation et lancement

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Organisation du code

```text
projet_ml_sante/
├── app.py                   # Navigation directe vers les 6 pages (st.navigation)
├── pages/
│   ├── 1_Donnees.py         # Chargement CSV, types, cible, répartition des classes
│   ├── 2_Visualisation.py   # Histogrammes, boxplots, barres, corrélations, nuage de points
│   ├── 3_Nettoyage.py       # Diagnostic qualité et prétraitements sans fuite de données
│   ├── 4_Modelisation.py    # Split stratifié/groupe, 5 modèles, GridSearchCV, class_weight
│   ├── 5_Evaluation.py      # Métriques, ROC/PR, seuil, importance, export joblib
│   └── 6_Prediction.py      # Prédiction unitaire et par lot (CSV)
├── src/                     # Fonctions réutilisables (aucun calcul dupliqué)
├── models/                  # Modèles enregistrés (.joblib)
├── data/                    # Jeu d'exemple (Heart Failure simulé) + nouveaux patients CSV
├── requirements.txt
└── README.md
```

## Vidéo de démonstration
[Voir la vidéo de démonstration](video/Screencast%20From%202026-12-27%2011-26-03.mp4)
