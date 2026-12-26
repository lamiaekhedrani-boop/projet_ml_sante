"""Point d'entrée de l'application Streamlit (navigation directe vers les 6 pages)."""

from __future__ import annotations

import streamlit as st

from src.ui_utils import init_session_state, show_disclaimer_banner, show_sidebar_status

st.set_page_config(
    page_title="Apprentissage supervisé en santé",
    page_icon="🩺",
    layout="wide",
)

init_session_state()

pages = [
    st.Page("pages/1_Donnees.py", title="1. Données", icon="📂", default=True),
    st.Page("pages/2_Visualisation.py", title="2. Visualisation", icon="📊"),
    st.Page("pages/3_Nettoyage.py", title="3. Nettoyage", icon="🧹"),
    st.Page("pages/4_Modelisation.py", title="4. Modélisation", icon="🤖"),
    st.Page("pages/5_Evaluation.py", title="5. Évaluation", icon="📈"),
    st.Page("pages/6_Prediction.py", title="6. Prédiction", icon="🎯"),
]

nav = st.navigation(pages)
show_disclaimer_banner()
show_sidebar_status()
nav.run()
