"""Utilitaires d'interface partagés entre les pages Streamlit."""

from __future__ import annotations

import streamlit as st

MEDICAL_DISCLAIMER = (
    "Outil pédagogique : ne remplace pas un avis médical."
)


def init_session_state() -> None:
    """Initialise les clés de session nécessaires pour conserver l'état entre les pages."""
    defaults = {
        "raw_df": None,
        "dataset_name": None,
        "clean_df": None,
        "target_col": None,
        "positive_label": None,
        "is_binary": True,
        "classes": [],
        "dropped_cols": [],
        "group_col": None,
        "numeric_features": [],
        "categorical_features": [],
        "imputation_num": "median",
        "imputation_cat": "most_frequent",
        "scale_numeric": True,
        "split_data": None,
        "trained_models": {},
        "cv_results": {},
        "gridsearch_results": {},
        "imbalance_comparison": None,
        "selected_model_name": None,
        "decision_threshold": 0.50,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def show_disclaimer_banner() -> None:
    """Affiche l'avertissement pédagogique obligatoire sur chaque page (6.5)."""
    st.caption(f"ℹ️ {MEDICAL_DISCLAIMER}")


def show_sidebar_status() -> None:
    """Affiche le jeu de données et le modèle actif dans la barre latérale."""
    with st.sidebar:
        st.markdown("---")
        ds_name = st.session_state.get("dataset_name") or "Aucun"
        model_name = st.session_state.get("selected_model_name") or "Aucun"
        st.caption(f"**Jeu :** {ds_name}")
        st.caption(f"**Modèle :** {model_name}")


def require_dataset() -> bool:
    """Vérifie qu'un jeu de données est chargé et qu'une cible est choisie."""
    if st.session_state.get("raw_df") is None:
        st.warning("Chargez d'abord un jeu de données sur la page **1. Données**.")
        return False
    if not st.session_state.get("target_col"):
        st.warning("Choisissez une variable cible sur la page **1. Données**.")
        return False
    return True


def get_working_dataframe():
    """Retourne le DataFrame nettoyé (s'il existe) ou le DataFrame brut."""
    if st.session_state.get("clean_df") is not None:
        return st.session_state["clean_df"]
    return st.session_state["raw_df"]
