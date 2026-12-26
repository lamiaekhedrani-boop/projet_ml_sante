"""Page 3 : Diagnostic qualité, nettoyage et prétraitement sans fuite de données."""

from __future__ import annotations

import streamlit as st

from src.cleaning import (
    apply_leak_free_cleaning,
    preview_transformed_dataframe,
    quality_diagnostic,
)
from src.ui_utils import require_dataset

st.title("3. Nettoyage et prétraitement")

if not require_dataset():
    st.stop()

raw_df = st.session_state["raw_df"]
target_col = st.session_state["target_col"]


st.subheader("3.1 Diagnostic qualité (sur le jeu brut)")
diag = quality_diagnostic(raw_df, target_col=target_col)

d1, d2, d3, d4 = st.columns(4)
d1.metric("Colonnes avec manquants", len(diag["missing_df"]))
d2.metric("Doublons détectés", diag["n_duplicates"])
d3.metric("Colonnes avec outliers (IQR)", len(diag["outliers_df"]))
d4.metric("Alertes valeurs impossibles", len(diag["impossible_df"]))

with st.expander("Valeurs manquantes par colonne", expanded=not diag["missing_df"].empty):
    if diag["missing_df"].empty:
        st.success("Aucune valeur manquante détectée.")
    else:
        st.dataframe(diag["missing_df"], use_container_width=True, hide_index=True)

with st.expander("Valeurs aberrantes (règle IQR : [Q1 − 1,5 EIQ ; Q3 + 1,5 EIQ])", expanded=False):
    if diag["outliers_df"].empty:
        st.success("Aucun outlier IQR détecté (hors variables binaires).")
    else:
        st.dataframe(diag["outliers_df"], use_container_width=True, hide_index=True)
        st.caption(
            "Note médicale : en santé, une valeur extrême (ex. créatinine très élevée) peut correspondre "
            "à un cas clinique sévère réel. On évite donc de la supprimer automatiquement."
        )

with st.expander("Valeurs impossibles et incohérences de format", expanded=False):
    if diag["impossible_df"].empty:
        st.success("Aucune valeur physiologiquement impossible détectée par les heuristiques.")
    else:
        st.dataframe(diag["impossible_df"], use_container_width=True, hide_index=True)
    if diag["format_df"].empty:
        st.success("Aucune incohérence de format texte détectée.")
    else:
        st.dataframe(diag["format_df"], use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("3.2 Traitements avant découpage (déterministes, sans fuite)")

candidate_drop_cols = [c for c in raw_df.columns if c != target_col]
default_drop = [c for c in ["time", "id", "ID", "patient_id"] if c in candidate_drop_cols]
if st.session_state.get("dropped_cols"):
    default_drop = [c for c in st.session_state["dropped_cols"] if c in candidate_drop_cols]

drop_cols = st.multiselect(
    "Colonnes à supprimer (identifiant, variable de fuite comme `time`, colonne presque vide)",
    options=candidate_drop_cols,
    default=default_drop,
)
if "time" in candidate_drop_cols and "time" not in drop_cols:
    st.warning(
        "La colonne `time` semble être une durée de suivi (fuite d'information typique dans *Heart Failure*). "
        "Pensez à la supprimer avant la modélisation."
    )

c_opt1, c_opt2 = st.columns(2)
with c_opt1:
    drop_dups = st.checkbox("Supprimer les doublons exacts", value=True)
with c_opt2:
    strip_text = st.checkbox("Nettoyer les espaces et tabulations parasites (colonnes texte)", value=True)

c_cast1, c_cast2 = st.columns(2)
remaining_cols = [c for c in candidate_drop_cols if c not in drop_cols]
with c_cast1:
    cast_to_cat = st.multiselect(
        "Convertir en variable catégorielle (ex. variable codée par entiers)",
        options=remaining_cols,
        default=[],
    )
with c_cast2:
    cast_to_num = st.multiselect(
        "Forcer en variable numérique (`errors='coerce'`)",
        options=[c for c in remaining_cols if c not in cast_to_cat],
        default=[],
    )

st.markdown("---")
st.subheader("3.3 Paramètres du Pipeline (ajustés sur `X_train` uniquement)")
p1, p2, p3 = st.columns(3)
with p1:
    imputation_num = st.selectbox(
        "Imputation numérique",
        options=["median", "mean"],
        index=0 if st.session_state.get("imputation_num", "median") == "median" else 1,
        help="La médiane est préférable en présence de distributions asymétriques ou d'outliers.",
    )
with p2:
    imputation_cat = st.selectbox(
        "Imputation catégorielle",
        options=["most_frequent"],
        index=0,
    )
with p3:
    scale_numeric = st.checkbox(
        "Normaliser les variables numériques (StandardScaler)",
        value=st.session_state.get("scale_numeric", True),
        help="Indispensable pour le MLP ; sans effet sur les arbres, forêts et boosting.",
    )

if st.button("Appliquer le nettoyage et enregistrer la configuration du Pipeline", type="primary"):
    cleaned_df = apply_leak_free_cleaning(
        raw_df,
        drop_cols=drop_cols,
        drop_duplicates=drop_dups,
        strip_text=strip_text,
        cast_to_category=cast_to_cat,
        cast_to_numeric=cast_to_num,
    )
    st.session_state["clean_df"] = cleaned_df
    st.session_state["dropped_cols"] = drop_cols
    st.session_state["imputation_num"] = imputation_num
    st.session_state["imputation_cat"] = imputation_cat
    st.session_state["scale_numeric"] = scale_numeric
    # On réinitialise les résultats d'entraînement pour éviter d'évaluer des modèles obsolètes
    st.session_state["split_data"] = None
    st.session_state["trained_models"] = {}
    st.session_state["cv_results"] = {}
    st.session_state["gridsearch_results"] = {}
    st.session_state["imbalance_comparison"] = None
    st.success(
        f"Nettoyage appliqué : {raw_df.shape[0]} → {cleaned_df.shape[0]} lignes, "
        f"{raw_df.shape[1]} → {cleaned_df.shape[1]} colonnes."
    )

clean_df = st.session_state.get("clean_df")
if clean_df is not None:
    st.markdown("---")
    st.subheader("Comparaison avant / après nettoyage")
    b_col, a_col = st.columns(2)
    with b_col:
        st.caption(f"Avant ({raw_df.shape[0]} × {raw_df.shape[1]})")
        st.dataframe(raw_df.head(5), use_container_width=True)
    with a_col:
        st.caption(f"Après opérations sans fuite ({clean_df.shape[0]} × {clean_df.shape[1]})")
        st.dataframe(clean_df.head(5), use_container_width=True)

    preview_df, _, _ = preview_transformed_dataframe(
        clean_df,
        target_col=target_col,
        imputation_num=st.session_state["imputation_num"],
        imputation_cat=st.session_state["imputation_cat"],
        scale_numeric=st.session_state["scale_numeric"],
    )
    with st.expander("Aperçu après imputation, encodage one-hot et normalisation", expanded=False):
        st.dataframe(preview_df.head(8), use_container_width=True)

    csv_clean = clean_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Télécharger le jeu nettoyé (sans fuite, avant split)",
        data=csv_clean,
        file_name="dataset_nettoye.csv",
        mime="text/csv",
    )
