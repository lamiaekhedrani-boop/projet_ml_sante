
"""Page 1 : Chargement des données, aperçu et sélection de la variable cible."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.data_loader import (
    build_variable_summary,
    compute_class_distribution,
    infer_column_types,
    load_csv_bytes,
    load_csv_path,
    parse_na_tokens,
)


st.title("1. Chargement et inspection des données")

st.markdown("Chargez un fichier CSV de santé ou utilisez le jeu d'exemple fourni dans `data/`.")

source_mode = st.radio(
    "Source des données",
    options=["Importer un fichier CSV", "Utiliser le jeu d'exemple (Heart Failure simulé)"],
    horizontal=True,
)

col_sep, col_na, col_enc = st.columns([1, 2, 1])

with col_sep:
    sep_label = st.selectbox(
        "Séparateur CSV",
        options=[", (virgule)", "; (point-virgule)", "\\t (tabulation)"]
    )
    sep_map = {
        ", (virgule)": ",",
        "; (point-virgule)": ";",
        "\\t (tabulation)": "\t"
    }
    sep = sep_map[sep_label]

with col_na:
    na_text = st.text_input(
        "Codes de valeurs manquantes (séparés par des virgules)",
        value="?, N/A, NA, null, None",
    )
    na_tokens = parse_na_tokens(na_text)

with col_enc:
    encoding = st.selectbox(
        "Encodage",
        options=["utf-8", "latin-1", "cp1252"],
        index=0
    )

loaded_df = None
loaded_name = None

if source_mode == "Importer un fichier CSV":
    uploaded = st.file_uploader("Choisir un fichier CSV", type=["csv"])

    if uploaded is not None:
        try:
            file_bytes = uploaded.getvalue()
            loaded_df = load_csv_bytes(
                file_bytes,
                sep=sep,
                na_values=na_tokens,
                encoding=encoding
            )
            loaded_name = uploaded.name

        except Exception as exc:
            st.error(
                f"Impossible de lire le fichier CSV : {exc}. "
                "Vérifiez le séparateur et l'encodage."
            )

else:
    sample_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "heart_failure_sample.csv"
    )

    if sample_path.exists():
        if st.button(
            "Charger le jeu d'exemple Heart Failure (simulé)",
            type="primary"
        ):
            try:
                loaded_df = load_csv_path(
                    str(sample_path),
                    sep=",",
                    na_values=na_tokens,
                    encoding="utf-8"
                )

                loaded_name = "heart_failure_sample.csv (simulé)"

                st.session_state["dataset_name"] = loaded_name
                st.session_state["raw_df"] = loaded_df
                st.session_state["clean_df"] = None
                st.session_state["split_data"] = None
                st.session_state["trained_models"] = {}
                st.session_state["cv_results"] = {}
                st.session_state["gridsearch_results"] = {}
                st.session_state["imbalance_comparison"] = None

                if "DEATH_EVENT" in loaded_df.columns:
                    st.session_state["target_col"] = "DEATH_EVENT"
                    st.session_state["positive_label"] = "1"

                st.success(
                    f"Jeu d'exemple chargé : "
                    f"{loaded_df.shape[0]} lignes × {loaded_df.shape[1]} colonnes."
                )

            except Exception as exc:
                st.error(f"Erreur lors du chargement de l'exemple : {exc}")

    else:
        st.warning(
            "Fichier d'exemple introuvable dans `data/`. "
            "Exécutez `python src/generate_sample_data.py`."
        )


if loaded_df is not None and source_mode == "Importer un fichier CSV":
    if (
        st.session_state.get("dataset_name") != loaded_name
        or st.session_state.get("raw_df") is None
    ):
        st.session_state["raw_df"] = loaded_df
        st.session_state["dataset_name"] = loaded_name
        st.session_state["clean_df"] = None
        st.session_state["split_data"] = None
        st.session_state["trained_models"] = {}
        st.session_state["cv_results"] = {}
        st.session_state["gridsearch_results"] = {}
        st.session_state["imbalance_comparison"] = None
        st.session_state["target_col"] = None
        st.session_state["positive_label"] = None


df = st.session_state.get("raw_df")

if df is None:
    st.stop()

if df.empty or df.shape[1] < 2:
    st.error(
        "Le fichier chargé est vide ou contient moins de 2 colonnes. "
        "Vérifiez le séparateur choisi."
    )
    st.stop()


st.markdown("---")
st.subheader("Dimensions et aperçu")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Lignes", df.shape[0])
m2.metric("Colonnes", df.shape[1])
m3.metric("Valeurs manquantes", int(df.isna().sum().sum()))
m4.metric("Doublons exacts", int(df.duplicated().sum()))

st.dataframe(df.head(10), use_container_width=True)


st.subheader("Types des variables et valeurs manquantes")

summary_df = build_variable_summary(df)

st.dataframe(
    summary_df,
    use_container_width=True,
    hide_index=True
)

num_cols, cat_cols = infer_column_types(
    df,
    target_col=st.session_state.get("target_col")
)

st.session_state["numeric_features"] = num_cols
st.session_state["categorical_features"] = cat_cols


with st.expander(
    "Résumé statistique (variables numériques et catégorielles)",
    expanded=False
):
    st.markdown("**Variables numériques**")

    num_df = df.select_dtypes(include="number")

    if not num_df.empty:
        st.dataframe(
            num_df.describe().T.round(3),
            use_container_width=True
        )
    else:
        st.write("Aucune variable numérique.")

    cat_df = df.select_dtypes(exclude="number")

    if not cat_df.empty:
        st.markdown("**Variables catégorielles**")
        st.dataframe(
            cat_df.describe().T,
            use_container_width=True
        )


st.markdown("---")
st.subheader("Variable cible et répartition des classes")

cols_list = list(df.columns)

default_target_idx = (
    cols_list.index(st.session_state["target_col"])
    if st.session_state.get("target_col") in cols_list
    else len(cols_list) - 1
)

target_col = st.selectbox(
    "Choisir la variable cible",
    options=cols_list,
    index=default_target_idx
)

st.session_state["target_col"] = target_col

unique_vals = [
    str(v) for v in df[target_col].dropna().unique()
]

unique_vals_sorted = sorted(unique_vals)

is_binary = len(unique_vals_sorted) == 2

st.session_state["is_binary"] = is_binary
st.session_state["classes"] = unique_vals_sorted

if is_binary:
    default_pos_idx = (
        unique_vals_sorted.index(
            str(st.session_state["positive_label"])
        )
        if str(st.session_state.get("positive_label")) in unique_vals_sorted
        else len(unique_vals_sorted) - 1
    )

    positive_label = st.selectbox(
        "Classe positive (classification binaire)",
        options=unique_vals_sorted,
        index=default_pos_idx,
        help="Par exemple `1` pour un décès, une maladie ou un AVC.",
    )

    st.session_state["positive_label"] = positive_label

else:
    st.session_state["positive_label"] = None

    st.info(
        f"Problème **multiclasse** détecté "
        f"({len(unique_vals_sorted)} classes)."
    )


dist_df = compute_class_distribution(df, target_col)

c_table, c_chart = st.columns([1, 1.5])

with c_table:
    st.dataframe(
        dist_df,
        use_container_width=True,
        hide_index=True
    )

    if is_binary:
        min_pct = float(dist_df["Pourcentage (%)"].min())

        if min_pct < 35.0:
            st.warning(
                f"Classes déséquilibrées détectées "
                f"(classe minoritaire : {min_pct:.1f} %). "
                "L'application activera les recommandations adaptées "
                "(découpage stratifié, F1/rappel, courbe précision-rappel "
                "et pondération `class_weight='balanced'`)."
            )

with c_chart:
    st.bar_chart(
        dist_df.set_index("Classe")["Effectif"]
    )
