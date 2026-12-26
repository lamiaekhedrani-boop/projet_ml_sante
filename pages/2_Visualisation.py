"""Page 2 : Exploration et visualisation des données par classe."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import infer_column_types
from src.ui_utils import get_working_dataframe, require_dataset

st.title("2. Exploration et visualisation")

if not require_dataset():
    st.stop()

df = get_working_dataframe().copy()
target_col = st.session_state["target_col"]
df["_classe_affichage"] = df[target_col].astype(str)

num_cols, cat_cols = infer_column_types(df.drop(columns=["_classe_affichage"]), target_col=target_col)

# On propose aussi les variables numériques binaires (0/1) comme option catégorielle pour la visualisation
low_card_num = [c for c in num_cols if df[c].nunique(dropna=True) <= 5]
cat_display_candidates = list(dict.fromkeys(cat_cols + low_card_num))

tab1, tab2, tab3 = st.tabs(
    ["Variables numériques", "Variables catégorielles", "Relations & corrélations"]
)

with tab1:
    st.subheader("Histogramme et boîte à moustaches par classe")
    if not num_cols:
        st.info("Aucune variable numérique disponible.")
    else:
        selected_num = st.selectbox("Variable numérique à explorer", options=num_cols, key="vis_num")
        classes = sorted(df["_classe_affichage"].dropna().unique())
        plot_df = df[[selected_num, "_classe_affichage"]].dropna()

        col_hist, col_box = st.columns(2)
        with col_hist:
            fig_h, ax_h = plt.subplots(figsize=(6, 4))
            for cls in classes:
                vals = plot_df.loc[plot_df["_classe_affichage"] == cls, selected_num]
                ax_h.hist(vals, bins=20, alpha=0.55, label=f"Classe {cls}", edgecolor="white")
            ax_h.set_title(f"Distribution de {selected_num} par classe")
            ax_h.set_xlabel(selected_num)
            ax_h.set_ylabel("Effectif")
            ax_h.legend()
            ax_h.grid(axis="y", alpha=0.25)
            st.pyplot(fig_h)
            plt.close(fig_h)

        with col_box:
            fig_b, ax_b = plt.subplots(figsize=(6, 4))
            groups = [plot_df.loc[plot_df["_classe_affichage"] == cls, selected_num].values for cls in classes]
            ax_b.boxplot(groups, tick_labels=[f"Classe {c}" for c in classes], patch_artist=True)
            ax_b.set_title(f"Boîte à moustaches : {selected_num}")
            ax_b.set_ylabel(selected_num)
            ax_b.grid(axis="y", alpha=0.25)
            st.pyplot(fig_b)
            plt.close(fig_b)

        st.caption(
            "Interprétation : si les médianes et les distributions se séparent nettement entre classes, "
            "la variable possède un fort pouvoir discriminant."
        )

with tab2:
    st.subheader("Diagramme en barres des effectifs par modalité et par classe")
    if not cat_display_candidates:
        st.info("Aucune variable catégorielle (ou numérique à faible cardinalité) détectée.")
    else:
        selected_cat = st.selectbox(
            "Variable catégorielle (ou binaire codée en entier)",
            options=cat_display_candidates,
            key="vis_cat",
        )
        ct = pd.crosstab(df[selected_cat].fillna("Manquant").astype(str), df["_classe_affichage"])
        fig_c, ax_c = plt.subplots(figsize=(7, 4))
        ct.plot(kind="bar", ax=ax_c, edgecolor="white")
        ax_c.set_title(f"Effectifs de {selected_cat} selon {target_col}")
        ax_c.set_xlabel(selected_cat)
        ax_c.set_ylabel("Effectif")
        ax_c.legend(title=target_col)
        ax_c.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=25, ha="right")
        st.pyplot(fig_c)
        plt.close(fig_c)

        st.dataframe(ct, use_container_width=True)

with tab3:
    st.subheader("Matrice de corrélation (carte de chaleur)")
    numeric_all = [c for c in df.columns if c != "_classe_affichage" and pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_all) < 2:
        st.info("Pas assez de variables numériques pour calculer une matrice de corrélation.")
    else:
        corr = df[numeric_all].corr(numeric_only=True)
        fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
        im = ax_corr.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax_corr.set_xticks(range(len(corr.columns)))
        ax_corr.set_yticks(range(len(corr.columns)))
        ax_corr.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
        ax_corr.set_yticklabels(corr.columns, fontsize=8)
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                ax_corr.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
        fig_corr.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
        ax_corr.set_title("Corrélations de Pearson entre variables numériques")
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    st.subheader("Nuage de points coloré selon la classe")
    if len(num_cols) < 2:
        st.info("Au moins 2 variables numériques sont nécessaires pour le nuage de points.")
    else:
        c_x, c_y = st.columns(2)
        with c_x:
            x_var = st.selectbox("Axe X", options=num_cols, index=0, key="scatter_x")
        with c_y:
            y_var = st.selectbox("Axe Y", options=num_cols, index=min(1, len(num_cols) - 1), key="scatter_y")

        classes = sorted(df["_classe_affichage"].dropna().unique())
        sc_df = df[[x_var, y_var, "_classe_affichage"]].dropna()
        fig_s, ax_s = plt.subplots(figsize=(7, 4.5))
        for cls in classes:
            sub = sc_df[sc_df["_classe_affichage"] == cls]
            ax_s.scatter(sub[x_var], sub[y_var], alpha=0.7, label=f"Classe {cls}", edgecolors="none")
        ax_s.set_xlabel(x_var)
        ax_s.set_ylabel(y_var)
        ax_s.set_title(f"{y_var} vs {x_var} (coloré par {target_col})")
        ax_s.legend()
        ax_s.grid(alpha=0.25)
        st.pyplot(fig_s)
        plt.close(fig_s)
