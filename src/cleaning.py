
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Chaque mot-clé est cherché (en minuscules) dans le nom des colonnes.
IMPOSSIBLE_ZERO_KEYWORDS = [
    "age",
    "pressure",
    "bp",
    "trestbps",
    "chol",
    "bmi",
    "imc",
    "glucose",
    "platelets",
    "creatinine",
    "sodium",
    "ejection_fraction",
    "heart_rate",
    "thalach",
]

IMPOSSIBLE_NEGATIVE_KEYWORDS = [
    "age",
    "pressure",
    "bp",
    "chol",
    "bmi",
    "imc",
    "glucose",
    "platelets",
    "creatinine",
    "phosphokinase",
    "cpk",
    "time",
    "sodium",
    "ejection_fraction",
]


def quality_diagnostic(df: pd.DataFrame, target_col: str | None = None) -> Dict[str, object]:
    """Calcule un diagnostic qualité complet sur le DataFrame."""
    n_rows = len(df)

    # 1. Valeurs manquantes
    missing_rows = []
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            missing_rows.append(
                {
                    "Colonne": col,
                    "Manquants (n)": n_miss,
                    "Manquants (%)": round(100.0 * n_miss / n_rows, 2) if n_rows > 0 else 0.0,
                }
            )
    missing_df = pd.DataFrame(missing_rows)

    # 2. Doublons
    n_duplicates = int(df.duplicated().sum())

    # 3. Valeurs aberrantes selon la règle IQR : [Q1 - 1.5*IQR ; Q3 + 1.5*IQR]
    outlier_rows = []
    numeric_cols = [
        c for c in df.columns
        if c != target_col and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    for col in numeric_cols:
        series = df[col].dropna()
        if series.nunique() <= 2:
            # Les variables binaires (0/1) n'ont pas de notion utile d'outlier IQR
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out = int(((series < lower) | (series > upper)).sum())
        if n_out > 0:
            outlier_rows.append(
                {
                    "Colonne": col,
                    "Q1": round(q1, 3),
                    "Q3": round(q3, 3),
                    "Borne inf.": round(lower, 3),
                    "Borne sup.": round(upper, 3),
                    "Outliers (n)": n_out,
                    "Outliers (%)": round(100.0 * n_out / len(series), 2),
                }
            )
    outliers_df = pd.DataFrame(outlier_rows)

    # 4. Valeurs impossibles (zéro ou négatif sur des grandeurs cliniques positives)
    impossible_rows = []
    for col in numeric_cols:
        col_low = col.lower()
        series = df[col].dropna()
        n_neg = int((series < 0).sum()) if any(k in col_low for k in IMPOSSIBLE_NEGATIVE_KEYWORDS) else 0
        n_zero = int((series == 0).sum()) if any(k in col_low for k in IMPOSSIBLE_ZERO_KEYWORDS) else 0
        if n_neg > 0 or n_zero > 0:
            impossible_rows.append(
                {
                    "Colonne": col,
                    "Valeurs négatives (n)": n_neg,
                    "Valeurs nulles (n)": n_zero,
                }
            )
    impossible_df = pd.DataFrame(impossible_rows)

    # 5. Incohérences de format (espaces parasites, tabulations, casse mixte sur texte)
    format_rows = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        s = df[col].dropna().astype(str)
        n_ws = int((s != s.str.strip()).sum())
        n_tabs = int(s.str.contains(r"\t|\r|\n", regex=True).sum())
        unique_raw = s.nunique()
        unique_norm = s.str.strip().str.lower().nunique()
        case_diff = unique_raw - unique_norm
        if n_ws > 0 or n_tabs > 0 or case_diff > 0:
            format_rows.append(
                {
                    "Colonne": col,
                    "Espaces début/fin (n)": n_ws,
                    "Tabulations/sauts ligne (n)": n_tabs,
                    "Variantes de casse/espaces": int(max(case_diff, 0)),
                }
            )
    format_df = pd.DataFrame(format_rows)

    return {
        "n_rows": n_rows,
        "n_cols": df.shape[1],
        "missing_df": missing_df,
        "n_duplicates": n_duplicates,
        "outliers_df": outliers_df,
        "impossible_df": impossible_df,
        "format_df": format_df,
    }


def apply_leak_free_cleaning(
    df: pd.DataFrame,
    drop_cols: List[str] | None = None,
    drop_duplicates: bool = True,
    strip_text: bool = True,
    cast_to_category: List[str] | None = None,
    cast_to_numeric: List[str] | None = None,
) -> pd.DataFrame:
    """Applique uniquement les opérations déterministes (sans apprentissage de paramètres)."""
    cleaned = df.copy()

    if drop_cols:
        existing = [c for c in drop_cols if c in cleaned.columns]
        cleaned = cleaned.drop(columns=existing)

    if strip_text:
        for col in cleaned.select_dtypes(include=["object"]).columns:
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = (
                cleaned.loc[mask, col]
                .astype(str)
                .str.replace(r"[\t\r\n]+", " ", regex=True)
                .str.strip()
            )

    if cast_to_numeric:
        for col in cast_to_numeric:
            if col in cleaned.columns:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if cast_to_category:
        for col in cast_to_category:
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].astype("object")

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    return cleaned


def preview_transformed_dataframe(
    df: pd.DataFrame,
    target_col: str,
    imputation_num: str = "median",
    imputation_cat: str = "most_frequent",
    scale_numeric: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Construit un aperçu visuel du jeu après imputation/encodage/normalisation.

    Important : cet aperçu sert uniquement à la visualisation et au téléchargement
    d'un CSV nettoyé sur la page 3. Lors de la modélisation (page 4), le vrai
    prétraitement est ajusté **exclusivement** sur `X_train` via un `Pipeline`.
    """
    work = df.copy()
    feature_cols = [c for c in work.columns if c != target_col]
    num_cols = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c])
    ]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    for col in num_cols:
        if work[col].isna().any():
            fill_val = work[col].median() if imputation_num == "median" else work[col].mean()
            work[col] = work[col].fillna(fill_val)
        if scale_numeric:
            std = work[col].std(ddof=0)
            if std and std > 0:
                work[col] = (work[col] - work[col].mean()) / std

    for col in cat_cols:
        if work[col].isna().any():
            mode = work[col].mode(dropna=True)
            fill_val = mode.iloc[0] if len(mode) > 0 else "inconnu"
            work[col] = work[col].fillna(fill_val)

    if cat_cols:
        work = pd.get_dummies(work, columns=cat_cols, dtype=int)

    return work, num_cols, cat_cols
