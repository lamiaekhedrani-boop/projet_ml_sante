"""Chargement, cache et inspection initiale des fichiers CSV."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

DEFAULT_NA_VALUES = ["?", "N/A", "n/a", "NA", "na", "null", "NULL", "None", "", " "]


@st.cache_data(show_spinner=False)
def load_csv_bytes(
    file_bytes: bytes,
    sep: str = ",",
    na_values: Tuple[str, ...] = tuple(DEFAULT_NA_VALUES),
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Charge un CSV depuis des octets mis en cache par Streamlit.

    Justification : passer des `bytes` immuables permet à `@st.cache_data` de
    ne pas relire le fichier à chaque interaction utilisateur.
    """
    buffer = io.BytesIO(file_bytes)
    df = pd.read_csv(
        buffer,
        sep=sep,
        na_values=list(na_values),
        keep_default_na=True,
        encoding=encoding,
    )
    return df


@st.cache_data(show_spinner=False)
def load_csv_path(
    file_path: str,
    sep: str = ",",
    na_values: Tuple[str, ...] = tuple(DEFAULT_NA_VALUES),
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Charge un CSV local depuis le dossier `data/` avec mise en cache."""
    path = Path(file_path)
    return pd.read_csv(
        path,
        sep=sep,
        na_values=list(na_values),
        keep_default_na=True,
        encoding=encoding,
    )


def infer_column_types(df: pd.DataFrame, target_col: str | None = None) -> Tuple[List[str], List[str]]:
    """Distingue les variables numériques et catégorielles.

    Heuristique d'ingénierie :
    - `object`, `category`, `bool` -> catégorielles ;
    - numériques à très faible cardinalité (<= 2 valeurs uniques) -> signalées
      comme binaires/numériques mais l'utilisateur peut les convertir en page 3.
    """
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []

    for col in df.columns:
        if col == target_col:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def build_variable_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Construit un tableau récapitulatif des types et valeurs manquantes."""
    rows = []
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        pct_missing = 100.0 * n_missing / len(df) if len(df) > 0 else 0.0
        n_unique = int(df[col].nunique(dropna=True))
        kind = (
            "Numérique"
            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
            else "Catégorielle"
        )
        rows.append(
            {
                "Colonne": col,
                "Type pandas": str(df[col].dtype),
                "Type détecté": kind,
                "Valeurs uniques": n_unique,
                "Manquants (n)": n_missing,
                "Manquants (%)": round(pct_missing, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_class_distribution(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Calcule effectifs et pourcentages de chaque classe de la variable cible."""
    counts = df[target_col].value_counts(dropna=False)
    total = int(counts.sum())
    dist = pd.DataFrame(
        {
            "Classe": [str(c) for c in counts.index],
            "Effectif": counts.values.astype(int),
            "Pourcentage (%)": np.round(100.0 * counts.values / total, 2) if total > 0 else 0.0,
        }
    )
    return dist


def parse_na_tokens(raw_text: str) -> Tuple[str, ...]:
    """Transforme une chaîne séparée par des virgules en tuple de codes de valeurs manquantes."""
    tokens = [tok.strip() for tok in raw_text.split(",") if tok.strip() != ""]
    merged = list(dict.fromkeys(tokens + ["", " "]))
    return tuple(merged)
