"""Modélisation supervisée : découpage, Pipeline sans fuite, 5 modèles et GridSearchCV."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GridSearchCV,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

MODEL_NAMES = [
    "Arbre de décision",
    "Forêt aléatoire",
    "AdaBoost",
    "Gradient Boosting",
    "MLP (Perceptron multicouche)",
]


def prepare_features_target(
    df: pd.DataFrame,
    target_col: str,
    positive_label: Any = None,
    group_col: str | None = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series | None, bool, List[Any]]:
    """Prépare X, y (binarisé en 0/1 si binaire avec classe positive explicite) et groupes."""
    work = df.dropna(subset=[target_col]).copy()
    groups = work[group_col].copy() if group_col and group_col in work.columns else None

    drop_cols = [target_col]
    if group_col and group_col in work.columns:
        drop_cols.append(group_col)

    X = work.drop(columns=drop_cols)
    y_raw = work[target_col]
    unique_classes = list(pd.unique(y_raw))
    is_binary = len(unique_classes) == 2

    if is_binary and positive_label is not None:
        y = (y_raw.astype(str) == str(positive_label)).astype(int)
        classes = [0, 1]
    else:
        y = y_raw.copy()
        classes = sorted(unique_classes, key=lambda v: str(v))

    return X, y, groups, is_binary, classes


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
    groups: pd.Series | None = None,
) -> Dict[str, Any]:
    """Découpe train/test stratifié ou par groupe (si plusieurs lignes par patient)."""
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
        g_train, g_test = groups.iloc[train_idx].copy(), groups.iloc[test_idx].copy()
        strategy = "GroupShuffleSplit (par patient)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        g_train, g_test = None, None
        strategy = "Stratifié (train_test_split)"

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "g_train": g_train,
        "g_test": g_test,
        "strategy": strategy,
        "test_size": test_size,
        "random_state": random_state,
    }


def build_preprocessor(
    X: pd.DataFrame,
    imputation_num: str = "median",
    imputation_cat: str = "most_frequent",
    scale_numeric: bool = True,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Construit un ColumnTransformer ajusté uniquement sur X_train (zéro fuite)."""
    num_cols = [
        c for c in X.columns
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])
    ]
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_steps = [("imputer", SimpleImputer(strategy=imputation_num))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipeline = Pipeline(steps=num_steps)

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=imputation_cat)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipeline, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipeline, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, num_cols, cat_cols


def build_estimator(model_name: str, params: Dict[str, Any], random_state: int = RANDOM_STATE):
    """Instancie l'estimateur scikit-learn correspondant au nom choisi."""
    if model_name == "Arbre de décision":
        return DecisionTreeClassifier(
            max_depth=params.get("max_depth", None),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight=params.get("class_weight", None),
            random_state=random_state,
        )
    if model_name == "Forêt aléatoire":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_features=params.get("max_features", "sqrt"),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight=params.get("class_weight", None),
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "AdaBoost":
        return AdaBoostClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.5),
            random_state=random_state,
        )
    if model_name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 3),
            random_state=random_state,
        )
    if model_name == "MLP (Perceptron multicouche)":
        return MLPClassifier(
            hidden_layer_sizes=params.get("hidden_layer_sizes", (64, 32)),
            activation=params.get("activation", "relu"),
            learning_rate_init=params.get("learning_rate_init", 0.001),
            alpha=params.get("alpha", 0.0001),
            max_iter=params.get("max_iter", 500),
            early_stopping=params.get("early_stopping", False),
            random_state=random_state,
        )
    raise ValueError(f"Modèle inconnu : {model_name}")


def build_pipeline(
    X_train: pd.DataFrame,
    model_name: str,
    params: Dict[str, Any],
    imputation_num: str = "median",
    imputation_cat: str = "most_frequent",
    scale_numeric: bool = True,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Assemble le prétraitement et le modèle dans un unique Pipeline scikit-learn."""
    # Pour le MLP, la normalisation est indispensable : on la force si l'utilisateur l'a décochée.
    effective_scale = True if model_name == "MLP (Perceptron multicouche)" else scale_numeric
    preprocessor, _, _ = build_preprocessor(
        X_train,
        imputation_num=imputation_num,
        imputation_cat=imputation_cat,
        scale_numeric=effective_scale,
    )
    estimator = build_estimator(model_name, params, random_state=random_state)
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def get_cv_splitter(groups: pd.Series | None = None, n_splits: int = 5, random_state: int = RANDOM_STATE):
    """Retourne le découpeur de validation croisée stratifiée (ou par groupe si besoin)."""
    if groups is not None:
        return StratifiedGroupKFold(n_splits=n_splits)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def evaluate_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scoring: str = "f1",
    groups: pd.Series | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> Dict[str, float]:
    """Calcule la validation croisée stratifiée 5 plis sur le jeu d'apprentissage."""
    cv = get_cv_splitter(groups=groups, n_splits=n_splits, random_state=random_state)
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        groups=groups,
        n_jobs=-1,
    )
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "scoring": scoring,
    }


def get_default_param_grid(model_name: str) -> Dict[str, List[Any]]:
    """Grilles d'hyperparamètres compactes et pertinentes pour GridSearchCV."""
    if model_name == "Arbre de décision":
        return {
            "model__max_depth": [2, 3, 5, 8, None],
            "model__min_samples_leaf": [1, 3, 5, 10],
        }
    if model_name == "Forêt aléatoire":
        return {
            "model__n_estimators": [100, 200],
            "model__max_features": ["sqrt", "log2"],
            "model__min_samples_leaf": [1, 3, 5],
        }
    if model_name == "AdaBoost":
        return {
            "model__n_estimators": [50, 100, 200],
            "model__learning_rate": [0.05, 0.1, 0.5, 1.0],
        }
    if model_name == "Gradient Boosting":
        return {
            "model__n_estimators": [50, 100, 150],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [2, 3],
        }
    if model_name == "MLP (Perceptron multicouche)":
        return {
            "model__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "model__activation": ["relu", "tanh"],
            "model__alpha": [0.0001, 0.001, 0.01],
        }
    raise ValueError(f"Modèle inconnu : {model_name}")


def run_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    imputation_num: str = "median",
    imputation_cat: str = "most_frequent",
    scale_numeric: bool = True,
    scoring: str = "f1",
    groups: pd.Series | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> Tuple[GridSearchCV, Dict[str, List[Any]]]:
    """Exécute GridSearchCV avec validation croisée stratifiée 5 plis sur X_train uniquement."""
    base_pipe = build_pipeline(
        X_train,
        model_name=model_name,
        params={},
        imputation_num=imputation_num,
        imputation_cat=imputation_cat,
        scale_numeric=scale_numeric,
        random_state=random_state,
    )
    param_grid = get_default_param_grid(model_name)
    cv = get_cv_splitter(groups=groups, n_splits=n_splits, random_state=random_state)

    grid = GridSearchCV(
        estimator=base_pipe,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    grid.fit(X_train, y_train, groups=groups)
    return grid, param_grid


def compare_class_weight_balanced(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    imputation_num: str = "median",
    imputation_cat: str = "most_frequent",
    scale_numeric: bool = True,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compare standard vs class_weight='balanced' pour Arbre et Forêt aléatoire (exigence 4.6)."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    rows = []
    for model_name in ["Arbre de décision", "Forêt aléatoire"]:
        for cw_label, cw_val in [("Standard (None)", None), ("Pondéré ('balanced')", "balanced")]:
            pipe = build_pipeline(
                X_train,
                model_name=model_name,
                params={"class_weight": cw_val},
                imputation_num=imputation_num,
                imputation_cat=imputation_cat,
                scale_numeric=scale_numeric,
                random_state=random_state,
            )
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            rows.append(
                {
                    "Modèle": model_name,
                    "Pondération": cw_label,
                    "Rappel (classe positive)": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                    "Précision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                    "F1-score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                }
            )
    return pd.DataFrame(rows)
