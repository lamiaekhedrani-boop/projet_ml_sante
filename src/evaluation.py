"""Évaluation des modèles, courbes ROC/PR, seuil de décision, importance et sauvegarde joblib."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Calcule l'ensemble des métriques de classification binaire."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    metrics: Dict[str, Any] = {
        "Exactitude": float(accuracy_score(y_true, y_pred)),
        "Précision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Rappel (Sensibilité)": float(recall_score(y_true, y_pred, zero_division=0)),
        "Spécificité": specificity,
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }

    if y_proba is not None:
        try:
            metrics["AUC-ROC"] = float(roc_auc_score(y_true, y_proba))
        except ValueError:
            metrics["AUC-ROC"] = float("nan")
        try:
            metrics["AUC-PR"] = float(average_precision_score(y_true, y_proba))
        except ValueError:
            metrics["AUC-PR"] = float("nan")
    else:
        metrics["AUC-ROC"] = float("nan")
        metrics["AUC-PR"] = float("nan")

    return metrics


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    labels: List[Any] | None = None,
) -> Dict[str, Any]:
    """Calcule les métriques multiclasse : matrice complète, macro, par classe et AUC OvR."""
    if labels is None:
        labels = sorted(list(set(y_true) | set(y_pred)), key=lambda v: str(v))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = []
    for idx, cls in enumerate(labels):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class.append(
            {
                "Classe": str(cls),
                "Précision": round(float(prec), 4),
                "Rappel (Sensibilité)": round(float(rec), 4),
                "Spécificité": round(float(spec), 4),
                "F1": round(float(f1), 4),
                "Support": int(cm[idx, :].sum()),
            }
        )

    auc_ovr = float("nan")
    if y_proba is not None and len(labels) >= 2:
        try:
            y_bin = label_binarize(y_true, classes=labels)
            auc_ovr = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
        except ValueError:
            auc_ovr = float("nan")

    return {
        "Exactitude": float(accuracy_score(y_true, y_pred)),
        "Précision (macro)": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Rappel (macro)": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1 (macro)": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "AUC-ROC (OvR macro)": auc_ovr,
        "confusion_matrix": cm,
        "labels": labels,
        "per_class_df": pd.DataFrame(per_class),
    }


def apply_decision_threshold(y_proba: np.ndarray, threshold: float) -> np.ndarray:
    """Convertit des probabilités de classe positive en prédictions 0/1 selon un seuil."""
    return (y_proba >= threshold).astype(int)


def get_roc_pr_data(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    """Calcule les courbes ROC et précision-rappel."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc_roc": float(roc_auc_score(y_true, y_proba)),
        "precision": precision,
        "recall": recall,
        "auc_pr": float(average_precision_score(y_true, y_proba)),
    }


def compute_permutation_importance_df(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scoring: str = "f1",
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Calcule l'importance par permutation sur les variables originales (jeu de test)."""
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    df = pd.DataFrame(
        {
            "Variable": X_test.columns,
            "Importance moyenne": result.importances_mean,
            "Écart-type": result.importances_std,
        }
    ).sort_values("Importance moyenne", ascending=False)
    return df.reset_index(drop=True)


def compute_impurity_importance_df(pipeline) -> pd.DataFrame | None:
    """Extrait l'importance fondée sur l'impureté si le modèle la fournit (arbres / ensembles)."""
    estimator = pipeline.named_steps.get("model")
    preprocessor = pipeline.named_steps.get("preprocessor")
    if estimator is None or not hasattr(estimator, "feature_importances_"):
        return None
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"f_{i}" for i in range(len(estimator.feature_importances_))]
    df = pd.DataFrame(
        {
            "Variable (transformée)": [str(n).replace("num__", "").replace("cat__", "") for n in feature_names],
            "Importance (impureté)": estimator.feature_importances_,
        }
    ).sort_values("Importance (impureté)", ascending=False)
    return df.reset_index(drop=True)


def serialize_model_bundle(bundle: Dict[str, Any]) -> bytes:
    """Sérialise le modèle complet (Pipeline + métadonnées) en mémoire via joblib."""
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()


def save_model_bundle_to_disk(bundle: Dict[str, Any], path: str | Path) -> Path:
    """Enregistre le bundle modèle (Pipeline + métadonnées) dans `models/`."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target_path)
    return target_path


def load_model_bundle(file_obj_or_bytes) -> Dict[str, Any]:
    """Charge un modèle enregistré avec joblib (accepte bytes ou objet fichier)."""
    if isinstance(file_obj_or_bytes, (bytes, bytearray)):
        return joblib.load(io.BytesIO(file_obj_or_bytes))
    return joblib.load(file_obj_or_bytes)
