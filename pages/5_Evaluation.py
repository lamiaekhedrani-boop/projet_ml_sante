"""Page 5 : Évaluation, comparaison, seuil de décision, importance et sauvegarde joblib."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluation import (
    apply_decision_threshold,
    compute_binary_metrics,
    compute_impurity_importance_df,
    compute_multiclass_metrics,
    compute_permutation_importance_df,
    get_roc_pr_data,
    save_model_bundle_to_disk,
    serialize_model_bundle,
)
from src.ui_utils import require_dataset

st.title("5. Évaluation et comparaison des modèles")

if not require_dataset():
    st.stop()

split_data = st.session_state.get("split_data")
trained_models = st.session_state.get("trained_models", {})

if split_data is None or not trained_models:
    st.warning("Aucun modèle entraîné. Rendez-vous d'abord sur la page **4. Modélisation**.")
    st.stop()

X_train, X_test = split_data["X_train"], split_data["X_test"]
y_train, y_test = split_data["y_train"], split_data["y_test"]
is_binary = split_data.get("is_binary", True)
classes = split_data.get("classes", [])
cv_results = st.session_state.get("cv_results", {})

st.subheader("5.1 – 5.2 Tableau comparatif global (Jeu de test & Validation croisée)")

comparison_rows = []
detailed_metrics = {}
probas_by_model = {}

for name, pipe in trained_models.items():
    y_pred = pipe.predict(X_test)
    y_proba_all = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
    cv_info = cv_results.get(name, {})
    cv_str = f"{cv_info['mean']:.4f} ± {cv_info['std']:.4f}" if cv_info else "—"

    if is_binary:
        y_proba_pos = y_proba_all[:, 1] if y_proba_all is not None else None
        probas_by_model[name] = y_proba_pos
        m = compute_binary_metrics(np.asarray(y_test), np.asarray(y_pred), y_proba_pos)
        detailed_metrics[name] = m
        comparison_rows.append(
            {
                "Modèle": name,
                "Exactitude": round(m["Exactitude"], 4),
                "Précision": round(m["Précision"], 4),
                "Rappel": round(m["Rappel (Sensibilité)"], 4),
                "Spécificité": round(m["Spécificité"], 4),
                "F1": round(m["F1"], 4),
                "AUC-ROC": round(m["AUC-ROC"], 4) if not np.isnan(m["AUC-ROC"]) else None,
                "AUC-PR": round(m["AUC-PR"], 4) if not np.isnan(m["AUC-PR"]) else None,
                "CV 5 plis": cv_str,
            }
        )
    else:
        probas_by_model[name] = y_proba_all
        m = compute_multiclass_metrics(np.asarray(y_test), np.asarray(y_pred), y_proba_all, labels=classes)
        detailed_metrics[name] = m
        comparison_rows.append(
            {
                "Modèle": name,
                "Exactitude": round(m["Exactitude"], 4),
                "Précision (macro)": round(m["Précision (macro)"], 4),
                "Rappel (macro)": round(m["Rappel (macro)"], 4),
                "F1 (macro)": round(m["F1 (macro)"], 4),
                "AUC-ROC (OvR)": round(m["AUC-ROC (OvR macro)"], 4)
                if not np.isnan(m["AUC-ROC (OvR macro)"])
                else None,
                "CV 5 plis": cv_str,
            }
        )

comp_df = pd.DataFrame(comparison_rows)
st.dataframe(comp_df, use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("Analyse détaillée d'un modèle")

model_names = list(trained_models.keys())
default_idx = (
    model_names.index(st.session_state["selected_model_name"])
    if st.session_state.get("selected_model_name") in model_names
    else 0
)
chosen_model_name = st.selectbox("Sélectionner le modèle à inspecter et retenir", options=model_names, index=default_idx)
chosen_pipe = trained_models[chosen_model_name]
m_info = detailed_metrics[chosen_model_name]

if is_binary:
    st.subheader("5.3 Seuil de décision (classification binaire)")
    y_proba_pos = probas_by_model[chosen_model_name]
    threshold = st.slider(
        "Seuil appliqué à la probabilité estimée de la classe positive",
        min_value=0.05,
        max_value=0.95,
        value=float(st.session_state.get("decision_threshold", 0.50)),
        step=0.05,
    )
    st.session_state["decision_threshold"] = threshold

    if y_proba_pos is not None:
        y_pred_thr = apply_decision_threshold(y_proba_pos, threshold)
        m_thr = compute_binary_metrics(np.asarray(y_test), y_pred_thr, y_proba_pos)
    else:
        m_thr = m_info

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Exactitude", f"{m_thr['Exactitude']:.3f}")
    k2.metric("Précision", f"{m_thr['Précision']:.3f}")
    k3.metric("Rappel (Sens.)", f"{m_thr['Rappel (Sensibilité)']:.3f}")
    k4.metric("Spécificité", f"{m_thr['Spécificité']:.3f}")
    k5.metric("F1-score", f"{m_thr['F1']:.3f}")

    c_cm, c_roc, c_pr = st.columns(3)
    with c_cm:
        fig_cm, ax_cm = plt.subplots(figsize=(4, 3.6))
        cm = m_thr["confusion_matrix"]
        ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Prédit 0", "Prédit 1"])
        ax_cm.set_yticklabels(["Réel 0", "Réel 1"])
        for i in range(2):
            for j in range(2):
                ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
        ax_cm.set_title(f"Matrice de confusion\n(seuil = {threshold:.2f})")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with c_roc:
        fig_r, ax_r = plt.subplots(figsize=(4, 3.6))
        for name, proba in probas_by_model.items():
            if proba is not None:
                data = get_roc_pr_data(np.asarray(y_test), proba)
                lw = 2.5 if name == chosen_model_name else 1.2
                ax_r.plot(data["fpr"], data["tpr"], lw=lw, label=f"{name} ({data['auc_roc']:.2f})")
        ax_r.plot([0, 1], [0, 1], "k--", lw=1)
        ax_r.set_xlabel("Taux faux positifs (1 - spécificité)")
        ax_r.set_ylabel("Taux vrais positifs (rappel)")
        ax_r.set_title("Courbes ROC")
        ax_r.legend(fontsize=7, loc="lower right")
        ax_r.grid(alpha=0.25)
        st.pyplot(fig_r)
        plt.close(fig_r)

    with c_pr:
        fig_p, ax_p = plt.subplots(figsize=(4, 3.6))
        for name, proba in probas_by_model.items():
            if proba is not None:
                data = get_roc_pr_data(np.asarray(y_test), proba)
                lw = 2.5 if name == chosen_model_name else 1.2
                ax_p.plot(data["recall"], data["precision"], lw=lw, label=f"{name} ({data['auc_pr']:.2f})")
        ax_p.set_xlabel("Rappel")
        ax_p.set_ylabel("Précision")
        ax_p.set_title("Courbes Précision-Rappel")
        ax_p.legend(fontsize=7, loc="lower left")
        ax_p.grid(alpha=0.25)
        st.pyplot(fig_p)
        plt.close(fig_p)
else:
    c_cm, c_tbl = st.columns([1, 1.3])
    with c_cm:
        fig_cm, ax_cm = plt.subplots(figsize=(4.8, 4.2))
        cm = m_info["confusion_matrix"]
        ax_cm.imshow(cm, cmap="Blues")
        lbls = [str(l) for l in m_info["labels"]]
        ax_cm.set_xticks(range(len(lbls)))
        ax_cm.set_yticks(range(len(lbls)))
        ax_cm.set_xticklabels(lbls, rotation=25)
        ax_cm.set_yticklabels(lbls)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11, fontweight="bold")
        ax_cm.set_xlabel("Prédit")
        ax_cm.set_ylabel("Réel")
        ax_cm.set_title("Matrice de confusion multiclasse")
        st.pyplot(fig_cm)
        plt.close(fig_cm)
    with c_tbl:
        st.markdown("**Métriques par classe**")
        st.dataframe(m_info["per_class_df"], use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("5.4 Importance des variables")
scoring_imp = "f1" if is_binary else "f1_macro"

c_imp1, c_imp2 = st.columns(2)
with c_imp1:
    st.markdown("**Importance par permutation (sur le jeu de test)**")
    try:
        perm_df = compute_permutation_importance_df(chosen_pipe, X_test, y_test, scoring=scoring_imp, n_repeats=10)
        fig_pi, ax_pi = plt.subplots(figsize=(5.5, 4))
        top_perm = perm_df.head(12).iloc[::-1]
        ax_pi.barh(top_perm["Variable"], top_perm["Importance moyenne"], xerr=top_perm["Écart-type"])
        ax_pi.set_xlabel(f"Baisse moyenne de {scoring_imp}")
        ax_pi.set_title(f"Permutation — {chosen_model_name}")
        ax_pi.grid(axis="x", alpha=0.25)
        st.pyplot(fig_pi)
        plt.close(fig_pi)
    except Exception as exc:
        st.error(f"Impossible de calculer l'importance par permutation : {exc}")

with c_imp2:
    st.markdown("**Importance fondée sur l'impureté (modèles à base d'arbres)**")
    imp_df = compute_impurity_importance_df(chosen_pipe)
    if imp_df is None:
        st.info("Ce modèle ne fournit pas d'importance d'impureté native (ex. MLP).")
    else:
        fig_ii, ax_ii = plt.subplots(figsize=(5.5, 4))
        top_imp = imp_df.head(12).iloc[::-1]
        ax_ii.barh(top_imp["Variable (transformée)"], top_imp["Importance (impureté)"])
        ax_ii.set_xlabel("Importance relative")
        ax_ii.set_title(f"Impureté — {chosen_model_name}")
        ax_ii.grid(axis="x", alpha=0.25)
        st.pyplot(fig_ii)
        plt.close(fig_ii)

st.markdown("---")
st.subheader("5.5 Choisir, enregistrer (`joblib.dump`) et télécharger le modèle final")

feature_metadata = {}
for col in X_train.columns:
    if pd.api.types.is_numeric_dtype(X_train[col]) and not pd.api.types.is_bool_dtype(X_train[col]):
        s = X_train[col].dropna()
        feature_metadata[col] = {
            "type": "numeric",
            "min": float(s.min()),
            "max": float(s.max()),
            "median": float(s.median()),
            "is_int": bool(pd.api.types.is_integer_dtype(X_train[col])),
        }
    else:
        vals = sorted([str(v) for v in X_train[col].dropna().unique()])
        feature_metadata[col] = {
            "type": "categorical",
            "options": vals if vals else ["inconnu"],
        }

bundle = {
    "pipeline": chosen_pipe,
    "model_name": chosen_model_name,
    "dataset_name": st.session_state.get("dataset_name"),
    "target_col": st.session_state.get("target_col"),
    "positive_label": st.session_state.get("positive_label"),
    "is_binary": is_binary,
    "classes": [str(c) for c in classes],
    "feature_names": list(X_train.columns),
    "feature_metadata": feature_metadata,
    "threshold": float(st.session_state.get("decision_threshold", 0.50)),
}

model_bytes = serialize_model_bundle(bundle)
safe_filename = f"modele_{chosen_model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib"

col_save1, col_save2 = st.columns(2)
with col_save1:
    if st.button("Enregistrer ce modèle dans `models/` et l'activer pour la prédiction", type="primary"):
        save_path = Path(__file__).resolve().parent.parent / "models" / safe_filename
        save_model_bundle_to_disk(bundle, save_path)
        st.session_state["selected_model_name"] = chosen_model_name
        st.session_state["active_bundle"] = bundle
        st.success(f"Modèle enregistré dans `models/{safe_filename}` et activé pour la page **6. Prédiction**.")
with col_save2:
    st.download_button(
        label=f"Télécharger `{safe_filename}`",
        data=model_bytes,
        file_name=safe_filename,
        mime="application/octet-stream",
    )
