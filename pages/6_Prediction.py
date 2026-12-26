"""Page 6 : Prédiction unitaire (formulaire patient) et prédiction par lot (CSV)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluation import load_model_bundle

st.title("6. Prédiction pour de nouveaux patients")

st.subheader("6.1 Source du modèle")
model_source = st.radio(
    "Modèle à utiliser",
    options=["Utiliser le modèle retenu dans la session", "Charger un fichier modèle (.joblib)"],
    horizontal=True,
)

bundle = None
if model_source == "Utiliser le modèle retenu dans la session":
    bundle = st.session_state.get("active_bundle")
    if bundle is None:
        st.warning(
            "Aucun modèle final n'est encore enregistré dans la session. "
            "Allez sur la page **5. Évaluation** pour enregistrer un modèle, "
            "ou chargez un fichier `.joblib` ci-dessus."
        )
        st.stop()
else:
    uploaded_model = st.file_uploader("Charger un modèle (.joblib)", type=["joblib", "pkl"])
    if uploaded_model is not None:
        try:
            loaded = load_model_bundle(uploaded_model.getvalue())
            if not isinstance(loaded, dict) or "pipeline" not in loaded or "feature_names" not in loaded:
                st.error(
                    "Le fichier `.joblib` chargé ne correspond pas au format attendu (bundle Pipeline + métadonnées)."
                )
                st.stop()
            bundle = loaded
            st.success(f"Modèle chargé : **{bundle.get('model_name', 'inconnu')}**")
        except Exception as exc:
            st.error(f"Impossible de charger le fichier `.joblib` : {exc}")
            st.stop()
    else:
        st.info("Chargez un fichier `.joblib` exporté depuis la page **5. Évaluation**.")
        st.stop()

pipeline = bundle["pipeline"]
feature_names = bundle["feature_names"]
feature_metadata = bundle.get("feature_metadata", {})
is_binary = bundle.get("is_binary", True)
classes = bundle.get("classes", ["0", "1"])
threshold = float(bundle.get("threshold", 0.50))

st.caption(
    f"Modèle actif : **{bundle.get('model_name', 'N/A')}** | "
    f"Jeu d'origine : `{bundle.get('dataset_name', 'N/A')}` | "
    f"Cible : `{bundle.get('target_col', 'N/A')}`"
    + (f" | Seuil de décision : **{threshold:.2f}**" if is_binary else "")
)

st.markdown("---")
st.subheader("6.2 – 6.3 Prédire pour un nouveau patient")

with st.form("single_patient_form"):
    cols = st.columns(3)
    patient_input = {}
    for idx, feat in enumerate(feature_names):
        meta = feature_metadata.get(feat, {"type": "numeric", "min": 0.0, "max": 100.0, "median": 0.0, "is_int": False})
        with cols[idx % 3]:
            if meta.get("type") == "numeric":
                min_v = float(meta["min"])
                max_v = float(meta["max"])
                med_v = float(meta["median"])
                if max_v <= min_v:
                    max_v = min_v + 1.0
                if meta.get("is_int", False):
                    patient_input[feat] = st.number_input(
                        feat,
                        min_value=int(np.floor(min_v)),
                        max_value=int(np.ceil(max_v)),
                        value=int(np.clip(round(med_v), np.floor(min_v), np.ceil(max_v))),
                        step=1,
                    )
                else:
                    patient_input[feat] = st.number_input(
                        feat,
                        min_value=min_v,
                        max_value=max_v,
                        value=float(np.clip(med_v, min_v, max_v)),
                        format="%.3f",
                    )
            else:
                options = meta.get("options", ["inconnu"])
                patient_input[feat] = st.selectbox(feat, options=options, index=0)
    submitted = st.form_submit_button("Prédire", type="primary")

if submitted:
    if any(v is None or (isinstance(v, str) and v.strip() == "") for v in patient_input.values()):
        st.error("Un ou plusieurs champs sont vides. Veuillez renseigner toutes les caractéristiques.")
    else:
        try:
            row_df = pd.DataFrame([patient_input], columns=feature_names)
            if is_binary and hasattr(pipeline, "predict_proba"):
                proba_pos = float(pipeline.predict_proba(row_df)[0, 1])
                is_pos = proba_pos >= threshold
                if is_pos:
                    st.markdown(
                        f"""
                        <div style="background-color:#fdecea;border-left:8px solid #d93025;padding:18px;border-radius:8px;margin-top:10px;">
                            <h2 style="color:#b3261e;margin:0;">🔴 POSITIF</h2>
                            <p style="font-size:18px;margin:6px 0 0 0;">
                                Probabilité estimée de la classe positive : <strong>{proba_pos:.2%}</strong>
                                (seuil = {threshold:.2f})
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div style="background-color:#e6f4ea;border-left:8px solid #1e8e3e;padding:18px;border-radius:8px;margin-top:10px;">
                            <h2 style="color:#137333;margin:0;">🟢 NÉGATIF</h2>
                            <p style="font-size:18px;margin:6px 0 0 0;">
                                Probabilité estimée de la classe positive : <strong>{proba_pos:.2%}</strong>
                                (seuil = {threshold:.2f})
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                pred_cls = pipeline.predict(row_df)[0]
                st.success(f"Classe prédite : **{pred_cls}**")
                if hasattr(pipeline, "predict_proba"):
                    probs = pipeline.predict_proba(row_df)[0]
                    model_classes = [str(c) for c in pipeline.classes_]
                    fig_prob, ax_prob = plt.subplots(figsize=(6, 3))
                    ax_prob.bar(model_classes, probs, color="#1a73e8")
                    ax_prob.set_ylim(0, 1)
                    ax_prob.set_ylabel("Probabilité estimée")
                    ax_prob.set_title("Distribution des probabilités par classe")
                    ax_prob.grid(axis="y", alpha=0.25)
                    st.pyplot(fig_prob)
                    plt.close(fig_prob)
        except Exception as exc:
            st.error(f"Erreur lors de la prédiction : {exc}")

st.markdown("---")
st.subheader("6.4 Prédiction par lot (fichier CSV sans la cible)")
st.caption(
    f"Colonnes attendues ({len(feature_names)}) : `{', '.join(feature_names)}`"
)

batch_file = st.file_uploader("Glisser un fichier CSV de nouveaux patients", type=["csv"], key="batch_csv")
if batch_file is not None:
    try:
        batch_df = pd.read_csv(batch_file)
    except Exception as exc:
        st.error(f"Fichier illisible : {exc}")
        st.stop()

    missing_cols = [c for c in feature_names if c not in batch_df.columns]
    if missing_cols:
        st.error(
            "Colonnes attendues absentes dans le fichier CSV : "
            + ", ".join(f"`{c}`" for c in missing_cols)
        )
    else:
        try:
            X_batch = batch_df[feature_names].copy()
            result_df = batch_df.copy()
            if is_binary and hasattr(pipeline, "predict_proba"):
                probas = pipeline.predict_proba(X_batch)[:, 1]
                preds = np.where(probas >= threshold, "POSITIF", "NÉGATIF")
                result_df["prédiction"] = preds
                result_df["probabilité"] = np.round(probas, 4)
            else:
                preds = pipeline.predict(X_batch)
                result_df["prédiction"] = preds
                if hasattr(pipeline, "predict_proba"):
                    result_df["probabilité"] = np.round(pipeline.predict_proba(X_batch).max(axis=1), 4)

            st.success(f"Prédictions calculées pour {len(result_df)} patients.")
            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                label="Télécharger les prédictions (CSV)",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="predictions_nouveaux_patients.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Erreur pendant la prédiction par lot : {exc}")
