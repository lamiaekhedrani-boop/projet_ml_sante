"""Page 4 : Découpage, entraînement des 5 modèles, GridSearchCV, diagnostic et classes déséquilibrées."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.modeling import (
    MODEL_NAMES,
    RANDOM_STATE,
    build_pipeline,
    compare_class_weight_balanced,
    evaluate_cv,
    prepare_features_target,
    run_grid_search,
    split_dataset,
)
from src.ui_utils import get_working_dataframe, require_dataset

st.title("4. Modélisation et réglage des hyperparamètres")

if not require_dataset():
    st.stop()

df = get_working_dataframe()
target_col = st.session_state["target_col"]
positive_label = st.session_state.get("positive_label")
imputation_num = st.session_state.get("imputation_num", "median")
imputation_cat = st.session_state.get("imputation_cat", "most_frequent")
scale_numeric = st.session_state.get("scale_numeric", True)

st.subheader("4.1 Découpage apprentissage / test")
c1, c2, c3 = st.columns(3)
with c1:
    test_size_pct = st.slider("Proportion du jeu de test (%)", min_value=10, max_value=40, value=20, step=5)
with c2:
    group_candidates = ["Aucune (découpage stratifié)"] + [c for c in df.columns if c != target_col]
    group_choice = st.selectbox(
        "Colonne patient pour GroupShuffleSplit (si plusieurs lignes par personne)",
        options=group_candidates,
        index=0,
    )
    group_col = None if group_choice.startswith("Aucune") else group_choice
with c3:
    seed = st.number_input("random_state (reproductibilité)", value=RANDOM_STATE, step=1)

if st.button("Découper les données (Train / Test)", type="primary"):
    try:
        X, y, groups, is_binary, classes = prepare_features_target(
            df,
            target_col=target_col,
            positive_label=positive_label,
            group_col=group_col,
        )
        split_data = split_dataset(
            X, y, test_size=test_size_pct / 100.0, random_state=int(seed), groups=groups
        )
        split_data["is_binary"] = is_binary
        split_data["classes"] = classes
        split_data["feature_names"] = list(X.columns)
        st.session_state["split_data"] = split_data
        st.session_state["group_col"] = group_col
        st.session_state["is_binary"] = is_binary
        st.session_state["classes"] = classes
        st.session_state["trained_models"] = {}
        st.session_state["cv_results"] = {}
        st.session_state["gridsearch_results"] = {}
        st.session_state["imbalance_comparison"] = None
        st.success(
            f"Découpage effectué ({split_data['strategy']}) : "
            f"{len(split_data['X_train'])} train / {len(split_data['X_test'])} test."
        )
    except Exception as exc:
        st.error(f"Erreur lors du découpage : {exc}")

split_data = st.session_state.get("split_data")
if split_data is None:
    st.info("Cliquez sur **Découper les données (Train / Test)** pour démarrer la modélisation.")
    st.stop()

X_train, X_test = split_data["X_train"], split_data["X_test"]
y_train, y_test = split_data["y_train"], split_data["y_test"]
g_train = split_data.get("g_train")
is_binary = split_data.get("is_binary", True)
scoring_metric = "f1" if is_binary else "f1_macro"

st.caption(
    f"Split actif : **{split_data['strategy']}** | "
    f"Train : {len(X_train)} lignes | Test : {len(X_test)} lignes | "
    f"Variables explicatives : {X_train.shape[1]} | Métrique CV : `{scoring_metric}`"
)

st.markdown("---")
st.subheader("4.2 – 4.3 Entraînement manuel des 5 modèles")

selected_model = st.selectbox("Choisir un algorithme", options=MODEL_NAMES)

params = {}
if selected_model == "Arbre de décision":
    w1, w2, w3 = st.columns(3)
    with w1:
        use_max_depth = st.checkbox("Limiter max_depth", value=True)
        params["max_depth"] = st.slider("Profondeur maximale", 1, 20, 4) if use_max_depth else None
    with w2:
        params["min_samples_leaf"] = st.slider("Effectif minimal par feuille", 1, 25, 3)
    with w3:
        cw = st.selectbox("class_weight", options=["None", "balanced"])
        params["class_weight"] = None if cw == "None" else "balanced"

elif selected_model == "Forêt aléatoire":
    w1, w2, w3 = st.columns(3)
    with w1:
        params["n_estimators"] = st.slider("Nombre d'arbres", 50, 500, 200, step=50)
    with w2:
        params["max_features"] = st.selectbox("Variables tirées à chaque nœud", ["sqrt", "log2", None])
    with w3:
        cw = st.selectbox("class_weight", options=["None", "balanced"])
        params["class_weight"] = None if cw == "None" else "balanced"

elif selected_model == "AdaBoost":
    w1, w2 = st.columns(2)
    with w1:
        params["n_estimators"] = st.slider("Nombre d'itérations", 20, 300, 100, step=20)
    with w2:
        params["learning_rate"] = st.slider("Taux d'apprentissage", 0.01, 2.0, 0.5, step=0.05)

elif selected_model == "Gradient Boosting":
    w1, w2, w3 = st.columns(3)
    with w1:
        params["n_estimators"] = st.slider("Nombre d'itérations", 20, 300, 100, step=20)
    with w2:
        params["learning_rate"] = st.slider("Taux d'apprentissage", 0.01, 0.5, 0.1, step=0.01)
    with w3:
        params["max_depth"] = st.slider("Profondeur des arbres", 1, 8, 3)

elif selected_model == "MLP (Perceptron multicouche)":
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        n_layers = st.selectbox("Nombre de couches cachées", [1, 2], index=1)
        n_neurons = st.slider("Neurones par couche", 8, 128, 64, step=8)
        params["hidden_layer_sizes"] = (n_neurons,) if n_layers == 1 else (n_neurons, max(8, n_neurons // 2))
    with w2:
        params["activation"] = st.selectbox("Fonction d'activation", ["relu", "tanh", "logistic"])
    with w3:
        params["learning_rate_init"] = st.select_slider(
            "Taux d'apprentissage", options=[0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.001
        )
    with w4:
        params["alpha"] = st.select_slider(
            "Régularisation L2 (alpha)", options=[0.00001, 0.0001, 0.001, 0.01, 0.1], value=0.0001
        )
    st.caption("Rappel : `StandardScaler` est automatiquement activé pour le MLP.")

b1, b2 = st.columns(2)
with b1:
    if st.button(f"Entraîner : {selected_model}", type="primary"):
        with st.spinner(f"Entraînement de {selected_model} en cours..."):
            pipe = build_pipeline(
                X_train,
                model_name=selected_model,
                params=params,
                imputation_num=imputation_num,
                imputation_cat=imputation_cat,
                scale_numeric=scale_numeric,
                random_state=int(seed),
            )
            pipe.fit(X_train, y_train)
            cv_res = evaluate_cv(
                pipe,
                X_train,
                y_train,
                scoring=scoring_metric,
                groups=g_train,
                n_splits=5,
                random_state=int(seed),
            )
            st.session_state["trained_models"][selected_model] = pipe
            st.session_state["cv_results"][selected_model] = cv_res
            st.session_state["selected_model_name"] = selected_model
            st.success(f"{selected_model} entraîné avec succès.")

with b2:
    if st.button("Entraîner les 5 modèles (configuration par défaut)"):
        with st.spinner("Entraînement et validation croisée 5 plis des 5 modèles..."):
            for name in MODEL_NAMES:
                pipe = build_pipeline(
                    X_train,
                    model_name=name,
                    params={},
                    imputation_num=imputation_num,
                    imputation_cat=imputation_cat,
                    scale_numeric=scale_numeric,
                    random_state=int(seed),
                )
                pipe.fit(X_train, y_train)
                cv_res = evaluate_cv(
                    pipe,
                    X_train,
                    y_train,
                    scoring=scoring_metric,
                    groups=g_train,
                    n_splits=5,
                    random_state=int(seed),
                )
                st.session_state["trained_models"][name] = pipe
                st.session_state["cv_results"][name] = cv_res
            st.session_state["selected_model_name"] = MODEL_NAMES[1]
            st.success("Les 5 modèles ont été entraînés et validés.")

st.markdown("---")
st.subheader("4.4 Réglage automatique par recherche sur grille (GridSearchCV — 5 plis)")
st.caption("Le jeu de test n'est **jamais** utilisé pendant le réglage des hyperparamètres.")

gs_model = st.selectbox("Modèle à optimiser via GridSearchCV", options=MODEL_NAMES, key="gs_model")
if st.button(f"Lancer GridSearchCV sur {gs_model}"):
    with st.spinner(f"Recherche sur grille en cours pour {gs_model}..."):
        grid, param_grid = run_grid_search(
            X_train,
            y_train,
            model_name=gs_model,
            imputation_num=imputation_num,
            imputation_cat=imputation_cat,
            scale_numeric=scale_numeric,
            scoring=scoring_metric,
            groups=g_train,
            n_splits=5,
            random_state=int(seed),
        )
        best_idx = grid.best_index_
        best_std = float(grid.cv_results_["std_test_score"][best_idx])
        st.session_state["gridsearch_results"][gs_model] = {
            "param_grid": param_grid,
            "best_params": grid.best_params_,
            "best_score": float(grid.best_score_),
            "best_std": best_std,
        }
        st.session_state["trained_models"][gs_model] = grid.best_estimator_
        st.session_state["cv_results"][gs_model] = {
            "mean": float(grid.best_score_),
            "std": best_std,
            "scoring": scoring_metric,
        }
        st.success(f"Meilleur modèle {gs_model} mis à jour dans la session.")

if st.session_state.get("gridsearch_results"):
    for m_name, gs_info in st.session_state["gridsearch_results"].items():
        with st.expander(f"Résultats GridSearchCV — {m_name}", expanded=True):
            st.write("**Grille explorée :**", gs_info["param_grid"])
            st.write("**Meilleurs hyperparamètres :**", gs_info["best_params"])
            st.write(
                f"**Score CV ({scoring_metric}) :** {gs_info['best_score']:.4f} ± {gs_info['best_std']:.4f}"
            )

st.markdown("---")
st.subheader("4.5 Diagnostic sur-apprentissage / sous-apprentissage (Train vs Test)")

trained_models = st.session_state.get("trained_models", {})
if not trained_models:
    st.info("Entraînez au moins un modèle pour afficher le diagnostic.")
else:
    diag_rows = []
    for name, pipe in trained_models.items():
        train_acc = float(pipe.score(X_train, y_train))
        test_acc = float(pipe.score(X_test, y_test))
        gap = train_acc - test_acc
        if gap > 0.12:
            statut = "Sur-apprentissage probable"
        elif train_acc < 0.70 and test_acc < 0.70:
            statut = "Sous-apprentissage probable"
        else:
            statut = "Compromis équilibré"
        cv_info = st.session_state.get("cv_results", {}).get(name, {})
        diag_rows.append(
            {
                "Modèle": name,
                "Score Train (acc.)": round(train_acc, 4),
                "Score Test (acc.)": round(test_acc, 4),
                "Écart Train−Test": round(gap, 4),
                f"CV 5 plis ({cv_info.get('scoring', scoring_metric)})": (
                    f"{cv_info['mean']:.4f} ± {cv_info['std']:.4f}" if cv_info else "—"
                ),
                "Diagnostic": statut,
            }
        )
    st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("4.6 Classes déséquilibrées : impact de `class_weight='balanced'`")
if not is_binary:
    st.info("La comparaison standard vs pondéré sur le rappel de la classe positive est prévue en classification binaire.")
else:
    if st.button("Comparer standard vs class_weight='balanced' (Arbre & Forêt aléatoire)"):
        with st.spinner("Comparaison en cours..."):
            comp_df = compare_class_weight_balanced(
                X_train,
                y_train,
                X_test,
                y_test,
                imputation_num=imputation_num,
                imputation_cat=imputation_cat,
                scale_numeric=scale_numeric,
                random_state=int(seed),
            )
            st.session_state["imbalance_comparison"] = comp_df

    comp_df = st.session_state.get("imbalance_comparison")
    if comp_df is not None:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.caption(
            "En santé, on privilégie souvent un **rappel élevé** sur la classe positive afin de limiter "
            "les faux négatifs (patients à risque non détectés)."
        )
