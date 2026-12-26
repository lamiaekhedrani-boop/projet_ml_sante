"""Générateur reproductible d'un jeu de données simulé au format UCI Heart Failure.""" 

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_heart_failure_sample(n_samples: int = 299, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(60.8, 11.9, n_samples), 40, 95).round(0)
    anaemia = rng.binomial(1, 0.43, n_samples)
    creatinine_phosphokinase = np.clip(rng.lognormal(5.8, 1.0, n_samples), 23, 7861).round(0).astype(int)
    diabetes = rng.binomial(1, 0.42, n_samples)
    ejection_fraction = np.clip(rng.normal(38.1, 11.8, n_samples), 14, 80).round(0).astype(int)
    high_blood_pressure = rng.binomial(1, 0.35, n_samples)
    platelets = np.clip(rng.normal(263358, 97804, n_samples), 25100, 850000).round(2)
    serum_creatinine = np.clip(rng.lognormal(0.22, 0.55, n_samples), 0.5, 9.4).round(2)
    serum_sodium = np.clip(rng.normal(136.6, 4.4, n_samples), 113, 148).round(0).astype(int)
    sex = rng.binomial(1, 0.65, n_samples)
    smoking = rng.binomial(1, 0.32, n_samples)

    # Probabilité latente réaliste : âge élevé, fraction d'éjection basse, créatinine haute -> risque accru
    logit = (
        -1.25
        + 0.045 * (age - 60)
        - 0.075 * (ejection_fraction - 38)
        + 1.05 * (serum_creatinine - 1.3)
        - 0.06 * (serum_sodium - 137)
        + 0.35 * high_blood_pressure
        + 0.25 * anaemia
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    death_event = (rng.random(n_samples) < prob).astype(int)

    # Variable de fuite d'information volontairement incluse pour illustrer la page 3 (Nettoyage) :
    # chez les patients décédés, la durée de suivi `time` est artificiellement beaucoup plus courte.
    time = np.where(
        death_event == 1,
        np.clip(rng.normal(70, 50, n_samples), 4, 241),
        np.clip(rng.normal(158, 65, n_samples), 12, 285),
    ).round(0).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "anaemia": anaemia,
            "creatinine_phosphokinase": creatinine_phosphokinase,
            "diabetes": diabetes,
            "ejection_fraction": ejection_fraction,
            "high_blood_pressure": high_blood_pressure,
            "platelets": platelets,
            "serum_creatinine": serum_creatinine,
            "serum_sodium": serum_sodium,
            "sex": sex,
            "smoking": smoking,
            "time": time,
            "DEATH_EVENT": death_event,
        }
    )

    # Ajout volontaire de quelques doublons (2) pour que le diagnostic qualité (page 3) les détecte.
    df = pd.concat([df, df.iloc[[3, 17]]], ignore_index=True)
    return df


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    full_df = generate_heart_failure_sample(n_samples=299, seed=42)
    full_path = data_dir / "heart_failure_sample.csv"
    full_df.to_csv(full_path, index=False)

    # Fichier d'exemple sans cible ni variable de fuite `time` pour la prédiction par lot (Page 6)
    batch_df = full_df.drop(columns=["DEATH_EVENT", "time"]).sample(n=8, random_state=7).reset_index(drop=True)
    batch_path = data_dir / "nouveaux_patients_exemple.csv"
    batch_df.to_csv(batch_path, index=False)

    print(f"Généré : {full_path} ({full_df.shape})")
    print(f"Généré : {batch_path} ({batch_df.shape})")
    print(f"Taux de positifs (DEATH_EVENT=1) : {full_df['DEATH_EVENT'].mean():.1%}")
