from pathlib import Path
import random

import pandas as pd
from sklearn.model_selection import train_test_split

from .predict import _predict_with_artifact, load_model_artifact


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "clean_dataset.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
SYMPTOM_LEVELS = (2, 3, 4)


def evaluate_partial() -> list[dict[str, float | int]]:
    dataset = pd.read_csv(DATA_PATH)
    if "disease" not in dataset.columns:
        raise ValueError("Le jeu préparé doit contenir une colonne 'disease'.")

    artifact = load_model_artifact()
    ordered_symptoms = artifact["symptoms"]
    missing_columns = set(ordered_symptoms) - set(dataset.columns)
    if missing_columns:
        raise ValueError(
            "Le jeu préparé ne contient pas toutes les colonnes du modèle : "
            + ", ".join(sorted(missing_columns))
        )

    features = dataset.loc[:, ordered_symptoms]
    target = dataset["disease"]
    _, X_test, _, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    eligible = X_test.sum(axis=1) >= max(SYMPTOM_LEVELS)
    X_test = X_test.loc[eligible]
    y_test = y_test.loc[eligible]
    if X_test.empty:
        raise ValueError("Aucun patient test n'a au moins 4 symptômes.")

    random_generator = random.Random(RANDOM_STATE)
    correct_top1 = {level: 0 for level in SYMPTOM_LEVELS}
    correct_top3 = {level: 0 for level in SYMPTOM_LEVELS}

    for row_index, (_, row) in enumerate(X_test.iterrows()):
        present_symptoms = [
            symptom for symptom in ordered_symptoms if row[symptom] == 1
        ]
        random_generator.shuffle(present_symptoms)
        true_disease = y_test.iloc[row_index]

        for level in SYMPTOM_LEVELS:
            ranked = _predict_with_artifact(
                present_symptoms[:level],
                artifact,
                warn_if_fewer_than_three=False,
            )
            if ranked[0][0] == true_disease:
                correct_top1[level] += 1
            if true_disease in {disease for disease, _ in ranked[:3]}:
                correct_top3[level] += 1

    sample_count = len(X_test)
    results = [
        {
            "symptoms": level,
            "patients": sample_count,
            "top1_accuracy": correct_top1[level] / sample_count,
            "top3_accuracy": correct_top3[level] / sample_count,
        }
        for level in SYMPTOM_LEVELS
    ]

    print(
        f"Cohorte commune : {sample_count}/{len(y_test) + int((~eligible).sum())} "
        f"patients test (au moins {max(SYMPTOM_LEVELS)} symptômes; "
        f"{int((~eligible).sum())} exclus)."
    )
    print("\nÉvaluation sur les symptômes partiels :")
    print(f"{'Symptômes gardés':>18} {'Patients':>10} {'Top 1':>10} {'Top 3':>10}")
    for result in results:
        print(
            f"{result['symptoms']:>18} {result['patients']:>10} "
            f"{result['top1_accuracy']:>9.1%} "
            f"{result['top3_accuracy']:>9.1%}"
        )
    print("Sous-ensembles aléatoires reproductibles, emboîtés (seed=42).")
    return results


if __name__ == "__main__":
    evaluate_partial()