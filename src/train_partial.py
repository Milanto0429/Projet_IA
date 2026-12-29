from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "clean_dataset.csv"
BASE_MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
PARTIAL_MODEL_PATH = PROJECT_ROOT / "models" / "model_partial.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_CV_FOLDS = 5
SYMPTOM_LEVELS = (2, 3, 4, 5)
MASKS_PER_LEVEL = 5


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    dataset = pd.read_csv(DATA_PATH)
    if "disease" not in dataset.columns:
        raise ValueError("Le jeu préparé doit contenir une colonne 'disease'.")
    if dataset.isna().any().any():
        raise ValueError("Le jeu préparé contient des valeurs manquantes.")

    features = dataset.drop(columns="disease")
    target = dataset["disease"]
    if features.empty or not features.isin([0, 1]).all().all():
        raise ValueError("Les colonnes symptômes doivent contenir uniquement 0 ou 1.")
    return features, target


def make_partial_cases(
    features: pd.DataFrame,
    labels: pd.Series,
    symptom_names: list[str],
    rng: random.Random,
    masks_per_level: int = MASKS_PER_LEVEL,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    rows = []
    partial_labels = []
    levels = []
    label_values = labels.to_numpy()

    for row_index, row in enumerate(features[symptom_names].itertuples(index=False, name=None)):
        present = [
            symptom_names[column_index]
            for column_index, value in enumerate(row)
            if value == 1
        ]
        for symptom_count in SYMPTOM_LEVELS:
            if len(present) < symptom_count:
                continue
            for _ in range(masks_per_level):
                selected = set(rng.sample(present, symptom_count))
                rows.append([int(symptom in selected) for symptom in symptom_names])
                partial_labels.append(str(label_values[row_index]))
                levels.append(symptom_count)

    if not rows:
        raise ValueError("Aucun profil ne contient au moins 2 symptômes.")

    return (
        pd.DataFrame(rows, columns=symptom_names, dtype="int8"),
        partial_labels,
        np.asarray(levels, dtype=np.int8),
    )


def augment_training_data(
    features: pd.DataFrame, labels: pd.Series, seed: int
) -> tuple[pd.DataFrame, pd.Series]:
    symptom_names = list(features.columns)
    partial_features, partial_labels, _ = make_partial_cases(
        features,
        labels,
        symptom_names,
        random.Random(seed),
    )
    augmented_features = pd.concat(
        [features.reset_index(drop=True), partial_features], ignore_index=True
    )
    augmented_labels = pd.concat(
        [
            labels.reset_index(drop=True),
            pd.Series(partial_labels, name=labels.name),
        ],
        ignore_index=True,
    )
    return augmented_features, augmented_labels


def calculate_metrics(
    estimator,
    features: pd.DataFrame,
    labels: list[str],
    levels: np.ndarray,
) -> dict[int, dict[str, float | int]]:
    probabilities = estimator.predict_proba(features)
    class_names = np.asarray(estimator.classes_)
    top_indexes = np.argsort(-probabilities, axis=1, kind="stable")[:, :3]
    top_predictions = class_names[top_indexes]
    true_labels = np.asarray(labels, dtype=object)
    top1_correct = top_predictions[:, 0] == true_labels
    top3_correct = np.any(top_predictions == true_labels[:, None], axis=1)

    results = {}
    for symptom_count in SYMPTOM_LEVELS:
        selected = levels == symptom_count
        if not selected.any():
            continue
        results[symptom_count] = {
            "top1": float(np.mean(top1_correct[selected])),
            "top3": float(np.mean(top3_correct[selected])),
            "cases": int(selected.sum()),
        }
    return results


def summarize_folds(
    fold_results: list[dict[int, dict[str, float | int]]],
) -> dict[str, object]:
    top1_by_level = {
        symptom_count: float(
            np.mean([result[symptom_count]["top1"] for result in fold_results])
        )
        for symptom_count in SYMPTOM_LEVELS
    }
    top3_by_level = {
        symptom_count: float(
            np.mean([result[symptom_count]["top3"] for result in fold_results])
        )
        for symptom_count in SYMPTOM_LEVELS
    }
    top1 = float(np.mean(list(top1_by_level.values())))
    top3 = float(np.mean(list(top3_by_level.values())))
    return {
        "top1_by_level": top1_by_level,
        "top3_by_level": top3_by_level,
        "top1": top1,
        "top3": top3,
        "selection_score": (top1 + top3) / 2,
    }


def make_candidates() -> dict[str, object]:
    return {
        "BernoulliNB": BernoulliNB(),
        "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
    }


def main() -> None:
    features, target = load_dataset()
    baseline_artifact = joblib.load(BASE_MODEL_PATH)
    symptom_names = list(features.columns)
    if baseline_artifact.get("symptoms") != symptom_names:
        raise ValueError("Les symptômes du modèle existant ne correspondent pas aux données.")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    smallest_class = int(y_train.value_counts().min())
    cv_folds = min(MAX_CV_FOLDS, smallest_class)
    if cv_folds < 2:
        raise ValueError("Chaque maladie doit avoir au moins 2 exemples par pli d'entraînement.")

    splitter = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds = list(splitter.split(X_train, y_train))
    candidates = make_candidates()
    candidate_fold_results = {name: [] for name in candidates}
    baseline_fold_results = []

    for fold_number, (train_indexes, validation_indexes) in enumerate(folds):
        X_fold_train = X_train.iloc[train_indexes]
        y_fold_train = y_train.iloc[train_indexes]
        X_fold_validation = X_train.iloc[validation_indexes]
        y_fold_validation = y_train.iloc[validation_indexes]

        X_augmented, y_augmented = augment_training_data(
            X_fold_train,
            y_fold_train,
            seed=RANDOM_STATE + 100 + fold_number,
        )
        X_validation_partial, y_validation_partial, validation_levels = (
            make_partial_cases(
                X_fold_validation,
                y_fold_validation,
                symptom_names,
                random.Random(RANDOM_STATE + 1000 + fold_number),
            )
        )

        baseline_model = clone(baseline_artifact["model"])
        baseline_model.fit(X_fold_train, y_fold_train)
        baseline_fold_results.append(
            calculate_metrics(
                baseline_model,
                X_validation_partial,
                y_validation_partial,
                validation_levels,
            )
        )

        for model_name, template in candidates.items():
            model = clone(template)
            model.fit(X_augmented, y_augmented)
            candidate_fold_results[model_name].append(
                calculate_metrics(
                    model,
                    X_validation_partial,
                    y_validation_partial,
                    validation_levels,
                )
            )
        print(f"Pli CV {fold_number + 1}/{cv_folds} terminé.")

    candidate_cv = {
        name: summarize_folds(fold_results)
        for name, fold_results in candidate_fold_results.items()
    }
    baseline_cv = summarize_folds(baseline_fold_results)
    best_name = max(
        candidate_cv,
        key=lambda name: candidate_cv[name]["selection_score"],
    )
    best_cv = candidate_cv[best_name]
    baseline_cv_score = float(baseline_cv["selection_score"])
    partial_is_better = float(best_cv["selection_score"]) > baseline_cv_score

    print(f"\nSplit train/test : {len(X_train)} / {len(X_test)}")
    print(f"Validation croisée : {cv_folds} plis stratifiés")
    print(
        "Score de sélection CV : moyenne des Top 1 et Top 3, "
        "eux-mêmes moyennés sur les budgets 2 à 5 symptômes."
    )
    print("\nComparaison CV sur masquages partiels :")
    print(f"{'Modèle':<32} {'Top 1':>10} {'Top 3':>10} {'Score CV':>10}")
    for model_name, metrics in candidate_cv.items():
        print(
            f"{model_name:<32} {metrics['top1']:>10.1%} "
            f"{metrics['top3']:>10.1%} {metrics['selection_score']:>10.4f}"
        )
    print(
        f"{'Baseline actuel (sans augmentation)':<32} "
        f"{baseline_cv['top1']:>10.1%} {baseline_cv['top3']:>10.1%} "
        f"{baseline_cv_score:>10.4f}"
    )
    print(f"Modèle partiel retenu par CV : {best_name}")
    print(
        "Meilleur que le baseline en CV : "
        f"{'oui' if partial_is_better else 'non'}"
    )

    X_augmented, y_augmented = augment_training_data(
        X_train,
        y_train,
        seed=RANDOM_STATE + 10_000,
    )
    selected_model = clone(candidates[best_name])
    selected_model.fit(X_augmented, y_augmented)

    X_test_partial, y_test_partial, test_levels = make_partial_cases(
        X_test,
        y_test,
        symptom_names,
        random.Random(RANDOM_STATE + 20_000),
    )
    baseline_test = calculate_metrics(
        baseline_artifact["model"],
        X_test_partial,
        y_test_partial,
        test_levels,
    )
    partial_test = calculate_metrics(
        selected_model,
        X_test_partial,
        y_test_partial,
        test_levels,
    )

    print("\nComparaison test avant/après sur les mêmes masquages :")
    print(
        f"{'Symptômes':>10} {'Cas masqués':>12} "
        f"{'Ancien Top 1':>14} {'Nouveau Top 1':>15} "
        f"{'Ancien Top 3':>14} {'Nouveau Top 3':>15}"
    )
    for symptom_count in SYMPTOM_LEVELS:
        old_metrics = baseline_test[symptom_count]
        new_metrics = partial_test[symptom_count]
        print(
            f"{symptom_count:>10} {old_metrics['cases']:>12} "
            f"{old_metrics['top1']:>13.1%} {new_metrics['top1']:>14.1%} "
            f"{old_metrics['top3']:>13.1%} {new_metrics['top3']:>14.1%}"
        )

    PARTIAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": selected_model,
            "symptoms": symptom_names,
            "model_name": best_name,
            "cv_selection_score": float(best_cv["selection_score"]),
            "baseline_cv_selection_score": baseline_cv_score,
            "cv_top1": best_cv["top1"],
            "cv_top3": best_cv["top3"],
            "cv_top1_by_level": best_cv["top1_by_level"],
            "cv_top3_by_level": best_cv["top3_by_level"],
            "selected_model_is_better_in_cv": partial_is_better,
            "test_metrics": partial_test,
        },
        PARTIAL_MODEL_PATH,
    )
    print(f"\nModèle partiel enregistré : {PARTIAL_MODEL_PATH}")
    if not partial_is_better:
        print("predict.py conservera le modèle actuel, le score CV partiel n'étant pas meilleur.")


if __name__ == "__main__":
    main()