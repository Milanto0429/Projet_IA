from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "clean_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
RANDOM_STATE = 42
MAX_CV_FOLDS = 5


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    dataset = pd.read_csv(DATA_PATH)
    if "disease" not in dataset.columns:
        raise ValueError("Le jeu préparé doit contenir une colonne 'disease'.")

    features = dataset.drop(columns="disease")
    target = dataset["disease"]
    if features.empty or target.isna().any():
        raise ValueError("Le jeu préparé doit contenir des symptômes et des maladies valides.")
    if dataset.isna().any().any():
        raise ValueError("Le jeu préparé contient des valeurs manquantes.")
    if not features.isin([0, 1]).all().all():
        raise ValueError("Les colonnes symptômes doivent contenir uniquement 0 ou 1.")
    return features, target


def main() -> None:
    features, target = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    smallest_class = int(y_train.value_counts().min())
    cv_folds = min(MAX_CV_FOLDS, smallest_class)
    if cv_folds < 2:
        raise ValueError(
            "La maladie la moins représentée doit avoir au moins 2 exemples "
            "dans l'entraînement pour la validation croisée."
        )

    cross_validation = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    candidates = [
        ("BernoulliNB", BernoulliNB()),
        (
            "RandomForest",
            RandomForestClassifier(random_state=RANDOM_STATE),
        ),
        (
            "LogisticRegression",
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
    ]

    results = []
    for model_name, estimator in candidates:
        scores = cross_val_score(
            estimator,
            X_train,
            y_train,
            cv=cross_validation,
            scoring="f1_macro",
        )
        results.append(
            {
                "model_name": model_name,
                "estimator": estimator,
                "mean_f1_macro": float(scores.mean()),
                "std_f1_macro": float(scores.std()),
            }
        )

    results.sort(key=lambda result: result["mean_f1_macro"], reverse=True)
    print(f"Taille entraînement/test : {len(X_train)} / {len(X_test)}")
    print(f"Validation croisée stratifiée : {cv_folds} plis")
    print("\nComparaison sur l'entraînement (F1 macro) :")
    print(f"{'Modèle':<22} {'Moyenne':>10} {'Écart-type':>12}")
    for result in results:
        print(
            f"{result['model_name']:<22} "
            f"{result['mean_f1_macro']:>10.4f} "
            f"{result['std_f1_macro']:>12.4f}"
        )

    best_result = results[0]
    best_model = best_result["estimator"]
    best_model.fit(X_train, y_train)
    test_predictions = best_model.predict(X_test)
    test_f1_macro = float(f1_score(y_test, test_predictions, average="macro"))
    print(f"\nMeilleur modèle : {best_result['model_name']}")
    print(f"F1 macro sur le test (évaluation unique) : {test_f1_macro:.4f}")

    if best_result["mean_f1_macro"] >= 0.95 or test_f1_macro >= 0.95:
        class_counts = target.value_counts()
        train_signatures = {tuple(row) for row in X_train.to_numpy()}
        test_signatures = [tuple(row) for row in X_test.to_numpy()]
        overlapping_signatures = sum(
            signature in train_signatures for signature in test_signatures
        )
        print(
            "\nAttention : un score proche de 100 % ne prouve pas une "
            "performance clinique. Le jeu ne contient que "
            f"{len(target)} profils distincts pour {target.nunique()} maladies "
            f"({int(class_counts.min())} à {int(class_counts.max())} profils par maladie). "
            "Des profils identiques entre entraînement et test peuvent aussi "
            "rendre le test trop facile; pour ce split, il y en a "
            f"{overlapping_signatures}. Une validation sur des données "
            "indépendantes et représentatives reste nécessaire."
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered_symptoms = list(features.columns)
    joblib.dump(
        {
            "model": best_model,
            "symptoms": ordered_symptoms,
            "model_name": best_result["model_name"],
            "cv_f1_macro": best_result["mean_f1_macro"],
            "test_f1_macro": test_f1_macro,
        },
        MODEL_PATH,
    )
    saved_artifact = joblib.load(MODEL_PATH)
    if saved_artifact["symptoms"] != ordered_symptoms:
        raise RuntimeError("L'ordre des symptômes a changé dans l'artefact sauvegardé.")
    print(f"Modèle et liste ordonnée de {len(ordered_symptoms)} symptômes : {MODEL_PATH}")


if __name__ == "__main__":
    main()