from pathlib import Path
import re
from typing import Sequence
import warnings

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
PARTIAL_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "model_partial.joblib"
)
PARTIAL_MODEL_MIN_SYMPTOMS = 2
PARTIAL_MODEL_MAX_SYMPTOMS = 5


def load_model_artifact() -> dict:
    return joblib.load(MODEL_PATH)


def load_partial_model_artifact() -> dict | None:
    if not PARTIAL_MODEL_PATH.exists():
        return None
    return joblib.load(PARTIAL_MODEL_PATH)


def _normalize_input_symptom(symptom: str) -> str:
    normalized = re.sub(r"\s+", "", symptom.strip().casefold())
    return re.sub(r"_+", "_", normalized)


def _normalize_symptom_list(symptoms: Sequence[str]) -> list[str]:
    if not symptoms:
        raise ValueError("Il faut fournir au moins un symptôme.")

    normalized_symptoms = []
    for symptom in symptoms:
        if not isinstance(symptom, str):
            raise TypeError("Chaque symptôme doit être une chaîne de caractères.")
        normalized = _normalize_input_symptom(symptom)
        if normalized and normalized not in normalized_symptoms:
            normalized_symptoms.append(normalized)
    if not normalized_symptoms:
        raise ValueError("Il faut fournir au moins un symptôme non vide.")
    return normalized_symptoms


def _partial_model_is_cv_better(
    symptom_count: int, partial_artifact: dict | None
) -> bool:
    if partial_artifact is None or not (
        PARTIAL_MODEL_MIN_SYMPTOMS <= symptom_count <= PARTIAL_MODEL_MAX_SYMPTOMS
    ):
        return False
    try:
        return float(partial_artifact["cv_selection_score"]) > float(
            partial_artifact["baseline_cv_selection_score"]
        )
    except (KeyError, TypeError, ValueError):
        return False


def _predict_with_artifact(
    symptoms: Sequence[str],
    artifact: dict,
    *,
    warn_if_fewer_than_three: bool = True,
) -> list[tuple[str, float]]:
    normalized_symptoms = _normalize_symptom_list(symptoms)

    ordered_symptoms = artifact.get("symptoms")
    model = artifact.get("model")
    if not ordered_symptoms or model is None:
        raise ValueError("L'artefact du modèle ne contient pas les symptômes et le modèle.")

    known_symptoms = set(ordered_symptoms)
    unknown_symptoms = sorted(set(normalized_symptoms) - known_symptoms)
    if unknown_symptoms:
        unknown = ", ".join(unknown_symptoms)
        raise ValueError(f"Symptômes inconnus : {unknown}")

    if warn_if_fewer_than_three and len(normalized_symptoms) < 3:
        warnings.warn(
            "Moins de 3 symptômes fournis : le résultat peut être peu fiable.",
            UserWarning,
            stacklevel=2,
        )

    selected = set(normalized_symptoms)
    feature_row = pd.DataFrame(
        [[int(symptom in selected) for symptom in ordered_symptoms]],
        columns=ordered_symptoms,
    )
    probabilities = model.predict_proba(feature_row)[0]
    classes = model.classes_
    top_indexes = sorted(
        range(len(probabilities)),
        key=lambda index: (-float(probabilities[index]), str(classes[index])),
    )[:3]
    return [
        (str(classes[index]), float(probabilities[index])) for index in top_indexes
    ]


def predict(symptoms: Sequence[str]) -> list[tuple[str, float]]:
    normalized_symptoms = _normalize_symptom_list(symptoms)
    baseline_artifact = load_model_artifact()
    selected_artifact = baseline_artifact

    partial_artifact = None
    if PARTIAL_MODEL_MIN_SYMPTOMS <= len(normalized_symptoms) <= PARTIAL_MODEL_MAX_SYMPTOMS:
        partial_artifact = load_partial_model_artifact()
    if (
        _partial_model_is_cv_better(len(normalized_symptoms), partial_artifact)
        and partial_artifact["symptoms"] == baseline_artifact["symptoms"]
    ):
        selected_artifact = partial_artifact

    return _predict_with_artifact(normalized_symptoms, selected_artifact)