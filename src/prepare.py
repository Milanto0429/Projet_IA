from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "dataset.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "clean_dataset.csv"


def normalize_disease(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().casefold())


def normalize_symptom(value: object) -> str:
    symptom = re.sub(r"\s+", "", str(value).strip().casefold())
    return re.sub(r"_+", "_", symptom)


def find_source_columns(frame: pd.DataFrame) -> tuple[str, list[str]]:
    disease_columns = [
        str(column)
        for column in frame.columns
        if str(column).casefold() == "disease"
    ]
    symptom_columns = [
        str(column)
        for column in frame.columns
        if re.fullmatch(r"symptom_\d+", str(column), re.IGNORECASE)
    ]
    if len(disease_columns) != 1 or not symptom_columns:
        raise ValueError(
            "Le CSV source doit contenir une colonne Disease et des colonnes Symptom_N."
        )
    return disease_columns[0], symptom_columns


def prepare_dataset() -> tuple[pd.DataFrame, int]:
    source = pd.read_csv(SOURCE_PATH)
    disease_column, symptom_columns = find_source_columns(source)

    if source[disease_column].isna().any():
        raise ValueError("La colonne des maladies contient des valeurs manquantes.")

    diseases = [normalize_disease(value) for value in source[disease_column]]
    if any(not disease for disease in diseases):
        raise ValueError("La colonne des maladies contient un nom vide.")

    symptoms_by_row = []
    all_symptoms = set()
    for row in source[symptom_columns].itertuples(index=False, name=None):
        symptoms = {
            normalize_symptom(value)
            for value in row
            if pd.notna(value) and str(value).strip()
        }
        symptoms.discard("")
        symptoms_by_row.append(symptoms)
        all_symptoms.update(symptoms)

    symptom_names = sorted(all_symptoms)
    symptom_indexes = {
        symptom: index for index, symptom in enumerate(symptom_names)
    }
    binary_features = pd.DataFrame(
        0,
        index=range(len(source)),
        columns=symptom_names,
        dtype="int8",
    )
    for row_index, symptoms in enumerate(symptoms_by_row):
        for symptom in symptoms:
            binary_features.iat[row_index, symptom_indexes[symptom]] = 1

    transformed = binary_features
    transformed.insert(0, "disease", diseases)
    rows_before_deduplication = len(transformed)
    cleaned = transformed.drop_duplicates(ignore_index=True)
    return cleaned, rows_before_deduplication


def main() -> None:
    cleaned, rows_before = prepare_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    saved = pd.read_csv(OUTPUT_PATH)
    missing_count = int(saved.isna().sum().sum())
    duplicate_count = int(saved.duplicated().sum())
    symptom_columns = [column for column in saved.columns if column != "disease"]
    binary_values_only = bool(saved[symptom_columns].isin([0, 1]).all().all())

    print(f"Lignes avant transformation : {rows_before}")
    print(f"Lignes après transformation et dédoublonnage : {len(saved)}")
    print("Exemples par maladie (après dédoublonnage) :")
    for disease, count in saved["disease"].value_counts().sort_index().items():
        print(f"- {disease} : {count}")
    print(f"Valeurs manquantes après sauvegarde : {missing_count}")
    print(f"Lignes dupliquées après sauvegarde : {duplicate_count}")
    print(f"Colonnes symptômes limitées à 0/1 : {binary_values_only}")
    print(f"Fichier enregistré : {OUTPUT_PATH}")

    if missing_count or duplicate_count or not binary_values_only:
        raise RuntimeError("La validation du jeu préparé a échoué.")


if __name__ == "__main__":
    main()