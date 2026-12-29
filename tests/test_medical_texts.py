from pathlib import Path

import pandas as pd

from src.medical_texts import (
    INFORMATION_NOT_AVAILABLE,
    display_description,
    display_precaution,
    normalize_disease_name,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DATA_PATH = DATA_DIR / "clean_dataset.csv"
TRANSLATED_TEXTS_PATH = DATA_DIR / "descriptions_precautions_fr.csv"
DESCRIPTION_SOURCE_PATH = DATA_DIR / "symptom_Description.csv"
PRECAUTION_SOURCE_PATH = DATA_DIR / "symptom_precaution.csv"
DESCRIPTION_ALIASES = {
    "dimorphic hemorrhoids(piles)": "dimorphic hemmorhoids(piles)",
}


def model_disease_key(value: str) -> str:
    normalized = normalize_disease_name(value)
    return DESCRIPTION_ALIASES.get(normalized, normalized)


def test_translated_texts_cover_model_diseases_and_sources():
    model_data = pd.read_csv(MODEL_DATA_PATH)
    translations = pd.read_csv(TRANSLATED_TEXTS_PATH)
    descriptions = pd.read_csv(DESCRIPTION_SOURCE_PATH)
    precautions = pd.read_csv(PRECAUTION_SOURCE_PATH)
    expected_diseases = set(model_data["disease"].unique())

    assert translations["nom_anglais"].is_unique
    assert set(translations["nom_anglais"]) == expected_diseases
    assert set(descriptions["Disease"].map(model_disease_key)) == expected_diseases
    assert set(precautions["Disease"].map(normalize_disease_name)) == expected_diseases

    translated_by_disease = translations.set_index("nom_anglais")
    assert translations["description_fr"].notna().all()
    for source in descriptions.itertuples(index=False):
        disease = model_disease_key(source.Disease)
        assert translated_by_disease.loc[disease, "description_fr"].strip()

    for source in precautions.itertuples(index=False):
        disease = normalize_disease_name(source.Disease)
        translated = translated_by_disease.loc[disease]
        for index in range(1, 5):
            source_text = getattr(source, f"Precaution_{index}")
            translated_text = translated[f"precaution_{index}_fr"]
            if pd.isna(source_text):
                assert pd.isna(translated_text) or not str(translated_text).strip()
            else:
                assert isinstance(translated_text, str) and translated_text.strip()

    flag_columns = [
        column for column in translations.columns if column.endswith("_a_verifier")
    ]
    for column in flag_columns:
        assert set(translations[column].dropna()) <= {"oui", "non"}


def test_review_precautions_are_not_displayable_and_missing_data_is_explicit():
    translations = pd.read_csv(TRANSLATED_TEXTS_PATH)
    for index in range(1, 5):
        text_column = f"precaution_{index}_fr"
        flag_column = f"precaution_{index}_a_verifier"
        reason_column = f"precaution_{index}_raison"
        flagged = translations.loc[translations[flag_column] == "oui"]
        assert flagged[reason_column].notna().all()
        for text in flagged[text_column]:
            assert display_precaution(text, "oui") is None

        missing = translations.loc[translations[text_column].isna()]
        for text in missing[text_column]:
            assert display_precaution(text, "non") == INFORMATION_NOT_AVAILABLE

    assert (
        display_description("Texte incomplet", "oui")
        == INFORMATION_NOT_AVAILABLE
    )