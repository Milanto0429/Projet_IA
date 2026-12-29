from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "clean_dataset.csv"
TRANSLATIONS_PATH = PROJECT_ROOT / "data" / "traductions_fr.csv"


def test_model_symptoms_and_diseases_have_unique_translations():
    dataset = pd.read_csv(DATA_PATH)
    translations = pd.read_csv(TRANSLATIONS_PATH)

    assert list(translations.columns) == [
        "type",
        "nom_anglais",
        "nom_francais",
        "a_verifier",
    ]
    assert translations[["type", "nom_anglais", "nom_francais"]].notna().all().all()
    assert translations["nom_anglais"].str.strip().ne("").all()
    assert translations["nom_francais"].str.strip().ne("").all()
    assert set(translations["a_verifier"]) <= {"oui", "non"}

    expected = {
        ("symptome", column)
        for column in dataset.columns
        if column != "disease"
    }
    expected.update(
        ("maladie", disease) for disease in dataset["disease"].unique()
    )
    actual = set(zip(translations["type"], translations["nom_anglais"]))

    assert actual == expected
    assert not translations.duplicated(["type", "nom_anglais"]).any()
    assert not translations.duplicated(["type", "nom_francais"]).any()