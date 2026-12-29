from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import predict as predict_module


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


@pytest.fixture
def mock_prediction(monkeypatch):
    calls = []

    def predict_stub(symptoms):
        calls.append(list(symptoms))
        return [
            ("common cold", 0.6),
            ("allergy", 0.25),
            ("acne", 0.15),
        ]

    monkeypatch.setattr(predict_module, "predict", predict_stub)
    return calls


def create_app_test() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=15).run()


def test_empty_selection_shows_clear_error(mock_prediction):
    app = create_app_test()
    app.button[0].click().run(timeout=15)

    assert any("Sélectionnez au moins un symptôme" in item.value for item in app.error)
    assert mock_prediction == []


def test_fewer_than_three_symptoms_warns_and_shows_three_results(mock_prediction):
    app = create_app_test()
    app.multiselect[0].set_value(["cough", "fatigue"]).run(timeout=15)

    assert any("Moins de 3 symptômes" in item.value for item in app.warning)

    app.button[0].click().run(timeout=15)

    assert mock_prediction == [["cough", "fatigue"]]
    assert len(app.progress) == 1
    assert any("rhume" in item.value.casefold() for item in app.markdown)


@pytest.mark.parametrize("symptom", ["chest_pain", "breathlessness", "coma"])
def test_emergency_symptoms_show_urgent_message_immediately(
    symptom, mock_prediction
):
    app = create_app_test()
    app.multiselect[0].set_value([symptom]).run(timeout=15)

    assert any("N'attendez pas" in item.value for item in app.markdown)
    assert mock_prediction == []