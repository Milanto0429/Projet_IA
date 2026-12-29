import numpy as np
import pytest

from src import predict as predict_module


class FakeClassifier:
    classes_ = np.array(["dengue", "grippe", "rhume", "allergie"])

    def __init__(self) -> None:
        self.received_features = None

    def predict_proba(self, features):
        self.received_features = features
        return np.array([[0.2, 0.1, 0.6, 0.1]])


@pytest.fixture
def fake_classifier(monkeypatch):
    classifier = FakeClassifier()
    artifact = {
        "model": classifier,
        "symptoms": ["cough", "fever", "skin_rash"],
    }
    monkeypatch.setattr(
        predict_module, "load_model_artifact", lambda: artifact
    )
    monkeypatch.setattr(predict_module, "load_partial_model_artifact", lambda: None)
    return classifier


def test_predict_rejects_empty_symptom_list():
    with pytest.raises(ValueError, match="au moins un symptôme"):
        predict_module.predict([])


def test_predict_reports_unknown_symptoms(fake_classifier):
    with pytest.raises(ValueError, match="Symptômes inconnus.*unknown_symptom"):
        predict_module.predict(["unknown_symptom"])


def test_predict_warns_with_fewer_than_three_symptoms(fake_classifier):
    with pytest.warns(UserWarning, match="peu fiable"):
        predictions = predict_module.predict(["COUGH", " fever "])

    assert len(predictions) == 3
    assert fake_classifier.received_features.loc[0, "cough"] == 1
    assert fake_classifier.received_features.loc[0, "fever"] == 1


def test_predict_returns_three_diseases_in_probability_order(fake_classifier):
    predictions = predict_module.predict(["cough", "fever", "skin_rash"])

    assert predictions == [
        ("rhume", 0.6),
        ("dengue", 0.2),
        ("allergie", 0.1),
    ]
    assert list(fake_classifier.received_features.columns) == [
        "cough",
        "fever",
        "skin_rash",
    ]


def test_partial_model_requires_better_cv_score():
    partial_artifact = {
        "cv_selection_score": 0.81,
        "baseline_cv_selection_score": 0.80,
    }

    assert predict_module._partial_model_is_cv_better(3, partial_artifact)
    assert not predict_module._partial_model_is_cv_better(
        3,
        {
            "cv_selection_score": 0.80,
            "baseline_cv_selection_score": 0.80,
        },
    )
    assert not predict_module._partial_model_is_cv_better(6, partial_artifact)


def test_predict_uses_partial_model_when_its_cv_score_is_better(
    fake_classifier, monkeypatch
):
    partial_classifier = FakeClassifier()
    partial_artifact = {
        "model": partial_classifier,
        "symptoms": ["cough", "fever", "skin_rash"],
        "cv_selection_score": 0.81,
        "baseline_cv_selection_score": 0.80,
    }
    monkeypatch.setattr(
        predict_module,
        "load_partial_model_artifact",
        lambda: partial_artifact,
    )

    predict_module.predict(["cough", "fever", "skin_rash"])

    assert partial_classifier.received_features is not None
    assert fake_classifier.received_features is None


def test_predict_keeps_baseline_when_partial_cv_score_is_not_better(
    fake_classifier, monkeypatch
):
    partial_artifact = {
        "model": FakeClassifier(),
        "symptoms": ["cough", "fever", "skin_rash"],
        "cv_selection_score": 0.80,
        "baseline_cv_selection_score": 0.81,
    }
    monkeypatch.setattr(
        predict_module,
        "load_partial_model_artifact",
        lambda: partial_artifact,
    )

    predict_module.predict(["cough", "fever", "skin_rash"])

    assert fake_classifier.received_features is not None
    assert partial_artifact["model"].received_features is None