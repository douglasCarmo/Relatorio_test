import numpy as np
import pytest
from model_ensemble import UncertaintyClassifier, get_training_data

@pytest.fixture(scope="module")
def trained_system():
    X, y = get_training_data()
    clf = UncertaintyClassifier(n_models=5, entropy_threshold=0.45)
    clf.fit(X, y)
    return clf

def test_incerteza_aleatoria_na_fronteira(trained_system):
    res = trained_system.predict_with_uncertainty(np.array([[0.5, 0.25]]))
    assert res["entropy"][0] > 0.6, "Entropia deveria ser próxima de ln(2) na fronteira."
    assert res["epistemic_uncertainty"][0] < 0.01, "Modelos deveriam concordar (ambiguidade é dos dados)."
    assert res["abstain"][0], "Caso ambíguo deve ir para revisão humana."
