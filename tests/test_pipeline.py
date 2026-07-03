"""End-to-end sanity checks for the training pipeline."""

import pytest

from iris_classifier.data import load_dataset
from iris_classifier.model import MODEL_NAMES, build_model, load_model, save_model


def test_dataset_split_shapes():
    data = load_dataset(test_size=0.2)
    assert data.X_train.shape[0] == 120
    assert data.X_test.shape[0] == 30
    assert len(data.target_names) == 3


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_trains_and_scores_well(name):
    data = load_dataset()
    model = build_model(name)
    model.fit(data.X_train, data.y_train)
    accuracy = model.score(data.X_test, data.y_test)
    # Iris is easy; anything below this signals a real regression.
    assert accuracy >= 0.9


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_model("not_a_real_model")


def test_model_roundtrip(tmp_path):
    data = load_dataset()
    model = build_model().fit(data.X_train, data.y_train)

    path = tmp_path / "model.joblib"
    save_model(model, path)
    reloaded = load_model(path)

    assert (reloaded.predict(data.X_test) == model.predict(data.X_test)).all()
