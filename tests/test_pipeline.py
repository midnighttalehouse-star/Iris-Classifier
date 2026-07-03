"""End-to-end sanity checks for the training pipeline."""

from iris_classifier.data import load_dataset
from iris_classifier.model import build_model, load_model, save_model


def test_dataset_split_shapes():
    data = load_dataset(test_size=0.2)
    assert data.X_train.shape[0] == 120
    assert data.X_test.shape[0] == 30
    assert len(data.target_names) == 3


def test_model_trains_and_scores_well():
    data = load_dataset()
    model = build_model()
    model.fit(data.X_train, data.y_train)
    accuracy = model.score(data.X_test, data.y_test)
    # Iris is easy; anything below this signals a real regression.
    assert accuracy >= 0.9


def test_model_roundtrip(tmp_path):
    data = load_dataset()
    model = build_model().fit(data.X_train, data.y_train)

    path = tmp_path / "model.joblib"
    save_model(model, path)
    reloaded = load_model(path)

    assert (reloaded.predict(data.X_test) == model.predict(data.X_test)).all()
