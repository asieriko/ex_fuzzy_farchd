import pytest
import numpy as np

from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from src.ex_fuzzy_farchd.FARCHD import FARCHD


def test_get_params_set_params_and_clone():
    model = FARCHD(n_labels=3, kt=1)

    params = model.get_params()
    assert params["n_labels"] == 3 and params["kt"] == 1

    model.set_params(max_depth=2)
    assert model.max_depth == 2

    copy = clone(model)
    assert copy is not model
    assert copy.get_params() == model.get_params()

    with pytest.raises(ValueError):
        model.set_params(not_a_parameter=1)
        

FAST = dict(n_labels=3, pop=10, evaluations=10)


def _iris_with_text_labels():
    X, y = load_iris(return_X_y=True)
    return X, np.array(["setosa", "versicolor", "virginica"])[y]


def test_fit_returns_self_and_predict_returns_original_labels():
    X, y = _iris_with_text_labels()
    model = FARCHD(**FAST)

    assert model.fit(X, y) is model
    y_pred = model.predict(X)

    assert set(y_pred) <= set(y)
    assert y_pred.shape == y.shape
    assert model.score(X, y) > 0.8
    assert list(model.classes_) == ["setosa", "versicolor", "virginica"]
    assert model.n_features_in_ == 4


def test_fit_does_not_modify_constructor_parameters():
    X, y = _iris_with_text_labels()
    model = FARCHD(**FAST)

    model.fit(X, y)

    assert model.partitions is None and model.classes_dict is None
    assert model.partitions_ is not None and model.classes_dict_ is not None


def test_predict_before_fit_raises():
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        FARCHD().predict(np.zeros((2, 4)))


def test_works_in_pipeline_and_cross_validation():
    X, y = _iris_with_text_labels()
    pipeline = make_pipeline(MinMaxScaler(), FARCHD(**FAST))

    scores = cross_val_score(pipeline, X, y, cv=3)

    assert scores.shape == (3,)
    assert np.all(scores > 0.6)


def test_verbose(capsys):
    X, y = _iris_with_text_labels()

    FARCHD(**FAST).fit(X, y)
    assert capsys.readouterr().out == ""

    FARCHD(**FAST, verbose=True).fit(X, y)
    out = capsys.readouterr().out
    assert "Stage 1" in out and "Stage 3" in out
