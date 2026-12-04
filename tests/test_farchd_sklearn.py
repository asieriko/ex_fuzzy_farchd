import pytest
from sklearn.base import clone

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
