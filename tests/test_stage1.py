import numpy as np
import pytest
import ex_fuzzy.fuzzy_sets as fs
import ex_fuzzy.utils as utils
from sklearn.datasets import load_iris, load_wine

from src.ex_fuzzy_farchd.common.fuzzy_partitions import uniform_triangular_fuzzy_variables
from src.ex_fuzzy_farchd.farchd_functions.stage1 import _stage1_by_levels, stage1


def _summary(rules):
    return [(rule.values, rule.class_j, rule.support, rule.confidence) for rule in rules]


@pytest.mark.parametrize("loader", [load_iris, load_wine])
@pytest.mark.parametrize("n_labels", [3, 5])
def test_stage1_matches_level_by_level_implementation(loader, n_labels):
    X, y = loader(return_X_y=True)
    partitions = uniform_triangular_fuzzy_variables(X, n_labels=n_labels)

    fast = stage1(X, y, partitions, 0.05, 0.8, 3)
    reference = _stage1_by_levels(X, y, partitions, 0.05, 0.8, 3)

    assert len(fast) > 0
    assert _summary(fast) == _summary(reference)


def test_stage1_type2_uses_level_by_level_implementation():
    X, y = load_iris(return_X_y=True)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t2, n_partitions=3)

    rules = stage1(X, y, partitions, 0.05, 0.8, 3)

    assert _summary(rules) == _summary(_stage1_by_levels(X, y, partitions, 0.05, 0.8, 3))
