import numpy as np
import ex_fuzzy.fuzzy_sets as fs

from src.ex_fuzzy_farchd.farchd_functions.Item import Item
from src.ex_fuzzy_farchd.farchd_functions.stage2 import (
    matching_degrees, stage2, wWRAcc_all, wWRAcc_f)


def _partitions(n_vars=2):
    # Triangles (a, b, c) written as ex-fuzzy trapezoids (a, b, b, c)
    triangles = [[-5, 0, 0, 5], [0, 5, 5, 10], [5, 10, 10, 15]]
    return [fs.fuzzyVariable(f"x{v}", [fs.FS(f"L{i}", t, [-5, 15]) for i, t in enumerate(triangles)])
            for v in range(n_vars)]


def test_wwracc_all_matches_wwracc_f():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, size=(40, 2))
    y = rng.choice(["C1", "C2"], size=40)
    weights = rng.choice([0.0, 0.5, 1.0], size=40)
    partitions = _partitions()
    rules = [Item([[0, a], [1, b]], confidence=rng.uniform(0.5, 1), class_j="C1")
             for a in range(3) for b in range(3)]
    rules.append(Item([[0, 2]], confidence=0.9, class_j="C1"))

    expected = [wWRAcc_f(rule, x, y, partitions, weights) for rule in rules]
    result = wWRAcc_all(matching_degrees(rules, x, partitions),
                        np.array([rule.confidence for rule in rules]), y == "C1", weights)

    np.testing.assert_allclose(result, expected)


def test_wwracc_all_paper_example():
    # Same example as test_wwracc (FARC-HD paper, confidence = 1 as in KEEL)
    x = np.array([[0, 10], [2.5, 4.0], [3.2, 1.0], [9.0, 5.0], [2.5, 10.0]])
    y = np.array(["C1", "C2", "C2", "C2", "C1"])
    weights = np.array([1.0, 1.0, 0.0, 1.0, 0.5])
    rule = Item([[0, 0], [1, 2]], confidence=1, class_j="C1")

    result = wWRAcc_all(matching_degrees([rule], x, _partitions()), np.array([1.0]), y == "C1", weights)

    np.testing.assert_almost_equal(result[0], 0.5)


def test_stage2_selects_rules_of_every_class_without_repeating():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, size=(60, 2))
    y = np.where(x[:, 0] > 5, "C2", "C1")
    rules = [Item([[0, a], [1, b]], confidence=0.8, class_j=c)
             for a in range(3) for b in range(3) for c in ("C1", "C2")]

    selected = stage2(rules, x, y, _partitions(), kt=2)

    assert {rule.class_j for rule in selected} == {"C1", "C2"}
    assert len({id(rule) for rule in selected}) == len(selected)
