#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Feb 11 10:27:42 2023

@author: asier
"""
import pytest
import numpy as np

import ex_fuzzy.fuzzy_sets as fs

from src.ex_fuzzy_farchd.farchd_functions.stage3 import (
    crossover,
    gray_distance,
    lateral_displacements,
    real_to_gray,
    translate_ex_fuzzy_partitions,
    )


def _gray(ones_at):
    expected = np.zeros(30)
    expected[ones_at] = 1
    return expected


@pytest.mark.parametrize("number, ones_at", [
    (-0.5, []),                    # lower bound
    (0.0, [0, 1]),                 # middle
    (0.5, [0]),                    # upper bound
    (-0.5 + 1 / 2**30, [-1]),      # one step above the lower bound
    (0.5 - 1 / 2**30, [0, -1]),    # one step below the upper bound
])
def test_real_to_gray(number, ones_at):
    np.testing.assert_equal(real_to_gray(number, 30), _gray(ones_at))


def test_gray_distance_0():
    c1 = [np.ones(5), np.array([0.75, 0.95])]
    c2 = [np.ones(5), np.array([0.75, 0.95])]
    assert gray_distance(c1, c2, 30) == 0


def test_gray_distance_part1():
    c1 = [np.ones(5), np.array([0.75, 0.95])]
    c2 = [np.ones(5), np.array([0.75, 0.95])]
    c2[0][0] = 0
    c2[0][-1] = 0
    assert gray_distance(c1, c2, 30) == 2


def test_gray_distance_part2():
    c1 = [np.ones(5), np.array([1.0, 0.95])]
    c2 = [np.ones(5), np.array([0.5, 0.95])]
    assert gray_distance(c1, c2, 30) == 1


def test_gray_distance_part22():
    c1 = [np.ones(5), np.array([0.75, 0.95])]
    c2 = [np.ones(5), np.array([0.5, 0.5])]
    assert gray_distance(c1, c2, 30) == 15


def test_crossover_hux():
    p1 = [np.ones(5), np.array([0.75, 0.95])]
    p2 = [np.ones(5), np.array([0.75, 0.95])]
    p2[0][0] = 0
    p2[0][1] = 0
    o1, o2 = crossover(p1, p2, 1)
    np.testing.assert_equal(o1[0][2:], o2[0][2:])
    np.testing.assert_equal(o1[0][2:], p1[0][2:])
    np.testing.assert_equal(o1[0][2:], p2[0][2:])
    np.testing.assert_equal(o1[1], o2[1])
    np.testing.assert_equal(o1[1], p1[1])
    np.testing.assert_equal(o1[1], p2[1])
    assert o1[0][0] != o2[0][0]
    assert o1[0][1] != o2[0][1]
    assert (o1[0][0] == p1[0][0]) ^ (o1[0][0] == p2[0][0])
    assert (o2[0][0] == p1[0][0]) ^ (o2[0][0] == p2[0][0])


def test_crossover_pcblx():
    # Tuning genes in [0, 1]; each child is sampled around its own parent within
    # alpha * |difference| (KEEL xPC_BLX), clipped to [0, 1]
    p1 = [np.ones(5), np.array([0.8, 0.95, 0.05])]
    p2 = [np.ones(5), np.array([0.7, 0.95, 0.0])]
    np.random.seed(0)
    for _ in range(50):
        o1, o2 = crossover(p1, p2, 1)
        np.testing.assert_equal(o1[0], p1[0])
        np.testing.assert_equal(o2[0], p2[0])
        assert 0.7 <= o1[1][0] <= 0.9 and 0.6 <= o2[1][0] <= 0.8
        assert o1[1][1] == o2[1][1] == 0.95      # equal genes do not change
        assert 0.0 <= o1[1][2] <= 0.1 and 0.0 <= o2[1][2] <= 0.05

def test_lateral_displacements_as_keel():
    centers = [0.0, 2.0, 6.0]          # gaps: 2 (left pair) and 4 (right pair)
    genes = [1.0, 0.25, 0.0]
    # first label: right gap; middle label moving left: left gap; last label: left gap
    np.testing.assert_allclose(lateral_displacements(centers, genes), [1.0, -0.5, -2.0])
    np.testing.assert_allclose(lateral_displacements(centers, [0.5, 0.75, 0.5]), [0.0, 1.0, 0.0])


def test_translate_partitions_uses_the_genes_of_each_variable():
    triangles = [[0, 0, 0, 2], [0, 2, 2, 6], [2, 6, 6, 6]]
    partitions = [fs.fuzzyVariable(f"x{v}", [fs.FS(f"L{i}", t, [0, 6]) for i, t in enumerate(triangles)])
                  for v in range(2)]
    genes = [0.5, 0.5, 0.5,     # variable 0: no change
             1.0, 0.5, 0.5]     # variable 1: first label moves right by half the gap (1.0)

    tuned = translate_ex_fuzzy_partitions(partitions, genes)
    
    params0 = [fset.membership_parameters for fset in tuned[0].linguistic_variables]
    params1 = [fset.membership_parameters for fset in tuned[1].linguistic_variables]
    np.testing.assert_allclose(params0, triangles)
    np.testing.assert_allclose(params1, [[1, 1, 1, 3], [0, 2, 2, 6], [2, 6, 6, 6]])
    # the original partitions are not modified
    np.testing.assert_allclose(partitions[1][0].membership_parameters, triangles[0])

@pytest.mark.parametrize("variant", ["paper", "keel"])
def test_stage3_counts_evaluations_and_returns_best(monkeypatch, variant):
    import src.ex_fuzzy_farchd.farchd_functions.stage3 as stage3_module
    from sklearn.datasets import load_iris
    from src.ex_fuzzy_farchd.common.fuzzy_partitions import uniform_triangular_fuzzy_variables
    from src.ex_fuzzy_farchd.farchd_functions.stage1 import stage1
    from src.ex_fuzzy_farchd.farchd_functions.stage2 import stage2

    X, y = load_iris(return_X_y=True)
    partitions = uniform_triangular_fuzzy_variables(X, n_labels=3)
    candidates = stage2(stage1(X, y, partitions, 0.05, 0.8, 3), X, y, partitions, 2)
    import pandas as pd
    y = pd.Series(y)

    calls = []
    original = stage3_module.chromosome_evaluation_exfuzzy

    def counting(*args, **kwargs):
        fitness = original(*args, **kwargs)
        calls.append(fitness)
        return fitness

    monkeypatch.setattr(stage3_module, "chromosome_evaluation_exfuzzy", counting)
    np.random.seed(0)
    pop, evaluations = 10, 200
    rule_base = stage3_module.stage3(candidates, X, y, partitions, {0: 0, 1: 1, 2: 2}, pop, evaluations, 30, 0.15, variant)

    # stops once the evaluation budget is used. The last generation may exceed it:ion may exceed it)
    # up to 4 evaluations per pair in the paper variant, plus a restart
    assert evaluations <= len(calls) < evaluations + 3 * pop    
    accuracy = np.mean(np.asarray(rule_base.predict(X)) == y.to_numpy())
    assert accuracy > 0.9

def test_stage3_rejects_unknown_variant():
    from src.ex_fuzzy_farchd.farchd_functions.stage3 import stage3

    with pytest.raises(ValueError):
        stage3([], np.zeros((1, 1)), np.zeros(1), [], {}, 2, 2, 30, .15, variant="other")
        
def _fitness_case():
    from src.ex_fuzzy_farchd.farchd_functions.Item import Item
    import pandas as pd

    triangles = [[0, 0, 0, 5], [0, 5, 5, 10], [5, 10, 10, 10]]
    partitions = [fs.fuzzyVariable("x0", [fs.FS(f"L{i}", t, [0, 10]) for i, t in enumerate(triangles)])]
    rules = [Item([[0, 0]], support=0.3, confidence=1.0, class_j="a"),
             Item([[0, 2]], support=0.3, confidence=1.0, class_j="b")]
    # third pattern is at the center of label 1: no rule covers it
    x = np.array([[0.0], [10.0], [5.0]])
    y = pd.Series(["a", "b", "b"])
    return rules, partitions, x, y, {"a": 0, "b": 1}


def test_fitness_paper_and_keel():
    from src.ex_fuzzy_farchd.farchd_functions.stage3 import chromosome_evaluation_exfuzzy

    rules, partitions, x, y, classes = _fitness_case()
    both = [np.array([1, 1]), np.array([0.5])]
    delta = 0.15

    paper = chromosome_evaluation_exfuzzy(both, rules, partitions, classes, x, y, delta, "paper")
    keel = chromosome_evaluation_exfuzzy(both, rules, partitions, classes, x, y, delta, "keel")
    keel_no_penalty = chromosome_evaluation_exfuzzy(both, rules, partitions, classes, x, y, delta, "keel",
                                                    rule_penalty=False)

    # paper: the uncovered pattern gets the default class ("b", the most frequent), so
    # 3 hits out of 3, minus one uncovered pattern
    np.testing.assert_allclose(paper, 3 / 3 - delta * 2 / 1 - 1)

    # keel: 2 covered hits out of 3, one uncovered pattern
    np.testing.assert_allclose(keel, 100 * 2 / 3 - delta * 2 / 1 - 5 * 1)
    np.testing.assert_allclose(keel_no_penalty, 100 * 2 / 3 - 5 * 1)


def test_fitness_penalizes_classes_without_rules():
    from src.ex_fuzzy_farchd.farchd_functions.stage3 import chromosome_evaluation_exfuzzy

    rules, partitions, x, y, classes = _fitness_case()
    only_a = [np.array([1, 0]), np.array([0.5])]

    keel = chromosome_evaluation_exfuzzy(only_a, rules, partitions, classes, x, y, 0.15, "keel")
    paper = chromosome_evaluation_exfuzzy(only_a, rules, partitions, classes, x, y, 0.15, "paper")

    # patterns 2 and 3 uncovered; class "b" has no rules.
    # keel: 1 covered hit. paper: the uncovered patterns get the default class "b" (hits)
    np.testing.assert_allclose(keel, 100 * 1 / 3 - 0.15 * 2 / 2 - 5 * 2 - 5 * 1)
    np.testing.assert_allclose(paper, 3 / 3 - 0.15 * 2 / 2 - 2 - 1)


def test_additive_combination_with_confidence_and_default_class():
    from src.ex_fuzzy_farchd.farchd_functions.Item import Item
    from src.ex_fuzzy_farchd.farchd_functions.stage3 import predict_from_matching

    items = [Item([[0, 0]], confidence=0.9, class_j="a"),
             Item([[0, 1]], confidence=0.5, class_j="b"),
             Item([[1, 1]], confidence=0.5, class_j="b")]
    classes = {"a": 0, "b": 1}
    matching = np.array([[1.0, 0.8, 0.5, 0.0],
                         [0.0, 1.0, 0.9, 0.0],
                         [0.0, 0.0, 0.0, 0.0]])
    # votes a: [0.9, 0.72, 0.45, 0]; votes b: [0, 0.5, 0.45, 0]
    paper = predict_from_matching(matching, items, classes, 2, default_class=1, variant="paper")
    keel = predict_from_matching(matching, items, classes, 2, default_class=1, variant="keel")

    np.testing.assert_array_equal(paper, [0, 0, 1, 1])   # tie and no match -> default class
    np.testing.assert_array_equal(keel, [0, 0, 0, -1])   # tie -> first class, no match -> -1


def test_gray_codes_match_real_to_gray():
    from src.ex_fuzzy_farchd.farchd_functions.stage3 import gray_codes

    rng = np.random.default_rng(0)
    genes = np.concatenate([[0.0, 0.5, 1.0, 1 / 2**30], rng.uniform(0, 1, 50)])
    for gene, code in zip(genes, gray_codes(genes, 30)):
        bits = np.array([int(b) for b in np.binary_repr(int(code), 30)])
        np.testing.assert_equal(bits, real_to_gray(gene - 0.5, 30))


@pytest.mark.parametrize("fuzzy_type", [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
def test_lateral_tuning_fast_path_matches_translated_partitions(fuzzy_type):
    import ex_fuzzy.utils as utils
    from sklearn.datasets import load_iris
    from src.ex_fuzzy_farchd.common.fuzzy_partitions import uniform_triangular_fuzzy_variables
    from src.ex_fuzzy_farchd.farchd_functions.Item import Item
    from src.ex_fuzzy_farchd.farchd_functions.stage3 import LateralTuning, rule_matching

    X, _ = load_iris(return_X_y=True)
    if fuzzy_type == fs.FUZZY_SETS.t1:
        partitions = uniform_triangular_fuzzy_variables(X, n_labels=5)
    else:
        partitions = utils.construct_partitions(X, fuzzy_type, n_partitions=3)
    n_labels = len(partitions[0].linguistic_variables)
    items = [Item([[0, 0], [2, n_labels - 1]]), Item([[1, 1]]), Item([[3, n_labels - 1], [1, 0]])]
    genes = np.random.default_rng(0).uniform(0, 1, n_labels * X.shape[1])

    fast = LateralTuning(partitions).rule_matching(items, genes, X)
    slow = rule_matching(items, translate_ex_fuzzy_partitions(partitions, genes), X)

    np.testing.assert_array_equal(fast, slow)
