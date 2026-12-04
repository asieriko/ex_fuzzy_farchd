import numpy as np
import pytest
import ex_fuzzy.fuzzy_sets as fs

from src.ex_fuzzy_farchd.Chi import ChiFuzzyRulesClassifier, chi_rules, rule_weight_values
from src.ex_fuzzy_farchd.common.fuzzy_partitions import uniform_triangular_fuzzy_variables


def test_rule_weight_values():
    class_sums = np.array([3.0, 1.0, 0.0])  # total = 4

    np.testing.assert_allclose(rule_weight_values(class_sums, "CF"), [0.75, 0.25, 0.0])
    # PCF_IV: (s_c - (total - s_c)) / total
    np.testing.assert_allclose(rule_weight_values(class_sums, "PCF_IV"), [0.5, -0.5, -1.0])
    # PCF_II: (s_c - (total - s_c) / (n_classes - 1)) / total
    np.testing.assert_allclose(rule_weight_values(class_sums, "PCF_II"), [0.625, -0.125, -0.5])
    np.testing.assert_allclose(rule_weight_values(class_sums, "none"), [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        rule_weight_values(class_sums, "other")


def test_conflicting_rules_keep_the_class_with_highest_weight():
    # One variable, two labels. Patterns 0-2 fall in label 0 (two of class 1, one of
    # class 0); pattern 3 falls in label 1 (class 0).
    memberships = np.array([[[1.0, 0.8, 0.6, 0.0],     # label 0
                             [0.0, 0.2, 0.4, 1.0]]])   # label 1
    y_idx = np.array([0, 1, 1, 0])

    antecedents, consequents, weights = chi_rules(memberships, y_idx, n_classes=2, rule_weight="CF")

    # Label 0: class sums [1.0, 1.4] -> class 1 wins with CF 1.4 / 2.4
    # Label 1: class sums [1.0, 0.6] -> class 0 with CF 1.0 / 1.6
    np.testing.assert_array_equal(antecedents, [[0], [1]])
    np.testing.assert_array_equal(consequents, [1, 0])
    np.testing.assert_allclose(weights, [1.4 / 2.4, 1.0 / 1.6])


def test_rules_with_non_positive_weight_are_discarded():
    memberships = np.array([[[1.0, 1.0, 1.0],
                             [0.0, 0.0, 0.0]]])
    y_idx = np.array([0, 1, 1])  # class 0 has PCF_IV < 0, class 1 > 0

    antecedents, consequents, weights = chi_rules(memberships, y_idx, n_classes=2, rule_weight="PCF_IV")

    np.testing.assert_array_equal(consequents, [1])
    np.testing.assert_allclose(weights, [1 / 3])


def test_chi_classifier_on_iris_with_text_labels():
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True)
    names = np.array(["setosa", "versicolor", "virginica"])
    partitions = uniform_triangular_fuzzy_variables(X, n_labels=3)
    model = ChiFuzzyRulesClassifier(partitions=partitions)

    assert model.fit(X, names[y]) is model
    y_pred = model.predict(X)

    assert set(y_pred) <= set(names)
    assert model.score(X, names[y]) > 0.9
    assert all(rule.weight > 0 for rule in model.rule_base_.get_rules())
    
def test_chi_default_partitions_and_sklearn_tools():
    from sklearn.base import clone
    from sklearn.datasets import load_wine
    from sklearn.exceptions import NotFittedError
    from sklearn.model_selection import cross_val_score

    X, y = load_wine(return_X_y=True)
    model = ChiFuzzyRulesClassifier(n_labels=3, rule_weight="CF")

    with pytest.raises(NotFittedError):
        model.predict(X)
    scores = cross_val_score(model, X, y, cv=3)
    assert np.all(scores > 0.8)

    model.fit(X, y)
    assert model.partitions is None and len(model.partitions_) == X.shape[1]
    assert [fset.name for fset in model.partitions_[0].linguistic_variables] == ["Low", "Medium", "High"]
    assert clone(model).get_params() == model.get_params()
