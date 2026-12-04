"""
Chi et al.'s fuzzy rule-based classifier with rule weights, as in KEEL Chi-RW.

Z. Chi, H. Yan, T. Pham. Fuzzy Algorithms with Applications to Image Processing
and Pattern Recognition. World Scientific, 1996.
H. Ishibuchi, T. Yamamoto. Rule weight specification in fuzzy rule-based
classification systems. IEEE Transactions on Fuzzy Systems 13(4), 2005.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules
from ex_fuzzy import eval_rules as evr
from ex_fuzzy import vis_rules
from ex_fuzzy import utils
from ex_fuzzy.evolutionary_fit import FitRuleBase

from src.ex_fuzzy_farchd.common.fuzzy_partitions import uniform_triangular_fuzzy_variables


RULE_WEIGHTS = ("PCF_IV", "PCF_II", "CF", "none")


def rule_weight_values(class_sums: np.ndarray, rule_weight: str = "PCF_IV") -> np.ndarray:
    """
    Weight that a rule would have for each possible class, as in KEEL Chi-RW.

    :param class_sums: sum of the compatibility degree of the rule antecedent with the
        training patterns of each class, shape (n_classes,).
    :param rule_weight: "PCF_IV" (penalized certainty factor IV, KEEL default),
        "PCF_II" (average penalized certainty factor), "CF" (certainty factor) or "none".
    :return: array (n_classes,) with the weight of the rule for each consequent class.
     """
    total = class_sums.sum()
    n_classes = len(class_sums)
    with np.errstate(divide="ignore", invalid="ignore"):
        if rule_weight == "CF":
            weights = class_sums / total
        elif rule_weight == "PCF_IV":
            weights = (class_sums - (total - class_sums)) / total
        elif rule_weight == "PCF_II":
            weights = (class_sums - (total - class_sums) / (n_classes - 1.0)) / total
        elif rule_weight == "none":
            weights = np.ones(n_classes)
        else:
            raise ValueError(f"Unknown rule_weight {rule_weight!r}; use one of {RULE_WEIGHTS}.")
    return np.nan_to_num(weights, nan=0.0)


def chi_rules(memberships: np.ndarray, y_idx: np.ndarray, n_classes: int,
              rule_weight: str = "PCF_IV"):
    """
    Chi et al.'s rule generation with rule weights, as in KEEL Chi-RW.

    Each pattern generates the rule whose antecedent takes, for each variable, the label
    with the highest membership and whose consequent is the class of the pattern. Rules
    with the same antecedent and different consequent are resolved by keeping the one
    with the highest weight (the first class found on ties), and rules whose weight is
    not positive are discarded. The compatibility degree uses the product t-norm.

    :param memberships: array (n_variables, n_labels, n_samples) with the membership of
        each pattern to each label of each variable.
    :param y_idx: class index (0..n_classes-1) of each pattern.
    :param n_classes: number of classes.
    :param rule_weight: see rule_weight_values.
    :return: (antecedents, consequents, weights): arrays (n_rules, n_variables),
        (n_rules,) and (n_rules,).
    """
    n_variables = memberships.shape[0]
    best_labels = np.argmax(memberships, axis=1).T  # (n_samples, n_variables)
    combos, first_seen, inverse = np.unique(best_labels, axis=0, return_index=True,
                                            return_inverse=True)
    inverse = np.ravel(inverse)
    antecedents, consequents, weights = [], [], []
    for k in np.argsort(first_seen):  # same order as the patterns, like KEEL
        combo = combos[k]
        compatibility = np.prod(memberships[np.arange(n_variables), combo, :], axis=0)
        class_sums = np.bincount(y_idx, weights=compatibility, minlength=n_classes)
        class_weights = rule_weight_values(class_sums, rule_weight)
        generating = np.where(inverse == k)[0]
        # classes of the patterns that generate this antecedent, in order of appearance
        _, order = np.unique(y_idx[generating], return_index=True)
        candidate_classes = y_idx[generating][np.sort(order)]
        best_class = candidate_classes[np.argmax(class_weights[candidate_classes])]
        if class_weights[best_class] > 0:
            antecedents.append(combo)
            consequents.append(best_class)
            weights.append(class_weights[best_class])
    return (np.array(antecedents, dtype=int).reshape(-1, n_variables),
            np.array(consequents, dtype=int), np.array(weights, dtype=float))


def create_rule_base(partitions, antecedents, consequents, weights,
                     consequent_names) -> rules.MasterRuleBase:
    """
    Builds an ex-fuzzy MasterRuleBase (one rule base per class) whose inference uses
    the rule weights (ds_mode=2): winning rule with compatibility x weight.
    """
    rule_bases = []
    for class_idx in range(len(consequent_names)):
        rule_lst = []
        for antecedent, weight in zip(antecedents[consequents == class_idx],
                                      weights[consequents == class_idx]):
            rule = rules.RuleSimple(list(antecedent), class_idx)
            rule.weight = weight
            rule_lst.append(rule)
        rule_base = rules.RuleBaseT1(antecedents=partitions, rules=rule_lst)
        rule_base.consequent = class_idx
        rule_bases.append(rule_base)
    return rules.MasterRuleBase(rule_bases, consequent_names, ds_mode=2)


def rule_base_from_data(X: np.ndarray, y_idx, fz_type_studied, consequent_names: list,
                        precomputed_partitions: list[fs.fuzzyVariable] = None,
                        rule_weight: str = "PCF_IV"):
    """
    Learns a Chi rule base from data.

    :param X: data, shape (n_samples, n_features).
    :param y_idx: class index (0..n_classes-1) of each sample.
    :param fz_type_studied: fuzzy set type, used only if the partitions are not given.
    :param consequent_names: names of the classes, in index order.
    :param precomputed_partitions: ex-fuzzy fuzzy variables. Only type-1 is supported.
    :param rule_weight: see rule_weight_values.
    :return: MasterRuleBase.
    """
    if precomputed_partitions is None:
        precomputed_partitions = utils.construct_partitions(X, fz_type_studied)
    if precomputed_partitions[0].fuzzy_type() != fs.FUZZY_SETS.t1:
        raise NotImplementedError("Chi is only implemented for type-1 fuzzy sets.")
    memberships = np.array(rules.compute_antecedents_memberships(precomputed_partitions, np.asarray(X)))
    y_idx = np.asarray(y_idx, dtype=int)
    antecedents, consequents, weights = chi_rules(memberships, y_idx, len(consequent_names), rule_weight)
    master_rule_base = create_rule_base(precomputed_partitions, antecedents, consequents, weights,
                                        consequent_names)
    # Samples that fire no rule are assigned the most frequent class
    master_rule_base.class_priors = np.bincount(y_idx, minlength=len(consequent_names)) / len(y_idx)
    return master_rule_base


class ChiFuzzyRulesClassifier(ClassifierMixin, BaseEstimator):
    """
    Chi et al.'s fuzzy rule-based classifier with rule weights (KEEL Chi-RW), as a
    scikit-learn estimator.

    :param n_labels: number of labels of the uniform triangular partitions built in
        fit when partitions is None.
    :param partitions: list of ex-fuzzy type-1 fuzzy variables, one per feature. If None
        (default), fit builds uniform triangular partitions with n_labels labels.
    :param rule_weight: "PCF_IV" (default, as KEEL), "PCF_II", "CF" or "none".
    :param verbose: if True, fit prints the number of rules.

    After fit: rule_base_ (ex-fuzzy MasterRuleBase), partitions_, classes_,
    n_features_in_ and eval_performance_ (ex-fuzzy evalRuleBase).
    """

    def __init__(self, n_labels: int = 3, partitions: list[fs.fuzzyVariable] = None,
                 rule_weight: str = "PCF_IV", verbose: bool = False) -> None:
        self.n_labels = n_labels
        self.partitions = partitions
        self.rule_weight = rule_weight
        self.verbose = verbose

    def fit(self, X, y, p_value_compute: bool = False, bootstrap_size: int = 1000):
        """
        Learns the rule base from the data.

        :param X: array-like or pandas DataFrame, shape (n_samples, n_features).
        :param y: labels, shape (n_samples,).
        :param p_value_compute: if True, computes the permutation and bootstrapping p-values.
        :param bootstrap_size: number of bootstrap samples for the p-values.
        :return: self.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.n_features_in_ = X.shape[1]
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        y_idx = np.ravel(y_idx)

        if self.partitions is None:
            self.partitions_ = uniform_triangular_fuzzy_variables(X, n_labels=self.n_labels)
            self._rename_labels(self.partitions_)
        else:
            self.partitions_ = self.partitions
 
        self.rule_base_ = rule_base_from_data(X, y_idx, fs.FUZZY_SETS.t1,
                                              [str(c) for c in self.classes_],
                                              self.partitions_, self.rule_weight)
        if self.verbose:
            print(f"Chi: {len(self.rule_base_.get_rules())} rules")

        self.eval_performance_ = evr.evalRuleBase(self.rule_base_, X, y_idx)
        self.eval_performance_.add_full_evaluation()
        if p_value_compute:
            self.p_value_validation(bootstrap_size)

        return self

    def p_value_validation(self, bootstrap_size: int = 100):
        """
        Computes the permutation and bootstrapping p-values for the classifier and its rules.

        :param bootstrap_size: integer. Number of bootstraps samples to use.
        """
        check_is_fitted(self, "rule_base_")
        self.p_value_class_structure_, self.p_value_feature_coalitions_ = \
            self.eval_performance_.p_permutation_classifier_validation()
        self.eval_performance_.p_bootstrapping_rules_validation(bootstrap_size)

    def predict(self, X):
        """
        Predicts the class of each sample with the winning rule (compatibility x weight).
        Samples that fire no rule get the most frequent training class.

        :param X: array-like or pandas DataFrame, shape (n_samples, n_features).
        :return: array (n_samples,) with labels as in the y given to fit.
        """
        check_is_fitted(self, "rule_base_")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        indices = np.asarray(self.rule_base_.winning_rule_predict(X)).astype(int)
        return self.classes_[indices]

    def print_rules(self, return_rules: bool = False):
        """Prints (or returns) the rules of the fitted rule base."""
        check_is_fitted(self, "rule_base_")
        return self.rule_base_.print_rules(return_rules)

    def plot_fuzzy_variables(self) -> None:
        """Plots the fuzzy partition of each variable."""
        check_is_fitted(self, "rule_base_")
        for fv in self.partitions_:
            vis_rules.plot_fuzzy_variable(fv)


    def get_rulebase(self) -> list[np.array]:
        """Returns the rule base as matrices (see ex-fuzzy get_rulebase_matrix)."""
        check_is_fitted(self, "rule_base_")
        return self.rule_base_.get_rulebase_matrix()

    @staticmethod
    def _rename_labels(partitions) -> None:
        """Names the labels Low, Medium, High... when there are between 2 and 5."""
        for fv in partitions:
            fuzzy_sets = fv.linguistic_variables
            # Same names that ex-fuzzy gives (Low, Medium, High... for 2 to 5 labels)
            if 2 <= len(fuzzy_sets) < len(FitRuleBase.vl_names):
                for fuzzy_set, name in zip(fuzzy_sets, FitRuleBase.vl_names[len(fuzzy_sets)]):
                    fuzzy_set.name = name
