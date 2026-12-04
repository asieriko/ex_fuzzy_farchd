#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 31 11:20:26 2023

@author: asier.urio

Implementation of the 2011 paper:
A Fuzzy Association Rule-Based Classification Model for High-Dimensional
Problems with Genetic Rule Selection and Lateral Tuning

From:
    Jesús Alcalá-Fdez,
    Rafael Alcalá, and
    Francisco Herrera, Member, IEEE

IEEE TRANSACTIONS ON FUZZY SYSTEMS

DOI: 10.1109/TFUZZ.2011.2147794
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from src.ex_fuzzy_farchd.common.fuzzy_partitions import (
    uniform_triangular_fuzzy_variables,
    )
from src.ex_fuzzy_farchd.farchd_functions.stage3 import stage3
from src.ex_fuzzy_farchd.farchd_functions.stage2 import stage2
from src.ex_fuzzy_farchd.farchd_functions.stage1 import stage1


class FARCHD(ClassifierMixin, BaseEstimator):
    """
    FARCHD class to implement the FARCHD algorithm for fuzzy rule-based classification.

    A Fuzzy Association Rule-Based Classification Model for High-Dimensional
    Problems with Genetic Rule Selection and Lateral Tuning
    """
    # [ex_fuzzy.fuzzy_sets.fuzzyVaraible]
    def __init__(self, partitions: list=None, classes_dict: dict=None,
                 n_labels: int=5, max_depth: int=3, min_support: float=0.05,
                 maxconf: float=0.8, kt: int=2, pop: int=50,
                 evaluations: int=15000, BITSGENE: int=30, delta: float=0.2, verbose: bool=False, variant: str="paper"):

        # Algorithm parameters
        self.n_labels = n_labels
        self.max_depth = max_depth
        self.min_support = min_support
        self.maxconf = maxconf
        self.kt = kt
        self.pop = pop
        self.evaluations = evaluations
        self.BITSGENE = BITSGENE
        self.delta = delta
        # "paper": Alcala-Fdez et al. (2011); "keel": KEEL's implementation
        self.variant = variant
        self.verbose = verbose

        self.partitions = partitions
        self.classes_dict = classes_dict


    def fit(self, x, y):
        """
        Fit the FARCHD model to the data.

        Parameters:
        x (array-like or pandas.DataFrame): Input data, shape (n_samples, n_features).
        y (array-like or pandas.Series): Target labels, shape (n_samples,).

        Returns:
        elf: the fitted estimator. The learned rule base is in rules_,
        the fuzzy partitions used in partitions_ and the classes in classes_.
        """
        x = np.asarray(x)
        y = pd.Series(np.asarray(y))
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.unique(y)

        if self.partitions is None:
            # FIXME: check also categorical variables
            self.partitions_ = uniform_triangular_fuzzy_variables(x, n_labels=self.n_labels)
        else:
            self.partitions_ = self.partitions

        if self.classes_dict is None:
            self.classes_dict_ = {c: i for i, c in enumerate(self.classes_)}
        else:
            self.classes_dict_ = self.classes_dict

        items = stage1(x, y, self.partitions_, self.min_support, self.maxconf, self.max_depth)
        self._log(f"Stage 1: {len(items)} rules")
        items = stage2(items, x, y, self.partitions_, self.kt)
        self._log(f"Stage 2: {len(items)} rules")
        self.rules_ = stage3(items, x, y, self.partitions_, self.classes_dict_, self.pop, self.evaluations, self.BITSGENE, self.delta, self.variant)
        self._log(f"Stage 3: {sum(len(rule_base) for rule_base in self.rules_)} rules")
        return self
    
    def _log(self, message):
        if self.verbose:
            print(message)

    def predict(self, x):
        """
        Predict the class labels for the input data using the trained rules.

        Parameters:
        x (array-like or pandas.DataFrame): Input data, shape (n_samples, n_features)
        or a single sample of shape (n_features,).

        Returns:
        numpy.ndarray: Predicted class labels, with the same values as y in fit.
        """
        check_is_fitted(self, "rules_")
        x = np.asarray(x)
        if x.ndim == 1:
            x = np.expand_dims(x, axis=0)
        indices = np.asarray(self.rules_.predict(x)).astype(int)
        index_to_class = {i: c for c, i in self.classes_dict_.items()}
        return np.array([index_to_class[i] for i in indices])
