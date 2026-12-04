#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb 19 13:50:15 2023

@author: asier
"""
import numpy as np
import pandas as pd

# Functions for stage2

def calculate_all_memberships(x, partitions, variables, labels):
    all_memberships = []
    for var_idx, label_idx in zip(variables, labels):
        membership_values = partitions[var_idx].linguistic_variables[label_idx].membership(x[:, var_idx])
        # FIXME: How to deal with IT2, it returns  2 membership values (lower, upper)
        # _, t = membership_values.shape
        t = membership_values.ndim
        if t == 2:
            membership_values = np.mean(membership_values,axis=1)

        all_memberships.append(membership_values)

    # Convert to numpy array and calculate product across variables
    all_memberships = np.array(all_memberships).T  # Transpose to get shape (n_samples, n_variables)
    return all_memberships

def wWRAcc_f(rule, x, y, partitions, pattern_weight):
    N = len(y)
    variables, labels = rule.get_variables_labels()
    class_j = rule.class_j

    # Calculate membership values using ex_fuzzy variables
    all_memberships = calculate_all_memberships(x, partitions, variables, labels)
    x_var_lab = np.prod(all_memberships, axis=1)

    prod = (x_var_lab * pattern_weight)
    nA = prod.sum()
    nAC = prod[y == class_j].sum()
    nC = pattern_weight[y == class_j].sum()
    NC = sum(y == class_j)

    # FIXME: Check 0 divisiona and assign -1 to wWRAcc
    if nC == 0 or nA == 0:
        wWRAcc = -1
    else:
        wWRAcc = nAC/nC * (nAC/nA - NC/N)
    # NOTE: From KEEL source
    wWRAcc *= rule.confidence

    return wWRAcc

def matching_degrees(rules, x, partitions):
    """Matching degree of every rule with every pattern, shape (n_rules, n_patterns)."""
    degrees = np.empty((len(rules), x.shape[0]))
    for i, rule in enumerate(rules):
        variables, labels = rule.get_variables_labels()
        degrees[i] = np.prod(calculate_all_memberships(x, partitions, variables, labels), axis=1)
    return degrees


def wWRAcc_all(degrees, confidences, in_class, pattern_weight):
    """wWRAcc of every rule at once; same formula as wWRAcc_f.

    degrees: (n_rules, n_patterns) matching degrees.
    confidences: (n_rules,) rule confidences.
    in_class: (n_patterns,) boolean mask of the patterns of the rules' class.
    pattern_weight: (n_patterns,) current pattern weights.
    """
    N = len(in_class)
    weighted = degrees * pattern_weight
    nA = weighted.sum(axis=1)
    nAC = weighted[:, in_class].sum(axis=1)
    nC = pattern_weight[in_class].sum()
    NC = in_class.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        wWRAcc = nAC / nC * (nAC / nA - NC / N)
    wWRAcc = np.where((nC == 0) | (nA == 0), -1.0, wWRAcc)
    # NOTE: From KEEL source
    return wWRAcc * confidences

# Stage 2. Candidate Rule Prescreening
def stage2(rules, x, y, partitions, kt: int):
    selected_rules = []
    classes = np.unique(y)
    if isinstance(x, pd.DataFrame):
        x = x.to_numpy()
    for class_j in classes:
        candidate_rule_set = [rule for rule in rules if rule.class_j == class_j]
        if len(candidate_rule_set) == 0:
             continue
        in_class = (y == class_j)
        # The matching degrees do not change between iterations: compute them once
        degrees = matching_degrees(candidate_rule_set, x, partitions)
        confidences = np.array([rule.confidence for rule in candidate_rule_set])
        available = np.ones(len(candidate_rule_set), dtype=bool)
        pattern_count = np.zeros(y.shape)
        # 7. Set the weight of the patterns as 1
        pattern_weight = np.ones(y.shape)
        # 11. If any pattern has been covered less than kt times and there are
        # more rules in the candidate rule set
        while np.any(pattern_count[in_class] < kt) and available.any():
            # 8. Calculate the wWRAcc value for each rule
            wWRAcc = wWRAcc_all(degrees, confidences, in_class, pattern_weight)
            wWRAcc[~available] = -np.inf
            best_idx = int(np.argmax(wWRAcc))  # first maximum, as the original loop
            # 9. Select the best rule as part of the initial RB for Stage 3 and
            # remove it from the candidate rule set.
            selected_rules.append(candidate_rule_set[best_idx])
            selected_rules[-1].wwracc = wWRAcc[best_idx]
            available[best_idx] = False
            # Decrease the weight of the patterns covered by the selected rule
            covered = degrees[best_idx] > 0
            pattern_count = np.where(covered, pattern_count + 1, pattern_count)
            pattern_weight = np.where(pattern_count >= kt, 0, 1 / (pattern_count + 1))

    return selected_rules
