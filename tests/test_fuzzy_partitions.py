#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 30 09:44:25 2022

@author: asier.urio
"""

import pytest
import numpy as np

from src.ex_fuzzy_farchd.common.fuzzy_partitions import (
    generate_fuzzy_partitions_array,
    generate_fuzzy_partitions_lims,
    label_for_data_array,
    membership_for_data_array,
    uniform_triangular_fuzzy_variables
    )


# Iris partitions used by several tests: sepal length and sepal width, 3 labels
IRIS_PARTITIONS = np.array([[[2.5, 4.3, 6.1],
                             [4.3, 6.1, 7.9],
                             [6.1, 7.9, 9.7]],
                            [[0.8, 2.0, 3.2],
                             [2.0, 3.2, 4.4],
                             [3.2, 4.4, 5.6]]])


def test_generate_fuzzy_partitions_array0():
    data = np.array([[1., 5.], [3., 2.], [2., 4.], [2., 8.]])
    partitions = generate_fuzzy_partitions_array(data, n_labels=3)
    expected_partitions = np.array([[[0.,  1.,  2.],
                                     [1.,  2.,  3.],
                                     [2.,  3.,  4.]],
                                    [[-1.,  2.,  5.],
                                     [2.,  5.,  8.],
                                     [5.,  8., 11.]]])
    np.testing.assert_equal(partitions, expected_partitions)


def test_generate_fuzzy_partitions_array():
    # Iris data
    data = np.array([[4.3, 2.0], [7.9, 4.4]])
    partitions = generate_fuzzy_partitions_array(data, n_labels=3)
    np.testing.assert_almost_equal(partitions, IRIS_PARTITIONS)


def test_generate_fuzzy_partitions_lims():
    # Iris data
    attrib_lims = np.array([[2.0, 4.4], [1.0, 6.9]])
    partitions = generate_fuzzy_partitions_lims(attrib_lims, n_labels=3)
    expected_partitions = np.array([[[0.8, 2.0, 3.2],
                                     [2.0, 3.2, 4.4],
                                     [3.2, 4.4, 5.6]],
                                    [[-1.95, 1.0, 3.95],
                                     [1.0, 3.95, 6.9],
                                     [3.95, 6.9, 9.85]]])
    np.testing.assert_almost_equal(partitions, expected_partitions)


def test_label_for_data():
    # Iris data
    data = np.array([[5.1, 3.5]])
    labels = label_for_data_array(data, IRIS_PARTITIONS)
    np.testing.assert_equal(labels, np.array([[0, 1]]))


def test_membership_for_data_array():
    # Iris data
    data = np.array([[7.9, 2.0]])
    labels = np.array([2, 0])
    memberships = membership_for_data_array(data, labels, IRIS_PARTITIONS)
    np.testing.assert_equal(memberships, np.array([[1, 1]]))


@pytest.mark.parametrize("value, expected", [
    (3.3, 0.4444444),  # inside the left slope
    (4.3, 1.0),        # peak
    (2.5, 0.0),        # left bound
    (2.0, 0.0),        # below the support
    (6.2, 0.0),        # above the support
])
def test_membership_for_data_single_triangle(value, expected):
    partitions = np.array([[[2.5, 4.3, 6.1]]])
    memberships = membership_for_data_array(np.array([[value]]), np.array([0]), partitions)
    np.testing.assert_almost_equal(memberships, np.array([[expected]]))

def test_uniform_triangular_fuzzy_variables():
    x = np.array([[2.0, 1.0], [4.4, 6.9], [3.0, 2.0]])
    variables = uniform_triangular_fuzzy_variables(x, n_labels=3)

    assert len(variables) == 2
    params = [list(fset.membership_parameters) for fset in variables[0].linguistic_variables]
    np.testing.assert_almost_equal(params, [[0.8, 2.0, 2.0, 3.2],
                                            [2.0, 3.2, 3.2, 4.4],
                                            [3.2, 4.4, 4.4, 5.6]])
    # Strong partition: memberships add up to 1 inside the domain
    values = np.linspace(2.0, 4.4, 7)
    total = sum(fset.membership(values) for fset in variables[0].linguistic_variables)
    np.testing.assert_almost_equal(total, np.ones_like(values))
