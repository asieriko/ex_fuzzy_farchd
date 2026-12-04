#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Feb 11 10:27:42 2023

@author: asier
"""
import pytest
import numpy as np

from src.ex_fuzzy_farchd.farchd_functions.stage3 import real_to_gray, gray_distance, crossover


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
    c1 = [np.ones(5), np.array([0.25, 0.45])]
    c2 = [np.ones(5), np.array([0.25, 0.45])]
    assert gray_distance(c1, c2, 30) == 0


def test_gray_distance_part1():
    c1 = [np.ones(5), np.array([0.25, 0.45])]
    c2 = [np.ones(5), np.array([0.25, 0.45])]
    c2[0][0] = 0
    c2[0][-1] = 0
    assert gray_distance(c1, c2, 30) == 2


def test_gray_distance_part2():
    c1 = [np.ones(5), np.array([0.5, 0.45])]
    c2 = [np.ones(5), np.array([-0.5, 0.45])]
    assert gray_distance(c1, c2, 30) == 1


def test_gray_distance_part22():
    c1 = [np.ones(5), np.array([0.25, 0.45])]
    c2 = [np.ones(5), np.array([0.0, 0.0])]
    assert gray_distance(c1, c2, 30) == 15


def test_crossover_hux():
    p1 = [np.ones(5), np.array([0.25, 0.45])]
    p2 = [np.ones(5), np.array([0.25, 0.45])]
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
    p1 = [np.ones(5), np.array([0.3, 0.45])]
    p2 = [np.ones(5), np.array([0.2, 0.45])]
    o1, o2 = crossover(p1, p2, 1)
    np.testing.assert_equal(o1[0], o2[0])
    np.testing.assert_equal(o1[0], p1[0])
    np.testing.assert_equal(o1[0], p2[0])
    assert p2[1][0] <= o1[1][0] <= p1[1][0]
