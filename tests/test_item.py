#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 15 13:02:23 2023

@author: asier.urio
"""

import pytest
from src.ex_fuzzy_farchd.farchd_functions.Item import Item


@pytest.mark.parametrize("values_i, values_j, compatible", [
    ([[0, 1]], [[0, 2]], False),                  # size 1, same variable
    ([[0, 1]], [[1, 2]], True),                   # size 1, different variables
    ([[0, 1], [1, 1]], [[0, 2], [2, 1]], False),  # size 2, different prefix
    ([[0, 1], [1, 1]], [[0, 1], [2, 3]], True),   # size 2, same prefix
])
def test_item_compatible(values_i, values_j, compatible):
    assert Item(values_i).compatible(Item(values_j)) == compatible
