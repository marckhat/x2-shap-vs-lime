import numpy as np
import pytest

from x2.compare import rank_corr, stability, topk_overlap
from x2.explainers import top_k


def test_top_k_uses_absolute_value():
    assert top_k([0.1, -5, 2, 0, 3], 3) == [1, 4, 2]


def test_overlap_counts_shared_features():
    a = np.array([5, 4, 3, 0, 0, 0, 0, 0.0])
    b = np.array([-5, 0, 3, 4, 0, 0, 0, 0.0])
    assert topk_overlap(a, b) == 2
    assert topk_overlap(a, a) == 3


def test_rank_corr():
    a = np.arange(8.0)
    assert rank_corr(a, a) == pytest.approx(1)
    assert rank_corr(a, -a) == pytest.approx(-1)


def test_stability_of_identical_runs_is_perfect():
    w = np.tile(np.array([3, 2, 1, 0, 0, 0, 0, 0.0]), (10, 1))
    st = stability(w)
    assert st["modal_top3_share"] == 1 and st["n_distinct_top3_sets"] == 1
    assert st["modal_top3"] == [0, 1, 2]


def test_stability_counts_distinct_sets():
    w = np.tile(np.array([3, 2, 1, 0, 0, 0, 0, 0.0]), (10, 1))
    w[:3, 3] = 5          # 3 seeds put feature 3 in the top-3
    st = stability(w)
    assert st["n_distinct_top3_sets"] == 2 and st["modal_top3_share"] == 0.7
