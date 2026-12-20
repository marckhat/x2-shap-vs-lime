"""Agreement between SHAP and LIME, and stability of LIME across seeds."""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from .config import TOP_K
from .explainers import top_k


def topk_overlap(a, b, k: int = TOP_K) -> int:
    """Number of features shared by the top-k (by |weight|) of a and b: 0..k."""
    return len(set(top_k(a, k)) & set(top_k(b, k)))


def rank_corr(a, b) -> float:
    """Spearman correlation of two weight vectors over all features (signed weights)."""
    rho = spearmanr(a, b).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def stability(weights_by_seed: np.ndarray, k: int = TOP_K) -> dict:
    """weights_by_seed: (n_seeds, n_features) LIME weights for one district.

    How much does the top-k set vary across seeds: number of distinct sets, the most common
    one, and the share of seeds that give it.
    """
    sets = [frozenset(top_k(w, k)) for w in weights_by_seed]
    modal_set, modal_count = Counter(sets).most_common(1)[0]
    return {
        "n_distinct_top3_sets": len(set(sets)),
        "modal_top3": sorted(modal_set),
        "modal_top3_share": modal_count / len(sets),
    }
