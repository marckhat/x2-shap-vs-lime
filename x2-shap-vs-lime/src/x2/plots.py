"""Figures for the report. Every function saves one PNG and returns its path."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shap  # noqa: E402

from .config import FEATURES, TOP_K  # noqa: E402

BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#a0aec0"


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def global_importance(mean_abs: np.ndarray, out: Path) -> Path:
    order = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([FEATURES[i] for i in order], mean_abs[order], color=BLUE)
    ax.set_xlabel("mean |SHAP value|  ($100k)")
    ax.set_title("Global importance: mean |SHAP| on the test set")
    return _save(fig, out)


def beeswarm(explanation, out: Path) -> Path:
    plt.figure(figsize=(7, 4.5))
    shap.plots.beeswarm(explanation, show=False, max_display=len(FEATURES))
    fig = plt.gcf()
    fig.suptitle("SHAP values of the 50 explained districts")
    return _save(fig, out)


def waterfall(explanation_row, title: str, out: Path) -> Path:
    plt.figure(figsize=(7, 4.5))
    shap.plots.waterfall(explanation_row, show=False, max_display=len(FEATURES))
    fig = plt.gcf()
    fig.suptitle(title)
    return _save(fig, out)


def side_by_side(shap_w, lime_w, title: str, out: Path) -> Path:
    y = np.arange(len(FEATURES))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, w, name, color in ((axes[0], shap_w, "SHAP", BLUE), (axes[1], lime_w, "LIME", ORANGE)):
        top = set(np.argsort(-np.abs(w))[:TOP_K])
        ax.barh(y, w, color=[color if i in top else GREY for i in range(len(w))])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{name} (top-{TOP_K} coloured)")
        ax.set_xlabel("contribution ($100k)")
    axes[0].set_yticks(y, FEATURES)
    axes[0].invert_yaxis()
    fig.suptitle(title)
    return _save(fig, out)


def overlap_hist(overlaps: np.ndarray, out: Path) -> Path:
    counts = [int((overlaps == k).sum()) for k in range(TOP_K + 1)]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(range(TOP_K + 1), counts, color=BLUE)
    ax.bar_label(bars)
    ax.set_xticks(range(TOP_K + 1))
    ax.set_xlabel(f"features shared by SHAP and LIME top-{TOP_K}")
    ax.set_ylabel("districts")
    ax.set_title(f"Top-{TOP_K} agreement on {len(overlaps)} districts")
    return _save(fig, out)


def corr_hist(rho: np.ndarray, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(rho, bins=np.linspace(-1, 1, 21), color=BLUE)
    ax.axvline(np.median(rho), color="black", ls="--", lw=1, label=f"median {np.median(rho):.2f}")
    ax.set_xlabel("Spearman rank correlation of the 8 weights, SHAP vs LIME")
    ax.set_ylabel("districts")
    ax.legend()
    return _save(fig, out)


def stability_summary(n_distinct: np.ndarray, out: Path) -> Path:
    values = range(1, int(n_distinct.max()) + 1)
    counts = [int((n_distinct == v).sum()) for v in values]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(list(values), counts, color=ORANGE)
    ax.bar_label(bars)
    ax.set_xticks(list(values))
    ax.set_xlabel("different top-3 sets over 10 LIME seeds")
    ax.set_ylabel("districts")
    ax.set_title("LIME stability (1 = same top-3 every time)")
    return _save(fig, out)


def seed_spread(weights_by_seed: np.ndarray, shap_w: np.ndarray, title: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([weights_by_seed[:, i] for i in range(len(FEATURES))], vert=False, tick_labels=FEATURES)
    ax.scatter(shap_w, np.arange(1, len(FEATURES) + 1), marker="x", color=BLUE, zorder=3, label="SHAP")
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("LIME weight over 10 seeds ($100k)")
    ax.legend()
    ax.set_title(title)
    return _save(fig, out)


def location_dependence(X, shap_values, out: Path) -> Path:
    lat, lon = FEATURES.index("Latitude"), FEATURES.index("Longitude")
    loc = shap_values[:, lat] + shap_values[:, lon]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sc = axes[0].scatter(X[:, lat], shap_values[:, lat], c=X[:, lon], s=4, cmap="viridis")
    fig.colorbar(sc, ax=axes[0], label="Longitude")
    axes[0].set_xlabel("Latitude")
    axes[0].set_ylabel("SHAP value of Latitude ($100k)")
    axes[0].set_title("Latitude effect depends on longitude")
    lim = np.percentile(np.abs(loc), 99)
    sc2 = axes[1].scatter(X[:, lon], X[:, lat], c=loc, s=4, cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(sc2, ax=axes[1], label="SHAP(Lat) + SHAP(Long)  ($100k)")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    axes[1].set_title("Location effect on the map")
    return _save(fig, out)
