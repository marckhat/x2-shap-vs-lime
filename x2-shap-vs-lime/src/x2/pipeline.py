"""End-to-end X2 pipeline: train, register, explain with SHAP and LIME, compare, log to MLflow.

Run:  python -m x2.pipeline   (MLFLOW_TRACKING_URI picks the server; default ./mlruns)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import plots
from .compare import rank_corr, stability, topk_overlap
from .config import (
    EXPERIMENT, FEATURES, GBR_PARAMS, LIME_NUM_SAMPLES, LIME_SEEDS, MODEL_ALIAS, MODEL_NAME,
    N_EXPLAIN, SEED, TEST_SIZE, TOP_K,
)
from .data import load_data, pick_explained, split
from .explainers import LimeExplainer, ShapExplainer, top_k

# Our own GradientBoosting model: its tree storage type is safe to load.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
OUT = Path(os.getenv("X2_OUT", "outputs"))


def names(idx) -> str:
    return ", ".join(FEATURES[i] for i in idx)


def train(X_train, y_train, X_test, y_test):
    model = GradientBoostingRegressor(**GBR_PARAMS).fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "test_r2": float(r2_score(y_test, pred)),
        "train_r2": float(r2_score(y_train, model.predict(X_train))),
    }
    return model, metrics


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    X_exp = pick_explained(X_test)
    y_exp = y_test.loc[X_exp.index]

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="gbr-train-and-explain") as run:
        # ---------- model ----------
        model, metrics = train(X_train, y_train, X_test, y_test)
        mlflow.log_params({**GBR_PARAMS, "seed": SEED, "test_size": TEST_SIZE,
                           "n_train": len(X_train), "n_test": len(X_test),
                           "n_explained": N_EXPLAIN, "top_k": TOP_K,
                           "lime_seeds": len(LIME_SEEDS), "lime_num_samples": LIME_NUM_SAMPLES,
                           "data_source": "csv" if os.getenv("X2_HOUSING_CSV") else "sklearn"})
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=MODEL_NAME,
            skops_trusted_types=TRUSTED_TYPES,
            input_example=X_test.head(3), signature=infer_signature(X_test, model.predict(X_test)),
        )
        version = str(info.registered_model_version)
        client = MlflowClient()
        client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)
        np.save(OUT / "lime_training_data.npy", X_train.to_numpy())
        mlflow.log_artifact(str(OUT / "lime_training_data.npy"), "explainer")
        print(f"model v{version} @{MODEL_ALIAS}: {metrics}")

        # ---------- SHAP ----------
        shap_exp = ShapExplainer(model)
        t0 = time.perf_counter()
        sv = shap_exp.explain(X_exp)
        shap_ms = (time.perf_counter() - t0) * 1000 / len(X_exp)
        pred_exp = model.predict(X_exp)
        add_err = np.abs(shap_exp.base_value + sv.sum(axis=1) - pred_exp)
        sv_test = shap_exp.explain(X_test)
        add_err_test = np.abs(shap_exp.base_value + sv_test.sum(axis=1) - model.predict(X_test))
        mean_abs = np.abs(sv_test).mean(axis=0)
        ranking = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": mean_abs}) \
            .sort_values("mean_abs_shap", ascending=False)
        ranking.to_csv(OUT / "shap_global_ranking.csv", index=False)
        pd.DataFrame(sv, columns=FEATURES, index=X_exp.index).assign(
            base_value=shap_exp.base_value, prediction=pred_exp, additivity_error=add_err,
        ).to_csv(OUT / "shap_values_50.csv", index_label="district")
        print(f"SHAP additivity: max error {add_err.max():.2e} (50), {add_err_test.max():.2e} (test)")

        # ---------- LIME ----------
        lime = LimeExplainer(model, X_train.to_numpy())
        t0 = time.perf_counter()
        lime_by_seed = np.stack([lime.explain_many(X_exp, seed=s) for s in LIME_SEEDS])  # (seeds, 50, 8)
        lime_ms = (time.perf_counter() - t0) * 1000 / lime_by_seed.shape[0] / len(X_exp)
        lw = lime_by_seed[0]
        lime_scores = [lime.explain_one(x, seed=0)[1]["score"] for x in X_exp.to_numpy()]
        pd.DataFrame(lw, columns=FEATURES, index=X_exp.index).assign(local_r2=lime_scores) \
            .to_csv(OUT / "lime_weights_50_seed0.csv", index_label="district")
        long = pd.DataFrame(
            [(s, d, *lime_by_seed[k, j]) for k, s in enumerate(LIME_SEEDS) for j, d in enumerate(X_exp.index)],
            columns=["seed", "district", *FEATURES],
        )
        long.to_csv(OUT / "lime_weights_all_seeds.csv", index=False)

        # ---------- agreement ----------
        rows = []
        for j, d in enumerate(X_exp.index):
            s, l = sv[j], lw[j]
            rows.append({
                "district": d,
                "true_value": float(y_exp.iloc[j]),
                "prediction": float(pred_exp[j]),
                "shap_top3": names(top_k(s)),
                "lime_top3": names(top_k(l)),
                "overlap": topk_overlap(s, l),
                "spearman": rank_corr(s, l),
                "lime_local_r2": lime_scores[j],
            })
        agree = pd.DataFrame(rows)
        agree.to_csv(OUT / "agreement.csv", index=False)

        # ---------- stability ----------
        st_rows = []
        for j, d in enumerate(X_exp.index):
            st = stability(lime_by_seed[:, j, :])
            st_rows.append({
                "district": d,
                "n_distinct_top3_sets": st["n_distinct_top3_sets"],
                "modal_top3": names(st["modal_top3"]),
                "modal_top3_share": st["modal_top3_share"],
            })
        stab = pd.DataFrame(st_rows)
        stab.to_csv(OUT / "lime_stability.csv", index=False)

        # ---------- figures ----------
        explanation = shap_exp.explanation(X_exp)
        explanation.feature_names = FEATURES
        worst = agree.sort_values(["overlap", "spearman"]).index[0]
        best = agree.sort_values(["overlap", "spearman"], ascending=False).index[0]
        unstable = stab.sort_values(["n_distinct_top3_sets", "modal_top3_share"],
                                    ascending=[False, True]).index[0]
        figs = [
            plots.global_importance(mean_abs, fig_dir / "shap_global_importance.png"),
            plots.beeswarm(explanation, fig_dir / "shap_beeswarm.png"),
            plots.overlap_hist(agree["overlap"].to_numpy(), fig_dir / "agreement_top3_overlap.png"),
            plots.corr_hist(agree["spearman"].to_numpy(), fig_dir / "agreement_spearman.png"),
            plots.stability_summary(stab["n_distinct_top3_sets"].to_numpy(), fig_dir / "lime_stability.png"),
            plots.location_dependence(X_test.to_numpy(), sv_test, fig_dir / "shap_location.png"),
        ]
        for tag, j in (("disagree", worst), ("agree", best)):
            d = X_exp.index[j]
            figs.append(plots.side_by_side(sv[j], lw[j], f"District {d}: overlap {agree.overlap[j]}/3, "
                                           f"Spearman {agree.spearman[j]:.2f}",
                                           fig_dir / f"compare_{tag}_district_{d}.png"))
            figs.append(plots.waterfall(explanation[j], f"SHAP, district {d}",
                                        fig_dir / f"shap_waterfall_{tag}_district_{d}.png"))
        d = X_exp.index[unstable]
        figs.append(plots.seed_spread(lime_by_seed[:, unstable, :], sv[unstable],
                                      f"District {d}: LIME weights over 10 seeds",
                                      fig_dir / f"lime_seed_spread_district_{d}.png"))

        # ---------- summary ----------
        counts = {k: int((agree.overlap == k).sum()) for k in range(TOP_K + 1)}
        summary = {
            "model_name": MODEL_NAME, "model_version": version, "run_id": run.info.run_id,
            **metrics,
            "shap_base_value": shap_exp.base_value,
            "shap_additivity_max_error_50": float(add_err.max()),
            "shap_additivity_max_error_test": float(add_err_test.max()),
            "shap_global_ranking": ranking["feature"].tolist(),
            "top3_overlap_counts": counts,
            "districts_full_top3_agreement": counts[TOP_K],
            "median_spearman": float(agree.spearman.median()),
            "lime_median_local_r2": float(np.median(lime_scores)),
            "lime_distinct_top3_sets_counts": {int(k): int(v) for k, v in
                                               stab.n_distinct_top3_sets.value_counts().sort_index().items()},
            "lime_districts_same_top3_all_seeds": int((stab.n_distinct_top3_sets == 1).sum()),
            "lime_mean_modal_top3_share": float(stab.modal_top3_share.mean()),
            "example_disagree_district": int(X_exp.index[worst]),
            "example_agree_district": int(X_exp.index[best]),
            "example_unstable_district": int(X_exp.index[unstable]),
            "shap_ms_per_district": shap_ms,
            "lime_ms_per_district": lime_ms,
        }
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
        mlflow.log_metrics({k: float(v) for k, v in summary.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in metrics})
        for f in OUT.glob("*.csv"):
            mlflow.log_artifact(str(f), "explanations/tables")
        mlflow.log_artifact(str(OUT / "summary.json"), "explanations")
        for f in figs:
            mlflow.log_artifact(str(f), "explanations/figures")
        for key in ("districts_full_top3_agreement", "median_spearman", "lime_mean_modal_top3_share"):
            client.set_model_version_tag(MODEL_NAME, version, key, str(round(summary[key], 3)))
        client.set_model_version_tag(MODEL_NAME, version, "explanations",
                                     f"runs:/{run.info.run_id}/explanations")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
