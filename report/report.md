# X2 — Local explanations: SHAP vs LIME (California Housing)

> **Draft.** The numbers below come from a development run on a rebuilt copy of the dataset
> (207 districts have an imputed `AveBedrms`). Re-run `make train` on the official
> `fetch_california_housing()` data and update every number from `outputs/summary.json` before submitting.

## Setup

- **Data:** scikit-learn California Housing, 20,640 districts, 8 features, target = median house value ($100k).
  Random 80/20 split, seed 42 (16,512 train / 4,128 test).
- **Model:** `GradientBoostingRegressor` (300 trees, depth 5, learning rate 0.1, subsample 0.8, seed 42).
  Test RMSE 0.46 ($46k), MAE 0.31, R² 0.84 (train R² 0.92). Registered in MLflow as
  `california-housing-gbr@champion`; all figures and tables below are artifacts of that model version's run.
- **SHAP:** TreeSHAP (exact, path-dependent). Additivity holds: |base + Σ contributions − prediction| ≤ 2e-14
  on the whole test set. Base value = 2.07 (mean training prediction).
- **LIME:** `LimeTabularExplainer`, regression mode, quartile discretisation (default), 5,000 samples,
  training data as background. Weights are those of the binary "feature is in this bin" indicators, in $100k.
- **Explained set:** 50 test districts drawn with seed 42. Agreement uses LIME seed 0; stability uses seeds 0–9.
- **Cost:** SHAP ≈ 0.6 ms per district, LIME ≈ 40 ms per district (≈ 70× slower).

Global importance (mean |SHAP| on the test set): Latitude 0.54, Longitude 0.47, MedInc 0.40, AveOccup 0.20,
AveRooms 0.11, HouseAge 0.05, Population 0.03, AveBedrms 0.03.

![global importance](figures/shap_global_importance.png)

## Q1. How often do SHAP and LIME agree on the top-3 features?

| Shared top-3 features | 3 | 2 | 1 | 0 |
| --- | --- | --- | --- | --- |
| Districts (of 50) | 26 | 22 | 2 | 0 |

- They agree on the **full top-3 for 26/50 districts** and on at least 2 of 3 for 48/50.
- Spearman rank correlation of the 8 weights: median **0.90**.

![overlap](figures/agreement_top3_overlap.png) ![spearman](figures/agreement_spearman.png)

**A district where they disagree: 3638** (true value $185k, prediction $189k, overlap 1/3).

![district 3638](figures/compare_disagree_district_3638.png)

- SHAP: AveOccup −0.25, Latitude +0.23, MedInc −0.12, Longitude +0.05.
- LIME: Latitude +0.70, Longitude −0.58, AveRooms −0.21.

Why they differ:
1. **They answer different questions.** SHAP splits *prediction − average prediction* among the features,
   averaging over all orders in which features can be added. LIME fits a linear model on perturbed samples
   around the point, and each weight says how much the prediction changes when the feature *leaves its
   current quartile bin*. Neither is wrong; they measure different things.
2. **Latitude × longitude interaction.** The location effect is a 2-D shape (coast vs inland, see Q3). A linear
   model on separate latitude and longitude bins can only approximate it with two large weights of opposite
   sign that mostly cancel (+0.70 − 0.58 = +0.12). SHAP gives the same combined effect (+0.29) but split
   differently, so Longitude falls out of SHAP's top-3 and two large location weights push AveOccup out of LIME's.
3. **LIME's local model fits badly here:** local R² = 0.08 (median over the 50 districts: 0.35). A surrogate that
   explains 8% of the variance of the model around the point should not be trusted feature by feature.

## Q2. How stable is LIME across seeds?

| Distinct top-3 sets over 10 seeds | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Districts (of 50) | 31 | 12 | 6 | 1 |

- 31/50 districts get the same top-3 set on all 10 seeds; 19/50 (38%) change with the seed.
- On average the most common top-3 set appears in 87% of the 10 runs.

![stability](figures/lime_stability.png)

The instability is in the **third** slot, among features of similar weight. District 16160 (the least stable,
4 different top-3 sets): Latitude (≈ −1.66) and Longitude (≈ +1.54) are first and second on every seed; the
third place goes to MedInc on 6 seeds and to AveRooms, AveBedrms or HouseAge on the others, all with weights
between 0.05 and 0.2 that move from seed to seed.

![seed spread](figures/lime_seed_spread_district_16160.png)

**What it means for users.** If the app recomputes LIME on each visit, users in about 4 districts out of 10 could see their
"third reason" change on refresh, with no change in data or model. That undermines trust in all the reasons
shown. Options: fix the seed (hides the noise, does not remove it), raise `num_samples` and average several
seeds (more CPU), show only the top-1 or 2 features, or use TreeSHAP, which is exact, deterministic and ~70×
faster for this model. The `/explain` endpoint therefore returns SHAP by default.

## Q3. Latitude and longitude come out on top. What are they capturing?

- Location is first: Latitude and Longitude are the two largest mean |SHAP| features, and at least one is in
  the SHAP top-3 for all 50 districts (both: 36/50; for LIME both: 49/50).
- Neither has a meaning on its own. The latitude effect depends on longitude (left plot): at the same latitude,
  a coastal district gets a large positive contribution and an inland one a negative one. Summed, the two
  contributions draw the map of California (right plot): the Bay Area and the LA–San Diego coast are strongly
  positive, the Central Valley and the north are negative.

![location](figures/shap_location.png)

They are a **proxy for location value**: proximity to the coast, to the Bay Area and LA job markets, climate,
school districts, and other neighbourhood factors that are not in the 8 features.

**Is it a problem for this use?**
- For *prediction*, no: location really drives house prices ("location, location, location").
- For *explanation to users*, partly:
  1. A sentence such as "your latitude lowered the value by $50k" is not meaningful or actionable; the user cannot change their latitude.
  2. Splitting one 2-D effect into two numbers with opposite signs (as in district 3638) is confusing, and the
     split differs between SHAP and LIME.
  3. Location can encode neighbourhood demographics, which is a fairness concern if the estimate is used for lending.
- Better for users: group Latitude + Longitude into one "location" contribution (SHAP values are additive, so
  the sum is exact), or replace the raw coordinates by interpretable features such as distance to the coast or
  to the nearest large city.

## Summary

| | SHAP (TreeSHAP) | LIME |
| --- | --- | --- |
| Exact / additive | Yes (error 2e-14) | No (local R² median 0.35) |
| Deterministic | Yes | No: 19/50 districts change top-3 with the seed |
| Time per district | ~0.6 ms | ~40 ms |
| Agreement | full top-3 on 26/50, ≥2 of 3 on 48/50, median Spearman 0.90 | |

## Reproduce

`make up && make train && make demo`. All outputs are in `outputs/` and in MLflow (localhost:5000), under the
run of the registered model version.
