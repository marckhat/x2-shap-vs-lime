---
title: "X2 — Local explanations: SHAP vs LIME (California Housing)"
subtitle: "Machine Learning Operations · ESIB · Fall 2026"
author:
  - "Marc Khattar (231614) · Angela Nabhan (230850) · Kristy Tannoury (232547)"
---

# 1. Setup

| Item | Choice |
| --- | --- |
| Data | scikit-learn California Housing, 20,640 districts, 8 features, target in $100k |
| Split | Random 80/20, seed 42 (16,512 train / 4,128 test) |
| Model | Gradient boosting regressor (300 trees, depth 5, learning rate 0.1), seed 42 |
| Test performance | RMSE 0.460, MAE 0.304, R² 0.838 |
| Tracking | MLflow model `california-housing-gbr` v3 (`@champion`); all figures and tables logged as artifacts of its run |
| SHAP | TreeSHAP (`shap.TreeExplainer`) on 50 test districts |
| LIME | `LimeTabularExplainer` (regression, quartile bins, 5,000 samples) on the same 50 districts |
| Serving | FastAPI `/explain`: SHAP by default, LIME with `?method=lime`, returns `compute_ms` |

**Additivity check.** Base value (2.072) + SHAP contributions = prediction for every district; maximum
error 2.1 × 10⁻¹⁴ on the whole test set.

**Cost.** SHAP 0.72 ms per district, LIME 53.8 ms (≈ 75× slower).

**Global ranking (mean |SHAP|).** Latitude 0.54, Longitude 0.47, MedInc 0.40, AveOccup 0.20,
AveRooms 0.11, HouseAge 0.05, Population 0.03, AveBedrms 0.03.

![Global mean |SHAP| ranking](figures/shap_global_importance.png){width=65%}

# 2. Agreement between SHAP and LIME

| Shared top-3 features | 3 | 2 | 1 | 0 |
| --- | --- | --- | --- | --- |
| Districts (of 50) | 26 | 22 | 2 | 0 |

- SHAP and LIME agree on the full top-3 for **26 of 50 districts**, and on at least 2 features for 48.
- Median Spearman rank correlation of the weights: **0.90**.
- Most disagreements concern the third feature: LIME often ranks **Longitude** where SHAP ranks
  **AveOccup**.

![Top-3 overlap](figures/agreement_top3_overlap.png){width=48%} ![Spearman correlation](figures/agreement_spearman.png){width=48%}

**Example of disagreement: district 3638** (overlap 1/3, Spearman 0.43).

| | 1st | 2nd | 3rd |
| --- | --- | --- | --- |
| SHAP | AveOccup −0.25 | Latitude +0.23 | MedInc −0.12 |
| LIME | Latitude +0.70 | Longitude −0.58 | AveRooms −0.21 |

![District 3638: SHAP vs LIME](figures/compare_disagree_district_3638.png){width=85%}

Why they disagree:

1. **Different definitions.** SHAP splits the gap between the prediction and the average prediction
   among the features. A LIME weight is the effect of the feature lying in its current quartile bin,
   estimated by a local linear model.
2. **Latitude × longitude interaction.** The location effect depends on both coordinates together.
   LIME's linear model can only approximate it with two large opposite weights (+0.70 − 0.58), which push
   AveOccup out of its top-3.
3. **Poor local fit.** LIME's local R² is 0.08 for this district (median 0.35 over the 50). Districts
   with local R² below 0.15 reach full agreement in 2 of 9 cases, against 24 of 41 otherwise.

# 3. Stability of LIME

| Different top-3 sets over 10 seeds | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Districts (of 50) | 31 | 12 | 6 | 1 |

- **31 of 50 districts** keep the same top-3 over 10 seeds; **19 (38%)** change.
- The most common top-3 appears in 87% of runs on average.
- The changes affect the third place. In district 16160 (least stable), Latitude and Longitude are
  always first and second, while the third place moves between MedInc, AveRooms, AveBedrms and HouseAge,
  whose weights are close.

![LIME stability](figures/lime_stability.png){width=48%} ![District 16160 over 10 seeds](figures/lime_seed_spread_district_16160.png){width=48%}

**Implication for users.** For about 4 districts in 10, a user could see a different reason after
reloading the page, with no change in data or model, which undermines trust. TreeSHAP is exact and
deterministic, so `/explain` uses SHAP by default.

# 4. Latitude and longitude

- They are the two most important features, and at least one of them is in SHAP's top-3 for all 50
  districts.
- Their effect depends on each other: at the same latitude, coastal districts get a positive
  contribution and inland districts a negative one. Their summed contribution maps the high-value
  coastal areas (Bay Area, Los Angeles to San Diego) against the Central Valley and the north.

![Location effect](figures/shap_location.png){width=90%}

**What they capture.** Location value: proximity to the coast and to major job markets, climate and
neighbourhood quality, which are not among the 8 features.

**Is it a problem?** Not for prediction, since location drives prices. It is a problem for user-facing
explanations: "your latitude lowered the value" is not meaningful or actionable, the single 2-D effect
is split into two numbers that SHAP and LIME split differently, and location can act as a proxy for
neighbourhood demographics. Reporting latitude and longitude as one "location" contribution (exact for
SHAP, since contributions add up) would make the explanation clearer.

# 5. Conclusion

SHAP and LIME broadly agree (26/50 identical top-3, median rank correlation 0.90) but differ on the third
feature, mainly because of the latitude × longitude interaction. LIME's top-3 changes with the seed for
38% of districts. For this tree model, TreeSHAP is exact, deterministic and 75× faster, and is the
better choice for explanations shown to users.
