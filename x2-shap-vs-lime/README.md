# X2 — Local explanations: SHAP vs LIME (California Housing)

A gradient boosting regressor predicts the median house value of a California district.
Each prediction is explained two ways, TreeSHAP and LIME, and the project measures
how often they agree and how stable LIME is across random seeds.

## Quick start (Docker Compose, laptop CPU)

```bash
make up        # builds the image, starts MLflow (localhost:5000) and the API (localhost:8000)
make train     # trains, registers california-housing-gbr@champion, logs every explanation, reloads the API
make demo      # live demo of /explain (SHAP, then LIME with 5 seeds)
make test      # unit + API tests inside the container
```

Without make: `docker compose up -d --build mlflow api`, then `docker compose run --rm trainer`,
then `curl -X POST localhost:8000/reload`.

The trainer downloads the data with `sklearn.datasets.fetch_california_housing()`.
On a machine without internet, put the raw `housing.csv` (Hands-On ML repository) in `./data/` and run
`X2_HOUSING_CSV=/app/data/housing.csv docker compose run --rm trainer`; see `src/x2/data.py`.

## What runs

| Step | Where | Output |
| --- | --- | --- |
| Random 80/20 split, seed 42 | `data.py` | 16,512 train / 4,128 test districts |
| Gradient boosting regressor | `pipeline.py` | RMSE, MAE, R² logged; model registered, alias `@champion` |
| TreeSHAP on 50 test districts + whole test set | `explainers.py` | additivity check, global mean \|SHAP\| ranking |
| LIME tabular on the same 50, seeds 0–9 | `explainers.py` | weights per seed |
| Agreement | `compare.py` | top-3 overlap and Spearman rank correlation, per district |
| Stability | `compare.py` | number of distinct top-3 sets over 10 seeds, most common set and its share |

Every table and figure is logged in MLflow under the run that produced the registered model version
(`explanations/figures`, `explanations/tables`, `explanations/summary.json`), and the model version
carries tags with the headline numbers and a link to them.

## API

`POST /explain?method=shap|lime&seed=0&num_samples=5000` with the 8 features as JSON:

```bash
curl -X POST localhost:8000/explain -H 'content-type: application/json' \
  -d '{"MedInc":8.33,"HouseAge":41,"AveRooms":6.98,"AveBedrms":1.02,"Population":322,"AveOccup":2.56,"Latitude":37.88,"Longitude":-122.23}'
```

Returns the prediction (in $100k), the base value, every feature's contribution sorted by size,
the top-3, the SHAP additivity error (or LIME's local R² and bin conditions) and `compute_ms`.
Interactive docs: http://localhost:8000/docs. Also `/predict`, `/health`, `/reload`.

## Layout

```
src/x2/config.py       seed, split, N=50, LIME seeds and samples, model hyper-parameters
src/x2/data.py         loading and split
src/x2/explainers.py   SHAP and LIME wrappers (shared by pipeline and API)
src/x2/compare.py      agreement and stability metrics
src/x2/plots.py        report figures
src/x2/pipeline.py     the whole offline run, logged to MLflow
src/x2/api.py          FastAPI service
tests/                 pytest
scripts/demo_explain.sh
report/                report draft and figures
```
