"""Fixed settings for the whole project. Change them here, nowhere else."""
import os

SEED = 42                 # split, model and choice of the 50 explained districts
TEST_SIZE = 0.20          # random 80/20 split
N_EXPLAIN = 50            # test districts explained by both methods
TOP_K = 3                 # size of the "top features" set compared between methods
LIME_SEEDS = list(range(10))   # stability: LIME re-run with these seeds
LIME_NUM_SAMPLES = 5000   # perturbations per LIME explanation

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET = "MedHouseVal"    # median house value, in units of $100,000

MODEL_NAME = os.getenv("X2_MODEL_NAME", "california-housing-gbr")
MODEL_ALIAS = os.getenv("X2_MODEL_ALIAS", "champion")
EXPERIMENT = os.getenv("X2_EXPERIMENT", "x2-shap-vs-lime")

GBR_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    random_state=SEED,
)
