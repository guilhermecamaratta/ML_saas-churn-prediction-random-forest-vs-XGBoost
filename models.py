"""Three model families and the small set of settings that validation chooses from."""
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# max_iter is one of the choices: stopping early is a form of regularization, not a failure.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

GRIDS = {
    "random_forest": {"max_depth": [6, 12, None], "min_samples_leaf": [1, 3, 10], "max_features": [3, 6]},
    "xgboost": {"max_depth": [3, 5], "n_estimators": [100, 300], "learning_rate": [0.05, 0.1],
                "min_child_weight": [1, 5]},
    "mlp": {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2, 1.0], "max_iter": [150, 500]},
}


def candidates(key):
    return list(ParameterGrid(GRIDS[key]))


def make_model(key, options, seed, jobs):
    if key == "random_forest":
        # Many trees on bootstrap samples; their leaf probabilities are averaged.
        return RandomForestClassifier(n_estimators=120, random_state=seed, n_jobs=jobs, **options)
    if key == "xgboost":
        # Trees are added in sequence, each adjusting the previous log-odds.
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                             colsample_bytree=0.85, device="cpu", random_state=seed, n_jobs=jobs, **options)
    # A multilayer perceptron takes the nine tabular inputs directly. Its scaler lives in the
    # pipeline, so fitting on the training rows is the only time means and deviations are learned.
    return make_pipeline(StandardScaler(), MLPClassifier(random_state=seed, **options))
