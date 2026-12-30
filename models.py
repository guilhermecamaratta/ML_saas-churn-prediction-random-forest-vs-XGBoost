"""The two candidates use the same features, target and chronological splits."""
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def make_models(seed, jobs):
    # Bagging: each tree learns from its own bootstrap sample. A random subset
    # of features is considered at each split. Averaging the fitted trees' leaf
    # probabilities reduces sensitivity to the particular rows in one sample.
    forest = RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=45,
                                    max_features="sqrt", max_samples=0.75, bootstrap=True,
                                    random_state=seed, n_jobs=jobs)
    # Boosting: each new tree learns an adjustment to the previous ensemble's
    # log-odds. The learning rate shrinks each adjustment. Histogram splits
    # keep fitting practical on a CPU. Every tree sees all rows: XGBoost's row subsampling
    # depends on the number of threads, so it would change the model between machines. Both models learn at the observed class mix.
    boosted = XGBClassifier(n_estimators=160, max_depth=4, learning_rate=0.055,
                            min_child_weight=10, colsample_bytree=0.85,
                            objective="binary:logistic", eval_metric="logloss",
                            tree_method="hist", device="cpu", random_state=seed, n_jobs=jobs)
    return {"random_forest": forest, "xgboost": boosted}
