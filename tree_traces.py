"""Trace both fitted ensembles on one account and check the arithmetic against each library."""
import json

import numpy as np
import xgboost as xgb
from scipy.special import expit, logit

from evaluation import calibrate

DRAWN_DEPTH = 4  # Levels of decisions shown in the animations.


def forest_layout(tree):
    """List the nodes in the top levels. The children of node k are 2k (left) and 2k + 1 (right)."""
    structure, nodes, pending = tree.tree_, [], [(0, 1)]
    while pending:
        node, position = pending.pop()
        nodes.append(position)
        left, right = structure.children_left[node], structure.children_right[node]
        if left != right and position < 1 << DRAWN_DEPTH:
            pending += [(left, 2 * position), (right, 2 * position + 1)]
    return sorted(nodes)


def boosted_layout(tree):
    nodes, pending = [], [(tree, 1)]
    while pending:
        node, position = pending.pop()
        nodes.append(position)
        if "leaf" not in node and position < 1 << DRAWN_DEPTH:
            children = {child["nodeid"]: child for child in node["children"]}
            pending += [(children[node["yes"]], 2 * position), (children[node["no"]], 2 * position + 1)]
    return sorted(nodes)


def forest_walk(tree, row, columns):
    """A scikit-learn split goes left for <= and right for >."""
    structure = tree.tree_
    node, decisions = 0, []
    while structure.children_left[node] != structure.children_right[node]:
        index = structure.feature[node]
        threshold = float(structure.threshold[node])
        observed = float(row.iloc[0, index])
        left = observed <= threshold
        decisions.append([columns[index], observed, "<=" if left else ">", threshold])
        node = structure.children_left[node] if left else structure.children_right[node]
    counts = structure.value[node, 0]
    return decisions, float(counts[1] / counts.sum())


def boosted_walk(tree, row):
    """An XGBoost numeric split follows its 'yes' child for a strict < comparison."""
    node, decisions = tree, []
    while "leaf" not in node:
        name, threshold = node["split"], node["split_condition"]
        observed = float(row[name].iloc[0])
        left = observed < threshold
        decisions.append([name, observed, "<" if left else ">=", threshold])
        child_id = node["yes" if left else "no"]
        node = next(child for child in node["children"] if child["nodeid"] == child_id)
    return decisions, int(node["nodeid"]), float(node["leaf"])


def trace_models(saved, row):
    traces = {}
    for key, bundle in saved["models"].items():
        model = bundle["estimator"]
        x = row[bundle["features"]]
        paths, values, layouts = [], [], []
        if key == "random_forest":
            for tree in model.estimators_:
                path, value = forest_walk(tree, x, bundle["features"])
                layouts.append(forest_layout(tree))
                paths.append(path)
                values.append(value)
            # The prefix at k is the mean of the first k leaf probabilities.
            prefix = np.cumsum(values) / np.arange(1, len(values) + 1)
            base = None
        else:
            booster = model.get_booster()
            config = json.loads(booster.save_config())["learner"]["learner_model_param"]
            base = float(logit(float(config["base_score"].strip("[]"))))
            leaves = booster.predict(xgb.DMatrix(x), pred_leaf=True)[0]
            for i, tree in enumerate(booster.get_dump(dump_format="json")):
                tree = json.loads(tree)
                layouts.append(boosted_layout(tree))
                path, leaf_id, adjustment = boosted_walk(tree, x)
                if leaf_id != leaves[i]:
                    raise ValueError("The displayed path differs from XGBoost's fitted leaf.")
                paths.append(path)
                values.append(adjustment)
            # The fitted leaf values already include the learning rate.
            prefix = expit(base + np.cumsum(values))
        expected = float(model.predict_proba(x)[0, 1])
        np.testing.assert_allclose(prefix[-1], expected, atol=2e-6)
        traces[key] = {"trees": len(values), "base_log_odds": base, "tree_outputs": values,
                       "prefix_risks": prefix.tolist(), "paths": paths, "layouts": layouts, "raw_risk": expected,
                       "calibrated_risk": float(calibrate(bundle["calibrator"], [expected])[0])}
    return traces
