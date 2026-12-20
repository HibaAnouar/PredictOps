"""Turn risk scores into decisions by minimising an explicit error cost."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import COST_FN, COST_FP


def error_cost(fn, fp, cost_fn=COST_FN, cost_fp=COST_FP):
    """cost = cost_fn * FN + cost_fp * FP"""
    return cost_fn * fn + cost_fp * fp


def cost_table(y_true, scores, cost_fn=COST_FN, cost_fp=COST_FP):
    """One row per candidate threshold with its confusion counts and total cost."""
    rows = []
    for threshold in np.round(np.arange(0.005, 1.0, 0.005), 3):
        predictions = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(threshold),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "cost": int(error_cost(fn, fp, cost_fn, cost_fp)),
            }
        )
    return pd.DataFrame(rows)


def select_threshold(table):
    """Return the cheapest threshold; if several tie, take the middle one of them."""
    cheapest = table.loc[table["cost"] == table["cost"].min(), "threshold"].tolist()
    return cheapest[len(cheapest) // 2]


def sensitivity_analysis(y_true, scores, ratios=(5, 10, 25, 50, 100)):
    """Show how the chosen threshold moves when a missed failure costs more or less."""
    rows = []
    for ratio in ratios:
        table = cost_table(y_true, scores, cost_fn=ratio * COST_FP, cost_fp=COST_FP)
        threshold = select_threshold(table)
        row = table[table["threshold"] == threshold].iloc[0]
        rows.append(
            {
                "fn_to_fp_cost_ratio": ratio,
                "threshold": threshold,
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "cost_eur": int(row["cost"]),
            }
        )
    return pd.DataFrame(rows)
