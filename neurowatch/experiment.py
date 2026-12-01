"""Shared Random Forest experiment settings and operating-point selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SEED
from .evaluation import evaluate

N_NEG = 200_000
RF_PARAMS = dict(n_estimators=300, max_features="sqrt", min_samples_leaf=5,
                 class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
THETAS = np.round(np.arange(0.05, 0.96, 0.05), 2)
KS = [1, 3, 5, 8]
FA_TARGET = 1.0
SELECTION_RULE = (f"maximise validation sensitivity subject to FA/h <= {FA_TARGET}; ties -> lower FA/h, "
                  "then lower median delay; if no setting meets the FA target, minimise FA/h")
CV_SELECTION_RULE = (f"maximise pooled event sensitivity subject to FA/h <= {FA_TARGET}; "
                     "ties -> lower FA/h, then lower median delay")
FALLBACK_RULE = ("if no setting meets FA/h target: minimise FA/h, then maximise pooled "
                 "event sensitivity, then minimise median detection delay")


def grid(win: pd.DataFrame, prob: np.ndarray, sz: pd.DataFrame, dur: pd.Series) -> pd.DataFrame:
    rows = []
    for k in KS:
        for theta in THETAS:
            metrics = evaluate(win, prob, sz, dur, theta=float(theta), k=k)
            metrics.pop("per_patient")
            rows.append({"k": k, "theta": float(theta), **metrics})
    return pd.DataFrame(rows)


def select_baseline(g: pd.DataFrame) -> pd.Series:
    """Keep the original baseline's selection behavior unchanged."""
    ok = g[g.fa_per_hour <= FA_TARGET]
    if len(ok):
        return ok.sort_values(["sensitivity", "fa_per_hour", "median_delay_s"],
                              ascending=[False, True, True]).iloc[0]
    return g.sort_values(["fa_per_hour", "sensitivity"], ascending=[True, False]).iloc[0]


def select_cv(g: pd.DataFrame) -> tuple[pd.Series, bool]:
    """Select a revised setting and report whether the FA target was achievable."""
    ok = g[g.fa_per_hour <= FA_TARGET]
    candidates = ok if len(ok) else g
    order = ["sensitivity", "fa_per_hour", "median_delay_s"]
    ascending = [False, True, True]
    if not len(ok):
        order = ["fa_per_hour", "sensitivity", "median_delay_s"]
        ascending = [True, False, True]
    return candidates.sort_values(order, ascending=ascending, na_position="last").iloc[0], bool(len(ok))
