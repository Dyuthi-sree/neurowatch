import numpy as np
import pandas as pd

from neurowatch.experiment import select_cv, select_baseline
from scripts.train_rf_cv import grouped_folds


def test_grouped_folds_keep_patients_together_and_cover_each_once():
    patients = np.repeat(["p1", "p2", "p3", "p4", "p5", "p6"], [2, 3, 1, 4, 2, 1])
    validation = []
    for train, valid in grouped_folds(patients, n_splits=3):
        assert not set(patients[train]) & set(patients[valid])
        validation.extend(patients[valid])
    assert sorted(validation) == sorted(patients)


def test_cv_selection_prefers_sensitivity_then_fa_then_delay():
    candidates = pd.DataFrame([
        {"k": 1, "theta": 0.1, "sensitivity": 0.8, "fa_per_hour": 0.8, "median_delay_s": 5.0},
        {"k": 3, "theta": 0.2, "sensitivity": 0.8, "fa_per_hour": 0.4, "median_delay_s": 8.0},
        {"k": 5, "theta": 0.3, "sensitivity": 0.8, "fa_per_hour": 0.4, "median_delay_s": 4.0},
        {"k": 8, "theta": 0.4, "sensitivity": 0.9, "fa_per_hour": 1.1, "median_delay_s": 2.0},
    ])
    chosen, target_met = select_cv(candidates)
    assert target_met
    assert chosen.k == 5


def test_cv_selection_records_fallback_when_target_is_unreachable():
    candidates = pd.DataFrame([
        {"k": 1, "theta": 0.1, "sensitivity": 0.9, "fa_per_hour": 2.0, "median_delay_s": 5.0},
        {"k": 3, "theta": 0.2, "sensitivity": 0.2, "fa_per_hour": 1.0 + 1e-8, "median_delay_s": 7.0},
        {"k": 5, "theta": 0.3, "sensitivity": 0.8, "fa_per_hour": 2.0, "median_delay_s": 3.0},
    ])
    chosen, target_met = select_cv(candidates)
    assert not target_met
    assert chosen.k == 3


def test_original_baseline_selector_is_unchanged():
    candidates = pd.DataFrame([
        {"k": 1, "theta": 0.1, "sensitivity": 0.9, "fa_per_hour": 2.0, "median_delay_s": 5.0},
        {"k": 3, "theta": 0.2, "sensitivity": 0.5, "fa_per_hour": 0.5, "median_delay_s": 7.0},
    ])
    assert select_baseline(candidates).k == 3
