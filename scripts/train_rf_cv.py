#!/usr/bin/env python
"""Patient-grouped OOF RF channel comparison and locked test evaluation.

The original scripts/train_rf.py baseline and its output files are not modified by
this runner. Channel ranks are derived from training-fold RF impurity importance;
outer-fold models then use fold-specific nested montages for OOF estimates.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from neurowatch.config import CACHE, CHANNELS_18, FIGURES, RESULTS, SEED  # noqa: E402
from neurowatch.evaluation import evaluate  # noqa: E402
from neurowatch.experiment import (CV_SELECTION_RULE, FALLBACK_RULE, FA_TARGET, N_NEG, RF_PARAMS,  # noqa: E402
                                   grid, select_cv)
from neurowatch.features import columns_for_channels  # noqa: E402

N_FOLDS = 6
MONTAGES = (18, 8, 4)
PREDICTION_CHUNK = 20_000


def grouped_folds(patients: np.ndarray, n_splits: int = N_FOLDS):
    """Yield row indices with patient groups kept wholly inside one fold."""
    groups = np.asarray(patients).astype(str)
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"{n_splits} folds require at least {n_splits} unique patients")
    splitter = GroupKFold(n_splits=n_splits)
    rows = np.arange(len(groups))
    for train_idx, valid_idx in splitter.split(rows, groups=groups):
        train_patients = set(groups[train_idx])
        valid_patients = set(groups[valid_idx])
        if train_patients & valid_patients:
            raise AssertionError("patient appears in both sides of a CV fold")
        yield train_idx, valid_idx


def _sample_training_rows(train_idx: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, int, int]:
    positive = train_idx[y[train_idx] == 1]
    negative = train_idx[y[train_idx] == 0]
    rng = np.random.default_rng(seed)
    sampled_negative = np.sort(rng.choice(negative, min(N_NEG, len(negative)), replace=False))
    return np.sort(np.r_[positive, sampled_negative]), len(positive), len(negative)


def _predict(model: RandomForestClassifier, X: np.ndarray, rows: np.ndarray,
             columns: list[int]) -> np.ndarray:
    return np.concatenate([
        model.predict_proba(np.asarray(X[chunk][:, columns]))[:, 1]
        for chunk in np.array_split(rows, max(1, int(np.ceil(len(rows) / PREDICTION_CHUNK))))
        if len(chunk)
    ])


def _fit(X: np.ndarray, y: np.ndarray, sampled_rows: np.ndarray,
         columns: list[int]) -> RandomForestClassifier:
    return RandomForestClassifier(**RF_PARAMS).fit(
        np.asarray(X[sampled_rows][:, columns]), y[sampled_rows]
    )


def _check_data(win: pd.DataFrame, split: dict[str, str]) -> pd.DataFrame:
    if not {"patient", "split", "record", "start_s", "label"}.issubset(win.columns):
        raise ValueError("windows.parquet is missing required columns")
    win = win.reset_index(drop=True)
    if win.groupby("patient", observed=True).split.nunique().gt(1).any():
        raise ValueError("a patient occurs in more than one development/test split")
    observed = win.groupby("patient", observed=True).split.first().astype(str).to_dict()
    if observed != split:
        raise ValueError("cached patient split differs from results/split.json")
    if win.groupby("record", observed=True).patient.nunique().gt(1).any():
        raise ValueError("a recording is assigned to multiple patients")
    return win


def _channel_columns(channels: list[str]) -> list[int]:
    return columns_for_channels(channels, CHANNELS_18)


def _patient_metrics(win: pd.DataFrame, prob: np.ndarray, sz: pd.DataFrame,
                     dur: pd.Series, theta: float, k: int) -> dict:
    return evaluate(win, prob, sz, dur, theta=theta, k=k)


def _unavailable_delays(metrics: dict) -> dict:
    if metrics["n_detected"] == 0:
        metrics["median_delay_s"] = "unavailable"
    for patient in metrics.get("per_patient", {}).values():
        if patient["n_detected"] == 0:
            patient["median_delay_s"] = "unavailable"
    return metrics


def main() -> None:
    started = time.time()
    win_path, feature_path = CACHE / "windows.parquet", CACHE / "features.npy"
    if not win_path.exists() or not feature_path.exists():
        raise FileNotFoundError(
            "Feature cache is missing. Build it after downloading the dataset: "
            "python scripts/build_cache.py --workers 8"
        )
    win = pd.read_parquet(win_path)
    split = json.loads((RESULTS / "split.json").read_text())["patient_split"]
    win = _check_data(win, split)
    X = np.load(feature_path, mmap_mode="r")
    if X.shape != (len(win), 18 * 6):
        raise ValueError(f"expected {(len(win), 108)} aligned features, got {X.shape}")
    rec = pd.read_csv(RESULTS / "recordings.csv")
    dur = rec.set_index("record").duration_s
    sz = pd.read_csv(RESULTS / "seizures.csv")
    sz = sz[sz.included]

    dev_rows = np.flatnonzero(win.split.astype(str).isin(["train", "val"]).to_numpy())
    test_rows = np.flatnonzero((win.split.astype(str) == "test").to_numpy())
    dev = win.iloc[dev_rows].reset_index(drop=True)
    y = win.label.to_numpy()
    fold_importance = []
    oof = {n: np.full(len(dev), np.nan, dtype=np.float32) for n in MONTAGES}
    fold_summary = []

    for fold, (train_idx, valid_idx) in enumerate(
            grouped_folds(dev.patient.astype(str).to_numpy()), start=1):
        train_global = dev_rows[train_idx]
        valid_global = dev_rows[valid_idx]
        sampled, n_pos, n_neg = _sample_training_rows(train_global, y, SEED + fold)
        full_cols = _channel_columns(CHANNELS_18)
        full_model = _fit(X, y, sampled, full_cols)
        by_channel = full_model.feature_importances_.reshape(18, 6).sum(axis=1)
        fold_importance.append(by_channel)
        rank = np.lexsort((np.arange(len(CHANNELS_18)), -by_channel))
        fold_channels = {18: CHANNELS_18, 8: [CHANNELS_18[i] for i in rank[:8]],
                         4: [CHANNELS_18[i] for i in rank[:4]]}
        oof[18][valid_idx] = _predict(full_model, X, valid_global, full_cols)
        for n in (8, 4):
            channels = fold_channels[n]
            columns = _channel_columns(channels)
            model = _fit(X, y, sampled, columns)
            oof[n][valid_idx] = _predict(model, X, valid_global, columns)
        fold_summary.append({
            "fold": fold, "train_patients": sorted(dev.iloc[train_idx].patient.astype(str).unique()),
            "validation_patients": sorted(dev.iloc[valid_idx].patient.astype(str).unique()),
            "n_train_positive": n_pos, "n_train_negative_total": n_neg,
            "n_train_negative_sampled": len(sampled) - n_pos,
            "fold_top8": fold_channels[8], "fold_top4": fold_channels[4],
        })
        print(f"fold {fold}/{N_FOLDS}: {len(fold_summary[-1]['train_patients'])} train patients, "
              f"{len(fold_summary[-1]['validation_patients'])} validation patients", flush=True)

    if any(not np.isfinite(p).all() for p in oof.values()):
        raise AssertionError("OOF predictions do not cover every development window")

    importance = np.mean(fold_importance, axis=0)
    rank = np.lexsort((np.arange(len(CHANNELS_18)), -importance))
    final_channels = {
        18: list(CHANNELS_18),
        8: [CHANNELS_18[i] for i in rank[:8]],
        4: [CHANNELS_18[i] for i in rank[:4]],
    }
    dev_sz = sz[sz.patient.isin(dev.patient.astype(str).unique())]
    dev_dur = dur[dur.index.isin(dev.record.astype(str).unique())]
    oof_grid, selected = {}, {}
    lock = {
        "protocol": "patient-grouped out-of-fold selection; revised evaluation of previously inspected held-out cohort",
        "seed": SEED, "n_folds": N_FOLDS, "rf_params": RF_PARAMS,
        "negative_sampling_per_fit": N_NEG, "candidate_k": [1, 3, 5, 8],
        "candidate_theta": [float(x) for x in np.round(np.arange(0.05, 0.96, 0.05), 2)],
        "selection_rule": CV_SELECTION_RULE, "fallback_rule": FALLBACK_RULE,
        "ranking_method": "mean channel-summed RF impurity importance, fitted only on each fold's training patients",
        "folds": fold_summary, "channel_importance_mean": {
            channel: float(importance[i]) for i, channel in enumerate(CHANNELS_18)
        },
        "channel_sets": {str(n): channels for n, channels in final_channels.items()},
        "selected": {},
    }
    for n in MONTAGES:
        oof_grid[n] = grid(dev, oof[n], dev_sz, dev_dur)
        choice, target_met = select_cv(oof_grid[n])
        selected[n] = {"k": int(choice.k), "theta": float(choice.theta),
                       "development_fa_target_met": target_met}
        lock["selected"][str(n)] = selected[n]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "revised_rf_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    for n in MONTAGES:
        oof_grid[n].assign(channels=n).to_csv(RESULTS / f"revised_rf{n}_oof_grid.csv", index=False)
        pred = dev[["record", "patient", "start_s", "label"]].copy()
        pred["prob"] = oof[n]
        pred.to_parquet(RESULTS / f"revised_rf{n}_oof_predictions.parquet", index=False)

    test = win.iloc[test_rows].reset_index(drop=True)
    test_sz = sz[sz.patient.isin(test.patient.astype(str).unique())]
    test_dur = dur[dur.index.isin(test.record.astype(str).unique())]
    results = {
        "protocol": lock["protocol"], "seed": SEED, "n_folds": N_FOLDS,
        "test_cohort_status": "previously inspected held-out cohort; settings locked from development OOF only",
        "changed_from_baseline": [
            "alert settings selected from 6-fold OOF predictions over all 18 development patients",
            "final RF refit uses all 18 development patients, rather than the original 14 training patients",
        ],
        "models": {},
    }
    for n in MONTAGES:
        channels = final_channels[n]
        columns = _channel_columns(channels)
        train_rows = dev_rows
        sampled, n_pos, n_neg = _sample_training_rows(train_rows, y, SEED)
        model = _fit(X, y, sampled, columns)
        prob = _predict(model, X, test_rows, columns)
        choice = selected[n]
        metrics = _unavailable_delays(_patient_metrics(
            test, prob, test_sz, test_dur, choice["theta"], choice["k"]
        ))
        labels = test.label.to_numpy()
        result = {
            "channels": channels, "n_channels": n, "selected": choice,
            "n_train_positive": n_pos, "n_train_negative_total": n_neg,
            "n_train_negative_sampled": len(sampled) - n_pos,
            "test_event": metrics,
            "test_window_auroc": float(roc_auc_score(labels, prob)),
            "test_window_auprc": float(average_precision_score(labels, prob)),
            "per_patient": metrics["per_patient"],
        }
        results["models"][str(n)] = result
        pred = test[["record", "patient", "start_s", "label"]].copy()
        pred["prob"] = prob
        pred.to_parquet(RESULTS / f"revised_rf{n}_test_predictions.parquet", index=False)
        print(f"test RF-{n}: {metrics['n_detected']}/{metrics['n_seizures']} seizures, "
              f"{metrics['fa_per_hour']:.3f} FA/h")

    baseline_sensitivity = results["models"]["18"]["test_event"]["sensitivity"]
    for model in results["models"].values():
        model["sensitivity_change_vs_rf18_pp"] = (
            model["test_event"]["sensitivity"] - baseline_sensitivity
        ) * 100.0
    results["patient_bootstrap"] = _patient_bootstrap(results["models"])
    results["runtime_seconds"] = round(time.time() - started, 1)
    (RESULTS / "revised_rf_comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    _write_csv(results)
    _plot(oof_grid, selected)
    _write_summary(results)


def _write_csv(results: dict) -> None:
    rows = []
    for n, model in results["models"].items():
        event = model["test_event"]
        rows.append({
            "model": "Random Forest", "channels_n": int(n), "channels": ";".join(model["channels"]),
            "k": model["selected"]["k"], "theta": model["selected"]["theta"],
            "selection_split": "development OOF", "seizures_detected": event["n_detected"],
            "seizures_total": event["n_seizures"], "event_sensitivity": event["sensitivity"],
            "sensitivity_change_vs_rf18_pp": model["sensitivity_change_vs_rf18_pp"],
            "false_alarms_per_hour": event["fa_per_hour"],
            "median_detection_delay_s": (
                event["median_delay_s"] if event["n_detected"] else "unavailable"
            ),
            "window_auroc": model["test_window_auroc"], "window_auprc": model["test_window_auprc"],
        })
    pd.DataFrame(rows).to_csv(RESULTS / "revised_rf_comparison.csv", index=False)


def _patient_bootstrap(models: dict, n_resamples: int = 10_000) -> dict:
    patients = sorted(set.intersection(*[
        set(model["per_patient"]) for model in models.values()
    ]))
    if not patients:
        raise ValueError("no shared test patients are available for patient bootstrap")
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(0, len(patients), size=(n_resamples, len(patients)))
    output = {}
    sensitivity_samples = {}
    fa_samples = {}
    for n, model in models.items():
        patient_metrics = model["per_patient"]
        sensitivities, false_alarm_rates = [], []
        for sample in sampled:
            selected = [patient_metrics[patients[i]] for i in sample]
            seizures = sum(x["n_seizures"] for x in selected)
            hours = sum(x["hours"] for x in selected)
            detected = sum(x["n_detected"] for x in selected)
            false_alarms = sum(x["n_false_alarms"] for x in selected)
            sensitivities.append(detected / seizures if seizures else np.nan)
            false_alarm_rates.append(false_alarms / hours if hours else np.nan)
        sensitivity_samples[n] = np.asarray(sensitivities)
        fa_samples[n] = np.asarray(false_alarm_rates)
        output[n] = {
            "sensitivity_95pct": np.nanpercentile(sensitivities, [2.5, 97.5]).tolist(),
            "fa_per_hour_95pct": np.nanpercentile(false_alarm_rates, [2.5, 97.5]).tolist(),
        }
    for n in ("8", "4"):
        delta = (sensitivity_samples[n] - sensitivity_samples["18"]) * 100.0
        output[n]["sensitivity_change_vs_rf18_pp_95pct"] = (
            np.nanpercentile(delta, [2.5, 97.5]).tolist()
        )
    return {
        "n_patients": len(patients), "patients": patients, "n_resamples": n_resamples,
        "warning": "Unstable descriptive intervals: only four test patients; patients are the resampling unit.",
        "metrics": output,
    }


def _plot(grids: dict, selected: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {18: "#2a78d6", 8: "#1baf7a", 4: "#6250d6"}
    for n in MONTAGES:
        k = selected[n]["k"]
        curve = grids[n][grids[n].k == k].sort_values("theta")
        ax.plot(curve.fa_per_hour, curve.sensitivity, marker="o", ms=3,
                color=colors[n], label=f"RF {n} channels (development OOF, k={k})")
        point = curve[curve.theta == selected[n]["theta"]].iloc[0]
        ax.scatter(point.fa_per_hour, point.sensitivity, marker="*", s=120,
                   color=colors[n], edgecolor="#0b0b0b", zorder=3)
    ax.axvline(FA_TARGET, color="#52514e", lw=0.8, ls="--", label="1 false alarm/hour target")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("False alarms per hour")
    ax.set_ylabel("Pooled event sensitivity")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=0)
    ax.set_title("Development OOF operating-point trade-off; stars are selected settings")
    ax.legend(loc="best")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "revised_rf_oof_tradeoff.png")
    plt.close(fig)


def _write_summary(results: dict) -> None:
    rows = []
    for n, model in results["models"].items():
        event = model["test_event"]
        delay = event["median_delay_s"]
        delta_text = "reference" if int(n) == 18 else (
            f"{model['sensitivity_change_vs_rf18_pp']:+.1f} pp "
            f"(95% patient-bootstrap "
            f"{results['patient_bootstrap']['metrics'][n]['sensitivity_change_vs_rf18_pp_95pct'][0]:+.1f} to "
            f"{results['patient_bootstrap']['metrics'][n]['sensitivity_change_vs_rf18_pp_95pct'][1]:+.1f})"
        )
        rows.append(
            f"| RF {n} | {', '.join(model['channels'])} | "
            f"{model['selected']['k']} / {model['selected']['theta']:.2f} | "
            f"{event['n_detected']}/{event['n_seizures']} ({event['sensitivity']:.1%}) | "
            f"{event['fa_per_hour']:.3f} | "
            f"{f'{delay:.1f}' if isinstance(delay, (int, float)) and np.isfinite(delay) else 'unavailable'} | "
            f"{model['test_window_auroc']:.3f} | {model['test_window_auprc']:.3f} | {delta_text} |"
        )
    base = RESULTS / "rf_all18.json"
    baseline = json.loads(base.read_text())["test_event"] if base.exists() else None
    baseline_row = ("| Original RF 18 | original 18 channels | 5 / 0.95 | "
                    f"{baseline['n_detected']}/{baseline['n_seizures']} "
                    f"({baseline['sensitivity']:.1%}) | {baseline['fa_per_hour']:.3f} | "
                    f"{baseline['median_delay_s'] if np.isfinite(baseline['median_delay_s']) else 'unavailable'} | "
                    "0.904 | 0.274 | historical baseline |") if baseline else (
                        "| Original RF 18 | see baseline report | — | — | — | — | — | — | not comparable |"
                    )
    hypothesis = []
    for n in ("8", "4"):
        lo, hi = results["patient_bootstrap"]["metrics"][n][
            "sensitivity_change_vs_rf18_pp_95pct"
        ]
        if lo >= -5.0:
            verdict = "consistent with a sensitivity loss no greater than 5 pp"
        elif hi < -5.0:
            verdict = "evidence of a sensitivity loss greater than 5 pp"
        else:
            verdict = "inconclusive relative to a 5 pp non-inferiority margin"
        hypothesis.append(f"- RF {n} channels: {verdict} (95% interval {lo:+.1f} to {hi:+.1f} pp).")
    contents = [
        "# NeuroWatch revised technical summary",
        "",
        "## Objective and protocol",
        "",
        "Measure cross-patient seizure-event detection after reducing the CHB-MIT bipolar montage "
        "from 18 to 8 or 4 channels, comparing handcrafted-feature Random Forests (RF) and a compact "
        "1D CNN. The existing dataset is 22 patients (chb24 excluded; chb21 grouped with chb01), "
        "split into 14 train, 4 validation, and 4 held-out test patients. The revised RF protocol "
        "selects alert settings from patient-grouped six-fold OOF predictions over the original "
        "18 development patients, locks settings before test scoring, and refits on all 18 "
        "development patients. This changes both threshold selection and final-fit data volume. "
        "The previously inspected test cohort remains a separate cohort; this is a revised evaluation, "
        "not a pristine untouched test.",
        "",
        "## Held-out results",
        "",
        "| Model | Channels | Selected k / threshold | Detected / total (sensitivity) | FA/h | Median delay (s) | Window AUROC | Window AUPRC | Δ sensitivity vs revised RF18 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        baseline_row,
        *rows,
        "",
        "## Interpretation and limitations",
        "",
        "A five-percentage-point sensitivity change is computed as reduced-montage sensitivity "
        "minus the revised 18-channel RF sensitivity, in percentage points. For a testable "
        "interpretation, the five-point hypothesis is treated as non-inferiority (loss no worse "
        "than 5 pp); its uncertainty should "
        "be interpreted cautiously with only four test patients. The test cohort was inspected in "
        "the original baseline, so revised estimates are not independent confirmation. The channel "
        f"ranking uses fold-training RF impurity importance (not permutation importance). The "
        f"patient-bootstrap intervals below use {results['patient_bootstrap']['n_patients']} patients "
        "and are unstable. CNN configurations and a consecutive-window rule are not produced by this "
        "RF-only runner; these remain incomplete unless added by a later experiment.",
        "",
        "Patient-bootstrap 95% intervals (descriptive and unstable):",
        *[f"- RF {n} sensitivity: {m['sensitivity_95pct'][0]:.1%}–{m['sensitivity_95pct'][1]:.1%}; "
          f"FA/h: {m['fa_per_hour_95pct'][0]:.3f}–{m['fa_per_hour_95pct'][1]:.3f}"
          for n, m in results["patient_bootstrap"]["metrics"].items()],
        "",
        "Five-percentage-point hypothesis (non-inferiority interpretation):",
        *hypothesis,
        "",
        "The original baseline is preserved in `results/rf_all18_report.md`. Revised outputs, when "
        "the experiment runs, are written separately under `results/revised_rf*`; development "
        "trade-offs are in `figures/revised_rf_oof_tradeoff.png`. Selection lock: "
        "`results/revised_rf_lock.json`.",
        "",
        "Status: revised result generation complete for RF only. CNN is not run by this script.",
    ]
    (RESULTS / "revised_summary.md").write_text(
    "\n".join(contents) + "\n", encoding="utf-8"
)


if __name__ == "__main__":
    main()
