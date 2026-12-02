"""HC3-style motif features for review sentiment on a verified cohort.

Mirrors the HC3 granularity experiment in the paper (canonical pipeline at
research revision f06309b): M3 motif frequency (MF) and weighted average depth
(WAD) from a catalog fitted on each training fold, either fine or projected to
the coarse maps. The motif extraction and features are motif_sfu.py's,
unchanged.

Two classifiers:
- logistic regression, as in motif_sfu.py (standardized features, C chosen by
  inner-fold macro-F1, threshold 0.5);
- random forest, as in the HC3 RF comparison (100 trees, scikit-learn defaults
  otherwise, random_state 42, threshold 0.5, no tuning).

Added after the pre-registered confirmation analysis. Descriptive: it shows
what structure-only RST features carry for sentiment, not a confirmatory test.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier

from .baseline import metrics, read_jsonl
from .confirm_granularity import contrast_table, summarize, write_predictions
from .granularity_diagnostics import (
    CONFIGS, add_data_arguments, bootstrap_p, holm, load_data, log_loss, resampled_means, runtime, source_hashes,
)
from .motif_sfu import MotifFeatures, fit_fold, review_motifs
from .parser_pilot import INVENTORIES, digest, write_json
from .relation_stability import ITERATIONS, SEED, bootstrap_weights, macro_f1

RF_SETTINGS = {"n_estimators": 100, "random_state": SEED, "threshold": 0.5,
               "other_parameters": "scikit-learn defaults", "tuning": "none (as in the HC3 RF comparison)"}


def rf_fold(reviews, by_id, fold, mapping, n_jobs):
    train, test = sorted(fold["train_ids"]), sorted(fold["test_ids"])
    features = MotifFeatures(mapping).fit([reviews[name] for name in train])
    model = RandomForestClassifier(n_estimators=RF_SETTINGS["n_estimators"], random_state=SEED, n_jobs=n_jobs)
    model.fit(features.transform([reviews[name] for name in train]), [by_id[name]["label"] for name in train])
    positive = model.predict_proba(features.transform([reviews[name] for name in test]))[
        :, list(model.classes_).index(1)]
    return dict(zip(test, positive.tolist(), strict=True)), len(features.catalog_)


def run(args):
    start = perf_counter()
    if digest(args.baseline_config) != digest(CONFIGS["amazon"]):
        raise ValueError("Use the frozen Amazon logistic-regression configuration")
    config = json.loads(args.baseline_config.read_text())
    data = load_data(args)
    metadata = data.metadata
    by_id = {row["document_id"]: row for row in metadata}
    index = {row["document_id"]: i for i, row in enumerate(metadata)}
    probabilities, folds = {}, {}
    for inventory, (path, _, mapping) in data.tree_specs.items():
        reviews = review_motifs(read_jsonl(path))
        if reviews.keys() != by_id.keys():
            raise ValueError(f"Motifs do not cover the cohort for {inventory}")
        for mode, projection in (("fine", None), ("coarse", mapping)):
            lr = np.full(len(metadata), np.nan)
            rf = np.full(len(metadata), np.nan)
            fold_rows = []
            for fold in data.splits["outer_folds"]:
                held_out, fitted, fit = fit_fold(reviews, by_id, fold, config, projection)
                for row in held_out:
                    lr[index[row["document_id"]]] = row["probability_positive"]
                rf_values, rf_motifs = rf_fold(reviews, by_id, fold, projection, args.rf_jobs)
                for name, value in rf_values.items():
                    rf[index[name]] = value
                fold_rows.append({"fold": fold["fold"], "motifs": fit["motifs"], "lr_selected_C": fit["selected_C"],
                                  "rf_motifs": rf_motifs})
            probabilities[f"lr/{inventory}/{mode}"] = lr
            probabilities[f"rf/{inventory}/{mode}"] = rf
            folds[f"{inventory}/{mode}"] = fold_rows
            print(f"motifs {inventory}/{mode} done after {perf_counter() - start:.0f}s", flush=True)
    if any(np.isnan(v).any() for v in probabilities.values()):
        raise ValueError("Missing held-out predictions")

    truth = data.truth
    weights = bootstrap_weights(metadata).astype(np.float64)
    losses = {name: log_loss(truth, value) for name, value in probabilities.items()}
    draws = {name: resampled_means(weights, loss) for name, loss in losses.items()}
    conditions = {name: summarize(truth, value) for name, value in sorted(probabilities.items())}
    pairs = [(f"{model}/{inv}/fine", f"{model}/{inv}/coarse") for model in ("lr", "rf") for inv in INVENTORIES]
    contrasts = contrast_table(pairs, losses, draws, conditions)
    f1_draws = {name: macro_f1(weights.astype(np.int64), truth, (value >= 0.5).astype(np.int16))
                for name, value in probabilities.items()}
    f1_p = {}
    for left, right in pairs:
        difference = f1_draws[left] - f1_draws[right]
        row = contrasts[f"{left} - {right}"]
        row["macro_f1_interval_95"] = np.quantile(difference, [0.025, 0.975]).tolist()
        f1_p[f"{left} - {right}"] = bootstrap_p(difference)
        row["macro_f1_bootstrap_p"] = f1_p[f"{left} - {right}"]
    for key, adjusted in holm(f1_p).items():
        contrasts[key]["macro_f1_holm_p"] = adjusted

    args.output.mkdir(parents=True)
    write_predictions(args.output / "predictions.jsonl", metadata, probabilities)
    write_json(args.output / "report.json", {
        "protocol": "cohort-motifs-v1",
        "note": "HC3-style structure-only features, added after the pre-registered confirmation; descriptive.",
        "features": "M3 motif frequency and weighted average depth (MF+WAD), training-fold catalog; coarse = "
                    "the fine catalog projected through the canonical maps (motif_sfu.MotifFeatures)",
        "lr": {"protocol": "standardized MF+WAD, C from inner-fold macro-F1, threshold 0.5",
               "config_sha256": digest(args.baseline_config)},
        "rf": RF_SETTINGS, "rf_jobs": args.rf_jobs,
        "resampling": {"draws": ITERATIONS, "seed": SEED, "unit": "review", "paired": True,
                       "strata": ["outer_fold", "domain", "label"]},
        "input_hashes": data.hashes, "conditions": conditions, "fine_minus_coarse": contrasts, "folds": folds,
        "source_hashes": source_hashes(extra=("cohort_motifs.py", "motif_sfu.py", "confirm_granularity.py")),
        "runtime": {**runtime(), "networkx": __import__("networkx").__version__,
                    "cpu_threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
        "seconds": perf_counter() - start, "predictions_sha256": digest(args.output / "predictions.jsonl"),
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_arguments(cli, corpora=("cohort",))
    cli.add_argument("--baseline-config", type=Path, required=True, help="Frozen Amazon baseline-config.json")
    cli.add_argument("--rf-jobs", type=int, default=4, help="Cores for each random forest fit")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run(args)


if __name__ == "__main__":
    main()
