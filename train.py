#!/usr/bin/env python3
"""Train and publish a complete model bundle using the bundled UCI dataset."""
import argparse
import logging
import platform
from uuid import uuid4

import numpy as np
import pandas as pd
import sklearn

from src.artifacts import load_bundle, save_bundle, write_bytes
from src.config import ARTIFACT_SCHEMA, BUNDLE_PATH, CV_FOLDS, DATA_PATH, LEGACY_DATA_PATH, RANDOM_STATE, REPORTS_DIR
from src.data_loader import dataset_fingerprint, load_dataset
from src.reporting import csv_bytes, feature_importance_report, json_bytes, model_comparison, model_summary
from src.train_models import train_classification, train_clustering, train_regression
from src.training import TRAINING_STATE_PATH, timestamp, training_lock


def build_bundle(frame: pd.DataFrame, notify, previous=None) -> dict:
    trainable = frame.drop_duplicates()
    version = f"3.0-{uuid4().hex[:8]}"
    regression = train_regression(trainable, notify)
    classification = train_classification(trainable, notify)
    notify("Comparing K-Means clusters and computing PCA")
    clusters = train_clustering(trainable)
    meta = {
        "version": version, "schema": ARTIFACT_SCHEMA, "trained_at": timestamp(),
        "dataset_sha256": dataset_fingerprint(frame), "records": len(frame),
        "columns": len(frame.columns), "duplicates_removed": len(frame) - len(trainable),
        "seed": RANDOM_STATE, "cv_folds": CV_FOLDS, "holdout_fraction": 0.2,
        "environment": {
            "python": platform.python_version(), "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__,
        },
    }
    review = {
        "Version": version, "Trained UTC": meta["trained_at"],
        "Dataset fingerprint": meta["dataset_sha256"][:12],
        "Grade model": regression["model_name"], "Holdout MAE": regression["test_metrics"]["MAE"],
        "Risk model": classification["model_name"], "Holdout recall": classification["test_metrics"]["Recall"],
        "Holdout ROC-AUC": classification["test_metrics"]["ROC_AUC"],
    }
    return {
        "meta": meta, "regression": regression, "classification": classification, "clustering": clusters,
        "history": [review, *(previous or {}).get("history", [])][:15],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--ensure", action="store_true", help="Train only if a compatible model is unavailable.")
    action.add_argument("--retrain", action="store_true", help="Force a fresh training run.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with training_lock() as acquired:
        if not acquired:
            logging.warning("Training is already running.")
            return 0 if args.ensure and BUNDLE_PATH.is_file() else 1

        started = timestamp()

        def state(status, phase):
            logging.info("%s", phase)
            write_bytes(TRAINING_STATE_PATH, json_bytes({
                "status": status, "phase": phase, "started_at": started, "updated_at": timestamp(),
            }))

        try:
            frame = load_dataset(DATA_PATH, LEGACY_DATA_PATH)
            previous = None
            try:
                previous = load_bundle(BUNDLE_PATH)
                if args.ensure and previous["meta"]["dataset_sha256"] == dataset_fingerprint(frame):
                    logging.info("Using model %s", previous["meta"]["version"])
                    return 0
            except (FileNotFoundError, ValueError) as exc:
                logging.info("Preparing a fresh bundle (%s)", exc)
            bundle = build_bundle(frame, lambda phase: state("running", phase), previous)
            state("running", "Publishing model pipelines and reports")
            write_bytes(REPORTS_DIR / "model_metrics.json", json_bytes(model_summary(bundle)))
            write_bytes(REPORTS_DIR / "model_comparison.csv", csv_bytes(model_comparison(bundle)))
            write_bytes(REPORTS_DIR / "feature_importance.csv", csv_bytes(feature_importance_report(bundle)))
            save_bundle(BUNDLE_PATH, bundle)
            state("completed", f"Published model {bundle['meta']['version']}")
            logging.info("%s", json_bytes(model_summary(bundle)).decode())
            return 0
        except Exception as exc:
            state("failed", "Training failed. See models/training.log or the training terminal for details.")
            logging.exception("Training failed: %s", exc)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
