"""Train and evaluate a leakage-aware bank term-deposit classifier."""
from __future__ import annotations

import argparse
import csv
import json
from math import ceil
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "y"


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load comma- or semicolon-delimited CSV data."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    # Inspect the source header before pandas can silently rename duplicates.
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        sample = source.read(8192)
        source.seek(0)
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\\t|").delimiter
        except csv.Error:
            delimiter = ","
        raw_headers = next(csv.reader(source, delimiter=delimiter), [])

    normalized_headers = [str(column).strip() for column in raw_headers]
    duplicates = sorted({
        name for name in normalized_headers if normalized_headers.count(name) > 1
    })
    if duplicates:
        raise ValueError(f"Duplicate column names after whitespace normalization: {duplicates}")

    frame = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET_COLUMN}'.")
    return frame


def prepare_features(
    frame: pd.DataFrame, *, include_duration: bool = False
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Separate the target and exclude post-call duration by default."""
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET_COLUMN}'.")

    values = frame[TARGET_COLUMN].astype(str).str.strip().str.lower()
    target = values.map({
        "yes": 1, "no": 0, "true": 1, "false": 0,
        "1": 1, "0": 0, "1.0": 1, "0.0": 0
    })
    if target.isna().any():
        unknown = sorted(values[target.isna()].unique().tolist())
        raise ValueError(f"Unsupported values in '{TARGET_COLUMN}': {unknown}")

    features = frame.drop(columns=[TARGET_COLUMN]).copy()
    excluded: list[str] = []
    if not include_duration and "duration" in features.columns:
        features = features.drop(columns=["duration"])
        excluded.append("duration")

    empty_columns = features.columns[features.isna().all()].tolist()
    if empty_columns:
        features = features.drop(columns=empty_columns)
        excluded.extend(empty_columns)
    if features.empty:
        raise ValueError("No usable feature columns remain after preprocessing.")

    return features, target.astype("int64"), excluded


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    """Build imputing, encoding, scaling and logistic-regression steps."""
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
    categorical = features.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()
    transformers = []

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    if not transformers:
        raise ValueError("Features must include numeric or categorical columns.")

    return Pipeline([
        ("preprocessor", ColumnTransformer(transformers=transformers)),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", solver="liblinear", random_state=42
        )),
    ])


def train_and_evaluate(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    include_duration: bool = False,
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit a stratified holdout model and return JSON-serializable metrics."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    features, target, excluded = prepare_features(
        frame, include_duration=include_duration
    )
    counts = target.value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("Target must contain both classes with at least 2 rows each.")

    test_rows = ceil(len(target) * test_size)
    training_rows = len(target) - test_rows
    if test_rows < len(counts) or training_rows < len(counts):
        raise ValueError(
            f"test_size={test_size} produces {training_rows} training rows and "
            f"{test_rows} test rows; each split must contain at least one "
            "sample from each target class."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )
    model = build_pipeline(x_train)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics: dict[str, Any] = {
        "rows": int(len(frame)),
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "feature_columns": features.columns.tolist(),
        "excluded_columns": excluded,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a leakage-aware logistic-regression term-deposit model."
    )
    parser.add_argument("--data", type=Path, default=Path("data.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--include-duration",
        action="store_true",
        help="Include call duration for retrospective analysis only.",
    )
    args = parser.parse_args()

    frame = load_dataset(args.data)
    _, metrics = train_and_evaluate(
        frame,
        test_size=args.test_size,
        random_state=args.random_state,
        include_duration=args.include_duration,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    report = args.output / "metrics.json"
    report.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Rows: {metrics['rows']}")
    print(f"Features used: {len(metrics['feature_columns'])}")
    print(f"Excluded columns: {', '.join(metrics['excluded_columns']) or 'none'}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"ROC AUC: {metrics['roc_auc']:.3f}")
    print(f"Evaluation report: {report}")


if __name__ == "__main__":
    main()
