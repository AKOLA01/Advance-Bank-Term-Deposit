# Advance Bank Term Deposit Analysis & Prediction

## Overview

This project explores customer and campaign characteristics associated with subscribing to a bank term deposit. It provides a reproducible Logistic Regression workflow for a bank-marketing CSV dataset.

## Analysis workflow

- Load comma- or semicolon-delimited CSV data.
- Separate the subscription target column, `y` (`yes` / `no`).
- Impute missing numeric and categorical values.
- Scale numeric features and one-hot encode categorical features.
- Split data into stratified training and test sets.
- Train a class-weighted Logistic Regression model.
- Report accuracy, ROC AUC and a classification report.

**Leakage prevention:** Call `duration` is excluded by default because it is only known after a marketing call. Use `--include-duration` only for retrospective analysis, not for a model intended to score customers before a call.

## Repository contents

- `train_model.py` — reusable preprocessing, model training and evaluation pipeline.
- `tests/test_train_model.py` — offline unit tests using synthetic data.
- `requirements.txt` — Python dependencies.
- `data.csv` — local input dataset; not included in this repository.

The earlier notebook referenced in project notes is not currently included. The Python script is the executable analysis entry point.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

Place your permitted bank-marketing dataset at `data.csv`. The file must contain a `y` target column with `yes` / `no` values (or equivalent boolean / 0-1 values). The loader detects comma and semicolon delimiters.

## Run the model

```bash
python train_model.py
```

Optional arguments:

```bash
python train_model.py --data path/to/data.csv --output outputs --test-size 0.25 --random-state 7
python train_model.py --include-duration
```

The evaluation report is written to `outputs/metrics.json`. It includes dataset and split sizes, selected and excluded feature columns, accuracy, ROC AUC and per-class precision / recall / F1 scores.

## Run tests

The unit tests use synthetic data and do not require the private or external dataset:

```bash
python -m unittest discover -s tests -v
```

## Important interpretation notes

- Do not publish customer data unless its source license and privacy terms permit redistribution.
- Accuracy alone can be misleading when subscription classes are imbalanced; review precision, recall, F1 and ROC AUC.
- Call duration is a post-contact variable and can cause target leakage in pre-call prediction.
- Model coefficients describe associations in the fitted model, not causal effects.
- Do not report model performance until the actual dataset has been evaluated and the resulting metrics reviewed.

## Author

AKOLA
