"""Unit tests for the bank term-deposit training pipeline."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from train_model import load_dataset, prepare_features, train_and_evaluate


class TrainModelTests(unittest.TestCase):
    def make_frame(self):
        return pd.DataFrame([
            {
                "age": 25 + i % 35,
                "job": "admin." if i % 3 else "technician",
                "duration": 100 + i,
                "campaign": 1 + i % 4,
                "y": "yes" if i % 2 == 0 else "no",
            }
            for i in range(60)
        ])

    def test_loader_detects_semicolon_delimiter(self):
        frame = self.make_frame()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bank.csv"
            frame.to_csv(path, sep=";", index=False)
            loaded = load_dataset(path)
        self.assertEqual(list(loaded.columns), list(frame.columns))
        self.assertEqual(len(loaded), len(frame))

    def test_loader_rejects_exact_duplicate_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            path.write_text("age,job,job,y\\n30,admin.,technician,yes\\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate column names"):
                load_dataset(path)

    def test_loader_rejects_headers_duplicated_after_trimming(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            path.write_text("age,job, job ,y\\n30,admin.,technician,yes\\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate column names"):
                load_dataset(path)

    def test_loader_accepts_utf8_bom(self):
        frame = self.make_frame()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bank.csv"
            frame.to_csv(path, index=False, encoding="utf-8-sig")
            loaded = load_dataset(path)
        self.assertEqual(list(loaded.columns), list(frame.columns))

    def test_duration_is_excluded_by_default(self):
        features, target, excluded = prepare_features(self.make_frame())
        self.assertNotIn("duration", features.columns)
        self.assertIn("duration", excluded)
        self.assertEqual(set(target.unique()), {0, 1})

    def test_duration_can_be_enabled_for_retrospective_analysis(self):
        features, _, excluded = prepare_features(
            self.make_frame(), include_duration=True
        )
        self.assertIn("duration", features.columns)
        self.assertNotIn("duration", excluded)

    def test_pipeline_handles_numeric_and_categorical_features(self):
        model, metrics = train_and_evaluate(self.make_frame(), random_state=7)
        self.assertIn("job", metrics["feature_columns"])
        self.assertIn("age", metrics["feature_columns"])
        self.assertNotIn("duration", metrics["feature_columns"])
        self.assertGreaterEqual(metrics["accuracy"], 0)
        self.assertLessEqual(metrics["accuracy"], 1)
        self.assertGreaterEqual(metrics["roc_auc"], 0)
        self.assertLessEqual(metrics["roc_auc"], 1)
        self.assertEqual(len(model.predict(self.make_frame().drop(columns=["y"]))), 60)

    def test_unknown_target_values_are_rejected(self):
        frame = self.make_frame()
        frame.loc[0, "y"] = "maybe"
        with self.assertRaisesRegex(ValueError, "Unsupported values"):
            prepare_features(frame)

    def test_float_encoded_binary_target_values_are_accepted(self):
        frame = self.make_frame()
        frame["y"] = frame["y"].map({"yes": 1.0, "no": 0.0})
        _, target, _ = prepare_features(frame)
        self.assertEqual(set(target.unique()), {0, 1})

    def test_pipeline_imputes_missing_numeric_and_categorical_values(self):
        frame = self.make_frame()
        frame.loc[0, "age"] = float("nan")
        frame.loc[1, "job"] = None
        _, metrics = train_and_evaluate(frame)
        self.assertEqual(metrics["rows"], 60)
        self.assertIn("age", metrics["feature_columns"])
        self.assertIn("job", metrics["feature_columns"])

    def test_single_class_minority_is_rejected_before_stratified_split(self):
        frame = self.make_frame()
        frame["y"] = "yes"
        frame.loc[0, "y"] = "no"
        with self.assertRaisesRegex(ValueError, "both classes"):
            train_and_evaluate(frame)

    def test_missing_target_column_is_rejected(self):
        frame = self.make_frame().drop(columns=["y"])
        with self.assertRaisesRegex(ValueError, "target column"):
            prepare_features(frame)

    def test_loader_detects_comma_delimiter(self):
        frame = self.make_frame()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bank.csv"
            frame.to_csv(path, index=False)
            loaded = load_dataset(path)
        self.assertEqual(list(loaded.columns), list(frame.columns))
        self.assertEqual(len(loaded), len(frame))

    def test_invalid_test_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "test_size"):
            train_and_evaluate(self.make_frame(), test_size=1.0)

    def test_test_split_rejects_too_few_test_rows_for_stratification(self):
        with self.assertRaisesRegex(ValueError, "each split must contain"):
            train_and_evaluate(self.make_frame(), test_size=0.01)

    def test_test_split_rejects_too_few_training_rows_for_stratification(self):
        frame = self.make_frame().iloc[:4].copy()
        with self.assertRaisesRegex(ValueError, "each split must contain"):
            train_and_evaluate(frame, test_size=0.75)


    def test_all_missing_feature_columns_are_excluded(self):
        frame = self.make_frame()
        frame["unused"] = float("nan")
        features, _, excluded = prepare_features(frame)
        self.assertNotIn("unused", features.columns)
        self.assertIn("unused", excluded)


if __name__ == "__main__":
    unittest.main()
