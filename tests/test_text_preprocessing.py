"""Tests for reusable feedback text preprocessing."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src" / "data")
)
from preprocess_text import (  # noqa: E402
    preprocess_dataframe,
    preprocess_feedback_file,
    preprocess_text,
)


class PreprocessTextTests(unittest.TestCase):
    def test_normal_text_is_retained(self):
        text = "Customer says the freezer is not working."

        self.assertEqual(preprocess_text(text), text)

    def test_empty_text_stays_empty(self):
        self.assertEqual(preprocess_text(""), "")

    def test_null_values_stay_null(self):
        self.assertTrue(pd.isna(preprocess_text(None)))
        self.assertTrue(pd.isna(preprocess_text(pd.NA)))

    def test_dataframe_handles_empty_and_null_values(self):
        frame = pd.DataFrame(
            {"original_text": ["", pd.NA], "clean_text": ["", pd.NA]}
        )

        result = preprocess_dataframe(frame)

        self.assertEqual(result.loc[0, "preprocessed_text"], "")
        self.assertTrue(pd.isna(result.loc[1, "preprocessed_text"]))

    def test_punctuation_numbers_negation_and_details_are_preserved(self):
        text = "URGENT: aisle 3's cooler is NOT working—4°C; called twice!"

        self.assertEqual(preprocess_text(text), text)

    def test_whitespace_noise_is_normalized_without_changing_original(self):
        original = "  Café\t aisle 3\nnot safe!  "
        frame = pd.DataFrame(
            {"original_text": [original], "clean_text": [original]}
        )

        result = preprocess_dataframe(frame)

        self.assertEqual(result.loc[0, "original_text"], original)
        self.assertEqual(
            result.loc[0, "preprocessed_text"], "Café aisle 3 not safe!"
        )
        self.assertEqual(frame.loc[0, "clean_text"], original)

    def test_file_pipeline_preserves_input_and_reports_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "cleaned_feedback.csv"
            output_path = root / "preprocessed_feedback.csv"
            report_path = root / "text_preprocessing_report.txt"
            pd.DataFrame(
                {
                    "feedback_id": ["FB-1", "FB-2", "FB-3"],
                    "text": ["source one", "", "source three"],
                    "original_text": ["source one", "", "source three"],
                    "clean_text": [" not bad! ", "", " source three "],
                }
            ).to_csv(input_path, index=False)
            input_before = input_path.read_bytes()

            summary = preprocess_feedback_file(
                input_path, output_path, report_path
            )

            output = pd.read_csv(
                output_path,
                dtype={
                    "original_text": "string",
                    "preprocessed_text": "string",
                },
                keep_default_na=False,
            )
            self.assertEqual(input_path.read_bytes(), input_before)
            self.assertEqual(summary["input_rows"], 3)
            self.assertEqual(summary["output_rows"], 3)
            self.assertEqual(output.loc[0, "original_text"], "source one")
            self.assertEqual(output.loc[0, "preprocessed_text"], "not bad!")
            self.assertEqual(output.loc[1, "preprocessed_text"], "")
            self.assertEqual(output.loc[2, "preprocessed_text"], "source three")
            self.assertIn(
                "row_count_preserved: PASS",
                report_path.read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
