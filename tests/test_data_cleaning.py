"""Tests for the feedback cleaning pipeline."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src" / "data")
)
from clean_feedback import clean_feedback_file, clean_text  # noqa: E402


class CleanTextTests(unittest.TestCase):
    def test_normalizes_text_without_losing_language_or_emojis(self):
        source = "  Cafe\u0301\tनमस्ते,\nnot bad! 😡 👩‍👩‍👧‍👦\x00 "

        result = clean_text(source)

        self.assertEqual(result, "Café नमस्ते, not bad! 😡 👩‍👩‍👧‍👦")
        self.assertIn("not bad!", result)


class CleanFeedbackFileTests(unittest.TestCase):
    def test_preserves_rows_values_and_creates_review_candidates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "feedback.csv"
            store_master_path = root / "store_master.csv"
            cleaned_path = root / "processed" / "cleaned_feedback.csv"
            review_path = root / "processed" / "store_id_recovery_review.csv"
            report_path = root / "reports" / "feedback_cleaning_report.txt"

            source_rows = [
                {
                    "feedback_id": "FB-001",
                    "channel": "in_app",
                    "created_at": "2026-03-30T10:00:00",
                    "store_id": "",
                    "rating": "",
                    "text": "Cafe\u0301 at Saffron Market Oak 😡",
                },
                {
                    "feedback_id": "FB-002",
                    "channel": "online_review",
                    "created_at": "2026-03-30T11:00:00",
                    "store_id": "ST-002",
                    "rating": "2",
                    "text": "नमस्ते, not good!",
                },
                {
                    "feedback_id": "FB-003",
                    "channel": "in_app",
                    "created_at": "2026-03-30T12:00:00",
                    "store_id": "",
                    "rating": "",
                    "text": (
                        "Saffron Market Oak and Saffron Market Pine"
                    ),
                },
                {
                    "feedback_id": "FB-003",
                    "channel": "staff_shift_note",
                    "created_at": "not-a-date",
                    "store_id": "",
                    "rating": "5",
                    "text": "No exact store reference.",
                },
            ]
            with input_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=source_rows[0].keys())
                writer.writeheader()
                writer.writerows(source_rows)

            pd.DataFrame(
                [
                    {"store_id": "ST-001", "store_name": "Saffron Market Oak"},
                    {"store_id": "ST-002", "store_name": "Saffron Market Pine"},
                ]
            ).to_csv(store_master_path, index=False)

            summary = clean_feedback_file(
                input_path=input_path,
                store_master_path=store_master_path,
                cleaned_output_path=cleaned_path,
                review_output_path=review_path,
                report_output_path=report_path,
            )

            original = pd.read_csv(
                input_path,
                dtype={"feedback_id": "string", "text": "string"},
                keep_default_na=False,
            )
            cleaned = pd.read_csv(
                cleaned_path,
                dtype={
                    "feedback_id": "string",
                    "original_text": "string",
                    "store_id": "string",
                },
            )
            review = pd.read_csv(review_path)
            report = report_path.read_text(encoding="utf-8")

            self.assertEqual(len(original), len(cleaned))
            self.assertEqual(
                original.feedback_id.tolist(), cleaned.feedback_id.tolist()
            )
            self.assertEqual(
                original.text.tolist(), cleaned.original_text.tolist()
            )
            self.assertEqual(
                original.store_id.eq("").tolist(),
                cleaned.store_id.isna().tolist(),
            )
            self.assertEqual(cleaned.rating.isna().sum(), 2)
            self.assertEqual(cleaned.created_at.isna().sum(), 1)
            self.assertEqual(
                cleaned.loc[0, "created_at_original"],
                "2026-03-30T10:00:00",
            )
            self.assertEqual(cleaned.loc[0, "clean_text"], "Café at Saffron Market Oak 😡")
            self.assertEqual(
                cleaned.loc[1, "clean_text"], "नमस्ते, not good!"
            )
            self.assertFalse(
                (
                    original.text.ne("")
                    & cleaned.clean_text.fillna("").eq("")
                ).any()
            )

            self.assertEqual(len(review), 3)
            self.assertEqual(
                review.candidate_status.tolist(),
                [
                    "single_exact_name_candidate",
                    "ambiguous_multiple_exact_name_candidates",
                    "no_exact_name_match",
                ],
            )
            self.assertEqual(json_list(review.loc[1, "candidate_store_ids"]), 2)
            self.assertEqual(summary["row_count"], 4)
            self.assertEqual(summary["duplicate_feedback_id_rows"], 2)
            self.assertEqual(summary["timestamp_failures"], 1)
            self.assertIn("failed conversion: 1", report)
            self.assertIn("feedback_ids_preserved_in_order: PASS", report)
            self.assertIn("store_ids_unchanged: PASS", report)


def json_list(value):
    """Count JSON array members stored in a candidate CSV cell."""
    import json

    return len(json.loads(value))


if __name__ == "__main__":
    unittest.main()
