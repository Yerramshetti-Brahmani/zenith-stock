"""Tests for issue taxonomy integrity and label references."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src" / "data")
)
from validate_data import validate_taxonomy_files  # noqa: E402


class TaxonomyValidationTests(unittest.TestCase):
    def write_fixture(
        self, root: Path, taxonomy_rows: list[dict], label_ids: list[str]
    ) -> tuple[Path, Path, Path, Path]:
        taxonomy_path = root / "issue_taxonomy.csv"
        labels_path = root / "feedback_labels.csv"
        output_path = root / "processed" / "validated_issue_taxonomy.csv"
        report_path = root / "reports" / "taxonomy_validation_report.txt"

        pd.DataFrame(taxonomy_rows).to_csv(taxonomy_path, index=False)
        pd.DataFrame({"issue_type_id": label_ids}).to_csv(
            labels_path, index=False
        )
        return taxonomy_path, labels_path, output_path, report_path

    def test_validates_references_and_preserves_missing_policy_reason(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rows = [
                {
                    "issue_type_id": "IT01",
                    "issue_type": "Checkout delay",
                    "description": "Long queue",
                    "owner_function": "Store Ops",
                    "policy_severity_floor": "low",
                    "policy_reason": "",
                    "is_actionable_category": 1,
                    "examples": "Queue at checkout",
                },
                {
                    "issue_type_id": "IT02",
                    "issue_type": "Staff misconduct",
                    "description": "Abusive conduct",
                    "owner_function": "HR",
                    "policy_severity_floor": "high",
                    "policy_reason": "Safety risk",
                    "is_actionable_category": 1,
                    "examples": "Staff shouted",
                },
            ]
            taxonomy_path, labels_path, output_path, report_path = (
                self.write_fixture(root, rows, ["IT01", "IT02"])
            )

            result = validate_taxonomy_files(
                taxonomy_path, labels_path, output_path, report_path
            )

            original = pd.read_csv(
                taxonomy_path, dtype="string", keep_default_na=False
            )
            validated = pd.read_csv(
                output_path, dtype="string", keep_default_na=False
            )
            self.assertTrue(original.equals(validated))
            self.assertEqual(result["taxonomy_rows"], 2)
            self.assertEqual(result["missing_policy_reasons"], 1)
            self.assertTrue(
                result["checks"]["all_label_issue_type_ids_resolve"]
            )
            self.assertIn("OVERALL RESULT: PASS WITH REVIEW", report_path.read_text())
            self.assertEqual(validated.loc[0, "policy_reason"], "")

    def test_reports_invalid_taxonomy_and_unknown_label_without_dropping_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rows = [
                {
                    "issue_type_id": "IT01",
                    "issue_type": "",
                    "description": "Description",
                    "owner_function": "Ops",
                    "policy_severity_floor": "urgent",
                    "policy_reason": "",
                    "is_actionable_category": 2,
                    "examples": "Example",
                },
                {
                    "issue_type_id": "IT01",
                    "issue_type": "Duplicate ID",
                    "description": "Description",
                    "owner_function": "Ops",
                    "policy_severity_floor": "high",
                    "policy_reason": "Reason",
                    "is_actionable_category": 0,
                    "examples": "Example",
                },
            ]
            taxonomy_path, labels_path, output_path, report_path = (
                self.write_fixture(root, rows, ["IT99"])
            )

            with self.assertRaisesRegex(RuntimeError, "Taxonomy validation failed"):
                validate_taxonomy_files(
                    taxonomy_path, labels_path, output_path, report_path
                )

            validated = pd.read_csv(
                output_path, dtype="string", keep_default_na=False
            )
            report = report_path.read_text(encoding="utf-8")
            self.assertEqual(len(validated), len(rows))
            self.assertIn("issue_type_ids_unique: FAIL", report)
            self.assertIn(
                "all_fields_except_policy_reason_populated: FAIL", report
            )
            self.assertIn("policy_severity_floor_values_valid: FAIL", report)
            self.assertIn("is_actionable_category_values_valid: FAIL", report)
            self.assertIn("all_label_issue_type_ids_resolve: FAIL", report)


if __name__ == "__main__":
    unittest.main()
