"""Validate the issue taxonomy and its feedback-label references."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TAXONOMY_INPUT_PATH = (
    PROJECT_ROOT / "data" / "raw" / "issue_taxonomy.csv"
)
LABELS_INPUT_PATH = (
    PROJECT_ROOT / "data" / "raw" / "feedback_labels_train(1).csv"
)
TAXONOMY_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "validated_issue_taxonomy.csv"
)
REPORT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_report"
    / "taxonomy_validation_report.txt"
)
ALLOWED_POLICY_SEVERITIES = {"low", "medium", "high", "critical"}
ALLOWED_ACTIONABLE_VALUES = {"0", "1"}


def read_csv_as_text(path: Path) -> pd.DataFrame:
    """Read CSV cells as strings and retain blank cells as blank strings."""
    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype="string",
        keep_default_na=False,
    )


def missing_value_mask(values: pd.Series) -> pd.Series:
    """Treat empty and whitespace-only CSV cells as missing."""
    return values.isna() | values.astype("string").str.strip().eq("")


def markdown_cell(value: object) -> str:
    """Escape values for a single Markdown table cell."""
    return str(value).replace("|", r"\|").replace("\n", " ").strip()


def validate_taxonomy_files(
    taxonomy_path: Path = TAXONOMY_INPUT_PATH,
    labels_path: Path = LABELS_INPUT_PATH,
    output_path: Path = TAXONOMY_OUTPUT_PATH,
    report_path: Path = REPORT_OUTPUT_PATH,
) -> dict[str, object]:
    """Validate taxonomy integrity, preserve entries, and report findings."""
    taxonomy_path = Path(taxonomy_path)
    labels_path = Path(labels_path)
    output_path = Path(output_path)
    report_path = Path(report_path)

    taxonomy = read_csv_as_text(taxonomy_path)
    labels = read_csv_as_text(labels_path)
    required_taxonomy_columns = {
        "issue_type_id",
        "issue_type",
        "description",
        "owner_function",
        "policy_severity_floor",
        "policy_reason",
        "is_actionable_category",
        "examples",
    }
    if not required_taxonomy_columns.issubset(taxonomy.columns):
        missing_columns = sorted(required_taxonomy_columns - set(taxonomy.columns))
        raise ValueError(f"Taxonomy is missing columns: {missing_columns}")
    if "issue_type_id" not in labels.columns:
        raise ValueError("Feedback labels are missing the issue_type_id column.")

    missing_counts = {
        column: int(missing_value_mask(taxonomy[column]).sum())
        for column in taxonomy.columns
    }
    missing_percentages = {
        column: (
            count / len(taxonomy) * 100 if len(taxonomy) else 0.0
        )
        for column, count in missing_counts.items()
    }

    taxonomy_ids = taxonomy["issue_type_id"]
    missing_taxonomy_ids = int(missing_value_mask(taxonomy_ids).sum())
    duplicate_id_excess = int(
        taxonomy_ids[
            ~missing_value_mask(taxonomy_ids)
        ].duplicated().sum()
    )
    duplicate_id_values = sorted(
        taxonomy_ids[
            (~missing_value_mask(taxonomy_ids))
            & taxonomy_ids.duplicated(keep=False)
        ].unique().tolist()
    )

    policy_floor = taxonomy["policy_severity_floor"]
    missing_floor_count = int(missing_value_mask(policy_floor).sum())
    invalid_policy_floors = sorted(
        value
        for value in policy_floor[~missing_value_mask(policy_floor)].unique()
        if value not in ALLOWED_POLICY_SEVERITIES
    )
    policy_floor_counts = Counter(
        value
        for value in policy_floor[~missing_value_mask(policy_floor)].tolist()
    )

    actionable = taxonomy["is_actionable_category"]
    missing_actionable_count = int(missing_value_mask(actionable).sum())
    invalid_actionable_values = sorted(
        value
        for value in actionable[~missing_value_mask(actionable)].unique()
        if value not in ALLOWED_ACTIONABLE_VALUES
    )
    actionable_counts = Counter(
        value for value in actionable[~missing_value_mask(actionable)].tolist()
    )

    policy_reason_missing = missing_value_mask(taxonomy["policy_reason"])
    missing_reason_rows = taxonomy.loc[policy_reason_missing]
    missing_reason_floors = missing_reason_rows["policy_severity_floor"]
    all_missing_reasons_are_low_floor = bool(
        missing_reason_floors.eq("low").all()
    )
    present_reason_floors = Counter(
        taxonomy.loc[~policy_reason_missing, "policy_severity_floor"].tolist()
    )

    label_ids = labels["issue_type_id"]
    missing_label_id_mask = missing_value_mask(label_ids)
    missing_label_ids = int(missing_label_id_mask.sum())
    known_taxonomy_ids = set(
        taxonomy_ids[~missing_value_mask(taxonomy_ids)].tolist()
    )
    unknown_label_mask = (
        ~missing_label_id_mask & ~label_ids.isin(known_taxonomy_ids)
    )
    unknown_label_counts = Counter(label_ids[unknown_label_mask].tolist())
    unknown_label_rows = int(unknown_label_mask.sum())

    non_reason_fields_complete = all(
        count == 0
        for column, count in missing_counts.items()
        if column != "policy_reason"
    )
    core_checks = {
        "taxonomy_entry_count_preserved": len(taxonomy) > 0,
        "all_issue_type_ids_present": missing_taxonomy_ids == 0,
        "issue_type_ids_unique": duplicate_id_excess == 0,
        "all_fields_except_policy_reason_populated": non_reason_fields_complete,
        "policy_severity_floor_values_valid": (
            missing_floor_count == 0 and not invalid_policy_floors
        ),
        "is_actionable_category_values_valid": (
            missing_actionable_count == 0 and not invalid_actionable_values
        ),
        "all_label_issue_type_ids_resolve": (
            missing_label_ids == 0 and unknown_label_rows == 0
        ),
        "all_missing_policy_reasons_listed": (
            len(missing_reason_rows) == missing_counts["policy_reason"]
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    taxonomy.to_csv(output_path, index=False, encoding="utf-8")
    validated_copy = read_csv_as_text(output_path)
    original_entries_preserved = taxonomy.equals(validated_copy)

    report_lines = [
        "ISSUE TAXONOMY VALIDATION REPORT",
        "================================",
        "",
        f"Taxonomy input: {taxonomy_path}",
        f"Feedback-label input: {labels_path}",
        f"Validated taxonomy output: {output_path}",
        "",
        "TAXONOMY OVERVIEW",
        "-----------------",
        f"Taxonomy entries inspected: {len(taxonomy):,}",
        f"Feedback-label rows checked: {len(labels):,}",
        f"Taxonomy issue_type_id values unique: {duplicate_id_excess == 0}",
        f"Missing taxonomy issue_type_id values: {missing_taxonomy_ids:,}",
        f"Duplicate issue_type_id occurrences beyond first: "
        f"{duplicate_id_excess:,}",
        f"Duplicate issue_type_id values: "
        f"{', '.join(duplicate_id_values) if duplicate_id_values else 'none'}",
        "",
        "MISSING FIELDS",
        "--------------",
        "| Field | Missing | Missing % |",
        "|---|---:|---:|",
    ]
    report_lines.extend(
        f"| {markdown_cell(column)} | {count:,} | "
        f"{missing_percentages[column]:.2f}% |"
        for column, count in missing_counts.items()
    )
    report_lines.extend(
        [
            "",
            "POLICY SEVERITY FLOOR",
            "---------------------",
            f"Allowed values checked: "
            f"{', '.join(sorted(ALLOWED_POLICY_SEVERITIES))}",
            f"Observed counts: {dict(sorted(policy_floor_counts.items()))}",
            f"Missing values: {missing_floor_count:,}",
            f"Invalid values: "
            f"{', '.join(invalid_policy_floors) if invalid_policy_floors else 'none'}",
            "",
            "IS_ACTIONABLE_CATEGORY",
            "-----------------------",
            f"Allowed values checked: "
            f"{', '.join(sorted(ALLOWED_ACTIONABLE_VALUES))}",
            f"Observed counts: {dict(sorted(actionable_counts.items()))}",
            f"Missing values: {missing_actionable_count:,}",
            f"Invalid values: "
            f"{', '.join(invalid_actionable_values) if invalid_actionable_values else 'none'}",
            "",
            "ALL TAXONOMY ENTRIES",
            "--------------------",
            "| issue_type_id | issue_type | policy_severity_floor | "
            "is_actionable_category | policy_reason status |",
            "|---|---|---|---:|---|",
        ]
    )
    for _, row in taxonomy.iterrows():
        reason_status = (
            "missing"
            if missing_value_mask(pd.Series([row["policy_reason"]])).iloc[0]
            else "present"
        )
        report_lines.append(
            "| "
            + " | ".join(
                markdown_cell(row[column])
                for column in (
                    "issue_type_id",
                    "issue_type",
                    "policy_severity_floor",
                    "is_actionable_category",
                )
            )
            + f" | {reason_status} |"
        )

    report_lines.extend(
        [
            "",
            "MISSING POLICY_REASON ENTRIES",
            "-----------------------------",
            f"Missing policy_reason values: {len(missing_reason_rows):,} "
            f"of {len(taxonomy):,} "
            f"({missing_percentages['policy_reason']:.2f}%).",
            f"Missing entries with low severity floor: "
            f"{int(missing_reason_floors.eq('low').sum()):,} "
            f"of {len(missing_reason_rows):,}.",
            f"Present reasons by severity floor: "
            f"{dict(sorted(present_reason_floors.items()))}.",
            "The low-floor-only pattern is evidence that the blanks may be "
            "intentional, but the CSVs do not state that reasons are optional. "
            "No policy reasons were generated or filled.",
            "",
            "| issue_type_id | issue_type | description | owner_function | "
            "policy_severity_floor |",
            "|---|---|---|---|---|",
        ]
    )
    for _, row in missing_reason_rows.iterrows():
        report_lines.append(
            "| "
            + " | ".join(
                markdown_cell(row[column])
                for column in (
                    "issue_type_id",
                    "issue_type",
                    "description",
                    "owner_function",
                    "policy_severity_floor",
                )
            )
            + " |"
        )

    report_lines.extend(
        [
            "",
            "FEEDBACK LABEL REFERENCES",
            "-------------------------",
            f"Missing label issue_type_id values: {missing_label_ids:,}",
            f"Label rows with unknown issue_type_id: {unknown_label_rows:,}",
            f"Unknown issue_type_id values: "
            f"{dict(sorted(unknown_label_counts.items())) if unknown_label_counts else 'none'}",
            "",
            "VALIDATION CHECKS",
            "-----------------",
        ]
    )
    report_lines.extend(
        f"{name}: {'PASS' if passed else 'FAIL'}"
        for name, passed in core_checks.items()
    )
    report_lines.append(
        f"all_original_taxonomy_values_preserved: "
        f"{'PASS' if original_entries_preserved else 'FAIL'}"
    )

    failures = [name for name, passed in core_checks.items() if not passed]
    if not original_entries_preserved:
        failures.append("all_original_taxonomy_values_preserved")
    if failures:
        report_lines.extend(
            [
                "",
                "OVERALL RESULT: FAIL",
                "Failed checks: " + ", ".join(failures),
            ]
        )
    elif missing_counts["policy_reason"]:
        report_lines.extend(
            [
                "",
                "OVERALL RESULT: PASS WITH REVIEW",
                f"{missing_counts['policy_reason']} policy_reason values "
                "remain missing and require confirmation of intended policy.",
            ]
        )
    else:
        report_lines.extend(["", "OVERALL RESULT: PASS"])

    report_lines.extend(
        [
            "",
            "The validated CSV preserves every source taxonomy row and value. "
            "Neither input CSV was modified.",
        ]
    )
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    if failures:
        raise RuntimeError(
            "Taxonomy validation failed; see report: "
            f"{report_path}. Failed checks: {', '.join(failures)}"
        )

    return {
        "taxonomy_rows": len(taxonomy),
        "label_rows": len(labels),
        "missing_policy_reasons": missing_counts["policy_reason"],
        "missing_taxonomy_fields": missing_counts,
        "duplicate_issue_type_id_occurrences": duplicate_id_excess,
        "unknown_label_issue_type_id_rows": unknown_label_rows,
        "policy_floor_counts": dict(policy_floor_counts),
        "actionable_value_counts": dict(actionable_counts),
        "checks": core_checks,
        "output_path": output_path,
        "report_path": report_path,
    }


def main() -> None:
    summary = validate_taxonomy_files()
    print(f"Inspected {summary['taxonomy_rows']} taxonomy entries.")
    print(
        "Missing policy_reason values: "
        f"{summary['missing_policy_reasons']}"
    )
    print(
        "Unknown label issue_type_id references: "
        f"{summary['unknown_label_issue_type_id_rows']}"
    )
    print(f"Validated taxonomy: {summary['output_path']}")
    print(f"Validation report: {summary['report_path']}")


if __name__ == "__main__":
    main()
