"""Inspect CSV datasets and write a data quality report."""

from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_report"
    / "data_inspection_report.txt"
)
CSV_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


def read_csv_with_fallbacks(csv_path: Path) -> pd.DataFrame:
    """Read a CSV using common encodings, trying another after decode errors."""
    for encoding in CSV_ENCODINGS:
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue

    # latin-1 can decode every byte, so this is mainly a clear final error
    # should the encoding list be changed to exclude it in the future.
    raise UnicodeError(f"Could not decode {csv_path.name} with the supported encodings.")


def find_likely_id_columns(columns: pd.Index) -> list[str]:
    """Find columns whose names suggest they contain identifiers."""
    id_pattern = re.compile(r"(?:^|[^a-z0-9])id(?:$|[^a-z0-9])|identifier", re.I)
    likely_ids = []

    for column in columns:
        column_name = str(column)
        normalized_name = re.sub(r"([a-z])([A-Z])", r"\1_\2", column_name)
        if id_pattern.search(normalized_name):
            likely_ids.append(column_name)

    return likely_ids


def format_dataset_report(csv_path: Path, data: pd.DataFrame) -> list[str]:
    """Return a human-readable report for one dataset."""
    row_count, column_count = data.shape
    report = [
        f"Filename: {csv_path.name}",
        f"Rows: {row_count}",
        f"Columns: {column_count}",
        "",
        "Column names and data types:",
    ]

    if column_count:
        report.extend(
            f"  {column}: {data[column].dtype}" for column in data.columns
        )
    else:
        report.append("  (No columns)")

    report.extend(["", "Missing values by column:"])
    if column_count:
        missing_counts = data.isna().sum()
        for column in data.columns:
            missing_count = int(missing_counts[column])
            percentage = (missing_count / row_count * 100) if row_count else 0
            report.append(
                f"  {column}: {missing_count} ({percentage:.2f}%)"
            )
    else:
        report.append("  (No columns)")

    report.extend(
        [
            "",
            f"Exact duplicate rows: {int(data.duplicated().sum())}",
            "Duplicate values in likely ID columns:",
        ]
    )
    id_columns = find_likely_id_columns(data.columns)
    if id_columns:
        for column in id_columns:
            duplicate_count = int(data[column].dropna().duplicated().sum())
            report.append(f"  {column}: {duplicate_count}")
    else:
        report.append("  (No likely ID columns identified)")

    report.extend(
        [
            "",
            "First 5 records:",
            data.head(5).to_string(index=False),
            "",
            "Basic numerical statistics:",
        ]
    )
    numerical_data = data.select_dtypes(include="number")
    if numerical_data.shape[1]:
        report.append(numerical_data.describe().to_string())
    else:
        report.append("  (No numerical columns)")

    return report


def create_inspection_report() -> str:
    """Inspect every CSV in the raw data directory and return the report."""
    report = ["DATA INSPECTION REPORT", "=" * 22, ""]

    if not RAW_DATA_DIR.is_dir():
        report.append(f"Raw data directory not found: {RAW_DATA_DIR}")
    else:
        csv_files = sorted(
            path
            for path in RAW_DATA_DIR.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        )
        if not csv_files:
            report.append(f"No CSV files found in {RAW_DATA_DIR}")

        for csv_path in csv_files:
            try:
                data = read_csv_with_fallbacks(csv_path)
            except Exception as error:
                report.extend(
                    [
                        f"Filename: {csv_path.name}",
                        f"Error reading file: {error}",
                        "",
                    ]
                )
                continue

            report.extend(format_dataset_report(csv_path, data))
            report.extend(["", "-" * 72, ""])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(report).rstrip() + "\n"
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    return report_text


if __name__ == "__main__":
    print(create_inspection_report())
    print(f"Report saved to: {REPORT_PATH}")
