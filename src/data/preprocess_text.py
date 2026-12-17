"""Reusable, conservative text preprocessing for feedback records."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_feedback.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessed_feedback.csv"
REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_report"
    / "text_preprocessing_report.txt"
)


def preprocess_text(value: object) -> object:
    """Normalize text formatting while retaining all meaningful content."""
    if pd.isna(value):
        return pd.NA

    normalized = unicodedata.normalize("NFC", str(value))
    without_controls = "".join(
        " " if unicodedata.category(character) == "Cc" else character
        for character in normalized
    )
    return re.sub(r"\s+", " ", without_controls).strip()


def preprocess_dataframe(feedback: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with original text retained and text preprocessed."""
    result = feedback.copy(deep=True)

    if "original_text" not in result.columns:
        if "text" not in result.columns:
            raise ValueError(
                "Input must contain original_text or a source text column."
            )
        result["original_text"] = result["text"].copy()

    source_column = (
        "clean_text" if "clean_text" in result.columns else "original_text"
    )
    result["preprocessed_text"] = (
        result[source_column].map(preprocess_text).astype("string")
    )
    return result


def read_feedback(path: Path) -> pd.DataFrame:
    """Read feedback without treating literal text like ``NA`` as missing."""
    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype={
            "text": "string",
            "original_text": "string",
            "clean_text": "string",
        },
        keep_default_na=False,
    )


def preprocess_feedback_file(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, object]:
    """Preprocess feedback text and write a reproducible summary report."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    report_path = Path(report_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must not overwrite the input file.")

    feedback = read_feedback(input_path)
    processed = preprocess_dataframe(feedback)
    source_column = (
        "clean_text" if "clean_text" in feedback.columns else "original_text"
    )
    source_text = feedback[source_column]
    preprocessed_text = processed["preprocessed_text"]

    original_text_source = (
        feedback["original_text"]
        if "original_text" in feedback.columns
        else feedback["text"]
    )
    row_count_preserved = len(feedback) == len(processed)
    original_text_preserved = original_text_source.equals(
        processed["original_text"]
    )
    input_columns_preserved = set(feedback.columns).issubset(processed.columns)
    feedback_ids_preserved = (
        "feedback_id" not in feedback.columns
        or feedback["feedback_id"].equals(processed["feedback_id"])
    )
    null_source_count = int(source_text.isna().sum())
    empty_source_count = int(
        (source_text.notna() & source_text.astype("string").eq("")).sum()
    )
    empty_after_preprocessing_count = int(
        (preprocessed_text.notna() & preprocessed_text.eq("")).sum()
    )
    changed_text_count = int(
        (source_text.notna() & source_text.ne(preprocessed_text)).sum()
    )
    control_char_count = sum(
        unicodedata.category(character) == "Cc"
        for value in source_text.dropna()
        for character in str(value)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False, encoding="utf-8")

    report_lines = [
        "FEEDBACK TEXT PREPROCESSING REPORT",
        "==================================",
        "",
        f"Input: {input_path}",
        f"Output: {output_path}",
        "",
        f"Input rows: {len(feedback):,}",
        f"Output rows: {len(processed):,}",
        f"Text source column: {source_column}",
        f"Null source text values: {null_source_count:,}",
        f"Empty source text values: {empty_source_count:,}",
        f"Empty values after preprocessing: "
        f"{empty_after_preprocessing_count:,}",
        f"Text values changed by normalization: {changed_text_count:,}",
        f"Control characters replaced with spaces: {control_char_count:,}",
        "",
        "Preprocessing is deterministic: apply Unicode NFC, replace Cc control "
        "characters with spaces, collapse consecutive whitespace, and trim "
        "leading/trailing whitespace.",
        "No words, negations, numbers, punctuation, emojis, or operational "
        "details are removed. No translation or spelling correction is used.",
        "The original_text column is preserved; preprocessed_text is a separate "
        "column. Null values remain null and empty text remains empty.",
        "",
        "Validation checks:",
        f"  row_count_preserved: "
        f"{'PASS' if row_count_preserved else 'FAIL'}",
        f"  original_text_preserved: "
        f"{'PASS' if original_text_preserved else 'FAIL'}",
        f"  input_columns_preserved: "
        f"{'PASS' if input_columns_preserved else 'FAIL'}",
        f"  feedback_ids_preserved_in_order: "
        f"{'PASS' if feedback_ids_preserved else 'FAIL'}",
        "",
        "The input file was read only and was not modified.",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    failures = [
        check
        for check, passed in (
            ("row_count_preserved", row_count_preserved),
            ("original_text_preserved", original_text_preserved),
            ("input_columns_preserved", input_columns_preserved),
            ("feedback_ids_preserved_in_order", feedback_ids_preserved),
        )
        if not passed
    ]
    if failures:
        raise RuntimeError(
            "Text preprocessing validation failed: " + ", ".join(failures)
        )

    return {
        "input_rows": len(feedback),
        "output_rows": len(processed),
        "null_source_text": null_source_count,
        "empty_source_text": empty_source_count,
        "changed_text": changed_text_count,
        "output_path": output_path,
        "report_path": report_path,
    }


def main() -> None:
    summary = preprocess_feedback_file()
    print(f"Preprocessed {summary['output_rows']:,} feedback records.")
    print(f"Output: {summary['output_path']}")
    print(f"Report: {summary['report_path']}")


if __name__ == "__main__":
    main()
