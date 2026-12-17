"""Clean feedback text while preserving source records and values."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_FEEDBACK_PATH = PROJECT_ROOT / "data" / "raw" / "feedback.csv"
STORE_MASTER_PATH = PROJECT_ROOT / "data" / "raw" / "store_master.csv"
CLEANED_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_feedback.csv"
REVIEW_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "store_id_recovery_review.csv"
)
REPORT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_report"
    / "feedback_cleaning_report.txt"
)


def clean_text(value: object) -> object:
    """Normalize text without translating or changing its wording."""
    if pd.isna(value):
        return pd.NA

    normalized = unicodedata.normalize("NFC", str(value))
    without_controls = "".join(
        " " if unicodedata.category(character) == "Cc" else character
        for character in normalized
    )
    return re.sub(r"\s+", " ", without_controls).strip()


def read_feedback(path: Path) -> pd.DataFrame:
    """Read feedback while preserving literal text such as ``NA``."""
    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype={
            "feedback_id": "string",
            "channel": "string",
            "created_at": "string",
            "store_id": "string",
            "text": "string",
        },
        keep_default_na=False,
        na_values={
            "created_at": [""],
            "rating": [""],
            "store_id": [""],
        },
    )


def find_store_candidates(
    text: object, store_patterns: list[tuple[str, str, re.Pattern[str]]]
) -> list[tuple[str, str]]:
    """Return exact store-name mentions without selecting a store ID."""
    if pd.isna(text):
        return []

    searchable_text = str(clean_text(text)).casefold()
    candidates = []
    for store_id, store_name, pattern in store_patterns:
        if pattern.search(searchable_text):
            candidates.append((store_id, store_name))
    return candidates


def build_store_review(
    feedback: pd.DataFrame, store_master_path: Path
) -> pd.DataFrame:
    """Create review rows for every feedback record missing a store ID."""
    stores = pd.read_csv(
        store_master_path,
        encoding="utf-8",
        dtype={"store_id": "string", "store_name": "string"},
        keep_default_na=False,
    )
    required_store_columns = {"store_id", "store_name"}
    if not required_store_columns.issubset(stores.columns):
        raise ValueError("store_master.csv must contain store_id and store_name.")

    store_patterns = []
    for row in stores[["store_id", "store_name"]].itertuples(index=False):
        store_id = str(row.store_id)
        store_name = str(clean_text(row.store_name))
        if not store_id or not store_name:
            continue
        pattern = re.compile(
            r"(?<!\w)" + re.escape(store_name.casefold()) + r"(?!\w)"
        )
        store_patterns.append((store_id, store_name, pattern))

    review_rows = []
    missing_rows = feedback.loc[feedback["store_id"].isna()]
    for row in missing_rows.itertuples(index=False):
        candidates = find_store_candidates(row.text, store_patterns)
        candidate_ids = sorted({store_id for store_id, _ in candidates})
        candidate_names = sorted({name for _, name in candidates})

        if not candidate_ids:
            status = "no_exact_name_match"
        elif len(candidate_ids) == 1:
            status = "single_exact_name_candidate"
        else:
            status = "ambiguous_multiple_exact_name_candidates"

        review_rows.append(
            {
                "feedback_id": row.feedback_id,
                "created_at_original": row.created_at,
                "channel": row.channel,
                "original_text": row.text,
                "candidate_store_ids": json.dumps(candidate_ids),
                "candidate_store_names": json.dumps(
                    candidate_names, ensure_ascii=False
                ),
                "candidate_count": len(candidate_ids),
                "candidate_status": status,
                "review_required": True,
            }
        )

    return pd.DataFrame(
        review_rows,
        columns=[
            "feedback_id",
            "created_at_original",
            "channel",
            "original_text",
            "candidate_store_ids",
            "candidate_store_names",
            "candidate_count",
            "candidate_status",
            "review_required",
        ],
    )


def validate_cleaned_data(
    original: pd.DataFrame, cleaned: pd.DataFrame
) -> dict[str, bool]:
    """Check that cleaning preserved records and original values."""
    original_nonempty_text = original["text"].notna() & original["text"].ne("")
    cleaned_empty_text = cleaned["clean_text"].isna() | cleaned[
        "clean_text"
    ].eq("")

    return {
        "row_count_preserved": len(original) == len(cleaned),
        "feedback_ids_preserved_in_order": original["feedback_id"]
        .reset_index(drop=True)
        .equals(cleaned["feedback_id"].reset_index(drop=True)),
        "original_text_preserved": original["text"].equals(
            cleaned["original_text"]
        ),
        "missing_ratings_preserved": original["rating"].isna().equals(
            cleaned["rating"].isna()
        )
        and original["rating"].equals(cleaned["rating"]),
        "store_ids_unchanged": original["store_id"].equals(cleaned["store_id"]),
        "nonempty_text_remains_nonempty": not bool(
            (original_nonempty_text & cleaned_empty_text).any()
        ),
    }


def clean_feedback_file(
    input_path: Path = RAW_FEEDBACK_PATH,
    store_master_path: Path = STORE_MASTER_PATH,
    cleaned_output_path: Path = CLEANED_OUTPUT_PATH,
    review_output_path: Path = REVIEW_OUTPUT_PATH,
    report_output_path: Path = REPORT_OUTPUT_PATH,
) -> dict[str, object]:
    """Clean feedback and write processed data, review candidates, and a report."""
    input_path = Path(input_path)
    store_master_path = Path(store_master_path)
    cleaned_output_path = Path(cleaned_output_path)
    review_output_path = Path(review_output_path)
    report_output_path = Path(report_output_path)

    original = read_feedback(input_path)
    required_columns = {
        "feedback_id",
        "channel",
        "created_at",
        "store_id",
        "rating",
        "text",
    }
    if not required_columns.issubset(original.columns):
        raise ValueError("feedback.csv is missing one or more required columns.")

    cleaned = original.copy(deep=True)
    cleaned["original_text"] = original["text"].copy()
    cleaned["clean_text"] = original["text"].map(clean_text).astype("string")
    cleaned["created_at_original"] = original["created_at"].copy()
    parsed_timestamps = pd.to_datetime(
        original["created_at"], format="ISO8601", errors="coerce"
    )
    timestamp_failures = original["created_at"].notna() & parsed_timestamps.isna()
    cleaned["created_at"] = parsed_timestamps

    store_review = build_store_review(original, store_master_path)
    validation_results = validate_cleaned_data(original, cleaned)

    duplicate_id_mask = original["feedback_id"].duplicated(keep=False)
    duplicate_id_rows = int(duplicate_id_mask.sum())
    duplicate_id_excess = int(original["feedback_id"].duplicated().sum())
    missing_store_count = int(original["store_id"].isna().sum())
    missing_rating_count = int(original["rating"].isna().sum())
    nonempty_source_text = original["text"].notna() & original["text"].ne("")
    cleaned_text_empty = cleaned["clean_text"].isna() | cleaned[
        "clean_text"
    ].eq("")
    empty_clean_text_count = int(
        (nonempty_source_text & cleaned_text_empty).sum()
    )
    control_char_count = sum(
        unicodedata.category(character) == "Cc"
        for value in original["text"].dropna()
        for character in str(value)
    )
    changed_text_count = int(
        (
            original["text"].notna()
            & original["text"].ne(cleaned["clean_text"])
        ).sum()
    )
    candidate_counts = store_review["candidate_status"].value_counts().to_dict()
    timestamp_failure_samples = original.loc[
        timestamp_failures, ["feedback_id", "created_at"]
    ].head(10)

    cleaned_output_path.parent.mkdir(parents=True, exist_ok=True)
    review_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_output_path, index=False, encoding="utf-8")
    store_review.to_csv(review_output_path, index=False, encoding="utf-8")

    report_lines = [
        "FEEDBACK CLEANING REPORT",
        "========================",
        "",
        f"Input: {input_path}",
        f"Cleaned output: {cleaned_output_path}",
        f"Store ID review file: {review_output_path}",
        "",
        f"Original records: {len(original):,}",
        f"Cleaned records: {len(cleaned):,}",
        f"Feedback IDs unique: {original['feedback_id'].is_unique}",
        f"Rows involved in duplicate feedback IDs: {duplicate_id_rows:,}",
        f"Duplicate feedback ID occurrences beyond first: {duplicate_id_excess:,}",
        "",
        f"Missing store_id values preserved: {missing_store_count:,}",
        f"Human-review rows written: {len(store_review):,}",
        "Human-review candidate statuses:",
    ]
    if candidate_counts:
        report_lines.extend(
            f"  {status}: {count:,}"
            for status, count in sorted(candidate_counts.items())
        )
    else:
        report_lines.append("  (No missing store IDs to review)")
    report_lines.extend(
        [
            "Candidate matches are not verified store assignments. The cleaned "
            "store_id column is unchanged; no candidate is assigned automatically.",
            "",
            f"Missing rating values preserved: {missing_rating_count:,}",
            "",
            "Text handling:",
            "  original_text is an unchanged copy of the input text column.",
            "  clean_text uses NFC, removes Cc control characters by replacing "
            "them with spaces, and collapses whitespace.",
            "  Punctuation, wording, regional languages, transliteration, and "
            "emoji are otherwise preserved; no translation or spelling "
            "correction is performed.",
            f"  Source texts changed by normalization: {changed_text_count:,}",
            f"  Control characters encountered: {control_char_count:,}",
            f"  Nonempty source texts that became empty: {empty_clean_text_count:,}",
            "",
            "Timestamp handling:",
            "  created_at is parsed as an ISO-8601 datetime; "
            "created_at_original preserves the source string.",
            f"  Missing source timestamps: {int(original['created_at'].isna().sum()):,}",
            f"  Non-missing timestamps that failed conversion: "
            f"{int(timestamp_failures.sum()):,}",
        ]
    )
    if timestamp_failure_samples.empty:
        report_lines.append("  Conversion failure samples: none")
    else:
        report_lines.append("  Conversion failure samples (feedback_id, original):")
        report_lines.extend(
            f"    {feedback_id!r}, {created_at!r}"
            for feedback_id, created_at in timestamp_failure_samples.itertuples(
                index=False, name=None
            )
        )

    report_lines.extend(["", "Validation checks:"])
    report_lines.extend(
        f"  {name}: {'PASS' if passed else 'FAIL'}"
        for name, passed in validation_results.items()
    )
    report_lines.extend(
        [
            "",
            "Source dataset was read only. No records were deleted, no missing "
            "ratings were imputed, and no store IDs were invented or assigned.",
        ]
    )
    report_output_path.write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    failed_checks = [
        name for name, passed in validation_results.items() if not passed
    ]
    if failed_checks:
        raise RuntimeError(
            "Feedback cleaning validation failed: " + ", ".join(failed_checks)
        )

    return {
        "row_count": len(cleaned),
        "duplicate_feedback_id_rows": duplicate_id_rows,
        "missing_store_ids": missing_store_count,
        "store_review_rows": len(store_review),
        "unique_exact_name_candidates": int(
            candidate_counts.get("single_exact_name_candidate", 0)
        ),
        "ambiguous_candidates": int(
            candidate_counts.get("ambiguous_multiple_exact_name_candidates", 0)
        ),
        "timestamp_failures": int(timestamp_failures.sum()),
        "report_path": report_output_path,
        "cleaned_path": cleaned_output_path,
        "review_path": review_output_path,
    }


def main() -> None:
    summary = clean_feedback_file()
    print(f"Cleaned {summary['row_count']:,} feedback records.")
    print(f"Cleaned data: {summary['cleaned_path']}")
    print(f"Store ID review file: {summary['review_path']}")
    print(f"Cleaning report: {summary['report_path']}")
    print(f"Timestamp conversion failures: {summary['timestamp_failures']}")


if __name__ == "__main__":
    main()
