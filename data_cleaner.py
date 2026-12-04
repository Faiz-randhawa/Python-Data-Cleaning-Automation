from pathlib import Path
import logging
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("data_cleaner")

SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}
TEXT_COLUMNS_TO_TITLE = {"name", "full_name", "city"}
MISSING_TOKENS = {"", "nan", "none", "null", "n/a"}


def normalize_column_name(col: object) -> str:
    """Convert a column header into clean snake_case."""
    cleaned = str(col).strip().lower()
    words = cleaned.split()
    normalized = "_".join(words)
    return normalized if normalized else "unnamed_column"


def deduplicate_column_names(columns: list[str]) -> list[str]:
    """Ensure all column names are unique."""
    seen = set()
    unique_cols = []

    for col in columns:
        candidate = col
        count = 2

        while candidate in seen:
            candidate = f"{col}_{count}"
            count += 1

        seen.add(candidate)
        unique_cols.append(candidate)

    return unique_cols


def clean_text_value(value: object) -> object:
    """Strip spaces from strings and convert blank/null tokens to pd.NA."""
    if not isinstance(value, str):
        return value

    stripped = value.strip()
    if stripped.lower() in MISSING_TOKENS:
        return pd.NA
    return stripped


def format_title_value(value: object) -> object:
    """Capitalize words cleanly if value is a string."""
    if not isinstance(value, str):
        return value
    return value.title()


def is_valid_email(value: object) -> bool:
    """Check email structure: local@domain.tld without spaces or invalid dots."""
    if not isinstance(value, str):
        return False

    email = value.strip().lower()
    if not email or any(ch.isspace() for ch in email):
        return False

    if email.count("@") != 1:
        return False

    local_part, domain_part = email.split("@", 1)
    if not local_part or not domain_part:
        return False

    if local_part.startswith(".") or local_part.endswith(".") or ".." in local_part:
        return False

    if "." not in domain_part or ".." in domain_part:
        return False

    domain_labels = domain_part.split(".")
    if any(not label or label.startswith("-") or label.endswith("-") for label in domain_labels):
        return False

    tld = domain_labels[-1]
    if len(tld) < 2 or not tld.isalpha():
        return False

    return True


def load_table(file_path: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Safely load a CSV or XLSX file and return (dataframe, error_message)."""
    suffix = file_path.suffix.lower()

    try:
        if suffix == ".csv":
            return pd.read_csv(file_path), None
        if suffix == ".xlsx":
            return pd.read_excel(file_path, engine="openpyxl"), None
        return None, f"Unsupported file format '{suffix}'. Use .csv or .xlsx."
    except FileNotFoundError:
        return None, f"File not found: '{file_path}'."
    except PermissionError:
        return None, f"Permission denied while reading '{file_path}'. Close the file if open in Excel."
    except pd.errors.EmptyDataError:
        return None, f"'{file_path.name}' is completely empty and has no columns or data."
    except ImportError as exc:
        return None, f"Missing dependency for '{file_path.name}': {exc}"
    except Exception as exc:
        return None, f"Could not read '{file_path.name}': {exc}"


def clean_dataframe(df: pd.DataFrame, file_name: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a DataFrame step by step and track row counts."""
    stats = {
        "initial_rows": len(df),
        "empty_rows_dropped": 0,
        "invalid_emails_dropped": 0,
        "duplicates_dropped": 0,
        "final_rows": 0,
    }

    if df.empty:
        logger.warning("'%s' has 0 rows of data. Nothing to clean.", file_name)
        return df, stats

    df = df.copy()
    normalized_cols = [normalize_column_name(col) for col in df.columns]
    unique_cols = deduplicate_column_names(normalized_cols)

    if unique_cols != normalized_cols:
        logger.warning(
            "Duplicate column names detected in '%s' — renamed to: %s",
            file_name,
            unique_cols,
        )

    df.columns = unique_cols

    # Step 1: Clean text fields first so spaces and null tokens become pd.NA
    for col in df.columns:
        df[col] = df[col].map(clean_text_value)

    # Step 2: Remove rows where every column is missing or blank
    before_blank = len(df)
    df = df.dropna(how="all").copy()
    stats["empty_rows_dropped"] = before_blank - len(df)

    if df.empty:
        logger.warning("'%s' has no non-empty rows left after removing blank rows.", file_name)
        stats["final_rows"] = 0
        return df, stats

    # Step 3: Format name/city columns if present
    for col in TEXT_COLUMNS_TO_TITLE:
        if col in df.columns:
            df[col] = df[col].map(format_title_value)

    # Step 4: Validate emails if an 'email' column exists
    if "email" in df.columns:
        df["email"] = df["email"].map(
            lambda v: v.lower() if isinstance(v, str) else v
        )
        before_email = len(df)
        valid_rows = df["email"].map(is_valid_email)
        df = df[valid_rows].copy()
        stats["invalid_emails_dropped"] = before_email - len(df)
    else:
        logger.info("No 'email' column in '%s' — skipped email validation.", file_name)

    # Step 5: Remove duplicate rows
    before_dupes = len(df)
    df = df.drop_duplicates().copy()
    stats["duplicates_dropped"] = before_dupes - len(df)

    stats["final_rows"] = len(df)
    return df, stats


def save_cleaned_table(df: pd.DataFrame, output_path: Path) -> str | None:
    """Save cleaned DataFrame to CSV or XLSX and return error message if any."""
    suffix = output_path.suffix.lower()
    try:
        if suffix == ".csv":
            df.to_csv(output_path, index=False)
        elif suffix == ".xlsx":
            df.to_excel(output_path, index=False, engine="openpyxl")
        else:
            return f"Unsupported output extension '{suffix}'."
        return None
    except PermissionError:
        return (
            f"Cannot write '{output_path.name}'. "
            f"If the file is open in Excel, close it and run the script again."
        )
    except ImportError as exc:
        return f"Missing dependency to save '{output_path.name}': {exc}"
    except Exception as exc:
        return f"Failed to save '{output_path.name}': {exc}"


def build_report_line(file_name: str, stats: dict[str, int]) -> str:
    """Format a readable single-line summary for one processed file."""
    return (
        f"{file_name} | start: {stats['initial_rows']} | "
        f"blank_dropped: {stats['empty_rows_dropped']} | "
        f"bad_email_dropped: {stats['invalid_emails_dropped']} | "
        f"dupes_dropped: {stats['duplicates_dropped']} | "
        f"final: {stats['final_rows']}"
    )


def run_cleaner(
    input_dir: Path = Path("raw_data"),
    output_dir: Path = Path("cleaned_data"),
    report_path: Path = Path("cleaning_report.txt"),
) -> None:
    """Find input files, clean them, save results, and write a summary report."""
    try:
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Could not create folders: %s", exc)
        return

    input_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not input_files:
        logger.warning(
            "Input folder '%s' is empty or has no .csv / .xlsx files. "
            "Place your input files inside '%s' and run again.",
            input_dir,
            input_dir,
        )
        return

    report_lines = ["DATA CLEANING REPORT", "-" * 50]
    processed_count = 0

    for file_path in input_files:
        df, load_error = load_table(file_path)
        if load_error or df is None:
            logger.error("%s Skipping file.", load_error)
            continue

        cleaned_df, stats = clean_dataframe(df, file_path.name)
        output_file = output_dir / f"cleaned_{file_path.name}"

        save_error = save_cleaned_table(cleaned_df, output_file)
        if save_error:
            logger.error("%s", save_error)
            continue

        processed_count += 1
        report_lines.append(build_report_line(file_path.name, stats))
        logger.info("Cleaned '%s' -> '%s'", file_path.name, output_file.name)

    if processed_count == 0:
        logger.warning("No files were successfully cleaned. Check the errors above.")
        return

    try:
        report_path.write_text("\n".join(report_lines), encoding="utf-8")
        logger.info("Saved summary report to '%s'", report_path)
    except OSError as exc:
        logger.error("Could not write report '%s': %s", report_path, exc)


if __name__ == "__main__":
    run_cleaner()