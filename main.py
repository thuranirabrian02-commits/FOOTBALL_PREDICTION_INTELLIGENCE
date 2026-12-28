
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from python.data_collection import (
    HistoricalDataCollector,
    FixtureCollector,
    OddsCollector,
)
from python.data_storage import (
    DataStorageEngine,
    DataStorageError,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "database" / "football_predictions.db"

DATA_DIRECTORIES = {
    "historical": PROJECT_ROOT / "data" / "historical",
    "fixtures": PROJECT_ROOT / "data" / "fixtures",
    "odds": PROJECT_ROOT / "data" / "raw",
}


def csv_files(directory: Path) -> list[Path]:
    """Return CSV files in a directory, sorted by path."""

    if not directory.exists():
        return []

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() == ".csv"
    )


def inspect_data_directories() -> dict[str, dict[str, Any]]:
    results = {}

    for name, directory in DATA_DIRECTORIES.items():
        files = csv_files(directory)

        results[name] = {
            "directory": str(directory),
            "exists": directory.exists(),
            "csv_files": len(files),
            "available": bool(files),
            "files": [str(path) for path in files],
        }

    return results


def inspect_database() -> dict[str, int]:
    engine = DataStorageEngine(str(DATABASE_PATH))

    try:
        return engine.get_record_counts()
    finally:
        engine.close()


def build_readiness_report() -> dict[str, Any]:
    directory_status = inspect_data_directories()
    database_counts = inspect_database()

    missing_inputs = []

    for table, description in (
        ("historical_matches", "Historical matches"),
        ("fixtures", "Upcoming fixtures"),
        ("odds", "Bookmaker odds"),
    ):
        if database_counts.get(table, 0) == 0:
            missing_inputs.append(
                f"{description} are missing from the database."
            )

    return {
        "application": "FOOTBALL_PREDICTION_INTELLIGENCE",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "database": {
            "path": str(DATABASE_PATH),
            "record_counts": database_counts,
        },
        "data_directories": directory_status,
        "missing_inputs": missing_inputs,
        "readiness_status": (
            "DATA_READY_FOR_PIPELINE_VALIDATION"
            if not missing_inputs
            else "DATA_INCOMPLETE"
        ),
        "betting_decision": "NO BET",
        "prediction_generated": False,
    }


def _dataframe_from_result(
    result: Any,
    attribute: str,
    file_path: Path,
) -> Any:
    """Extract a collector's accepted DataFrame."""

    data = getattr(result, attribute, None)

    if data is None:
        raise ValueError(
            f"{file_path.name}: collector result has no "
            f"'{attribute}' attribute."
        )

    if not hasattr(data, "columns"):
        raise ValueError(
            f"{file_path.name}: '{attribute}' is not a DataFrame."
        )

    return data


def ingest_historical(
    engine: DataStorageEngine,
) -> dict[str, Any]:
    collector = HistoricalDataCollector()

    report = {
        "files_processed": 0,
        "records_accepted": 0,
        "records_rejected": 0,
        "records_inserted": 0,
        "duplicates": 0,
        "errors": [],
        "files": [],
    }

    for file_path in csv_files(DATA_DIRECTORIES["historical"]):
        try:
            result = collector.load_csv(file_path)

            accepted = _dataframe_from_result(
                result,
                "matches",
                file_path,
            )

            rejected = getattr(result, "rejected", None)
            rejected_count = (
                len(rejected) if rejected is not None else 0
            )

            stored = engine.store_historical_matches(accepted)

            report["files_processed"] += 1
            report["records_accepted"] += len(accepted)
            report["records_rejected"] += rejected_count
            report["records_inserted"] += stored["inserted"]
            report["duplicates"] += stored["duplicates"]

            report["files"].append({
                "file": str(file_path),
                "accepted": len(accepted),
                "rejected": rejected_count,
                "storage": stored,
                "status": "PROCESSED",
            })

        except Exception as exc:
            report["errors"].append({
                "file": str(file_path),
                "error": str(exc),
            })

    return report


def ingest_fixtures(
    engine: DataStorageEngine,
) -> dict[str, Any]:
    collector = FixtureCollector()

    report = {
        "files_processed": 0,
        "records_accepted": 0,
        "records_rejected": 0,
        "records_inserted": 0,
        "duplicates": 0,
        "errors": [],
        "files": [],
    }

    for file_path in csv_files(DATA_DIRECTORIES["fixtures"]):
        try:
            result = collector.load_csv(file_path)

            accepted = _dataframe_from_result(
                result,
                "fixtures",
                file_path,
            )

            rejected = getattr(result, "rejected", None)
            rejected_count = (
                len(rejected) if rejected is not None else 0
            )

            stored = engine.store_fixtures(accepted)

            report["files_processed"] += 1
            report["records_accepted"] += len(accepted)
            report["records_rejected"] += rejected_count
            report["records_inserted"] += stored["inserted"]
            report["duplicates"] += stored["duplicates"]

            report["files"].append({
                "file": str(file_path),
                "accepted": len(accepted),
                "rejected": rejected_count,
                "storage": stored,
                "status": "PROCESSED",
            })

        except Exception as exc:
            report["errors"].append({
                "file": str(file_path),
                "error": str(exc),
            })

    return report


def ingest_odds(
    engine: DataStorageEngine,
) -> dict[str, Any]:
    collector = OddsCollector()

    report = {
        "files_processed": 0,
        "records_accepted": 0,
        "records_rejected": 0,
        "records_inserted": 0,
        "duplicates": 0,
        "errors": [],
        "files": [],
    }

    for file_path in csv_files(DATA_DIRECTORIES["odds"]):
        try:
            # Do not invent collected_at timestamps.
            # The CSV must contain genuine collection timestamps.
            result = collector.collect(
                file_path,
                source_name=file_path.stem,
            )

            accepted = _dataframe_from_result(
                result,
                "odds",
                file_path,
            )

            rejected = getattr(result, "rejected", None)
            rejected_count = (
                len(rejected) if rejected is not None else 0
            )

            stored = engine.store_odds(accepted)

            report["files_processed"] += 1
            report["records_accepted"] += len(accepted)
            report["records_rejected"] += rejected_count
            report["records_inserted"] += stored["inserted"]
            report["duplicates"] += stored["duplicates"]

            report["files"].append({
                "file": str(file_path),
                "accepted": len(accepted),
                "rejected": rejected_count,
                "storage": stored,
                "status": "PROCESSED",
            })

        except Exception as exc:
            report["errors"].append({
                "file": str(file_path),
                "error": str(exc),
            })

    return report



def run_ingestion() -> dict[str, Any]:
    engine = DataStorageEngine(str(DATABASE_PATH))

    try:
        ingestion = {
            "historical": ingest_historical(engine),
            "fixtures": ingest_fixtures(engine),
            "odds": ingest_odds(engine),
        }

        counts = engine.get_record_counts()

    finally:
        engine.close()

    errors_exist = any(
        section["errors"]
        for section in ingestion.values()
    )

    files_processed = sum(
        section["files_processed"]
        for section in ingestion.values()
    )

    records_inserted = sum(
        section["records_inserted"]
        for section in ingestion.values()
    )

    if errors_exist:
        ingestion_status = "COMPLETED_WITH_ERRORS"
    elif files_processed == 0:
        ingestion_status = "NO_INPUT_FILES"
    elif records_inserted == 0:
        ingestion_status = "NO_NEW_RECORDS"
    else:
        ingestion_status = "COMPLETED"

    return {
        "application": "FOOTBALL_PREDICTION_INTELLIGENCE",
        "ingestion_time": datetime.now(timezone.utc).isoformat(),
        "database": str(DATABASE_PATH),
        "ingestion": ingestion,
        "database_record_counts": counts,
        "ingestion_status": ingestion_status,
        "prediction_generated": False,
        "betting_decision": "NO BET",
    }


def save_report(
    report: dict[str, Any],
    filename: str,
) -> Path:
    directory = PROJECT_ROOT / "reports" / "daily"
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / filename

    path.write_text(
        json.dumps(report, indent=4, default=str),
        encoding="utf-8",
    )

    return path


def print_readiness(report: dict[str, Any]) -> None:
    print("\n" + "=" * 65)
    print("FOOTBALL PREDICTION INTELLIGENCE")
    print("APPLICATION DATA READINESS")
    print("=" * 65)

    print(f"\nReadiness: {report['readiness_status']}")

    for table, count in report["database"]["record_counts"].items():
        print(f"  {table}: {count}")

    print("\nMISSING INPUTS")

    if report["missing_inputs"]:
        for item in report["missing_inputs"]:
            print(f"  [MISSING] {item}")
    else:
        print("  No missing database record categories detected.")

    print("\nBETTING DECISION: NO BET")
    print("PREDICTION GENERATED: False")
    print("=" * 65)


def print_ingestion(report: dict[str, Any]) -> None:
    print("\n" + "=" * 65)
    print("FOOTBALL PREDICTION INTELLIGENCE")
    print("DATA INGESTION")
    print("=" * 65)

    print(f"\nStatus: {report['ingestion_status']}")

    for category, details in report["ingestion"].items():
        print(f"\n{category.upper()}")

        print(f"  Files processed: {details['files_processed']}")
        print(f"  Accepted: {details['records_accepted']}")
        print(f"  Rejected: {details['records_rejected']}")
        print(f"  Inserted: {details['records_inserted']}")
        print(f"  Duplicates: {details['duplicates']}")

        for error in details["errors"]:
            print(f"  ERROR: {error['file']}")
            print(f"         {error['error']}")

    print("\nDATABASE RECORD COUNTS")

    for table, count in report["database_record_counts"].items():
        print(f"  {table}: {count}")

    print("\nBETTING DECISION: NO BET")
    print("PREDICTION GENERATED: False")
    print("=" * 65)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Football Prediction Intelligence application."
    )

    parser.add_argument(
        "--status",
        action="store_true",
        help="Inspect database readiness.",
    )

    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Import CSV data into the SQLite database.",
    )

    args = parser.parse_args()

    try:
        if args.ingest:
            report = run_ingestion()
            print_ingestion(report)

            path = save_report(
                report,
                "data_ingestion.json",
            )

        else:
            report = build_readiness_report()
            print_readiness(report)

            path = save_report(
                report,
                "application_readiness.json",
            )

        print(f"\nReport saved: {path}")
        return 0

    except (DataStorageError, OSError, ValueError) as exc:
        print(f"\nAPPLICATION ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
