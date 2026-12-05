"""Dataset ingestion and normalization supporting both 6-column NVDA and 7-column multi-ticker CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Any

from src.data.validation import REQUIRED_COLUMNS, compute_canonical_data_sha256, validate_bars


def _coerce_price(raw: str | None) -> float | str | None:
    if raw is None:
        return None
    s = raw.strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return s


def _coerce_volume(raw: str | None) -> int | float | str | None:
    if raw is None:
        return None
    s = raw.strip()
    if s == "":
        return None
    if "." in s:
        try:
            return float(s)
        except ValueError:
            return s
    try:
        return int(s)
    except ValueError:
        return s


def load_csv_to_bars(csv_path: str | Path, symbol: str = "NVDA") -> list[dict[str, Any]]:
    """Load bars from a 6-column NVDA CSV or filter a 7-column multi-ticker CSV by symbol."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{path}' has no header row.")

        fieldnames = [col.strip() for col in reader.fieldnames]
        missing = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(f"CSV '{path}' missing required columns: {missing}")

        ticker_col = next((c for c in ("Name", "name", "symbol", "ticker") if c in fieldnames), None)
        target_symbol = symbol.strip().upper()
        bars: list[dict[str, Any]] = []

        for row in reader:
            if ticker_col is not None:
                row_sym = (row.get(ticker_col) or "").strip().upper()
                if row_sym != target_symbol:
                    continue
            bars.append(
                {
                    "date": (row.get("date") or "").strip(),
                    "open": _coerce_price(row.get("open")),
                    "high": _coerce_price(row.get("high")),
                    "low": _coerce_price(row.get("low")),
                    "close": _coerce_price(row.get("close")),
                    "volume": _coerce_volume(row.get("volume")),
                }
            )

    return bars


def file_sha256(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_nvda_dataset(
    source_csv: str | Path,
    output_csv: str | Path,
    max_date: str | None = None,
    symbol: str = "NVDA",
) -> dict[str, Any]:
    """Ingest, filter, validate, and write canonical 6-column NVDA CSV without mutating source."""
    bars = load_csv_to_bars(source_csv, symbol=symbol)
    if max_date is not None:
        bars = [b for b in bars if isinstance(b.get("date"), str) and b["date"] <= max_date]

    validation = validate_bars(bars, require_chronological=True)
    if not validation.is_valid:
        preview = "; ".join(validation.errors[:5])
        raise ValueError(f"Dataset validation failed ({len(validation.errors)} errors): {preview}")

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=list(REQUIRED_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(validation.valid_bars)

    return {
        "source_csv": str(source_csv),
        "output_csv": str(output_csv),
        "row_count": len(validation.valid_bars),
        "date_min": validation.valid_bars[0]["date"],
        "date_max": validation.valid_bars[-1]["date"],
        "file_sha256": file_sha256(out_path),
        "data_sha256": compute_canonical_data_sha256(validation.valid_bars),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical 6-column NVDA dataset.")
    parser.add_argument("--source", required=True, help="Path to source CSV.")
    parser.add_argument("--output", required=True, help="Path to canonical output CSV.")
    parser.add_argument("--max-date", default=None, help="Optional inclusive YYYY-MM-DD cutoff.")
    parser.add_argument("--symbol", default="NVDA", help="Ticker symbol to filter when Name column exists.")
    args = parser.parse_args()

    meta = prepare_nvda_dataset(
        source_csv=args.source,
        output_csv=args.output,
        max_date=args.max_date,
        symbol=args.symbol,
    )
    print(meta)


if __name__ == "__main__":
    main()
