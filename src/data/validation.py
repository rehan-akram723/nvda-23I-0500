"""Strict OHLCV and date validation plus canonical snapshot hashing."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

REQUIRED_COLUMNS: tuple[str, ...] = ("date", "open", "high", "low", "close", "volume")


@dataclass
class BarValidationResult:
    """Validation result for a single daily bar."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    bar: dict[str, Any] | None = None


@dataclass
class SnapshotValidationResult:
    """Validation result for a full bar snapshot."""

    is_valid: bool
    valid_bars: list[dict[str, Any]]
    invalid_indices: list[int]
    errors: list[str]
    latest_bar_valid: bool
    data_sha256: str | None


def _parse_iso_date(value: Any) -> str | None:
    """Validate strict YYYY-MM-DD date string without mutating invalid types."""
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return None
    return value


def _parse_positive_float(value: Any) -> float | None:
    """Parse finite strictly-positive float, rejecting booleans and NaN/Inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return num


def _parse_nonnegative_int(value: Any) -> int | None:
    """Parse finite nonnegative integer volume, rejecting booleans and fractional values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or value < 0:
            return None
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if not s or "." in s:
            return None
        try:
            num = int(s)
        except ValueError:
            return None
        return num if num >= 0 else None
    return None


def compute_canonical_data_sha256(bars: list[dict[str, Any]]) -> str | None:
    """Compute lowercase SHA-256 hex of canonical sorted JSON bar array, or None on serialization failure."""
    try:
        sorted_bars = sorted(bars, key=lambda b: str(b.get("date", "")) if isinstance(b, dict) else "")
        payload = json.dumps(
            sorted_bars,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_bar(bar: dict[str, Any], index: int = 0) -> BarValidationResult:
    """Validate a single OHLCV bar against the assignment contract."""
    if not isinstance(bar, dict):
        return BarValidationResult(is_valid=False, errors=[f"bar[{index}]: expected dict"], bar=None)

    errors: list[str] = []
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in bar]
    if missing_cols:
        errors.append(f"bar[{index}]: missing columns {missing_cols}")
        return BarValidationResult(is_valid=False, errors=errors, bar=None)

    parsed_date = _parse_iso_date(bar.get("date"))
    if parsed_date is None:
        errors.append(f"bar[{index}]: invalid ISO date '{bar.get('date')}'")

    open_p = _parse_positive_float(bar.get("open"))
    high_p = _parse_positive_float(bar.get("high"))
    low_p = _parse_positive_float(bar.get("low"))
    close_p = _parse_positive_float(bar.get("close"))
    vol = _parse_nonnegative_int(bar.get("volume"))

    for name, val in (("open", open_p), ("high", high_p), ("low", low_p), ("close", close_p)):
        if val is None:
            errors.append(f"bar[{index}]: invalid positive finite price '{name}'={bar.get(name)!r}")
    if vol is None:
        errors.append(f"bar[{index}]: invalid nonnegative integer 'volume'={bar.get('volume')!r}")

    if None not in (open_p, high_p, low_p, close_p):
        if low_p > high_p:
            errors.append(f"bar[{index}]: low ({low_p}) > high ({high_p})")
        if not (low_p <= open_p <= high_p):
            errors.append(f"bar[{index}]: open ({open_p}) outside [low={low_p}, high={high_p}]")
        if not (low_p <= close_p <= high_p):
            errors.append(f"bar[{index}]: close ({close_p}) outside [low={low_p}, high={high_p}]")

    if errors:
        return BarValidationResult(is_valid=False, errors=errors, bar=None)

    normalized = {
        "date": parsed_date,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": vol,
    }
    return BarValidationResult(is_valid=True, errors=[], bar=normalized)


def validate_bars(bars: list[dict[str, Any]], require_chronological: bool = True) -> SnapshotValidationResult:
    """Validate a snapshot of bars, checking OHLCV bounds, duplicates, and chronological ordering."""
    data_sha256 = compute_canonical_data_sha256(bars)
    if not bars:
        return SnapshotValidationResult(
            is_valid=False,
            valid_bars=[],
            invalid_indices=[],
            errors=["snapshot contains zero bars"],
            latest_bar_valid=False,
            data_sha256=data_sha256,
        )

    valid_bars: list[dict[str, Any]] = []
    invalid_indices: list[int] = []
    errors: list[str] = []
    seen_dates: set[str] = set()
    prev_date: str | None = None
    latest_bar_valid = False
    last_idx = len(bars) - 1

    for idx, raw_bar in enumerate(bars):
        res = validate_bar(raw_bar, index=idx)
        row_ok = res.is_valid
        if not res.is_valid:
            errors.extend(res.errors)
        else:
            assert res.bar is not None
            d = res.bar["date"]
            if d in seen_dates:
                errors.append(f"bar[{idx}]: duplicate date '{d}'")
                row_ok = False
            if require_chronological and prev_date is not None and d < prev_date:
                errors.append(f"bar[{idx}]: non-chronological date '{d}' < '{prev_date}'")
                row_ok = False
            seen_dates.add(d)
            if prev_date is None or d > prev_date:
                prev_date = d

        if row_ok and res.bar is not None:
            valid_bars.append(res.bar)
        else:
            invalid_indices.append(idx)

        if idx == last_idx:
            latest_bar_valid = row_ok

    return SnapshotValidationResult(
        is_valid=len(errors) == 0,
        valid_bars=valid_bars,
        invalid_indices=invalid_indices,
        errors=errors,
        latest_bar_valid=latest_bar_valid,
        data_sha256=data_sha256,
    )
