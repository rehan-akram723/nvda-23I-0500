"""Unit and contract tests for Phase 1: config, ingestion, OHLCV validation, and canonical hashing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.config import Settings
from src.data.ingestion import load_csv_to_bars, prepare_nvda_dataset
from src.data.validation import (
    compute_canonical_data_sha256,
    validate_bar,
    validate_bars,
)


def _valid_bar(
    date: str = "2025-03-06",
    open_p: float = 120.0,
    high: float = 124.0,
    low: float = 119.0,
    close: float = 123.0,
    volume: int = 210000000,
) -> dict:
    return {
        "date": date,
        "open": open_p,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


def test_settings_offline_and_replay_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.delenv("MARKET_API_URL", raising=False)
    monkeypatch.delenv("MARKET_API_TOKEN", raising=False)
    monkeypatch.delenv("SESSION_ID", raising=False)
    monkeypatch.setenv("ROLL_NO", "")
    s_offline = Settings.from_env(load_env_file=False)
    s_offline.validate_for_mode()

    monkeypatch.setenv("DATA_MODE", "replay")
    s_replay = Settings.from_env(load_env_file=False)
    with pytest.raises(ValueError, match="MARKET_API_URL"):
        s_replay.validate_for_mode()


def test_ingestion_supports_six_and_seven_column_csvs(tmp_path: Path) -> None:
    six_col = tmp_path / "nvda_6.csv"
    six_col.write_text(
        "date,open,high,low,close,volume\n"
        "2025-03-06,120.0,124.0,119.0,123.0,210000000\n"
        "2025-03-07,123.0,126.0,122.0,125.0,0\n",
        encoding="utf-8",
    )
    bars_6 = load_csv_to_bars(six_col)
    assert len(bars_6) == 2
    assert bars_6[1]["volume"] == 0
    assert validate_bars(bars_6).is_valid

    seven_col = tmp_path / "multi_7.csv"
    seven_col.write_text(
        "date,open,high,low,close,volume,Name\n"
        "2025-03-06,10.0,11.0,9.0,10.5,100,AAPL\n"
        "2025-03-06,120.0,124.0,119.0,123.0,210000000,NVDA\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "out_nvda.csv"
    meta = prepare_nvda_dataset(seven_col, out_csv)
    assert meta["row_count"] == 1
    assert meta["date_min"] == "2025-03-06"
    assert out_csv.read_text(encoding="utf-8").startswith("date,open,high,low,close,volume\n")


@pytest.mark.parametrize(
    "bad_override",
    [
        {"close": None},
        {"open": 0.0},
        {"low": -1.0},
        {"high": 118.0},  # high < open and close
        {"low": 121.0},   # low > open
        {"open": 125.0},  # open > high
        {"close": float("nan")},
        {"close": float("inf")},
        {"open": True},
        {"volume": -5},
        {"volume": 100.5},
        {"volume": "100.5"},
        {"volume": True},
        {"date": "2025/03/06"},
        {"date": "2025-02-30"},
        {"date": 20250306},
    ],
)
def test_validate_bar_rejects_malformed_records(bad_override: dict) -> None:
    bar = _valid_bar()
    bar.update(bad_override)
    res = validate_bar(bar)
    assert not res.is_valid
    assert len(res.errors) >= 1


def test_validate_bars_rejects_duplicates_and_non_chronological() -> None:
    dup = [_valid_bar("2025-03-06"), _valid_bar("2025-03-06")]
    res_dup = validate_bars(dup)
    assert not res_dup.is_valid
    assert not res_dup.latest_bar_valid
    assert any("duplicate" in e for e in res_dup.errors)

    unordered = [_valid_bar("2025-03-07"), _valid_bar("2025-03-06")]
    res_order = validate_bars(unordered)
    assert not res_order.is_valid
    assert any("non-chronological" in e for e in res_order.errors)


def test_canonical_data_sha256_determinism_and_nan_handling() -> None:
    b1 = {"volume": 100, "date": "2025-03-06", "close": 123.0, "low": 119.0, "high": 124.0, "open": 120.0}
    b2 = _valid_bar("2025-03-07")
    h_a = compute_canonical_data_sha256([b2, b1])
    h_b = compute_canonical_data_sha256([b1, b2])
    assert h_a is not None
    assert h_a == h_b
    assert len(h_a) == 64

    # Stable sort preserves order of duplicate dates
    dup_a = _valid_bar("2025-03-06", close=121.0)
    dup_b = _valid_bar("2025-03-06", close=122.0)
    assert compute_canonical_data_sha256([dup_a, dup_b]) != compute_canonical_data_sha256([dup_b, dup_a])

    # NaN fails allow_nan=False and returns None
    nan_bar = _valid_bar("2025-03-06", close=math.nan)
    assert compute_canonical_data_sha256([nan_bar]) is None


def test_dvc_tracked_nvda_dataset_is_valid() -> None:
    dataset_path = Path("data/nvda.csv")
    assert dataset_path.exists(), "data/nvda.csv should be present via ingestion or dvc pull"
    bars = load_csv_to_bars(dataset_path)
    res = validate_bars(bars, require_chronological=True)
    assert res.is_valid
    assert len(res.valid_bars) >= 1200
