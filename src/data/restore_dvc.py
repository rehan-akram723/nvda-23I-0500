"""Restore a DVC-tracked file directly from the repo-local dvc_store with MD5 verification."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def _read_dvc_md5(dvc_file: Path) -> str:
    for line in dvc_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- md5:") or s.startswith("md5:"):
            return s.split(":", 1)[1].strip()
    raise ValueError(f"Could not find md5 in {dvc_file}")


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def restore_from_dvc_store(
    dvc_file: str | Path,
    store_dir: str | Path,
    destinations: list[str | Path],
) -> str:
    """Restore DVC-tracked artifact from local store and verify MD5 integrity."""
    dvc_path = Path(dvc_file)
    md5_hex = _read_dvc_md5(dvc_path)
    obj_path = Path(store_dir) / "files" / "md5" / md5_hex[:2] / md5_hex[2:]
    if not obj_path.exists():
        raise FileNotFoundError(f"DVC object missing in store: {obj_path}")

    actual = _file_md5(obj_path)
    if actual != md5_hex:
        raise ValueError(f"DVC store checksum mismatch: expected {md5_hex}, got {actual}")

    for dest in destinations:
        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(obj_path, dest_path)

    return md5_hex


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore DVC-tracked file from local dvc_store.")
    parser.add_argument("--dvc-file", default="data/nvda.csv.dvc")
    parser.add_argument("--store-dir", default="dvc_store")
    parser.add_argument("--dest", nargs="+", required=True)
    args = parser.parse_args()
    md5_hex = restore_from_dvc_store(args.dvc_file, args.store_dir, args.dest)
    print(f"Restored {args.dest} (md5={md5_hex})")


if __name__ == "__main__":
    main()
