"""Deterministic hashing, timestamps, and atomic JSON/CSV serialization."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def read_json(path: str | Path) -> Any:
    """Read strict JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write_json(path: str | Path, data: Any) -> str:
    """Atomically write strict RFC-8259 JSON (disallow NaN/Infinity) and return SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{uuid.uuid4().hex}")
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, target)
    return sha256_file(target)


def atomic_write_csv(path: str | Path, frame: pd.DataFrame, float_format: str = "%.17g") -> str:
    """Atomically write DataFrame to CSV with Unix newlines and return SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{uuid.uuid4().hex}")
    frame.to_csv(tmp, index=False, lineterminator="\n", float_format=float_format)
    os.replace(tmp, target)
    return sha256_file(target)
