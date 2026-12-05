"""Evaluation data access for the sealed Paper B splits."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def require_holdout_authorization(
    split: str,
    *,
    prereg: Path | None = None,
    freeze: Path | None = None,
    h1_receipt: Path | None = None,
) -> None:
    """Require an approved freeze of the exact prereg and H1 completion before H2."""
    if split in {"train", "val"}:
        return
    if split not in {"H1", "H2"}:
        raise ValueError(f"Unknown evaluation split {split}")
    if prereg is None or freeze is None or not prereg.is_file() or not freeze.is_file():
        raise PermissionError(f"{split} is sealed without a preregistration and author freeze")
    digest = hashlib.sha256(prereg.read_bytes()).hexdigest()
    approval = json.loads(freeze.read_text(encoding="utf-8"))
    if approval.get("approved") is not True or approval.get("prereg_sha256") != digest:
        raise PermissionError("The author freeze does not approve this preregistration hash")
    if split == "H2":
        if h1_receipt is None or not h1_receipt.is_file():
            raise PermissionError("H2 is sealed until H1 is complete")
        receipt = json.loads(h1_receipt.read_text(encoding="utf-8"))
        if (
            receipt.get("split") != "H1"
            or receipt.get("status") != "complete"
            or receipt.get("prereg_sha256") != digest
        ):
            raise PermissionError("H1 completion does not match the current preregistration")


def read_scoring_split(
    path: Path,
    split: str,
    *,
    prereg: Path | None = None,
    freeze: Path | None = None,
    h1_receipt: Path | None = None,
) -> pd.DataFrame:
    require_holdout_authorization(split, prereg=prereg, freeze=freeze, h1_receipt=h1_receipt)
    return pq.read_table(path, filters=[("split", "=", split)]).to_pandas()


def read_development(path: Path, columns: list[str]) -> pd.DataFrame:
    """Project the selected features and development rows at the parquet reader."""
    return pq.read_table(
        path, columns=columns, filters=[("split", "in", ["train", "val"])]
    ).to_pandas()
