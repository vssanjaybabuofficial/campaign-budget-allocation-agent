"""Mutated-fixture builder: copy the real dataset and apply one targeted SQL change.

Each trap test builds a throwaway copy of `dataset/` with a single deliberate
change (a report moved past the cutoff, a scope made ineligible, a decoy
event injected, ...) and asserts that the agent and evaluator react to it.
The real `dataset/` is never touched.
"""
from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET = REPO_ROOT / "dataset"


def copy_dataset(dest: Path) -> Path:
    """Copy the SQLite files, CSVs and briefs into `dest` (media is linked, not copied)."""
    dest.mkdir(parents=True, exist_ok=True)
    for src in DATASET.iterdir():
        if src.suffix in {".sqlite", ".csv", ".md"}:
            shutil.copy2(src, dest / src.name)
    shutil.copytree(DATASET / "campaign_briefs", dest / "campaign_briefs")
    (dest / "media").symlink_to(DATASET / "media", target_is_directory=True)
    return dest


def mutate(dest: Path, db_name: str, sql: str, params: tuple = ()) -> Path:
    """Copy the dataset into `dest` and run one write statement against `db_name`."""
    root = copy_dataset(dest)
    con = sqlite3.connect(root / db_name)
    try:
        cur = con.execute(sql, params)
        if cur.rowcount == 0:
            raise AssertionError(f"mutation matched no rows: {sql} {params}")
        con.commit()
    finally:
        con.close()
    return root
