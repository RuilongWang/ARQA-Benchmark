from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Set


def read_packs(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and isinstance(obj.get("packs"), list):
        return obj["packs"]
    if isinstance(obj, list):
        return obj
    raise ValueError("packs JSON must be array or object with key 'packs'")


def sample_qas(packs: List[Dict[str, Any]], k: int, seed: int = 42) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    # Deprecated: sampling not used in current experiments. Keep for backward compatibility.
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pack in packs:
        for qa in (pack.get("qas") or []):
            if qa.get("verified") is True:
                pairs.append((pack, qa))
    return pairs


def load_context_from_agg_db(db_path: str, table_id: str, table: str = "context_packs") -> Dict[str, Any] | None:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT headers, merged_headers, rows, stub_col, paragraphs FROM {table} WHERE table_id=?",
            (table_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        headers, merged_headers, rows, stub_col, paragraphs = row
        return {
            "headers": json.loads(headers) if headers else [],
            "merged_headers": json.loads(merged_headers) if merged_headers else None,
            "rows": json.loads(rows) if rows else [],
            "stub_col": json.loads(stub_col) if stub_col else None,
            "paragraphs": json.loads(paragraphs) if paragraphs else [],
        }
    finally:
        conn.close()


def _load_verified_table_ids(meta_path: str) -> Set[str]:
    p = Path(meta_path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    good = obj.get("good_packs", {})
    tids = good.get("table_ids") or []
    return set(tids)


def iter_samples_with_context(packs_path: str, db_path: str, seed: int = 42, meta_path: str | None = None, limit_packs: int | None = None) -> Iterable[Dict[str, Any]]:
    packs = read_packs(packs_path)
    # Take the first N packs in order (no pack-level filtering)
    if limit_packs is not None and limit_packs > 0:
        packs = packs[:limit_packs]

    for pack in packs:
        tid = pack.get("table_id")
        ctx = load_context_from_agg_db(db_path, tid) or {}
        for qa in (pack.get("qas") or []):
            if qa.get("verified") is True:
                yield {
                    "table_id": tid,
                    "pack": pack,
                    "qa": qa,
                    "context": ctx,
                }


