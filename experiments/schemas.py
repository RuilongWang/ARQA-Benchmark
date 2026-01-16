from __future__ import annotations

from typing import Any, Dict, List, Optional, Union


CellEvidence = Dict[str, Any]
TextSpanEvidence = Dict[str, Any]


def is_cell_evidence(obj: Any) -> bool:
    return isinstance(obj, dict) and all(k in obj for k in ("table_id", "row", "col"))


def is_text_span(obj: Any) -> bool:
    return isinstance(obj, dict) and all(k in obj for k in ("para_id", "start", "end"))


def validate_lookup(pred: Dict[str, Any]) -> bool:
    required = ["answer_text", "evidence"]
    if not all(k in pred for k in required):
        return False
    ev = pred.get("evidence")
    if not isinstance(ev, list) or not ev:
        return False
    return all(is_cell_evidence(e) or is_text_span(e) for e in ev)


def validate_arithmetic(pred: Dict[str, Any]) -> bool:
    required = ["answer_text", "answer_value", "unit", "program", "evidence"]
    if not all(k in pred for k in required):
        return False
    if not isinstance(pred.get("program"), list):
        return False
    ev = pred.get("evidence")
    if not isinstance(ev, list) or not all(is_cell_evidence(e) for e in ev):
        return False
    return True


def validate_insight(pred: Dict[str, Any]) -> bool:
    if "answer_text" not in pred:
        return False
    claims = pred.get("claims")
    if not isinstance(claims, list) or not claims:
        return False
    ok = True
    for c in claims:
        if not isinstance(c, dict) or "text" not in c:
            ok = False
            break
        ev = c.get("evidence")
        if not isinstance(ev, list) or not ev:
            ok = False
            break
        if not all(is_cell_evidence(e) or is_text_span(e) for e in ev):
            ok = False
            break
    return ok


def validate_by_family(family: str, pred: Dict[str, Any]) -> bool:
    f = family.lower()
    if f.startswith("lookup"):
        return validate_lookup(pred)
    if f.startswith("arith"):
        return validate_arithmetic(pred)
    if f.startswith("insight"):
        return validate_insight(pred)
    return False


