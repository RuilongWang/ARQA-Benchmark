from __future__ import annotations

from typing import Any, Dict, List, Tuple, Optional

from .model_adapters import ModelAdapter
from .prompts import (
    SYSTEM,
    user_prompt_s1,
    user_prompt_s1_enhanced,
    user_prompt_lookup,
    user_prompt_lookup_enhanced,
    user_prompt_arithmetic,
    user_prompt_arithmetic_enhanced,
    user_prompt_insight,
    user_prompt_insight_enhanced,
    planner_prompt,
    verifier_prompt,
)
from .json_utils import parse_json_with_repair
from .schemas import validate_by_family


def _build_prompt_pack(pack: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    prompt_pack = {
        "table_id": pack.get("table_id"),
    }
    for key in ("headers", "merged_headers", "rows", "stub_col", "paragraphs"):
        if key in context:
            if key == "paragraphs":
                # Only keep para_id and text for each paragraph
                pars_in = context.get("paragraphs") or []
                pars_out: List[Dict[str, Any]] = []
                if isinstance(pars_in, list):
                    for p in pars_in:
                        if not isinstance(p, dict):
                            continue
                        pid = p.get("para_id")
                        txt = p.get("text", "")
                        if isinstance(pid, str) and pid:
                            pars_out.append({"para_id": pid, "text": str(txt or "")})
                prompt_pack["paragraphs"] = pars_out
            else:
                prompt_pack[key] = context[key]
    return prompt_pack


def run_s1(adapter: ModelAdapter, pack: Dict[str, Any], qa: Dict[str, Any], context: Dict[str, Any], temperature: float, top_p: Optional[float] = None, enhanced: bool = False) -> Dict[str, Any]:
    sanitized_pack = _build_prompt_pack(pack, context)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (user_prompt_s1_enhanced if enhanced else user_prompt_s1)(sanitized_pack, {"question": qa.get("question")})},
    ]
    out = adapter.generate_json(messages, schema_hint=None, temperature=temperature, top_p=top_p)
    return {
        "family": qa.get("q_type") or "",
        "raw": out.get("raw"),
        "json": out.get("json"),
        "repaired": out.get("repaired"),
        "latency_s": out.get("latency_s"),
        "usage": out.get("usage"),
        "messages": messages,
    }


def run_s2(adapter: ModelAdapter, pack: Dict[str, Any], qa: Dict[str, Any], context: Dict[str, Any], temperature: float, top_p: Optional[float] = None, enhanced: bool = False) -> Dict[str, Any]:
    family = str(qa.get("q_type") or "").lower()
    sanitized_pack = _build_prompt_pack(pack, context)
    if family.startswith("lookup"):
        content = (user_prompt_lookup_enhanced if enhanced else user_prompt_lookup)(sanitized_pack, {"question": qa.get("question")})
    elif family.startswith("arith"):
        content = (user_prompt_arithmetic_enhanced if enhanced else user_prompt_arithmetic)(sanitized_pack, {"question": qa.get("question")})
    else:
        content = (user_prompt_insight_enhanced if enhanced else user_prompt_insight)(sanitized_pack, {"question": qa.get("question")})
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]
    out = adapter.generate_json(messages, schema_hint=None, temperature=temperature, top_p=top_p)
    return {
        "family": family,
        "raw": out.get("raw"),
        "json": out.get("json"),
        "repaired": out.get("repaired"),
        "latency_s": out.get("latency_s"),
        "usage": out.get("usage"),
        "messages": messages,
    }


def run_s3(adapter: ModelAdapter, pack: Dict[str, Any], qa: Dict[str, Any], context: Dict[str, Any], temp_planner: float, temp_exec: float, top_p: Optional[float] = None, enhanced: bool = False) -> Dict[str, Any]:
    # Planner
    sanitized_pack = _build_prompt_pack(pack, context)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": planner_prompt(sanitized_pack, {"question": qa.get("question")})},
    ]
    pl_out = adapter.generate_json(messages, schema_hint=None, temperature=temp_planner, top_p=top_p)
    planner_json = pl_out.get("json") or {}
    family = (planner_json.get("family") or "lookup").lower()

    # Executor
    if family.startswith("lookup"):
        content = (user_prompt_lookup_enhanced if enhanced else user_prompt_lookup)(sanitized_pack, {"question": qa.get("question")})
    elif family.startswith("arith"):
        content = (user_prompt_arithmetic_enhanced if enhanced else user_prompt_arithmetic)(sanitized_pack, {"question": qa.get("question")})
    else:
        content = (user_prompt_insight_enhanced if enhanced else user_prompt_insight)(sanitized_pack, {"question": qa.get("question")})
    ex_messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]
    ex_out = adapter.generate_json(ex_messages, schema_hint=None, temperature=temp_exec, top_p=top_p)
    ans_json = ex_out.get("json") or {}

    # Verifier
    vf_messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": verifier_prompt(family, sanitized_pack, {"question": qa.get("question")}, ans_json)},
    ]
    vf_out = adapter.generate_json(vf_messages, schema_hint=None, temperature=temp_exec, top_p=top_p)
    vf_json = vf_out.get("json") or {}
    # Prefer new schema: { final: <json>, repaired: bool }
    if isinstance(vf_json, dict):
        if isinstance(vf_json.get("final"), dict):
            candidate = vf_json.get("final")
            if validate_by_family(family, candidate):
                ans_json = candidate
        # Backward compatibility: old schema { ok: bool, fix: <json> }
        elif (not vf_json.get("ok")) and isinstance(vf_json.get("fix"), dict):
            candidate = vf_json.get("fix")
            if validate_by_family(family, candidate):
                ans_json = candidate

    return {
        "family": family,
        "planner": {"raw": pl_out.get("raw"), "json": planner_json},
        "raw": ex_out.get("raw"),
        "json": ans_json,
        "repaired": ex_out.get("repaired"),
        "latency_s": ex_out.get("latency_s"),
        "usage": ex_out.get("usage"),
        "verifier": {"raw": vf_out.get("raw"), "json": vf_json},
        "messages": ex_messages,
    }


