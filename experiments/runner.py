from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .config import load_config
from .loader import iter_samples_with_context
from .model_adapters import build_adapter
from .dispatcher import run_s1, run_s2, run_s3


def _parse_qa_range(spec: str | None) -> tuple[int | None, int | None]:
    """
    Parse slice-like range specs such as:
      ":1000"  -> (None, 1000)
      "1000:"  -> (1000, None)
      "100:200"-> (100, 200)
    Brackets like "[...]" are allowed but optional.
    """
    if spec is None:
        return (None, None)
    s = spec.strip()
    if not s:
        return (None, None)
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid qa_range spec: {spec!r}. Expected forms like ':1000', '1000:', or '100:200'.")
    start_str, end_str = parts[0].strip(), parts[1].strip()
    start = int(start_str) if start_str != "" else None
    end = int(end_str) if end_str != "" else None
    if start is not None and start < 0:
        raise ValueError("qa_range start must be >= 0")
    if end is not None and end < 0:
        raise ValueError("qa_range end must be >= 0")
    if start is not None and end is not None and end < start:
        raise ValueError("qa_range end must be >= start")
    return (start, end)


def run_experiment(
    model: str,
    setup: str,
    split: str = "dev",
    out_dir: str = "experiments/out",
    cfg_path: str | None = None,
    seed: int = 42,
    limit_packs: int | None = None,
    enhanced: bool = False,
    qa_range: str | None = None,
) -> str:
    cfg = load_config(cfg_path)
    adapter = build_adapter(model, cfg)
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    tag = "enhanced" if enhanced else "base"
    pred_path = outp / f"pred_{Path(model).name.replace(':','_')}_{setup}_{tag}_{split}.jsonl"
    pred_array_path = outp / f"pred_{Path(model).name.replace(':','_')}_{setup}_{tag}_{split}.json"

    # Temperatures configured to 0 per user request; top_p is read from config (default 1.0)
    temperature_exec = 0.0
    temperature_planner = 0.0
    top_p = float(cfg.get("top_p", 1.0))
    # enhanced flag is user-controlled (ablation); default False

    # Resume support: read existing JSONL to skip processed QAs and append new ones
    processed_keys: set[tuple[str, str]] = set()
    if pred_path.exists():
        try:
            for line in pred_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    tid = str(obj.get("table_id") or "")
                    qid = str(obj.get("qa_id") or "")
                    if tid and qid:
                        processed_keys.add((tid, qid))
                except Exception:
                    continue
        except Exception:
            processed_keys = set()

    # Open in append mode if resuming; else create new
    mode = "a" if pred_path.exists() else "w"
    with pred_path.open(mode, encoding="utf-8") as f:
        qa_start, qa_end = _parse_qa_range(qa_range)
        idx = 0
        for item in iter_samples_with_context(
            cfg["packs_json"],
            cfg["agg_db"],
            seed=seed,
            limit_packs=limit_packs,
        ):
            # Apply global QA index range filtering
            if qa_end is not None and idx >= qa_end:
                break
            if qa_start is not None and idx < qa_start:
                idx += 1
                continue
            idx += 1

            pack = item["pack"]
            qa = item["qa"]
            table_id = item["table_id"]

            qa_key = (str(table_id), str(qa.get("qa_id") or ""))
            if qa_key[0] and qa_key[1] and qa_key in processed_keys:
                # Skip already processed QA to resume from last
                continue

            if setup == "S1":
                result = run_s1(adapter, pack, qa, item.get("context") or {}, temperature_exec, top_p=top_p, enhanced=enhanced)
            elif setup == "S2":
                result = run_s2(adapter, pack, qa, item.get("context") or {}, temperature_exec, top_p=top_p, enhanced=enhanced)
            else:
                result = run_s3(adapter, pack, qa, item.get("context") or {}, temperature_planner, temperature_exec, top_p=top_p, enhanced=enhanced)

            # Print model input messages for transparency
            msgs = result.get("messages") or []
            print("--- MODEL INPUT ---")
            for m in msgs:
                role = m.get("role")
                content = m.get("content")
                print(f"[{role}]\n{content}\n")
            print("-------------------")

            record = {
                "table_id": table_id,
                "qa_id": qa.get("qa_id"),
                "q_type": qa.get("q_type"),
                "question": qa.get("question"),
                "output": result.get("json"),
                "latency_s": result.get("latency_s"),
                "usage": result.get("usage"),
                #"family": result.get("family"),
                # "raw_text": result.get("raw"),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            processed_keys.add(qa_key)

    # Build pretty JSON array from the final JSONL
    all_records: List[Dict[str, Any]] = []
    try:
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                all_records.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        all_records = []
    pred_array_path.write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(pred_path)


def score_predictions(gold_path: str, pred_path: str, out_path: str) -> str:
    # Placeholder scorer stub per user request (evaluation done later)
    out = {
        "note": "Scoring placeholder - implement later",
        "gold": gold_path,
        "pred": pred_path,
    }
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


