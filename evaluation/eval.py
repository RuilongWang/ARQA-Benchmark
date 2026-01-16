"""
VW Annual Report QA Evaluator

Description:
- Scores experiment predictions (JSON or JSONL) against the benchmark packs JSON.
- Computes macro-averaged metrics over packs for Lookup, Arithmetic, and Insight families.
- Requires bert-score for claim semantic F1.

Usage:
  python evaluation/eval.py --gold data/annualreport_processed/packs_db/merged_packs_after_validation.json  --pred experiments/out/pred_Meta-Llama-3.1-8B-Instruct_S3_cotoff_k0_dev.jsonl --out experiments/out/metrics_overall.json
CUDA_VISIBLE_DEVICES=0 python3 evaluation/eval.py --gold data/merged_packs_after_validation.json  --pred experiments/out3/pred_Llama-3.3-70B-Instruct_S1_cotoff_k0_dev.jsonl --out experiments/out/eval_Llama-3.3-70B-Instruct_S1_2.json
Inputs:
- Gold packs JSON with packs[].qas and gold annotations
- Predictions produced by experiments runner (JSON/JSONL)

Outputs:
- metrics_overall.json with macro-averaged metrics and by-family counts
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import re
from tqdm import tqdm
import transformers
transformers.logging.set_verbosity_error()

# High precision decimal context for arithmetic recomputation
getcontext().prec = 28


########################
# Utility: Data loading and normalization #
########################


def read_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str) -> List[Any]:
    out: List[Any] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def load_predictions(pred_path: str) -> List[Dict[str, Any]]:
    p = Path(pred_path)
    if p.suffix.lower() == ".jsonl":
        return read_jsonl(str(p))
    return read_json(str(p))


# ---------------------
# Normalization helpers
# ---------------------

def normalize_unit_text(u: str) -> str:
    if not isinstance(u, str):
        return ""
    t = u.strip().lower()
    # Remove trailing punctuation and normalize spaces
    while t and t[-1] in ",.;:!?" :
        t = t[:-1]
    t = " ".join(t.split())
    # Glossary groups
    group1 = {"units", "unit", "", "vehicles", "vehicle"}
    group2 = {"thousand vehicles", "thousand units", "thousand", "thousands"}
    group3 = {"€ million", "million €", "€million" "million"}
    group4 = {"€ billion", "billion €", "€billion" "billion"}
    # Normalize currency spacing variants
    t = t.replace("eur million", "€ million").replace("eur", "€")
    t = t.replace("million eur", "million €")
    # Canonical mapping
    if t in {x.lower() for x in group1}:
        return "unit"
    if t in {x.lower() for x in group2}:
        return "thousand"
    if t in {x.lower() for x in group3}:
        return "€ million"
    if t in {x.lower() for x in group4}:
        return "€ billion"
    return t


######################################
# Gold extraction from packs JSON file #
######################################


@dataclass
class GoldQA:
    table_id: str
    qa_id: str
    q_type: str
    obj: Dict[str, Any]


def index_gold_qas(packs_json_path: str) -> Dict[str, GoldQA]:
    data = read_json(packs_json_path)
    packs = data.get("packs") if isinstance(data, dict) else data
    index: Dict[str, GoldQA] = {}
    for pack in packs:
        table_id = pack.get("table_id")
        for qa in (pack.get("qas") or []):
            qid = qa.get("qa_id")
            if not qid:
                continue
            index[qid] = GoldQA(
                table_id=table_id,
                qa_id=qid,
                q_type=str(qa.get("q_type") or ""),
                obj=qa,
            )
    return index


############################
# Canonicalization helpers #
############################


def parse_number(s: str) -> Optional[Decimal]:
    if s is None:
        return None
    ss = str(s).strip()
    # Remove thousands separators and spaces
    ss = ss.replace("\xa0", " ").replace(" ", "").replace(",", "")
    # Replace common minus sign variants
    ss = ss.replace("−", "-")
    # Remove currency symbols but keep unit words
    for sym in ["€", "$", "£", "¥"]:
        ss = ss.replace(sym, "")
    try:
        return Decimal(ss)
    except Exception:
        return None


def unit_scale_from_text(text: str) -> Decimal:
    t = (text or "").lower()
    if "billion" in t:
        return Decimal(1_000_000_000)
    if "million" in t:
        return Decimal(1_000_000)
    if "thousand" in t:
        return Decimal(1_000)
    return Decimal(1)


def extract_value_and_unit(answer_text: str) -> Tuple[Optional[Decimal], str]:
    if not isinstance(answer_text, str):
        return None, ""
    # Heuristic: split number and trailing unit words
    parts = answer_text.strip().split()
    # find first token that yields a number
    value: Optional[Decimal] = None
    unit_tokens: List[str] = []
    for i, tok in enumerate(parts):
        v = parse_number(tok)
        if v is not None:
            value = v
            unit_tokens = parts[i + 1 :]
            break
    unit = " ".join(unit_tokens)
    # Apply scaling if unit words include thousand/million/billion
    scale = unit_scale_from_text(unit)
    if value is not None and scale != 1:
        value = value * scale
    return value, unit


########################
# Evidence computations #
########################


def span_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    a0, a1 = a
    b0, b1 = b
    if a1 <= a0 or b1 <= b0:
        return 0.0
    inter = max(0, min(a1, b1) - max(a0, b0))
    union = max(a1 - a0, 0) + max(b1 - b0, 0) - inter
    if union <= 0:
        return 0.0
    return inter / union


def evidence_sets_lookup(pred: Dict[str, Any], family: str) -> Tuple[set, List[Tuple[str, str, Tuple[int, int]]]]:
    cells = set()
    spans: List[Tuple[str, str, Tuple[int, int]]] = []
    ev = pred.get("evidence")
    if isinstance(ev, dict):
        if {"table_id","row","col"} <= ev.keys():
            cells.add((str(ev["table_id"]), str(ev["row"]), str(ev["col"])))
        if {"para_id","char_start","char_end"} <= ev.keys():
            spans.append((str(ev["para_id"]), "span", (int(ev["char_start"]), int(ev["char_end"]))))
    elif isinstance(ev, list):
        for e in ev:
            if not isinstance(e, dict): 
                continue
            if {"table_id","row","col"} <= e.keys():
                cells.add((str(e["table_id"]), str(e["row"]), str(e["col"])))
            # accept both naming conventions for spans
            if {"para_id","char_start","char_end"} <= e.keys():
                spans.append((str(e["para_id"]), "span", (int(e["char_start"]), int(e["char_end"]))))
            elif {"para_id","start","end"} <= e.keys():
                spans.append((str(e["para_id"]), "span", (int(e["start"]), int(e["end"]))))
    return cells, spans


def _value_row_cells_from_evidence(obj: Dict[str, Any]) -> set:
    """
    Build set of (table_id, row, value_norm) triples from an object's evidence block.
    Value is normalized to a string; numeric values are parsed to Decimal then stringified.
    """
    cells = set()
    ev = obj.get("evidence")
    def norm_val(v: Any) -> str:
        # Prefer numeric normalization when possible
        d = None
        try:
            d = parse_number(v if isinstance(v, str) else str(v))
        except Exception:
            d = None
        if d is not None:
            return str(d)
        return (str(v).strip() if v is not None else "")
    def add_one(e: Dict[str, Any]) -> None:
        tid = e.get("table_id")
        row = e.get("row")
        if tid is None or row is None:
            return
        # prefer 'value', else 'cell_text', else 'text'
        if "value" in e:
            val = e.get("value")
        elif "cell_text" in e:
            val = e.get("cell_text")
        else:
            val = e.get("text")
        val_s = norm_val(val)
        cells.add((str(tid), str(row), val_s))
    if isinstance(ev, dict):
        add_one(ev)
    elif isinstance(ev, list):
        for e in ev:
            if isinstance(e, dict):
                add_one(e)
    return cells


def evidence_sets_insight(ans: Dict[str, Any]) -> Tuple[set, List[Tuple[str, str, Tuple[int, int]]]]:
    cells = set()
    spans: List[Tuple[str, str, Tuple[int, int]]] = []
    for cl in (ans.get("claims") or []):
        ev = (cl.get("evidence") or {})
        for c in (ev.get("table_cells") or []):
            cells.add((str(c.get("table_id")), str(c.get("row")), str(c.get("col"))))
        for s in (ev.get("text_spans") or []):
            spans.append((str(s.get("para_id")), "span", (int(s.get("char_start", 0)), int(s.get("char_end", 0)))))
    return cells, spans


def f1_from_matches(pred_cells: set, gold_cells: set, pred_spans: List[Tuple[str, str, Tuple[int, int]]], gold_spans: List[Tuple[str, str, Tuple[int, int]]]) -> Tuple[float, float, float]:
    # Cell exact matches
    cell_tp = len(pred_cells & gold_cells)
    # Span matches by IoU >= 0.5 and same para_id
    span_tp = 0
    used_gold = set()
    for pid, _, (ps, pe) in pred_spans:
        best_j = -1
        best_iou = 0.0
        for j, (gid, _, (gs, ge)) in enumerate(gold_spans):
            if j in used_gold or gid != pid:
                continue
            iou = span_iou((ps, pe), (gs, ge))
            if iou >= 0.5 and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            span_tp += 1
            used_gold.add(best_j)
    tp = cell_tp + span_tp
    pred_total = len(pred_cells) + len(pred_spans)
    gold_total = len(gold_cells) + len(gold_spans)
    if pred_total == 0 and gold_total == 0:
        return 1.0, 1.0, 1.0
    if pred_total == 0:
        return 0.0, 0.0, 0.0
    precision = tp / pred_total
    recall = tp / gold_total if gold_total > 0 else 1.0
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


#############################
# Arithmetic recomputation  #
#############################


def decimal_from_cell_value(val: Any) -> Optional[Decimal]:
    if val is None:
        return None
    return parse_number(str(val))


def run_program(program: List[Dict[str, Any]]) -> Optional[Decimal]:
    regs: Dict[str, Decimal] = {}
    last = None
    for step in program or []:
        op = step.get("op")
        if op == "read":
            alias = step.get("as")
            cell = step.get("cell") or {}
            v = decimal_from_cell_value((cell.get("value")))
            if v is None:
                return None
            if alias:
                regs[alias] = v
                last = v
        elif op in ("add", "sub", "mul", "div"):
            ins = step.get("inputs") or []
            if len(ins) != 2:
                return None
            # Resolve operands: allow register names or numeric constants (int/float/str/dict with value)
            def resolve_operand(x: Any) -> Optional[Decimal]:
                # Register by name
                if isinstance(x, str):
                    if x in regs:
                        return regs[x]
                    # Also allow numeric strings
                    return parse_number(x)
                # Numeric literals
                if isinstance(x, (int, float, Decimal)):
                    try:
                        return Decimal(str(x))
                    except Exception:
                        return None
                # Dict with 'value'
                if isinstance(x, dict) and ("value" in x):
                    return decimal_from_cell_value(x.get("value"))
                return None
            a = resolve_operand(ins[0])
            b = resolve_operand(ins[1])
            if a is None or b is None:
                return None
            if op == "add":
                last = a + b
            elif op == "sub":
                last = a - b
            elif op == "mul":
                last = a * b
            elif op == "div":
                try:
                    is_zero = (b == 0) or (b == Decimal("0"))
                except Exception:
                    is_zero = False
                if is_zero:
                    return None
                last = a / b
            out_as = step.get("as")
            if out_as:
                regs[out_as] = last
        else:
            # Unsupported op ignored → fail program
            return None
    return last


def ulp_tolerance(x: Decimal) -> Decimal:
    # ULP ~ 1 at the exponent of x
    exp = x.as_tuple().exponent
    return Decimal(1).scaleb(exp)


def decimals_equal_ulp_round(a: Decimal, b: Decimal) -> bool:
    try:
        if abs(a - b) <= abs(ulp_tolerance(b)):
            return True
    except Exception:
        pass
    try:
        if a.quantize(Decimal('0.01')) == b.quantize(Decimal('0.01')):
            return True
    except Exception:
        pass
    try:
        if a.quantize(Decimal('0.1')) == b.quantize(Decimal('0.1')):
            return True
    except Exception:
        pass
    return False


#############################
# Insight claim alignment    #
#############################


# Removed legacy align_claims_by_evidence; using align_claims_insight exclusively


def _para_ids_from_claim(cl: Dict[str, Any]) -> set:
    ids = set()
    ev = (cl.get("evidence") or {})
    for s in (ev.get("text_spans") or []):
        pid = s.get("para_id")
        if isinstance(pid, str) and pid:
            ids.add(pid)
    return ids


def align_claims_insight(pred_claims: List[Dict[str, Any]], gold_claims: List[Dict[str, Any]]) -> List[Tuple[int, int, float, float]]:
    """Hungarian alignment specialized for Insight claims on a unified [0,1] similarity matrix.

    Similarity:
    - Table claims: Jaccard index over cited table cells (table_id,row,col) sets
    - Text claims: BERTScore-F1 between claim_texts
    - Cross-type pairs are hard-masked (not allowed to match)

    Returns list of (p_idx, g_idx, similarity, bert_f1_for_pair).
    """
    # Precompute evidence sets for tables
    def cell_set(cl: Dict[str, Any]) -> set:
        s = set()
        ev = (cl.get("evidence") or {})
        for c in (ev.get("table_cells") or []):
            if isinstance(c, dict):
                s.add((str(c.get("table_id")), str(c.get("row")), str(c.get("col"))))
        return s

    p_cells = [cell_set(c) for c in pred_claims]
    g_cells = [cell_set(c) for c in gold_claims]

    # Claim texts
    p_texts = [str(c.get("claim_text") or "") for c in pred_claims]
    g_texts = [str(c.get("claim_text") or "") for c in gold_claims]

    p_types = [str(c.get("type") or "").lower() for c in pred_claims]
    g_types = [str(c.get("type") or "").lower() for c in gold_claims]

    n = len(pred_claims)
    m = len(gold_claims)
    if n == 0 or m == 0:
        return []

    # Build similarity matrix in [0,1]
    sim_matrix: List[List[float]] = [[0.0 for _ in range(m)] for __ in range(n)]
    allow_matrix: List[List[bool]] = [[False for _ in range(m)] for __ in range(n)]
    pair_bert_cache: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        for j in range(m):
            pi = p_types[i]
            gj = g_types[j]
            if pi.startswith("table") and gj.startswith("table"):
                a = p_cells[i]
                b = g_cells[j]
                if not a and not b:
                    sim = 1.0
                else:
                    inter = len(a & b)
                    union = len(a | b) if (a or b) else 1
                    sim = float(inter) / float(union) if union > 0 else 0.0
                sim_matrix[i][j] = sim
                allow_matrix[i][j] = True
            elif pi.startswith("text") and gj.startswith("text"):
                pt = p_texts[i]
                gt = g_texts[j]
                if pt and gt:
                    bert_val = bertscore_f1([pt], [gt])
                    pair_bert_cache[(i, j)] = bert_val
                    sim_matrix[i][j] = bert_val
                else:
                    sim_matrix[i][j] = 0.0
                allow_matrix[i][j] = True
            else:
                sim_matrix[i][j] = 0.0
                allow_matrix[i][j] = False

    # Solve max-weight matching with Hungarian on cost = 1 - sim
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
        import numpy as np  # type: ignore
        BIG = 1e6
        cost_rows = []
        for i in range(n):
            row_cost = []
            for j in range(m):
                if allow_matrix[i][j]:
                    row_cost.append(1.0 - sim_matrix[i][j])
                else:
                    row_cost.append(BIG)
            cost_rows.append(row_cost)
        cost = np.array(cost_rows, dtype=float)
        row_ind, col_ind = linear_sum_assignment(cost)
        matches: List[Tuple[int, int, float, float]] = []
        for ii, jj in zip(row_ind, col_ind):
            sim = float(sim_matrix[ii][jj])
            if not allow_matrix[ii][jj] or sim <= 0.0:
                continue
            # supply pair_bert for text-text, else 0.0 (will be recomputed where needed)
            if p_types[ii].startswith("text") and g_types[jj].startswith("text"):
                pb = float(pair_bert_cache.get((ii, jj), sim))
            else:
                pb = 0.0
            matches.append((int(ii), int(jj), sim, pb))
        return matches
    except Exception:
        # Fallback to greedy alignment if SciPy/Numpy unavailable
        used_g = set()
        matches: List[Tuple[int, int, float, float]] = []
        for i in range(n):
            best_j = -1
            best_score: float = 0.0
            pair_bert: float = 0.0
            for j in range(m):
                if j in used_g or not allow_matrix[i][j]:
                    continue
                score = sim_matrix[i][j]
                if score > best_score:
                    best_score = score
                    best_j = j
                    pair_bert = float(pair_bert_cache.get((i, j), 0.0)) if p_types[i].startswith("text") and g_types[j].startswith("text") else 0.0
            if best_j >= 0 and best_score > 0:
                used_g.add(best_j)
                matches.append((i, best_j, best_score, pair_bert))
        return matches


def _extract_all_numbers_scaled(text: str) -> List[Tuple[Decimal, bool]]:
    """Extract numbers with simple unit handling.
    Returns list of (value_decimal_scaled, is_percent_in_text).
    """
    if not isinstance(text, str) or not text:
        return []
    out: List[Tuple[Decimal, bool]] = []
    # crude regex: number with optional decimal, possibly followed by unit tokens
    pattern = re.compile(r"([+-]?(?:\d+(?:[\.,]\d+)?))\s*(%|percent|thousand|million|billion|€|eur|euro|euros)?", re.IGNORECASE)
    for m in pattern.finditer(text):
        num_s = m.group(1)
        unit = (m.group(2) or '').lower()
        num_s = num_s.replace(',', '')
        try:
            val = Decimal(num_s)
        except Exception:
            continue
        # scale by words
        if unit in {"thousand"}:
            val = val * Decimal(1_000)
        elif unit in {"million"}:
            val = val * Decimal(1_000_000)
        elif unit in {"billion"}:
            val = val * Decimal(1_000_000_000)
        is_percent = unit in {"%", "percent"}
        out.append((val, is_percent))
    return out


def _numeric_from_cell(cell: Dict[str, Any]) -> Optional[Decimal]:
    raw = cell.get("value")
    if isinstance(raw, str) and raw.endswith('%'):
        try:
            return Decimal(raw.strip('%'))
        except Exception:
            pass
    v = decimal_from_cell_value(raw)
    if v is not None:
        return v
    # fallback to text
    txt = _get_cell_text(cell)
    if txt.endswith('%'):
        try:
            return Decimal(txt.strip('%'))
        except Exception:
            pass
    try:
        return parse_number(txt)
    except Exception:
        return None


def _overall_evidence_f1_insight(p_claims: List[Dict[str, Any]], g_claims: List[Dict[str, Any]]) -> float:
    # Build predicted and gold evidence sets: cells exact and spans with para
    p_cells = set()
    g_cells = set()
    p_spans = []
    g_spans = []
    for cl in p_claims:
        ev = (cl.get("evidence") or {})
        for c in (ev.get("table_cells") or []):
            if isinstance(c, dict):
                p_cells.add((str(c.get("table_id")), str(c.get("row"))))
        for s in (ev.get("text_spans") or []):
            if isinstance(s, dict):
                pid = str(s.get("para_id") or "")
                p_spans.append((pid, (int(s.get("char_start", 0)), int(s.get("char_end", 0)))))
    for cl in g_claims:
        ev = (cl.get("evidence") or {})
        for c in (ev.get("table_cells") or []):
            if isinstance(c, dict):
                g_cells.add((str(c.get("table_id")), str(c.get("row"))))
        for s in (ev.get("text_spans") or []):
            if isinstance(s, dict):
                pid = str(s.get("para_id") or "")
                g_spans.append((pid, (int(s.get("char_start", 0)), int(s.get("char_end", 0)))))

    # Cell exact matches
    cell_tp = len(p_cells & g_cells)

    # Span matches by IoU >= 0.5 and same para_id
    span_tp = 0
    used_g = set()
    for i, (pid, (ps, pe)) in enumerate(p_spans):
        best_j = -1
        best_iou = 0.0
        for j, (gid, (gs, ge)) in enumerate(g_spans):
            if j in used_g or gid != pid:
                continue
            iou = span_iou((ps, pe), (gs, ge))
            if iou >= 0.5 and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            used_g.add(best_j)
            span_tp += 1

    tp = cell_tp + span_tp
    pred_total = len(p_cells) + len(p_spans)
    gold_total = len(g_cells) + len(g_spans)
    if pred_total == 0 and gold_total == 0:
        return 1.0
    if pred_total == 0:
        return 0.0
    precision = tp / pred_total
    recall = tp / gold_total if gold_total > 0 else 1.0
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return f1


def _table_evidence_f1(p_claims: List[Dict[str, Any]], g_claims: List[Dict[str, Any]]) -> float:
    def row_key(cell: Dict[str, Any]) -> Tuple[str, str]:
        tid = str(cell.get("table_id"))
        # Prefer explicit row index, else row name
        row_idx = cell.get("row")
        row_name = _get_row_name(cell)
        row = str(row_idx) if row_idx is not None else row_name
        return (tid, row)

    p_rows = set()
    g_rows = set()
    for cl in p_claims:
        for c in ((cl.get("evidence") or {}).get("table_cells") or []):
            if isinstance(c, dict):
                p_rows.add(row_key(c))
    for cl in g_claims:
        for c in ((cl.get("evidence") or {}).get("table_cells") or []):
            if isinstance(c, dict):
                g_rows.add(row_key(c))

    tp = len(p_rows & g_rows)
    if not p_rows and not g_rows:
        return 1.0
    prec = tp / len(p_rows) if p_rows else 0.0
    rec = tp / len(g_rows) if g_rows else 1.0
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)


def _text_evidence_metrics(p_claims: List[Dict[str, Any]], g_claims: List[Dict[str, Any]]) -> Tuple[float, float]:
    # Paragraph hit rate
    g_para_all = set()
    for cl in g_claims:
        g_para_all |= _para_ids_from_claim(cl)
    pred_text_claims = [cl for cl in p_claims if str(cl.get("type") or "").startswith("text")]
    if not pred_text_claims:
        paragraph_hit = 1.0 if not g_para_all else 0.0
        return paragraph_hit, 1.0
    hits = 0
    p_spans = []
    g_spans = []
    for cl in pred_text_claims:
        pids = _para_ids_from_claim(cl)
        if pids & g_para_all:
            hits += 1
        for s in ((cl.get("evidence") or {}).get("text_spans") or []):
            if isinstance(s, dict):
                p_spans.append((str(s.get("para_id") or ""), (int(s.get("char_start", 0)), int(s.get("char_end", 0)))))
    for cl in g_claims:
        for s in ((cl.get("evidence") or {}).get("text_spans") or []):
            if isinstance(s, dict):
                g_spans.append((str(s.get("para_id") or ""), (int(s.get("char_start", 0)), int(s.get("char_end", 0)))))

    paragraph_hit = hits / len(pred_text_claims) if pred_text_claims else 0.0

    # Text span F1 within matching paragraphs
    def span_pairs(spans: List[Tuple[str, Tuple[int, int]]]) -> Dict[str, List[Tuple[int, int]]]:
        d: Dict[str, List[Tuple[int, int]]] = {}
        for pid, rng in spans:
            d.setdefault(pid, []).append(rng)
        return d

    p_by_pid = span_pairs(p_spans)
    g_by_pid = span_pairs(g_spans)
    tp = 0
    p_total = 0
    g_total = 0
    for pid, p_list in p_by_pid.items():
        if pid not in g_by_pid:
            continue
        g_list = g_by_pid[pid]
        p_total += len(p_list)
        g_total += len(g_list)
        used_g = set()
        for ps, pe in p_list:
            best_j = -1
            best_iou = 0.0
            for j, (gs, ge) in enumerate(g_list):
                if j in used_g:
                    continue
                iou = span_iou((ps, pe), (gs, ge))
                if iou >= 0.5 and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                used_g.add(best_j)
                tp += 1
    if p_total == 0 and g_total == 0:
        return paragraph_hit, 1.0
    prec = tp / p_total if p_total else 0.0
    rec = tp / g_total if g_total else 1.0
    span_f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return paragraph_hit, span_f1


# ------------------------- Insight helpers (new) ------------------------- #

def _get_row_name(cell: Dict[str, Any]) -> str:
    # Try common keys for row name/label
    for k in ("row_name", "row_label", "row_header", "row_title"):
        v = cell.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _get_cell_text(cell: Dict[str, Any]) -> str:
    # Try common keys for cell textual value
    for k in ("value", "cell_text", "text"):
        v = cell.get(k)
        if v is not None:
            return str(v).strip()
    return ""


def _table_claim_correct(pred_claim: Dict[str, Any], gold_table_claims: List[Dict[str, Any]]) -> bool:
    p_cells = (pred_claim.get("evidence") or {}).get("table_cells") or []
    if not isinstance(p_cells, list):
        return False
    # Build gold table cells
    g_cells_all: List[Dict[str, Any]] = []
    for gc in gold_table_claims:
        ev = (gc.get("evidence") or {})
        for c in (ev.get("table_cells") or []):
            if isinstance(c, dict):
                g_cells_all.append(c)

    for pc in p_cells:
        if not isinstance(pc, dict):
            continue
        p_tid = str(pc.get("table_id") or "")
        p_row = _get_row_name(pc)
        p_text = _get_cell_text(pc)
        if not p_tid or not p_text:
            continue
        for gc in g_cells_all:
            g_tid = str(gc.get("table_id") or "")
            g_row = _get_row_name(gc)
            g_text = _get_cell_text(gc)
            if not g_tid or not g_text:
                continue
            if p_tid != g_tid:
                continue
            # Row name must match when both provided; otherwise ignore row name
            row_ok = True if (not p_row or not g_row) else (p_row == g_row)
            if row_ok and p_text == g_text:
                return True
    return False


def _text_claim_correct(pred_claim: Dict[str, Any], gold_text_claims: List[Dict[str, Any]], iou_threshold: float = 0.5, bert_threshold: float = 0.8) -> bool:
    # Claim text similarity by best BERTScore
    p_text = str(pred_claim.get("claim_text") or "").strip()
    if not p_text:
        return False
    gold_texts: List[str] = []
    for gc in gold_text_claims:
        t = str(gc.get("claim_text") or "").strip()
        if t:
            gold_texts.append(t)
    if not gold_texts:
        return False

    # Find best matching gold by BERTScore
    best_score = 0.0
    best_idx = -1
    for idx, gt in enumerate(gold_texts):
        score = bertscore_f1([p_text], [gt])  # type: ignore[arg-type]
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_score < bert_threshold or best_idx < 0:
        return False

    # Evidence alignment: require para_id match AND IoU >= threshold with the best gold
    p_spans = ((pred_claim.get("evidence") or {}).get("text_spans") or [])
    if not isinstance(p_spans, list):
        return False
    # Select the corresponding gold claim object for best_idx among gold_text_claims that had non-empty text
    # Reconstruct mapping index->claim
    gold_with_text: List[Dict[str, Any]] = [gc for gc in gold_text_claims if isinstance(gc.get("claim_text"), str) and str(gc.get("claim_text")).strip()]
    g_claim = gold_with_text[best_idx] if 0 <= best_idx < len(gold_with_text) else None
    if not isinstance(g_claim, dict):
        return False
    g_spans = ((g_claim.get("evidence") or {}).get("text_spans") or [])
    if not isinstance(g_spans, list):
        return False

    for ps in p_spans:
        if not isinstance(ps, dict):
            continue
        pid = str(ps.get("para_id") or "")
        ps_tuple = (int(ps.get("char_start", 0)), int(ps.get("char_end", 0)))
        if not pid:
            continue
        for gs in g_spans:
            if not isinstance(gs, dict):
                continue
            gid = str(gs.get("para_id") or "")
            if gid != pid:
                continue
            gs_tuple = (int(gs.get("char_start", 0)), int(gs.get("char_end", 0)))
            if span_iou(ps_tuple, gs_tuple) >= iou_threshold:
                return True
    return False


_BERT_SCORER = None  # lazy-initialized global scorer
_BERT_F1_CACHE: Dict[Tuple[str, str], float] = {}


def _get_bert_scorer():
    global _BERT_SCORER
    if _BERT_SCORER is not None:
        return _BERT_SCORER
    try:
        from bert_score import BERTScorer  # type: ignore
        _BERT_SCORER = BERTScorer(lang="en", rescale_with_baseline=True, model_type="roberta-large")
        return _BERT_SCORER
    except Exception:
        print("BERTScore not found, returning 0.0, install Bertscore with `pip install bertscore`")
        return None


def bertscore_f1(pred_texts: List[str], gold_texts: List[str]) -> float:
    if not pred_texts or not gold_texts:
        return 0.0
    # Fast path cache for single-pair calls (most common usage here)
    if len(pred_texts) == 1 and len(gold_texts) == 1:
        key = (pred_texts[0], gold_texts[0])
        if key in _BERT_F1_CACHE:
            return _BERT_F1_CACHE[key]
    scorer = _get_bert_scorer()
    if scorer is None:
        return 0.0
    try:
        P, R, F1 = scorer.score(pred_texts, gold_texts)  # type: ignore[attr-defined]
        f1_val = float(F1.mean().item()) if hasattr(F1, "mean") else float(sum(F1) / len(F1))
        if len(pred_texts) == 1 and len(gold_texts) == 1:
            _BERT_F1_CACHE[(pred_texts[0], gold_texts[0])] = f1_val
        return f1_val
    except Exception:
        return 0.0


########################
# Scoring per QA       #
########################


def parse_pred_envelope(out: Any) -> Tuple[str, Dict[str, Any]]:
    # Expect { predicted_family, prediction }, but be robust to wrong types
    if not isinstance(out, dict):
        return "", {}
    fam = str(out.get("predicted_family") or "").lower()
    payload = out.get("prediction") if isinstance(out.get("prediction"), dict) else out
    if not isinstance(payload, dict):
        payload = {}
    return fam, payload


def score_lookup_table(pred_payload: Dict[str, Any], gold_qa: Dict[str, Any]) -> Tuple[float, float, float, Dict[str, Any]]:
    reasons: List[str] = []
    # Prefer canonical value fields if present
    def canonical_value(obj: Dict[str, Any]) -> Optional[Decimal]:
        v = obj.get("value_canonical")
        if v is not None:
            try:
                return Decimal(str(v))
            except Exception:
                return None
        return extract_value_and_unit(str(obj.get("answer_text") or ""))[0]

    p_val = canonical_value(pred_payload)
    g_val = canonical_value(gold_qa)
    # Tolerant equality: prefer value_canonical; else parsed+scaled; compare with ULP/rounding tolerance
    value_em = 0.0
    if p_val is None or g_val is None:
        reasons.append("missing canonical or parsed value in prediction or gold")
    else:
        if decimals_equal_ulp_round(p_val, g_val):
            value_em = 1.0
        else:
            reasons.append(f"value mismatch: pred={p_val} vs gold={g_val} (after canonicalization)")
    if value_em == 0.0:
        pass

    # Unit comparison: only compare explicit 'unit' field; ignore answer_text parsing
    p_unit_field = pred_payload.get("unit")
    g_unit_field = gold_qa.get("unit")
    unit_match = 0.0
    if isinstance(p_unit_field, str) and isinstance(g_unit_field, str):
        p_unit_s = p_unit_field.strip()
        g_unit_s = g_unit_field.strip()
        # Case-insensitive glossary normalization for explicit unit fields
        p_unit_norm = normalize_unit_text(p_unit_s)
        g_unit_norm = normalize_unit_text(g_unit_s)
        if p_unit_norm == g_unit_norm:
            unit_match = 1.0
        else:
            unit_match = 0.0
            reasons.append(f"unit mismatch: pred='{p_unit_s}'→'{p_unit_norm}' vs gold='{g_unit_s}'→'{g_unit_norm}'")
    else:
        reasons.append("missing unit in prediction or gold")

    vu_em = 1.0 if (value_em == 1.0 and unit_match == 1.0) else 0.0
    # Evidence F1 based on evidence block: match (table_id, row) like insight table evidence
    def _rows_from_evidence(obj: Dict[str, Any]) -> set:
        out = set()
        ev = obj.get("evidence")
        def add_one(e: Dict[str, Any]) -> None:
            tid = e.get("table_id")
            row = e.get("row")
            if tid is None or row is None:
                return
            out.add((str(tid), str(row)))
        if isinstance(ev, dict):
            add_one(ev)
        elif isinstance(ev, list):
            for e in ev:
                if isinstance(e, dict):
                    add_one(e)
        return out
    p_rows = _rows_from_evidence(pred_payload)
    g_rows = _rows_from_evidence(gold_qa)
    if not p_rows and not g_rows:
        evidence_f1 = 1.0
    elif not p_rows:
        evidence_f1 = 0.0
    else:
        tp = len(p_rows & g_rows)
        prec = tp / len(p_rows) if p_rows else 0.0
        rec = tp / len(g_rows) if g_rows else 1.0
        evidence_f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return value_em, unit_match, vu_em, {"reasons": reasons, "evidence_f1": float(evidence_f1)}


def score_lookup_text(pred_payload: Dict[str, Any], gold_qa: Dict[str, Any]) -> Tuple[float, float, float, Dict[str, Any]]:
    reasons: List[str] = []
    # Evidence spans and paragraph overlap
    _cells_p, p_spans = evidence_sets_lookup(pred_payload, "lookup")
    _cells_g, g_spans = evidence_sets_lookup(gold_qa, "lookup")
    pred_para_ids = {pid for (pid, _t, _rng) in p_spans}
    gold_para_ids = {pid for (pid, _t, _rng) in g_spans}
    para_match = 1.0 if (pred_para_ids & gold_para_ids) else 0.0
    if para_match == 0.0 and (pred_para_ids or gold_para_ids):
        reasons.append("no paragraph id overlap between prediction and gold")

    # Semantic similarity via BERTScore between answer_texts (continuous)
    p_text = str(pred_payload.get("answer_text") or "")
    g_text = str(gold_qa.get("answer_text") or "")
    semantic_f1 = bertscore_f1([p_text], [g_text]) if (p_text and g_text) else 0.0

    # Evidence F1 for text spans (IoU >= 0.5 and same paragraph id)
    _, _, evidence_f1 = f1_from_matches(set(), set(), p_spans, g_spans)
    return semantic_f1, evidence_f1, para_match, {"reasons": reasons}


def score_arithmetic(pred_payload: Dict[str, Any], gold_qa: Dict[str, Any]) -> Tuple[float, float, float, float, float, Dict[str, Any]]:
    """
    Returns (vu_em, lookup_ev_f1, math_recompute, arithmetic_ev_f1, gc_pass_placeholder)

    - math_recompute (3rd value) remains the "gold match" metric (recomputed ~= gold answer_value within ±1 ULP)
      to preserve downstream aggregation compatibility.
    - Additionally computes an internal consistency check (recomputed == predicted answer_value),
      which you can log separately if desired.
    """
    reasons: List[str] = []
    # Recompute from program
    recomputed = run_program(pred_payload.get("program") or [])

    # Internal consistency: predicted answer_value vs recomputed (ULP/rounding tolerant)
    internal_ok = 0.0
    pred_val_dec: Optional[Decimal] = None
    try:
        if pred_payload.get("answer_value") is not None:
            pred_val_dec = Decimal(str(pred_payload["answer_value"]))
    except Exception:
        pred_val_dec = None
    if recomputed is None:
        reasons.append("program recomputation failed or returned None")
    if pred_val_dec is None:
        reasons.append("predicted answer_value not numeric")
    if pred_val_dec is not None and recomputed is not None:
        if decimals_equal_ulp_round(pred_val_dec, recomputed):
            internal_ok = 1.0
        else:
            reasons.append(f"internal mismatch: answer_value {pred_val_dec} != recomputed {recomputed} within ULP/rounding")

    # GOLD numeric
    gold_val_dec: Optional[Decimal] = None
    try:
        if isinstance(gold_qa.get("answer_value"), (int, float)):
            gold_val_dec = Decimal(str(gold_qa["answer_value"]))
    except Exception:
        gold_val_dec = None
    if gold_val_dec is None:
        reasons.append("gold answer_value not numeric or missing")

    # Benchmark metric: recomputed(program) ≈ gold within ULP/rounding
    math_ok = 0.0
    if recomputed is not None and gold_val_dec is not None:
        if decimals_equal_ulp_round(recomputed, gold_val_dec):
            math_ok = 1.0
        else:
            reasons.append(f"recompute mismatch: recomputed {recomputed} != gold {gold_val_dec} within ULP/rounding")

    # Optional diagnostic: predicted vs gold numeric (not used for metric)
    if pred_val_dec is not None and gold_val_dec is not None:
        if not decimals_equal_ulp_round(pred_val_dec, gold_val_dec):
            reasons.append(f"gold mismatch: answer_value {pred_val_dec} != gold {gold_val_dec} within ULP/rounding")

    # Evidence F1 from evidence block only; match on (table_id, row, value), ignoring column
    p_cells = _value_row_cells_from_evidence(pred_payload)
    g_cells = _value_row_cells_from_evidence(gold_qa)
    if not p_cells and not g_cells:
        ev_f1 = 1.0
    elif not p_cells:
        ev_f1 = 0.0
    else:
        tp = len(p_cells & g_cells)
        precision = tp / len(p_cells) if p_cells else 0.0
        recall = tp / len(g_cells) if g_cells else 1.0
        ev_f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

    # Keep return shape: (0,0,gold_ok,ev_f1,0) and return diagnostics extras
    return 0.0, 0.0, math_ok, ev_f1, 0.0, {"internal_ok": float(internal_ok), "reasons": reasons}


def score_insight(pred_payload: Dict[str, Any], gold_qa: Dict[str, Any]) -> Dict[str, float]:
    """
    Computes insight metrics:
    - answer_sem_f1: BERTScore-F1 between predicted answer text and gold answer text
    - claim_sem_f1: mean BERTScore over aligned claim pairs
    - evidence metrics: overall evidence F1, table-row F1, text evidence F1 (IoU>=0.5 with same paragraph)
    """
    # Predicted claims
    p_claims = pred_payload.get("claims") or []

    # Gold claims (support both 'claims' and legacy 'claim_object')
    g_ans = gold_qa.get("gold_answer") or {}
    g_claims = g_ans.get("claims") or g_ans.get("claim_object") or []

    # Answer Semantic F1 between full answer texts
    gold_answer_text = str(g_ans.get("answer") or "").strip()
    pred_answer_text = str(pred_payload.get("answer") or "").strip()
    # if not gold_answer_text:
    #     print(f"[WARN] Insight gold answer missing/empty for qa_id={gold_qa.get('qa_id')}")
    # if not pred_answer_text:
    #     print(f"[WARN] Insight predicted answer missing/empty for qa_id={gold_qa.get('qa_id')}")
    answer_sem_f1 = bertscore_f1([pred_answer_text], [gold_answer_text]) if (pred_answer_text and gold_answer_text) else 0.0

    # Partition gold claims
    gold_table_claims = [c for c in g_claims if str(c.get("type") or "").startswith("table")]
    gold_text_claims = [c for c in g_claims if str(c.get("type") or "").startswith("text")]

    # Greedy alignment specialized for insight
    matches = align_claims_insight(p_claims, g_claims)

    # Claim Semantic F1: mean BERTScore over aligned pairs
    pair_berts: List[float] = []
    for i, j, score, pair_bert in matches:
        # For table pairs, if score>0 but pair_bert may be 0 (we didn't compute); compute now
        if pair_bert == 0.0:
            pt = str(p_claims[i].get("claim_text") or "")
            gt = str(g_claims[j].get("claim_text") or "")
            pair_bert = bertscore_f1([pt], [gt]) if (pt and gt) else 0.0
        pair_berts.append(pair_bert)
    claim_sem_f1 = float(sum(pair_berts) / len(pair_berts)) if pair_berts else 0.0

    # Evidence metrics
    evidence_f1 = _overall_evidence_f1_insight(p_claims, g_claims)
    table_ev_f1 = _table_evidence_f1(p_claims, g_claims)
    _para_hit_unused, text_span_f1 = _text_evidence_metrics(p_claims, g_claims)

    # Evidence diagnostics only
    reasons: List[str] = []
    # Build gold evidence indices
    gold_table_cells_all: List[Dict[str, Any]] = []
    for gc in g_claims:
        ev = (gc.get("evidence") or {})
        for c in (ev.get("table_cells") or []):
            if isinstance(c, dict):
                gold_table_cells_all.append(c)
    gold_tables = {str(c.get("table_id") or "") for c in gold_table_cells_all}
    gold_rows_by_table: Dict[str, set] = {}
    for c in gold_table_cells_all:
        tid = str(c.get("table_id") or "")
        row = str(c.get("row") or "")
        if tid:
            gold_rows_by_table.setdefault(tid, set()).add(row)
    gold_spans_by_para: Dict[str, List[Tuple[int, int]]] = {}
    for gc in g_claims:
        ev = (gc.get("evidence") or {})
        for s in (ev.get("text_spans") or []):
            if isinstance(s, dict):
                pid = str(s.get("para_id") or "")
                if not pid:
                    continue
                rng = (int(s.get("char_start", 0)), int(s.get("char_end", 0)))
                gold_spans_by_para.setdefault(pid, []).append(rng)
    gold_para_ids = set(gold_spans_by_para.keys())

    # Inspect predicted evidence for issues
    for cl in p_claims or []:
        ev = (cl.get("evidence") or {})
        # Table evidence checks
        for c in (ev.get("table_cells") or []):
            if not isinstance(c, dict):
                continue
            ptid = str(c.get("table_id") or "")
            prow = str(c.get("row") or "")
            if not ptid:
                reasons.append("table evidence missing table_id")
                continue
            if ptid not in gold_tables:
                reasons.append(f"wrong table_id cited: pred table_id='{ptid}'")
                continue
            gold_rows = gold_rows_by_table.get(ptid, set())
            if prow and prow not in gold_rows:
                reasons.append(f"wrong table row cited: table_id='{ptid}', row='{prow}'")
        # Text evidence checks
        for s in (ev.get("text_spans") or []):
            if not isinstance(s, dict):
                continue
            ppid = str(s.get("para_id") or "")
            ps = int(s.get("char_start", 0))
            pe = int(s.get("char_end", 0))
            if not ppid:
                reasons.append("text evidence missing para_id")
                continue
            if ppid not in gold_para_ids:
                reasons.append(f"wrong para_id cited: pred para_id='{ppid}'")
                continue
            # IoU check with any gold span in same paragraph
            gold_spans = gold_spans_by_para.get(ppid, [])
            best_iou = 0.0
            for gs, ge in gold_spans:
                iou = span_iou((ps, pe), (gs, ge))
                if iou > best_iou:
                    best_iou = iou
            if best_iou < 0.5:
                reasons.append(f"text span IoU<0.5 for para_id='{ppid}': pred=({ps},{pe}), best_gold_iou={best_iou:.2f}")

    return {
        "answer_sem_f1": float(answer_sem_f1),
        "claim_sem_f1": float(claim_sem_f1),
        "evidence_f1": float(evidence_f1),
        "table_evidence_f1": float(table_ev_f1),
        "text_evidence_f1": float(text_span_f1),
        "reasons": reasons,
    }


########################
# Aggregation          #
########################


def aggregate_macro_over_packs(per_qa_scores: List[Tuple[str, Dict[str, float]]]) -> Dict[str, Any]:
    # Group by table_id
    by_pack: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for tid, scores in per_qa_scores:
        by_pack[tid].append(scores)

    # Macro over packs: average per-pack means
    def avg(vals: List[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    families = ["lookup_table", "lookup_text", "arithmetic", "insight"]
    overall: Dict[str, Dict[str, float]] = {f: defaultdict(float) for f in families}
    pack_counts: Dict[str, int] = {f: 0 for f in families}

    for _tid, items in by_pack.items():
        fam_acc: Dict[str, List[float]] = {f: [] for f in families}
        fam_metrics: Dict[str, Dict[str, List[float]]] = {
            "lookup_table": {"value_em": [], "unit_match": [], "vu_em": [], "evidence_f1": []},
            "lookup_text": {"semantic_f1": [], "evidence_f1": [], "para_match": []},
            "arithmetic": {"math_recompute": [], "evidence_f1": []},
            "insight": {"answer_sem_f1": [], "claim_sem_f1": [], "evidence_f1": [], "table_evidence_f1": [], "text_evidence_f1": []},
        }
        for sc in items:
            fam = sc.get("family")
            if fam == "lookup_table":
                fam_metrics["lookup_table"]["value_em"].append(sc.get("value_em", 0.0))
                fam_metrics["lookup_table"]["unit_match"].append(sc.get("unit_match", 0.0))
                fam_metrics["lookup_table"]["vu_em"].append(sc.get("vu_em", 0.0))
                fam_metrics["lookup_table"]["evidence_f1"].append(sc.get("evidence_f1", 0.0))
            elif fam == "lookup_text":
                fam_metrics["lookup_text"]["semantic_f1"].append(sc.get("semantic_f1", 0.0))
                fam_metrics["lookup_text"]["evidence_f1"].append(sc.get("evidence_f1", 0.0))
                fam_metrics["lookup_text"]["para_match"].append(sc.get("para_match", 0.0))
            elif fam == "arithmetic":
                fam_metrics["arithmetic"]["math_recompute"].append(sc.get("math_recompute", 0.0))
                fam_metrics["arithmetic"]["evidence_f1"].append(sc.get("evidence_f1", 0.0))
            elif fam == "insight":
                fam_metrics["insight"]["answer_sem_f1"].append(sc.get("answer_sem_f1", 0.0))
                fam_metrics["insight"]["claim_sem_f1"].append(sc.get("claim_sem_f1", 0.0))
                fam_metrics["insight"]["evidence_f1"].append(sc.get("evidence_f1", 0.0))
                fam_metrics["insight"]["table_evidence_f1"].append(sc.get("table_evidence_f1", 0.0))
                fam_metrics["insight"]["text_evidence_f1"].append(sc.get("text_evidence_f1", 0.0))

        # Per-pack means and accumulate
        if fam_metrics["lookup_table"]["value_em"] or fam_metrics["lookup_table"]["unit_match"] or fam_metrics["lookup_table"]["vu_em"] or fam_metrics["lookup_table"]["evidence_f1"]:
            if fam_metrics["lookup_table"]["value_em"]:
                overall["lookup_table"]["value_em"] += avg(fam_metrics["lookup_table"]["value_em"])  # type: ignore
            if fam_metrics["lookup_table"]["unit_match"]:
                overall["lookup_table"]["unit_match"] += avg(fam_metrics["lookup_table"]["unit_match"])  # type: ignore
            if fam_metrics["lookup_table"]["vu_em"]:
                overall["lookup_table"]["vu_em"] += avg(fam_metrics["lookup_table"]["vu_em"])  # type: ignore
            if fam_metrics["lookup_table"]["evidence_f1"]:
                overall["lookup_table"]["evidence_f1"] += avg(fam_metrics["lookup_table"]["evidence_f1"])  # type: ignore
            pack_counts["lookup_table"] += 1
        if fam_metrics["lookup_text"]["semantic_f1"] or fam_metrics["lookup_text"]["evidence_f1"] or fam_metrics["lookup_text"]["para_match"]:
            if fam_metrics["lookup_text"]["semantic_f1"]:
                overall["lookup_text"]["semantic_f1"] += avg(fam_metrics["lookup_text"]["semantic_f1"])  # type: ignore
            if fam_metrics["lookup_text"]["evidence_f1"]:
                overall["lookup_text"]["evidence_f1"] += avg(fam_metrics["lookup_text"]["evidence_f1"])  # type: ignore
            if fam_metrics["lookup_text"]["para_match"]:
                overall["lookup_text"]["para_match"] += avg(fam_metrics["lookup_text"]["para_match"])  # type: ignore
            pack_counts["lookup_text"] += 1
        if fam_metrics["arithmetic"]["math_recompute"]:
            overall["arithmetic"]["math_recompute"] += avg(fam_metrics["arithmetic"]["math_recompute"])  # type: ignore
            overall["arithmetic"]["evidence_f1"] += avg(fam_metrics["arithmetic"]["evidence_f1"])  # type: ignore
            pack_counts["arithmetic"] += 1
        if fam_metrics["insight"]["answer_sem_f1"] or fam_metrics["insight"]["claim_sem_f1"]:
            if fam_metrics["insight"]["answer_sem_f1"]:
                overall["insight"]["answer_sem_f1"] += avg(fam_metrics["insight"]["answer_sem_f1"])  # type: ignore
            if fam_metrics["insight"]["claim_sem_f1"]:
                overall["insight"]["claim_sem_f1"] += avg(fam_metrics["insight"]["claim_sem_f1"])  # type: ignore
            if fam_metrics["insight"]["evidence_f1"]:
                overall["insight"]["evidence_f1"] += avg(fam_metrics["insight"]["evidence_f1"])  # type: ignore
            if fam_metrics["insight"]["table_evidence_f1"]:
                overall["insight"]["table_evidence_f1"] += avg(fam_metrics["insight"]["table_evidence_f1"])  # type: ignore
            if fam_metrics["insight"]["text_evidence_f1"]:
                overall["insight"]["text_evidence_f1"] += avg(fam_metrics["insight"]["text_evidence_f1"])  # type: ignore
            pack_counts["insight"] += 1

    # Normalize by pack counts
    out_overall: Dict[str, Any] = {}
    for f, sums in overall.items():
        count = max(1, pack_counts.get(f, 0))
        out_overall[f] = {k: (float(v) / count) for k, v in sums.items()}
    return out_overall


########################
# Main scoring routine  #
########################


def evaluate(gold_packs_path: str, pred_path: str, out_path: str) -> str:
    gold_index = index_gold_qas(gold_packs_path)
    preds = load_predictions(pred_path)

    per_qa_scores: List[Tuple[str, Dict[str, float]]] = []
    by_family_counts = defaultdict(int)
    diagnostics: List[Dict[str, Any]] = []
    # Family classification tracking
    family_total = 0
    family_correct = 0
    family_confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))  # gold -> pred counts

    for rec in tqdm(preds, total=len(preds), desc="Scoring QAs"):
        qa_id = rec.get("qa_id")
        gold = gold_index.get(str(qa_id))
        if not gold:
            continue
        pred_out = rec.get("output") or rec.get("prediction") or {}
        # If the predicted output is not a dict, deny and give zero metrics
        if not isinstance(pred_out, dict):
            diagnostics.append({
                "qa_id": qa_id,
                "family": "",  # unknown from pred
                "passed": False,
                "reasons": ["invalid prediction format: expected object/dict"],
            })
            # Zero metrics under GOLD family
            sc_zero: Dict[str, float] = {"family": gold.q_type.lower()}  # type: ignore
            gold_fam_guess = ("lookup_text" if str(gold.q_type).lower().startswith("lookup_text")
                              else ("lookup_table" if (str(gold.q_type).lower().startswith("lookup_table") or str(gold.q_type).lower().startswith("lookup"))
                                    else ("arithmetic" if str(gold.q_type).lower().startswith("arith") else ("insight" if str(gold.q_type).lower().startswith("insight") else ""))))
            if gold_fam_guess == "lookup_table":
                sc_zero = {"family": gold_fam_guess, "value_em": 0.0, "unit_match": 0.0, "vu_em": 0.0, "evidence_f1": 0.0}  # type: ignore
            elif gold_fam_guess == "lookup_text":
                sc_zero = {"family": gold_fam_guess, "semantic_f1": 0.0, "evidence_f1": 0.0, "para_match": 0.0}  # type: ignore
            elif gold_fam_guess == "arithmetic":
                sc_zero = {"family": gold_fam_guess, "math_recompute": 0.0, "evidence_f1": 0.0}  # type: ignore
            elif gold_fam_guess == "insight":
                sc_zero = {"family": gold_fam_guess, "answer_sem_f1": 0.0, "claim_sem_f1": 0.0, "evidence_f1": 0.0, "table_evidence_f1": 0.0, "text_evidence_f1": 0.0}  # type: ignore
            per_qa_scores.append((gold.table_id, sc_zero))  # type: ignore[arg-type]
            by_family_counts[gold_fam_guess] += 1
            continue
        fam, payload = parse_pred_envelope(pred_out)
        fam_lower = fam.lower()
        if fam_lower.startswith("lookup_table"):
            fam_norm = "lookup_table"
        elif fam_lower.startswith("lookup_text"):
            fam_norm = "lookup_text"
        elif fam_lower.startswith("lookup"):
            # Fallback: infer from presence of spans vs table cells in prediction
            p_cells, p_spans = evidence_sets_lookup(payload, "lookup")
            fam_norm = "lookup_text" if (not p_cells and p_spans) else "lookup_table"
        else:
            fam_norm = "arithmetic" if fam_lower.startswith("arith") else ("insight" if fam_lower.startswith("insight") else "")
        # Gold family normalization
        gt = str(gold.q_type).lower()
        if not fam_norm:
            # fallback from gold if undefined
            if gt.startswith("lookup_text"):
                fam_norm = "lookup_text"
            elif gt.startswith("lookup_table") or gt.startswith("lookup"):
                fam_norm = "lookup_table"
            else:
                fam_norm = "arithmetic" if gt.startswith("arith") else ("insight" if gt.startswith("insight") else "")
        gold_fam = ("lookup_text" if gt.startswith("lookup_text")
                    else ("lookup_table" if (gt.startswith("lookup_table") or gt.startswith("lookup"))
                          else ("arithmetic" if gt.startswith("arith") else ("insight" if gt.startswith("insight") else ""))))
        # Update family confusion
        if gold_fam:
            family_total += 1
            family_confusion[gold_fam][fam_norm or ""] += 1
            if fam_norm == gold_fam:
                family_correct += 1
       
        if gold_fam and fam_norm and fam_norm != gold_fam:
            # record diagnostics
            diagnostics.append({
                "qa_id": qa_id,
                "family": fam_norm,
                "gold_family": gold_fam,
                "passed": False,
                "reasons": [f"family misclassification: pred='{fam_norm}' vs gold='{gold_fam}'"],
            })
            continue

        vu_em = ev_f1 = math_ok = ar_ev_f1 = 0.0
        value_em = unit_match = span_match = 0.0
        reasons: List[str] = []
        gc_pass = claim_ev_f1 = claim_sem_f1 = 0.0
        ins: Dict[str, float] = {}
        try:
            if fam_norm == "lookup_table":
                value_em, unit_match, vu_em, extra = score_lookup_table(payload, gold.obj)
                reasons.extend(extra.get("reasons", []))
            elif fam_norm == "lookup_text":
                semantic_f1, evidence_f1_lu, para_match, extra = score_lookup_text(payload, gold.obj)
                reasons.extend(extra.get("reasons", []))
            elif fam_norm == "arithmetic":
                _a, _b, math_ok, ar_ev_f1, _c, extra = score_arithmetic(payload, gold.obj)
                # report diagnostics if internal or gold check failed
                if extra.get("internal_ok") != 1.0 or math_ok != 1.0:
                    diagnostics.append({
                        "qa_id": qa_id,
                        "family": fam_norm,
                        "passed": False,
                        "reasons": extra.get("reasons", []),
                    })
            elif fam_norm == "insight":
                ins = score_insight(payload, gold.obj)
            # Only evidence-related diagnostics
            insight_reasons = ins.get("reasons") if isinstance(ins, dict) else []
            if isinstance(insight_reasons, list) and insight_reasons:
                diagnostics.append({
                    "qa_id": qa_id,
                    "family": fam_norm,
                    "passed": False,
                    "reasons": insight_reasons,
                })
        except Exception:
            pass

        # Always index metrics under the GOLD family
        sc: Dict[str, float] = {"family": gold_fam}  # type: ignore
        if fam_norm == "lookup_table":
            sc.update({"value_em": float(value_em), "unit_match": float(unit_match), "vu_em": float(vu_em), "evidence_f1": float(extra.get("evidence_f1", 0.0))})
            # diagnostics for failures
            if value_em < 1.0 or unit_match < 1.0:
                diagnostics.append({
                    "qa_id": qa_id,
                    "family": gold_fam,
                    "passed": False,
                    "reasons": reasons,
                })
        elif fam_norm == "lookup_text":
            sc.update({"semantic_f1": float(semantic_f1), "evidence_f1": float(evidence_f1_lu), "para_match": float(para_match)})
            if para_match < 1.0:
                diagnostics.append({
                    "qa_id": qa_id,
                    "family": gold_fam,
                    "passed": False,
                    "reasons": reasons,
                })
        elif fam_norm == "arithmetic":
            sc.update({"math_recompute": float(math_ok), "evidence_f1": float(ar_ev_f1)})
        elif fam_norm == "insight":
            sc.update({
                "answer_sem_f1": float(ins.get("answer_sem_f1", 0.0)),
                "claim_sem_f1": float(ins.get("claim_sem_f1", 0.0)),
                "evidence_f1": float(ins.get("evidence_f1", 0.0)),
                "table_evidence_f1": float(ins.get("table_evidence_f1", 0.0)),
                "text_evidence_f1": float(ins.get("text_evidence_f1", 0.0)),
            })
        per_qa_scores.append((gold.table_id, sc))
        by_family_counts[gold_fam] += 1

    overall = aggregate_macro_over_packs(per_qa_scores)
    # Family accuracy and confusion matrix
    family_accuracy = (family_correct / family_total) if family_total > 0 else 0.0
    # materialize confusion into plain dict
    family_confusion_dict: Dict[str, Dict[str, int]] = {}
    for gk, preds_map in family_confusion.items():
        family_confusion_dict[gk] = dict(preds_map)

    out = {
        "metrics_overall": overall,
        "by_family_counts": by_family_counts,
        "under_evaluated": diagnostics,
        "family_accuracy": float(family_accuracy),
        "family_confusion": family_confusion_dict,
    }
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate experiment predictions against VW packs benchmark")
    ap.add_argument("--gold", required=True, help="Path to benchmark.json")
    ap.add_argument("--pred", required=True, help="Path to predictions JSON or JSONL")
    ap.add_argument("--out", required=True, help="Path to write metrics JSON")
    args = ap.parse_args()
    outp = evaluate(args.gold, args.pred, args.out)
    print(outp)


if __name__ == "__main__":
    main()

