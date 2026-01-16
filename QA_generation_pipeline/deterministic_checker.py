import argparse
import json
import sqlite3
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .utils import safe_float, flatten_headers, resolve_row_indices, resolve_col_index

#python -m QA_generation_pipeline.deterministic_checker --packs_json data/annualreport_processed/packs_db/divisions/agg/packs_divisions_1409_text_corrected.json --context_db data/annualreport_processed/packs_db/divisions/agg/agg_context_divisions_1409.db --out tmp/deterministic_report_divisions.json
#python -m QA_generation_pipeline.deterministic_checker --packs_json data/annualreport_processed/packs_db/management/agg/packs_management_1409.json --context_db data/annualreport_processed/packs_db/management/agg/agg_context_management_1409.db --out tmp/deterministic_report_management.json
#python -m QA_generation_pipeline.deterministic_checker --packs_json data/annualreport_processed/packs_db/merged_packs.json --context_db data/annualreport_processed/packs_db/pack_context.db --out data/annualreport_processed/packs_db/deterministic_report_merged.json
Number = Optional[float]


def _as_list(obj: Any) -> List[Any]:
    if obj is None:
        return []
    return obj if isinstance(obj, list) else [obj]


def _num_close(a: Number, b: Number, atol: float = 1e-4, rtol: float = 1e-3) -> bool:
    if a is None or b is None:
        return False
    da = abs(a - b)
    return da <= max(atol, rtol * max(abs(a), abs(b)))


def _final_numeric_pass(av: Number, comp: Number) -> bool:
    """Final result comparator: pass if within 1 ULP or rounds equal at 2 or 1 decimals."""
    if av is None or comp is None:
        return False
    try:
        # 1 ULP tolerance
        ulp = math.ulp(float(comp))
    except Exception:
        ulp = 0.0
    if abs(float(av) - float(comp)) <= max(ulp, 0.0):
        return True
    # 2-decimal rounding match
    if round(float(av), 2) == round(float(comp), 2):
        return True
    # 1-decimal rounding match
    if round(float(av), 1) == round(float(comp), 1):
        return True
    return False
def _strip_trailing_punct(s: str) -> str:
    try:
        return re.sub(r"[\s\u00A0\u200B]*[\.,;:!?…\)\]""'”“’]+\s*$", "", s)
    except Exception:
        return s


def _find_text_with_optional_trailing_punct(para_text: str, snippet: str) -> Optional[Tuple[int, int]]:
    pt = para_text.lower()
    sn = snippet.lower()
    # Direct match
    pos = pt.find(sn)
    if pos != -1:
        return pos, pos + len(snippet)
    # Match with trailing punctuation stripped from snippet
    sn2 = _strip_trailing_punct(snippet)
    if sn2 and sn2.lower() != sn:
        pos2 = pt.find(sn2.lower())
        if pos2 != -1:
            return pos2, pos2 + len(sn2)
    # Match with Unicode-escaped version of snippet (e.g., Š -> \u0160)
    esc = _to_unicode_escape(snippet).lower()
    pos3 = pt.find(esc)
    if pos3 != -1:
        return pos3, pos3 + len(esc)
    # Match with Unicode-escaped and trailing punctuation stripped
    if sn2:
        esc2 = _to_unicode_escape(sn2).lower()
        pos4 = pt.find(esc2)
        if pos4 != -1:
            return pos4, pos4 + len(esc2)
    return None


def _spans_equivalent_with_optional_trailing_punct(para_text: str, cs: int, ce: int, expected_text: str) -> bool:
    if not isinstance(cs, int) or not isinstance(ce, int):
        return False
    if cs < 0 or ce <= cs or ce > len(para_text):
        return False
    provided = para_text[cs:ce]
    a = provided.lower()
    b = expected_text.lower()
    b_esc = _to_unicode_escape(expected_text).lower()
    # Apply custom mappings (€, dashes, quotes, escapes) and unify quotes
    a_map = _map_custom_escapes(a)
    b_map = _map_custom_escapes(b)
    b_esc_map = _map_custom_escapes(b_esc)
    a_stripped = _strip_trailing_punct(a_map)
    b_stripped = _strip_trailing_punct(b_map)
    b_esc_stripped = _strip_trailing_punct(b_esc_map)
    return (
        a_map == b_map or
        a_map == b_esc_map or
        a_stripped == b_map or
        a_stripped == b_stripped or
        a_stripped == b_esc_map or
        a_stripped == b_esc_stripped
    )


def _to_unicode_escape(s: str) -> str:
    out: List[str] = []
    for ch in s:
        code = ord(ch)
        if code < 128:
            out.append(ch)
        else:
            out.append('\\u%04x' % code)
    return ''.join(out)


def _map_custom_escapes(s: str) -> str:
    # Map literal unicode escape fragments encountered in data to their characters
    # Specifically requested: "\u20" (often intended for the Euro symbol) -> "€"
    # Also handle full form "\u20AC" (case-insensitive)
    s2 = re.sub(r"\\u20ac", "€", s, flags=re.IGNORECASE)
    s2 = re.sub(r"\\u2013", "-", s2, flags=re.IGNORECASE)
    # Map escaped curly quotes to plain quotes
    s2 = re.sub(r"\\u201[cd]", '"', s2, flags=re.IGNORECASE)  # “ ”
    s2 = re.sub(r"\\u201[89]", "'", s2, flags=re.IGNORECASE)  # ‘ ’
    # Also normalize actual Unicode characters that appear in text
    s2 = s2.replace("–", "-")  # en dash U+2013
    s2 = s2.replace("“", '"').replace("”", '"')
    s2 = s2.replace("‘", "'").replace("’", "'")
    # Unify quotes: treat ' and " as equivalent by normalizing to '
    s2 = s2.replace('"', "'")
    return s2


def _contains_text_with_mappings(para_text: str, snippet: str) -> bool:
    if not isinstance(snippet, str):
        return False
    pt = _map_custom_escapes(para_text).lower()
    sn = _map_custom_escapes(snippet).lower()
    if sn in pt:
        return True
    sn2 = _strip_trailing_punct(snippet)
    if sn2 and _map_custom_escapes(sn2).lower() in pt:
        return True
    return False



def _extract_packs(path: Path) -> List[Dict[str, Any]]:
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    # Support either {"packs": [...]} or a plain list
    if isinstance(data, dict) and 'packs' in data and isinstance(data['packs'], list):
        return data['packs']
    if isinstance(data, list):
        return data
    return []


class ContextDB:
    def __init__(self, db_path: Path, table_name: str = 'context_packs'):
        self.db_path = Path(db_path)
        self.table_name = table_name
        self._conn: Optional[sqlite3.Connection] = None
        self._pack_cache: Dict[str, Dict[str, Any]] = {}

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
        return self._conn

    def get_pack(self, table_id: str) -> Optional[Dict[str, Any]]:
        if table_id in self._pack_cache:
            return self._pack_cache[table_id]
        conn = self._connect()
        cur = conn.cursor()
        try:
            cur.execute(
                f"SELECT table_id, doc_id, year, page, bucket, section_name, title, headers, merged_headers, rows, stub_col, paragraphs FROM {self.table_name} WHERE table_id=?",
                (table_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            (
                tid,
                doc_id,
                year,
                page,
                bucket,
                section_name,
                title,
                headers,
                merged_headers,
                rows,
                stub_col,
                paragraphs,
            ) = row
            pack = {
                'table_id': tid,
                'doc_id': doc_id,
                'year': year,
                'page': page,
                'bucket': bucket,
                'section_name': section_name,
                'title': title,
                'headers': json.loads(headers) if headers else [],
                'merged_headers': json.loads(merged_headers) if merged_headers else None,
                'rows': json.loads(rows) if rows else [],
                'stub_col': json.loads(stub_col) if stub_col else None,
                'paragraphs': json.loads(paragraphs) if paragraphs else [],
            }
            self._pack_cache[table_id] = pack
            return pack
        finally:
            cur.close()

    def get_cell_text(self, table_id: str, row_label: str, col_label: Optional[str]) -> Optional[str]:
        pack = self.get_pack(table_id)
        if not pack:
            return None
        headers = flatten_headers(pack.get('headers') or [], pack.get('merged_headers'))
        rows = pack.get('rows') or []
        stub_col = pack.get('stub_col')
        if not col_label:
            return None
        c_idx = resolve_col_index(col_label, headers)
        if c_idx is None:
            return None
        indices = resolve_row_indices(row_label, rows, stub_col)
        if not indices:
            return None
        for r_idx in indices:
            if r_idx is None or r_idx < 0 or r_idx >= len(rows):
                continue
            row_vals = rows[r_idx] if isinstance(rows[r_idx], list) else []
            if c_idx < len(row_vals):
                return str(row_vals[c_idx])
            if (c_idx + 1) < len(row_vals):
                return str(row_vals[c_idx + 1])
        return None

    def get_paragraph_text(self, table_id: str, para_id: str) -> Optional[str]:
        pack = self.get_pack(table_id)
        if not pack:
            return None
        for p in (pack.get('paragraphs') or []):
            if p.get('para_id') == para_id:
                return p.get('text')
        return None

    def get_row_cells(self, table_id: str, row_label: str) -> Optional[List[str]]:
        pack = self.get_pack(table_id)
        if not pack:
            return None
        rows = pack.get('rows') or []
        stub_col = pack.get('stub_col')
        indices = resolve_row_indices(row_label, rows, stub_col)
        if not indices:
            return None
        all_vals: List[str] = []
        for r_idx in indices:
            if r_idx is None or r_idx < 0 or r_idx >= len(rows):
                continue
            row_vals = rows[r_idx] if isinstance(rows[r_idx], list) else []
            all_vals.extend([str(v) for v in row_vals])
        return all_vals if all_vals else None


def _check_lookup_table(qa: Dict[str, Any], ctx: ContextDB) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    ev = qa.get('evidence') or {}
    table_id = ev.get('table_id') or qa.get('table_id')
    if not table_id:
        reasons.append('missing evidence.table_id')
    if ev.get('row') is None:
        reasons.append('missing evidence.row')
    # 'col' may be empty/omitted for stub-column reads; don't fail on empty

    # Determine canonical to check primarily as numeric; fallback to answer_text string ONLY if missing
    value_canonical = qa.get('value_canonical')
    details: Dict[str, Any] = {'value_canonical': value_canonical}

    # Use gold context DB: first match row label; then check value presence.
    if table_id and ev.get('row') is not None:
        row_vals = ctx.get_row_cells(table_id, ev.get('row'))
        if row_vals is None:
            reasons.append('row not found in context db for given table_id')
        else:
            # Primary path: numeric value_canonical must match a numeric in the row
            if value_canonical not in (None, ''):
                can_num = safe_float(value_canonical)
                if can_num is None:
                    reasons.append('value_canonical not numeric')
                else:
                    numeric_row_vals: List[float] = []
                    for v in (row_vals or []):  # search all elements in the row
                        vn = safe_float(v)
                        if vn is not None:
                            numeric_row_vals.append(vn)
                    found_numeric = any(_num_close(can_num, vn, atol=0.0, rtol=0.0) for vn in numeric_row_vals)
                    details['row_numeric_match_found'] = found_numeric
                    if not found_numeric:
                        reasons.append('numeric value_canonical not found in ground-truth row numbers')
            else:
                # Fallback: when and only when value_canonical is missing/empty, match answer_text string
                answer_text = qa.get('answer_text')
                if answer_text in (None, ''):
                    reasons.append('missing value_canonical and answer_text')
                else:
                    found_answer = any(str(answer_text) == s for s in row_vals)
                    details['row_answer_text_match_found'] = found_answer
                    if not found_answer:
                        reasons.append('answer_text not found in ground-truth row cells')
    else:
        reasons.append('missing table_id or row for lookup_table evidence')

    passed = len(reasons) == 0
    return passed, reasons, details


def _check_lookup_text(qa: Dict[str, Any], ctx: ContextDB) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    ev = qa.get('evidence') or {}
    para_id = ev.get('para_id')
    cs = ev.get('char_start')
    ce = ev.get('char_end')
    text = ev.get('text')

    details: Dict[str, Any] = {}
    if para_id:
        details['para_id'] = para_id
    # Always record provided positions if available
    if isinstance(cs, int):
        details['provided_char_start'] = cs
    if isinstance(ce, int):
        details['provided_char_end'] = ce

    if not para_id:
        reasons.append('missing evidence.para_id')
    if not isinstance(cs, int) or not isinstance(ce, int):
        reasons.append('char_start/char_end must be integers')
    else:
        if cs < 0 or ce <= cs:
            reasons.append('invalid char span (must satisfy 0 <= start < end)')
        # Skip span length check per requirements

    # Compare to ground-truth paragraph and compute correct span when possible
    table_id = qa.get('table_id') or ev.get('table_id')
    if table_id and para_id:
        para_text = ctx.get_paragraph_text(table_id, para_id)
        if para_text is None:
            reasons.append('para_id not found in context db')
        else:
            details['paragraph_length'] = len(para_text)
            if isinstance(text, str):
                found = _find_text_with_optional_trailing_punct(para_text, text)
                if not found:
                    # Fallback: accept if it exists after custom escape mapping (no reliable positions)
                    if not _contains_text_with_mappings(para_text, text):
                        reasons.append('evidence.text not found in paragraph')
                else:
                    pos, end = found
                    details['correct_char_start'] = pos
                    details['correct_char_end'] = end
                    if isinstance(cs, int) and isinstance(ce, int):
                        if not _spans_equivalent_with_optional_trailing_punct(para_text, cs, ce, text):
                            reasons.append('char_start/char_end incorrect for evidence.text')
            # If text not provided, still validate provided span against paragraph bounds
            if isinstance(cs, int) and isinstance(ce, int):
                if cs < 0 or ce > len(para_text) or cs >= ce:
                    reasons.append('char span out of paragraph bounds')

    passed = len(reasons) == 0
    return passed, reasons, details


def _resolve_input_value(name_or_value: Any, vars_map: Dict[str, Number]) -> Number:
    # Variable reference
    if isinstance(name_or_value, str) and name_or_value in vars_map:
        return vars_map[name_or_value]
    # Literal numeric
    if isinstance(name_or_value, (int, float)):
        return float(name_or_value)
    # String literal that may be numeric
    v = safe_float(name_or_value)
    return v


def _check_arithmetic_program(qa: Dict[str, Any], ctx: ContextDB) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    program = qa.get('program') or []
    if not isinstance(program, list) or not program:
        reasons.append('missing or empty program')
        return False, reasons, {}

    vars_map: Dict[str, Number] = {}
    last_result: Number = None
    all_results: List[Number] = []

    def expect_result(step_result: Any, computed: Number, label: str) -> None:
        # Intermediate step results are not deterministically enforced in final check
        return

    for idx, step in enumerate(program):
        if not isinstance(step, dict):
            reasons.append(f'non-dict step at index {idx}')
            continue
        op = step.get('op')
        as_var = step.get('as')
        label = f"step[{idx}].{op}"
        if op == 'read':
            cell = step.get('cell') or {}
            val_text = step.get('value') or cell.get('value')
            vnum = safe_float(val_text)
            if vnum is None and val_text is not None and str(val_text).strip() != '':
                reasons.append(f"read value not numeric: '{val_text}'")
            # Cross-check program read against ground-truth when possible (row-wide like lookup_table)
            table_id = cell.get('table_id') or qa.get('table_id')
            row_label = cell.get('row')
            if table_id and row_label is not None:
                row_vals = ctx.get_row_cells(table_id, row_label)
                if row_vals is None:
                    reasons.append('program.read cannot resolve ground-truth row')
                else:
                    if val_text is not None and str(val_text).strip() != '':
                        if vnum is not None:
                            numeric_row_vals: List[float] = []
                            for v in (row_vals or []):
                                vn = safe_float(v)
                                if vn is not None:
                                    numeric_row_vals.append(vn)
                            found_numeric = any(_num_close(vnum, vn, atol=0.0, rtol=0.0) for vn in numeric_row_vals)
                            if not found_numeric:
                                reasons.append('program.read numeric value not found in ground-truth row numbers')
                        else:
                            found_string = any(str(val_text) == s for s in row_vals)
                            if not found_string:
                                reasons.append('program.read string value not found in ground-truth row cells')
            if as_var:
                vars_map[as_var] = vnum
            last_result = vnum
            if vnum is not None:
                all_results.append(vnum)
        elif op in {'add', 'sub', 'mul', 'div', 'ratio', 'min', 'max', 'avg', 'sum'}:
            inputs = _as_list(step.get('inputs'))
            values: List[Number] = [_resolve_input_value(x, vars_map) for x in inputs]
            if any(v is None for v in values):
                reasons.append(f"{label}: missing numeric inputs")
                continue
            comp: Number
            if op == 'add':
                comp = sum(values)
            elif op == 'sub':
                comp = values[0]
                for v in values[1:]:
                    comp -= v
            elif op == 'mul':
                comp = 1.0
                for v in values:
                    comp *= v
            elif op in {'div', 'ratio'}:
                comp = values[0]
                for v in values[1:]:
                    if v == 0:
                        reasons.append(f"{label}: division by zero")
                        comp = None
                        break
                    comp /= v
            elif op == 'min':
                comp = min(values)
            elif op == 'max':
                comp = max(values)
            elif op == 'avg':
                comp = sum(values) / len(values) if values else None
            else:  # sum
                comp = sum(values)
            expect_result(step.get('result'), comp, label)
            if as_var:
                vars_map[as_var] = comp
            last_result = comp
            if comp is not None:
                all_results.append(comp)
        elif op in {'pct_change', 'pct_point_change', 'share'}:
            inputs = _as_list(step.get('inputs'))
            values: List[Number] = [_resolve_input_value(x, vars_map) for x in inputs]
            if len(values) < 2 or any(v is None for v in values):
                reasons.append(f"{label}: need 2 numeric inputs")
                continue
            comp: Number
            if op == 'pct_change':
                old, new = values[0], values[1]
                if old == 0:
                    reasons.append(f"{label}: division by zero (old=0)")
                    comp = None
                else:
                    comp = (new - old) / abs(old) * 100.0
            elif op == 'pct_point_change':
                old, new = values[0], values[1]
                comp = new - old
            else:  # share
                part, total = values[0], values[1]
                if total == 0:
                    reasons.append(f"{label}: division by zero (total=0)")
                    comp = None
                else:
                    comp = (part / total) * 100.0
            expect_result(step.get('result'), comp, label)
            if as_var:
                vars_map[as_var] = comp
            last_result = comp
            if comp is not None:
                all_results.append(comp)
        elif op == 'abs':
            inputs = _as_list(step.get('inputs'))
            if len(inputs) != 1:
                reasons.append(f"{label}: abs requires exactly 1 numeric input")
                continue
            val = _resolve_input_value(inputs[0], vars_map)
            if val is None:
                reasons.append(f"{label}: missing numeric input")
                continue
            comp = abs(val)
            expect_result(step.get('result'), comp, label)
            if as_var:
                vars_map[as_var] = comp
            last_result = comp
            if comp is not None:
                all_results.append(comp)
        elif op == 'count':
            inputs = _as_list(step.get('inputs'))
            comp = float(len(inputs))
            expect_result(step.get('result'), comp, label)
            if as_var:
                vars_map[as_var] = comp
            last_result = comp
            if comp is not None:
                all_results.append(comp)
        else:
            # Unknown op: cannot verify computation, but do not fail
            # Record in details by tagging a synthetic warning via reasons that doesn't affect pass
            # We avoid appending to reasons to keep pass status unaffected
            continue

    # Check answer_value consistency if present
    if 'answer_value' in qa:
        av_raw = qa.get('answer_value')
        def values_list(x: Any) -> List[float]:
            if x is None:
                return []
            if isinstance(x, dict):
                vals = list(x.values())
            elif isinstance(x, list):
                vals = x
            else:
                vals = [x]
            out: List[float] = []
            for v in vals:
                try:
                    fv = float(v)
                    out.append(fv)
                except Exception:
                    # ignore non-numeric entries for multi-answer; they are considered naming
                    continue
            return out

        expected_vals = values_list(av_raw)
        computed_vals = [float(v) for v in all_results if v is not None]

        if isinstance(av_raw, (dict, list)):
            # For multi-answer outputs, require that every expected value appears among computed values (order and names ignored)
            for ev in expected_vals:
                found_match = any(_final_numeric_pass(ev, cv) for cv in computed_vals)
                if not found_match:
                    reasons.append(f"multi answer_value component {ev} not found among computed results")
        else:
            # Single numeric behavior as before, but don't require last_result to exist if we have any computed values
            try:
                av_single = float(av_raw) if av_raw is not None else None
            except Exception:
                av_single = None
            if av_single is None:
                reasons.append('answer_value not numeric')
            else:
                candidates = computed_vals if computed_vals else ([last_result] if last_result is not None else [])
                if not any(_final_numeric_pass(av_single, cv) for cv in candidates):
                    reasons.append(f"answer_value {av_single} not found among computed results")

    passed = len([r for r in reasons if r]) == 0
    return passed, reasons, {'final_result': last_result, 'all_results': all_results}


def _check_insight(qa: Dict[str, Any], ctx: ContextDB) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    details: Dict[str, Any] = {}
    corrections: List[Dict[str, Any]] = []
    ga = qa.get('gold_answer') or {}
    claims = ga.get('claims') or []
    # Only machine-verifiable fields: table_cell fields and text span bounds.
    for idx, cl in enumerate(claims):
        if not isinstance(cl, dict):
            reasons.append(f'claim[{idx}] not a dict')
            continue
        ctype = cl.get('type')
        ev = (cl.get('evidence') or {})
        if ctype == 'table':
            cells = _as_list((ev.get('table_cells') or []))
            if not cells:
                reasons.append(f'claim[{idx}].table has no table_cells')
            for j, cell in enumerate(cells):
                if not isinstance(cell, dict):
                    reasons.append(f'claim[{idx}].table_cells[{j}] not a dict')
                    continue
                # Require table_id, and require row to be present but allow empty string ('')
                if cell.get('table_id') in (None, ''):
                    reasons.append(f'claim[{idx}].table_cells[{j}] missing table_id')
                if 'row' not in cell or cell.get('row') is None:
                    reasons.append(f'claim[{idx}].table_cells[{j}] missing row')
                # only require that claimed cell_text exists somewhere in the referenced row
                cell_text = cell.get('cell_text')
                if cell_text in (None, ''):
                    reasons.append(f'claim[{idx}].table_cells[{j}] missing cell_text')
                else:
                    table_id = cell.get('table_id')
                    row_label = cell.get('row')
                    if table_id and row_label is not None:
                        row_vals = ctx.get_row_cells(table_id, row_label)
                        if row_vals is None:
                            reasons.append(f'claim[{idx}].table_cells[{j}] cannot resolve ground-truth row')
                        else:
                            # Try numeric-aware match first (same as lookup/arithmetic reads)
                            vnum = safe_float(cell_text)
                            if vnum is not None:
                                numeric_row_vals: List[float] = []
                                for v in (row_vals or []):
                                    vn = safe_float(v)
                                    if vn is not None:
                                        numeric_row_vals.append(vn)
                                found_numeric = any(_num_close(vnum, vn, atol=0.0, rtol=0.0) for vn in numeric_row_vals)
                                if not found_numeric and str(cell_text) not in row_vals:
                                    reasons.append(f'claim[{idx}].table_cells[{j}].cell_text not found in ground-truth row')
                            else:
                                # Fallback to exact string presence across any duplicate rows
                                if str(cell_text) not in row_vals:
                                    reasons.append(f'claim[{idx}].table_cells[{j}].cell_text not found in ground-truth row')
        elif ctype == 'text':
            spans = _as_list((ev.get('text_spans') or []))
            if not spans:
                reasons.append(f'claim[{idx}].text has no text_spans')
            for j, span in enumerate(spans):
                if not isinstance(span, dict):
                    reasons.append(f'claim[{idx}].text_spans[{j}] not a dict')
                    continue
                for key in ('para_id', 'char_start', 'char_end'):
                    if span.get(key) in (None, ''):
                        reasons.append(f'claim[{idx}].text_spans[{j}] missing {key}')
                cs = span.get('char_start')
                ce = span.get('char_end')
                text = span.get('text')
                if isinstance(cs, int) and isinstance(ce, int) and isinstance(text, str):
                    if ce <= cs or cs < 0:
                        reasons.append(f'claim[{idx}].text_spans[{j}] invalid span bounds')
                    # Skip span length check per requirements
                    # Ground-truth comparison using context DB
                    table_id = qa.get('table_id') or span.get('table_id')
                    para_id = span.get('para_id')
                    if table_id and para_id:
                        para_text = ctx.get_paragraph_text(table_id, para_id)
                        if para_text is None:
                            reasons.append(f'claim[{idx}].text_spans[{j}] para_id not found in context db')
                        else:
                            found = _find_text_with_optional_trailing_punct(para_text, text)
                            if not found:
                                if not _contains_text_with_mappings(para_text, text):
                                    reasons.append(f'claim[{idx}].text_spans[{j}] text not found in paragraph')
                            else:
                                pos, end = found
                                if not _spans_equivalent_with_optional_trailing_punct(para_text, cs, ce, text):
                                    reasons.append(f'claim[{idx}].text_spans[{j}] char_start/char_end incorrect for text')
                                    corrections.append({
                                        'claim_index': idx,
                                        'span_index': j,
                                        'para_id': para_id,
                                        'provided_char_start': cs,
                                        'provided_char_end': ce,
                                        'correct_char_start': pos,
                                        'correct_char_end': end,
                                    })
                            # Also ensure span is within bounds
                            if cs < 0 or ce > len(para_text) or cs >= ce:
                                reasons.append(f'claim[{idx}].text_spans[{j}] char span out of paragraph bounds')
                else:
                    # If text present but cs/ce not ints, still try to find and report correct positions
                    if isinstance(text, str):
                        table_id = qa.get('table_id') or span.get('table_id')
                        para_id = span.get('para_id')
                        if table_id and para_id:
                            para_text = ctx.get_paragraph_text(table_id, para_id)
                            if para_text is None:
                                reasons.append(f'claim[{idx}].text_spans[{j}] para_id not found in context db')
                            else:
                                found = _find_text_with_optional_trailing_punct(para_text, text)
                                if not found:
                                    if not _contains_text_with_mappings(para_text, text):
                                        reasons.append(f'claim[{idx}].text_spans[{j}] text not found in paragraph')
                                else:
                                    pos, end = found
                                    corrections.append({
                                        'claim_index': idx,
                                        'span_index': j,
                                        'para_id': para_id,
                                        'provided_char_start': cs,
                                        'provided_char_end': ce,
                                        'correct_char_start': pos,
                                        'correct_char_end': end,
                                    })
        else:
            reasons.append(f'claim[{idx}] unknown type: {ctype}')
    if corrections:
        details['text_span_corrections'] = corrections
    passed = len(reasons) == 0
    return passed, reasons, details


def check_qa(qa: Dict[str, Any], ctx: ContextDB) -> Dict[str, Any]:
    qtype = qa.get('q_type')
    result: Dict[str, Any] = {
        'qa_id': qa.get('qa_id'),
        'q_type': qtype,
        'deterministic_pass': False,
        'reasons': [],
    }
    reasons: List[str]
    details: Dict[str, Any]
    passed = False

    if qtype == 'lookup_table':
        passed, reasons, details = _check_lookup_table(qa, ctx)
    elif qtype == 'lookup_text':
        passed, reasons, details = _check_lookup_text(qa, ctx)
    elif qtype in {'arithmatic', 'arithmetic'}:
        passed, reasons, details = _check_arithmetic_program(qa, ctx)
    elif qtype == 'insight':
        passed, reasons, details = _check_insight(qa, ctx)
    else:
        passed, reasons, details = False, [f'unknown q_type: {qtype}'], {}

    result['deterministic_pass'] = bool(passed)
    if reasons:
        result['reasons'] = reasons
    if details:
        result['details'] = details
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description='Deterministic QA checker (machine-verifiable fields only)')
    parser.add_argument('--packs_json', default='data/annualreport_processed/packs_db/divisions/agg/packs_divisions_1409.json', help='Path to aggregated packs JSON')
    parser.add_argument('--out', default='tmp/deterministic_report_divisions.json', help='Output report JSON path (defaults to <packs_json>.deterministic_report.json)')
    parser.add_argument('--context_db', default='data/annualreport_processed/packs_db/divisions/agg/agg_context_divisions_1409.db', help='Path to ground-truth context SQLite DB')
    parser.add_argument('--table_name', default='context_packs', help='Table name in context DB')
    parser.add_argument('--apply_text_corrections', action='store_true', help='Apply corrected char_start/char_end to QA evidence and write corrected packs JSON')
    parser.add_argument('--out_packs', default='data/annualreport_processed/packs_db/management/agg/packs_management_1409_text_corrected.json', help='Output corrected packs JSON (defaults to <packs_json>.corrected.json when --apply_text_corrections)')
    args = parser.parse_args()

    packs_path = Path(args.packs_json)
    # Load original structure to preserve shape if we write corrections
    with packs_path.open('r', encoding='utf-8') as f_in:
        original_data = json.load(f_in)
    packs = _extract_packs(packs_path)
    ctx = ContextDB(Path(args.context_db), table_name=args.table_name)

    report_items: List[Dict[str, Any]] = []
    corrections_applied = 0
    for pack in packs:
        table_id = pack.get('table_id')
        qas = pack.get('qas') or []
        for qa in qas:
            # Skip items explicitly marked as unverified
            if qa.get('verified') is False:
                continue
            item = check_qa(qa, ctx)
            item['table_id'] = table_id
            report_items.append(item)

            # Optionally apply text span corrections to QA pack content
            if args.apply_text_corrections:
                qtype = item.get('q_type')
                details = item.get('details') or {}
                # lookup_text: one evidence span
                if qtype == 'lookup_text':
                    cs = details.get('correct_char_start')
                    ce = details.get('correct_char_end')
                    if isinstance(cs, int) and isinstance(ce, int):
                        ev = qa.get('evidence') or {}
                        prev_cs = ev.get('char_start')
                        prev_ce = ev.get('char_end')
                        if prev_cs != cs or prev_ce != ce:
                            ev['char_start'] = cs
                            ev['char_end'] = ce
                            qa['evidence'] = ev
                            corrections_applied += 1
                # insight: possibly multiple text spans
                elif qtype == 'insight':
                    corrs = details.get('text_span_corrections') or []
                    if corrs:
                        ga = qa.get('gold_answer') or {}
                        claims = ga.get('claims') or []
                        for corr in corrs:
                            ci = corr.get('claim_index')
                            si = corr.get('span_index')
                            cs = corr.get('correct_char_start')
                            ce = corr.get('correct_char_end')
                            if (isinstance(ci, int) and 0 <= ci < len(claims) and
                                isinstance(si, int) and isinstance(cs, int) and isinstance(ce, int)):
                                claim = claims[ci]
                                if isinstance(claim, dict) and claim.get('type') == 'text':
                                    ev2 = (claim.get('evidence') or {})
                                    spans = (ev2.get('text_spans') or [])
                                    if isinstance(spans, list) and 0 <= si < len(spans) and isinstance(spans[si], dict):
                                        spans[si]['char_start'] = cs
                                        spans[si]['char_end'] = ce
                                        ev2['text_spans'] = spans
                                        claim['evidence'] = ev2
                                        claims[ci] = claim
                                        corrections_applied += 1
                        ga['claims'] = claims
                        qa['gold_answer'] = ga

    # Summary
    total = len(report_items)
    passed = sum(1 for r in report_items if r.get('deterministic_pass'))
    # Per-q_type breakdown
    type_counts: Dict[str, Dict[str, Any]] = {}
    for r in report_items:
        qt = r.get('q_type') or 'unknown'
        if qt not in type_counts:
            type_counts[qt] = {'total': 0, 'passed': 0, 'failed': 0, 'pass_rate': 0.0}
        type_counts[qt]['total'] += 1
        if r.get('deterministic_pass'):
            type_counts[qt]['passed'] += 1
        else:
            type_counts[qt]['failed'] += 1
    for qt, stats in type_counts.items():
        t = stats['total'] or 0
        stats['pass_rate'] = (stats['passed'] / t) if t else 0.0

    summary = {
        'total_qas': total,
        'passed': passed,
        'failed': total - passed,
        'pass_rate': (passed / total) if total else 0.0,
        'by_qtype': type_counts,
    }

    out_path = Path(args.out) if args.out else packs_path.with_suffix('.deterministic_report.json')
    with out_path.open('w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'results': report_items}, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, ensure_ascii=False))

    # Optionally write corrected packs JSON
    if args.apply_text_corrections:
        out_packs_path = Path(args.out_packs) if args.out_packs else packs_path.with_name(packs_path.stem + '.corrected.json')
        # Rebuild original shape with updated packs
        if isinstance(original_data, dict) and 'packs' in original_data and isinstance(original_data['packs'], list):
            original_data['packs'] = packs
            out_data = original_data
        else:
            out_data = packs
        out_packs_path.parent.mkdir(parents=True, exist_ok=True)
        with out_packs_path.open('w', encoding='utf-8') as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()


