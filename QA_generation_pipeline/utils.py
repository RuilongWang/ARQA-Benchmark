import json
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import re


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    p = Path(path)
    with p.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip malformed lines rather than failing entire run
                continue
    return items


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write('\n')


def extract_json_from_response(text: str) -> Optional[Any]:
    raw = text.strip()
    if raw.startswith('```json'):
        raw = raw.split('```json', 1)[1]
    if raw.endswith('```'):
        raw = raw.rsplit('```', 1)[0]
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def flatten_headers(headers: List[List[str]], merged_headers: Optional[List[str]] = None) -> List[str]:
    if merged_headers and len(merged_headers) > 0:
        return merged_headers
    # Fallback: join multi-rows with ' | '
    max_len = max((len(r) for r in headers), default=0)
    col_texts: List[str] = []
    for c in range(max_len):
        parts: List[str] = []
        for r in range(len(headers)):
            if c < len(headers[r]):
                val = str(headers[r][c]).strip()
                if val:
                    parts.append(val)
        col_texts.append(' | '.join(parts) if parts else f'col_{c}')
    return col_texts


def build_row_index(rows: List[List[Any]], stub_col: Optional[List[str]]) -> Dict[str, int]:
    index: Dict[str, int] = {}
    if stub_col and len(stub_col) == len(rows):
        for i, name in enumerate(stub_col):
            index[str(name).strip()] = i
    else:
        # Try to use first cell of each row
        for i, row in enumerate(rows):
            if row:
                index[str(row[0]).strip()] = i
    return index


def resolve_row_index(row_label: str, row_index: Dict[str, int]) -> Optional[int]:
    key = str(row_label).strip()
    # 1) Exact match
    if key in row_index:
        return row_index.get(key)

    # 2) Normalize evidence like the stub_col normalization (insert caret before trailing digits)
    def normalize_for_index(s: str) -> str:
        # convert unicode superscripts to ^digit
        sup_map = str.maketrans({
            "⁰": "^0", "¹": "^1", "²": "^2", "³": "^3", "⁴": "^4",
            "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9",
        })
        s2 = s.translate(sup_map)
        # ensure a space before ^digit
        s2 = re.sub(r"(?<!\s)\^(?=\d)", " ^", s2)
        # 4-digit year followed by a trailing digit: 20221 -> 2022 ^1
        s2 = re.sub(r"\b(2\d{3})(\d)\b", r"\1 ^\2", s2)
        # word (>=4 letters) + trailing digit: Revenue1 -> Revenue ^1
        s2 = re.sub(r"\b([A-Za-z]{4,})(\d)\b", r"\1 ^\2", s2)
        return re.sub(r"\s+", " ", s2).strip()

    alt = normalize_for_index(key)
    if alt in row_index:
        return row_index.get(alt)

    # 3) Symmetric fallback: compare after stripping caret markers from both sides
    def strip_caret_marks(s: str) -> str:
        return re.sub(r"\s*\^(\d)", r"\1", s)

    target = strip_caret_marks(key)
    for k, idx in row_index.items():
        if strip_caret_marks(str(k)) == target:
            return idx

    return None


def resolve_row_indices(row_label: str, rows: List[List[Any]], stub_col: Optional[List[str]]) -> List[int]:
    key = str(row_label).strip()

    def normalize_for_index(s: str) -> str:
        # convert unicode superscripts to ^digit
        sup_map = str.maketrans({
            "⁰": "^0", "¹": "^1", "²": "^2", "³": "^3", "⁴": "^4",
            "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9",
        })
        s2 = s.translate(sup_map)
        # ensure a space before ^digit
        s2 = re.sub(r"(?<!\s)\^(?=\d)", " ^", s2)
        # 4-digit year followed by a trailing digit: 20221 -> 2022 ^1
        s2 = re.sub(r"\b(2\d{3})(\d)\b", r"\1 ^\2", s2)
        # word (>=4 letters) + trailing digit: Revenue1 -> Revenue ^1
        s2 = re.sub(r"\b([A-Za-z]{4,})(\d)\b", r"\1 ^\2", s2)
        return re.sub(r"\s+", " ", s2).strip()

    def strip_caret_marks(s: str) -> str:
        return re.sub(r"\s*\^(\d)", r"\1", s)

    labels: List[str] = []
    if stub_col and len(stub_col) == len(rows):
        for i, name in enumerate(stub_col):
            labels.append(str(name).strip())
    else:
        for i, row in enumerate(rows):
            labels.append(str(row[0]).strip() if row else "")

    # 1) Exact matches
    matches = [i for i, name in enumerate(labels) if name == key]
    if matches:
        return matches

    # 2) Normalize both sides and compare
    alt = normalize_for_index(key)
    matches = [i for i, name in enumerate(labels) if normalize_for_index(name) == alt]
    if matches:
        return matches

    # 3) Strip caret markers and compare
    target = strip_caret_marks(key)
    matches = [i for i, name in enumerate(labels) if strip_caret_marks(name) == target]
    return matches


def resolve_col_index(col_label: str, col_headers: List[str]) -> Optional[int]:
    label = str(col_label).strip()
    # exact match first
    for idx, name in enumerate(col_headers):
        if label == str(name).strip():
            return idx
    # contains match fallback
    lowered = label.lower()
    for idx, name in enumerate(col_headers):
        if lowered in str(name).lower():
            return idx
    return None


def safe_float(value: Any) -> Optional[float]:
    try:
        s = str(value).replace(',', '').replace('−', '-').replace('–', '-')
        s = s.replace('%', '').strip()
        # handle dashes like '–' or '—' or '–'
        if s in {'', '-', '–', '—', '–'}:
            return None
        return float(s)
    except Exception:
        return None


def extract_numbers_from_text(text: str) -> List[float]:
    import re
    nums: List[float] = []
    for m in re.finditer(r"[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?", text):
        v = safe_float(m.group(0))
        if v is not None:
            nums.append(v)
    return nums


def find_subspan(text: str, snippet: str) -> Optional[Tuple[int, int]]:
    try:
        start = text.index(snippet)
        end = start + len(snippet)
        return start, end
    except ValueError:
        return None 


def _stable_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(obj)


def generate_short_hash(content: str, length: int = 10) -> str:
    h = hashlib.sha256(content.encode('utf-8')).hexdigest()
    return h[: max(4, min(length, len(h)))]


def generate_qa_id(qa: Dict[str, Any], length: int = 10) -> str:
    core = {
        'table_id': qa.get('table_id'),
        'q_type': qa.get('q_type'),
        'question': qa.get('question'),
        'answer_text': qa.get('answer_text'),
        'arith_type': qa.get('arith_type'),
        # evidence contributes but can be large; include its hash only
        'evidence_hash': hashlib.sha256(_stable_json(qa.get('evidence')).encode('utf-8')).hexdigest()[:16]
    }
    return generate_short_hash(_stable_json(core), length=length)