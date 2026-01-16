import json
import logging
import sqlite3
from glob import glob
from pathlib import Path
from typing import Any, Dict, List
import sys

# Ensure project root is importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Always use absolute imports after adjusting sys.path
from QA_generation_pipeline.planner_agent import PlannerAgent
from QA_generation_pipeline.lookup_generator import LookupQAGenerator
from QA_generation_pipeline.numerical_generator import NumericalQAGenerator
from QA_generation_pipeline.insight_generator import InsightQAGenerator
from QA_generation_pipeline.verifier import QAVerifier
from QA_generation_pipeline.utils import generate_qa_id


def _row_to_pack(row: tuple) -> Dict[str, Any]:
    (
        table_id,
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
    return {
        'table_id': table_id,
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


def _process_pack(pack: Dict[str, Any], planner: PlannerAgent) -> Dict[str, Any]:
    # Skip if no paragraphs at all
    if not pack.get('paragraphs'):
        return {}

    plan_out = planner.plan(pack, relevance_threshold=0.5)
    plan = plan_out.get('plan') or {}

    # Use filtered paragraphs if present
    filtered_meta = plan_out.get('filtered_paragraphs')
    if filtered_meta is not None:
        keep_ids = {p.get('para_id') for p in filtered_meta if p.get('para_id')}
        pack_for_gen = dict(pack)
        pack_for_gen['paragraphs'] = [p for p in (pack.get('paragraphs') or []) if p.get('para_id') in keep_ids]
        paragraph_ids = [pid for pid in keep_ids if pid is not None]
        if not pack_for_gen['paragraphs']:
            return {}
    else:
        pack_for_gen = pack
        paragraph_ids = [p.get('para_id') for p in (pack.get('paragraphs') or []) if p.get('para_id')]

    plan_body = plan
    family_counts = plan_body.get('family_counts', {})
    lookup_items = plan_body.get('lookup_items', []) or []
    numerical_items = plan_body.get('numerical_items', []) or []

    # Derive lookup subtype counts; fallback to cap
    n_lookup_table = sum(1 for it in lookup_items if it.get('q_type') == 'lookup_table')
    n_lookup_text = sum(1 for it in lookup_items if it.get('q_type') == 'lookup_text')
    if n_lookup_table + n_lookup_text == 0:
        cap = int(family_counts.get('lookup', 0) or 0)
        n_lookup_table = cap
        n_lookup_text = 0

    # Derive numerical subtype counts by arith_type; fallback to minmax/diff
    numerical_counts: Dict[str, int] = {}
    for it in numerical_items:
        at = it.get('arith_type') or it.get('q_type')
        if not at:
            continue
        numerical_counts[at] = numerical_counts.get(at, 0) + 1
    if sum(numerical_counts.values()) == 0:
        cap = int(family_counts.get('numerical', 0) or 0)
        if cap > 0:
            numerical_counts['minmax'] = 1
            if cap > 1:
                numerical_counts['diff'] = cap - 1

    # Generators
    lookup_gen = LookupQAGenerator(language='english')
    numerical_gen = NumericalQAGenerator(language='english')
    insight_gen = InsightQAGenerator(language='english')

    lookup_qas = lookup_gen.generate(pack_for_gen, n_lookup_table, n_lookup_text, plan_body)
    numerical_qas = numerical_gen.generate(pack_for_gen, numerical_counts, plan_body)
    insight_qas = insight_gen.generate(pack_for_gen, plan_body)
    # Ensure insight items are labeled with q_type='insight'
    for iq in insight_qas:
        if isinstance(iq, dict) and 'q_type' not in iq:
            iq['q_type'] = 'insight'

    all_qas: List[Dict[str, Any]] = []
    for qa in lookup_qas + numerical_qas + insight_qas:
        qa['table_id'] = pack_for_gen.get('table_id')
        qa['qa_id'] = generate_qa_id(qa)
        ordered = {'qa_id': qa['qa_id']}
        # Place q_type immediately after qa_id when present
        if 'q_type' in qa:
            ordered['q_type'] = qa['q_type']
        for k, v in qa.items():
            if k in ('qa_id', 'q_type'):
                continue
            ordered[k] = v
        all_qas.append(ordered)

    # Verify
    verifier = QAVerifier()
    verification = verifier.verify(pack_for_gen, all_qas)
    qas_with_flags = verification.get('qas', all_qas)

    # One-round repair/regenerate loop for all QAs (lookup, arithmatic, insight)
    repaired_records: List[Dict[str, Any]] = []
    if qas_with_flags:
        final_qas: List[Dict[str, Any]] = []
        for qa in qas_with_flags:
            if qa.get('verified'):
                final_qas.append(qa)
                continue
            action = qa.get('verification_action') or 'repair'
            advice = qa.get('verification_advice') or ''
            # Try repair/regenerate based on type
            qtype = qa.get('q_type')
            if qtype == 'insight':
                new_items = insight_gen.repair(pack_for_gen, qa, advice, mode=('regenerate' if action == 'regenerate' else 'repair'))
            elif qtype in ('lookup_table', 'lookup_text'):
                new_items = lookup_gen.repair(pack_for_gen, qa, advice, mode=('regenerate' if action == 'regenerate' else 'repair'))
            elif qtype == 'arithmatic':
                new_items = numerical_gen.repair(pack_for_gen, qa, advice, mode=('regenerate' if action == 'regenerate' else 'repair'))
            else:
                new_items = []
            # Verify the attempted fix
            fixed_qas: List[Dict[str, Any]] = []
            for item in new_items:
                if isinstance(item, dict):
                    if qtype == 'insight' and 'q_type' not in item:
                        item['q_type'] = 'insight'
                    item['table_id'] = pack_for_gen.get('table_id')
                    item['qa_id'] = generate_qa_id(item)
                    ordered = {'qa_id': item['qa_id'], 'q_type': item.get('q_type', qtype)}
                    for k, v in item.items():
                        if k in ('qa_id', 'q_type'):
                            continue
                        ordered[k] = v
                    fixed_qas.append(ordered)
            if fixed_qas:
                fix_ver = verifier.verify(pack_for_gen, fixed_qas)
                fixed_with_flags = fix_ver.get('qas', fixed_qas)
                # choose the first verified, else take first unverified attempt
                chosen = next((x for x in fixed_with_flags if x.get('verified')), fixed_with_flags[0]) if fixed_with_flags else qa
            else:
                chosen = qa
            repaired_records.append({
                'table_id': pack_for_gen.get('table_id'),
                'qa_id': qa.get('qa_id'),
                'q_type': qtype,
                'action': action,
                'advice': advice,
                'before': qa,
                'after': chosen
            })
            final_qas.append(chosen)
        qas_with_flags = final_qas
    # If all QAs are unverified, log useful diagnostics and pause for inspection
    if qas_with_flags and all((not q.get('verified')) for q in qas_with_flags):
        logging.error('All QAs unverified for table_id=%s', pack_for_gen.get('table_id'))
        logging.error('Headers: %s', pack_for_gen.get('merged_headers') or pack_for_gen.get('headers'))
        logging.error('Rows preview: %s', (pack_for_gen.get('rows') or [])[:10])
        logging.error('Paragraph ids used: %s', [p.get('para_id') for p in (pack_for_gen.get('paragraphs') or [])])
        logging.error('Verifier raw response (truncated): %s', str(verification.get('raw_response', ''))[:1000])
        try:
            input('Paused due to all-unverified QAs. Press Enter to continue...')
        except Exception:
            pass

    return {
        'table_id': pack_for_gen.get('table_id'),
        'paragraph_ids': paragraph_ids,
        'qas': qas_with_flags,
        'repairs': repaired_records
    }


def run_pipeline(db_glob: str = 'data/annualreport_processed/packs_db/management/*.db', table_name: str = 'context_packs') -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('pipeline')

    db_paths = sorted(Path(p) for p in glob(db_glob))
    if not db_paths:
        logger.info(f'No DB files matched glob: {db_glob}')
        return

    planner = PlannerAgent(language='english')

    for db_path in db_paths:
        logger.info(f'Processing DB: {db_path}')
        results: List[Dict[str, Any]] = []
        repairs_all: List[Dict[str, Any]] = []
        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            cur.execute(
                f"SELECT table_id, doc_id, year, page, bucket, section_name, title, headers, merged_headers, rows, stub_col, paragraphs FROM {table_name}"
            )
            rows = cur.fetchall()
            for row in rows:
                pack = _row_to_pack(row)
                item = _process_pack(pack, planner)
                if item:
                    results.append({k: v for k, v in item.items() if k != 'repairs'})
                    for r in item.get('repairs', []) or []:
                        repairs_all.append(r)
        finally:
            conn.close()

        # Save one JSON per DB (same directory)
        out_path = db_path.with_suffix('.json')
        with out_path.open('w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f'Wrote {len(results)} table entries to {out_path}')
        # Save repairs alongside with summary at the beginning
        repairs_path = db_path.with_suffix('.repairs.json')
        # Build summary: count items where before.verified == False and after.verified == True per q_type
        summary_counts: Dict[str, int] = {}
        total_fixed = 0
        for r in repairs_all:
            qtype = r.get('q_type') or 'unknown'
            before_v = bool((r.get('before') or {}).get('verified'))
            after_v = bool((r.get('after') or {}).get('verified'))
            if (not before_v) and after_v:
                summary_counts[qtype] = summary_counts.get(qtype, 0) + 1
                total_fixed += 1
        summary = {
            'fixed_by_type': summary_counts,
            'total_fixed': total_fixed,
            'total_attempted_repairs': len(repairs_all)
        }
        with repairs_path.open('w', encoding='utf-8') as f:
            json.dump({'summary': summary, 'repairs': repairs_all}, f, indent=2, ensure_ascii=False)
        logger.info(f"Wrote {len(repairs_all)} repaired QA records to {repairs_path} (fixed={total_fixed})")


def main():
    # Default run over divisions bucket DBs
    run_pipeline()


if __name__ == '__main__':
    main()


