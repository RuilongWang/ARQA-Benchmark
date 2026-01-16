import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set
import sqlite3

from myframework.agent import Agent
from myframework.models.openai import OpenAIChat
from myframework.models.openai.config import OpenAIConfig

from .utils import read_jsonl, write_jsonl, extract_json_from_response


class RelevanceScorer:
    def __init__(self, language: str = 'english'):
        self.language = 'english'
        self.config = OpenAIConfig.from_ini()
        self.agent = self._create_agent()

    def _create_agent(self) -> Agent:
        model = OpenAIChat(
            id='gpt-4o',
            client_id=self.config.client_id,
            client_secret=self.config.client_secret,
            llm_api_client_id=self.config.llm_api_client_id,
            api_base=self.config.api_base,
        )
        instructions = [
            'You score paragraph relevance to tables (0.0–1.0).',
            'Return JSON array with para_id, relevance_score, reason.'
        ]
        return Agent(model=model, instructions=instructions, markdown=False)

    def score_paragraphs(self, table_id: str, table_headers: List[Any], table_rows: List[Any], table_stub: List[Any], paragraphs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        para_preview = [
            {"para_id": p.get('para_id'), "text": p.get('text', '')[:600]} for p in paragraphs
        ]
        if self.language == 'german':
            prompt = {
                'task': 'relevance_scoring',
                'table_id': table_id,
                'headers_preview': table_headers,
                'rows_preview': table_rows[:10],
                'stub_col_preview': (table_stub[:10] if table_stub else []),
                'paragraphs': para_preview,
                'relevance_definition': 'Relevanz bedeutet, dass der Absatz thematisch zum Inhalt/Titel der Tabelle passt; es ist NICHT erforderlich, dass er konkrete Zahlen aus der Tabelle erwähnt.',
                'output_schema': 'list of {para_id, relevance_score in [0,1], reason}'
            }
        else:
            prompt = {
                'task': 'relevance_scoring',
                'table_id': table_id,
                'headers_preview': table_headers,
                'rows_preview': table_rows[:10],
                'stub_col_preview': (table_stub if table_stub else []),
                'paragraphs': para_preview,
                'relevance_definition': 'Relevance means the paragraph matches the topic/scope of the table; it does NOT need to repeat specific numbers from the table.',
                'output_schema': 'list of {para_id, relevance_score in [0,1], reason}'
            }
        response = self.agent.get_response(str(prompt))
        data = extract_json_from_response(response)
        results: List[Dict[str, Any]] = []
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                pid = item.get('para_id')
                score = item.get('relevance_score')
                if pid is None or score is None:
                    continue
                try:
                    score = float(score)
                except Exception:
                    continue
                results.append({'para_id': pid, 'relevance_score': max(0.0, min(1.0, score)), 'reason': item.get('reason', '')})
        return results


def build_context_packs(tables_path: str, paragraphs_path: str, score_relevance: bool = False, relevance_threshold: float = 0.5, language: str = 'english') -> List[Dict[str, Any]]:
    tables = read_jsonl(tables_path)
    paragraphs = read_jsonl(paragraphs_path)

    packs: List[Dict[str, Any]] = []
    scorer = RelevanceScorer(language=language) if score_relevance else None

    # Helper to normalize page to int when possible
    def to_int_page(v: Any) -> int:
        try:
            return int(v)
        except Exception:
            return -10_000_000  # sentinel far away

    for t in tables:
        table_id = t.get('table_id') or t.get('id')
        if not table_id:
            continue
        section_name = t.get('section_name') or t.get('title')
        page = to_int_page(t.get('page'))

        # Collect candidate paragraphs: same section_name OR within page-1..page+1
        candidates: List[Dict[str, Any]] = []
        seen_para_ids: Set[str] = set()
        for p in paragraphs:
            p_section = p.get('section_name')
            p_page = to_int_page(p.get('page'))
            same_section = (section_name is not None and p_section == section_name)
            near_page = (p_page >= page - 1 and p_page <= page + 1) if page > -1_000_000 else False
            if same_section or near_page:
                pid = p.get('para_id')
                if pid and pid in seen_para_ids:
                    continue
                if pid:
                    seen_para_ids.add(pid)
                candidates.append(p)

        # Score relevance if requested and filter
        if scorer:
            headers = t.get('merged_headers') or t.get('headers') or []
            rows = t.get('rows') or []
            stub = t.get('stub_col') or []
            scores = scorer.score_paragraphs(table_id, headers, rows, stub, candidates)
            score_by_id = {s['para_id']: s for s in scores}
            filtered_candidates = [
                p for p in candidates 
                if score_by_id.get(p.get('para_id'), {}).get('relevance_score', 0) >= relevance_threshold
            ]
        else:
            filtered_candidates = candidates
            score_by_id = {}

        # Light digest for each candidate paragraph
        para_digests: List[Dict[str, Any]] = []
        for p in filtered_candidates:
            digest = {
                'para_id': p.get('para_id'),
                'page': p.get('page'),
                'section_name': p.get('section_name'),
                'section_level': p.get('section_level'),
                'text': p.get('text', ''),
            }
            # Add relevance score if available
            if p.get('para_id') in score_by_id:
                digest['relevance_score'] = score_by_id[p.get('para_id')]['relevance_score']
                digest['relevance_reason'] = score_by_id[p.get('para_id')]['reason']
            para_digests.append(digest)

        pack = {
            'table_id': table_id,
            'doc_id': t.get('doc_id'),
            'year': t.get('year'),
            'page': t.get('page'),
            'bucket': t.get('bucket'),
            'section_name': section_name,
            'title': t.get('title'),
            'headers': t.get('headers') or [],
            'merged_headers': t.get('merged_headers'),
            'rows': t.get('rows') or [],
            'stub_col': t.get('stub_col'),
            'paragraphs': para_digests,
        }
        packs.append(pack)

    return packs


def save_packs_to_sqlite(packs: List[Dict[str, Any]], db_path: str, table_name: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        # Create table if not exists
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                table_id TEXT PRIMARY KEY,
                doc_id TEXT,
                year INTEGER,
                page INTEGER,
                bucket TEXT,
                section_name TEXT,
                title TEXT,
                headers TEXT,
                merged_headers TEXT,
                rows TEXT,
                stub_col TEXT,
                paragraphs TEXT
            )
        """)
        # Upsert packs
        sql = f"""
            INSERT INTO {table_name} (
                table_id, doc_id, year, page, bucket, section_name, title,
                headers, merged_headers, rows, stub_col, paragraphs
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(table_id) DO UPDATE SET
                doc_id=excluded.doc_id,
                year=excluded.year,
                page=excluded.page,
                bucket=excluded.bucket,
                section_name=excluded.section_name,
                title=excluded.title,
                headers=excluded.headers,
                merged_headers=excluded.merged_headers,
                rows=excluded.rows,
                stub_col=excluded.stub_col,
                paragraphs=excluded.paragraphs
        """
        for p in packs:
            cur.execute(
                sql,
                (
                    p.get('table_id'),
                    p.get('doc_id'),
                    p.get('year'),
                    p.get('page'),
                    p.get('bucket'),
                    p.get('section_name'),
                    p.get('title'),
                    json.dumps(p.get('headers')),  # store as JSON text
                    json.dumps(p.get('merged_headers')),
                    json.dumps(p.get('rows')),
                    json.dumps(p.get('stub_col')),
                    json.dumps(p.get('paragraphs')),
                ),
            )
        conn.commit()
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description='Pick table contexts with linked paragraphs')
    parser.add_argument('--tables', default="data/annualreport_processed/2024/linked_tables.jsonl", required=True, help='Path to linked_tables.jsonl')
    parser.add_argument('--paragraphs', default="data/annualreport_processed/2024/linked_paragraphs.jsonl", required=True, help='Path to linked_paragraphs.jsonl')
    parser.add_argument('--output', help='Optional path to write packs jsonl')
    parser.add_argument('--db_path', default="tmp/QA_generation_pipeline/2024/context_packs.db", required=True, help='Path to SQLite .db file to store context packs')
    parser.add_argument('--table_name', default='context_packs', help='SQLite table name (default: context_packs)')
    parser.add_argument('--score_relevance', action='store_true', help='Score paragraph relevance and filter')
    parser.add_argument('--relevance_threshold', type=float, default=0.5, help='Relevance score threshold (default: 0.5)')
    parser.add_argument('--language', choices=['english', 'german'], default='english', help='Language for relevance scoring')
    args = parser.parse_args()

    packs = build_context_packs(args.tables, args.paragraphs, score_relevance=args.score_relevance, relevance_threshold=args.relevance_threshold, language=args.language)

    # Save to SQLite .db
    save_packs_to_sqlite(packs, args.db_path, args.table_name)

    # Optionally also write JSONL
    if args.output:
        write_jsonl(args.output, packs)


if __name__ == '__main__':
    main()
