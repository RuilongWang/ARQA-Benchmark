import logging
from typing import Any, Dict, List

from myframework.agent import Agent
from myframework.models.openai import OpenAIChat
from myframework.models.openai.config import OpenAIConfig
from .prompts import LOOKUP_INSTRUCTIONS, lookup_prompt, lookup_repair_prompt

from .utils import extract_json_from_response, flatten_headers, build_row_index

logger = logging.getLogger(__name__)


class LookupQAGenerator:
    def __init__(self, language: str = 'english'):
        self.language = 'english'
        self.config = OpenAIConfig.from_ini()
        self.agent = self._create_agent()

    def _create_agent(self) -> Agent:
        model = OpenAIChat(
            id='gpt-4o-mini',
            client_id=self.config.client_id,
            client_secret=self.config.client_secret,
            llm_api_client_id=self.config.llm_api_client_id,
            api_base=self.config.api_base,
            temperature=0.2,
        )
        instructions = LOOKUP_INSTRUCTIONS
        return Agent(model=model, instructions=instructions, markdown=False)

    def generate(self, pack: Dict[str, Any], count_table: int, count_text: int, plan: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        qas: List[Dict[str, Any]] = []
        headers = flatten_headers(pack.get('headers') or [], pack.get('merged_headers'))
        rows = pack.get('rows') or []
        stub_col = pack.get('stub_col')
        table_id = pack.get('table_id')
        row_index = build_row_index(rows, stub_col)
        paras = pack.get('paragraphs') or []

        # Build prompt
        table_context = {
            'table_id': table_id,
            'headers': headers,
            'rows_preview': rows[: min(10, len(rows))],
            'stub_col_preview': stub_col[: min(10, len(stub_col) if stub_col else 0)] if stub_col else None,
        }
        para_context = [
            {
                'para_id': p.get('para_id'),
                'text': p.get('text', ''),
            }
            for p in paras
        ]

        lookup_plans = []
        if plan:
            for it in (plan.get('lookup_items') or []):
                if isinstance(it, dict) and 'desc' in it:
                    lookup_plans.append(it)
        prompt = lookup_prompt(table_context, para_context, table_id, count_table, count_text, lookup_plans)
        response = self.agent.get_response(prompt)
        data = extract_json_from_response(response)
        if not isinstance(data, list):
            return qas
        # Minimal structural validation; leave deep validation to verifier
        for item in data:
            if not isinstance(item, dict):
                continue
            qt = item.get('q_type')
            if qt not in {'lookup_table', 'lookup_text'}:
                continue
            if qt == 'lookup_table':
                ev = item.get('evidence') or {}
                if ev.get('table_id') != table_id:
                    continue
                # optional: sanity check the referenced cell exists
                row_label = ev.get('row')
                col_label = ev.get('col')
                if row_label is None or col_label is None:
                    continue
                # require value/unit fields and evidence.value
                value = item.get('value')
                unit = item.get('unit')
                ev_value = ev.get('value')
                if value is None or unit is None or ev_value is None:
                    continue
                # enforce answer_text composition: value + ' ' + unit (unit may be empty)
                expected_answer = f"{value}{' ' + unit if unit else ''}"
                if item.get('answer_text') != expected_answer:
                    continue
                # enforce equality between item.value and evidence.value
                if ev_value != value:
                    continue
            if qt == 'lookup_text':
                ev = item.get('evidence') or {}
                if 'para_id' not in ev or 'char_start' not in ev or 'char_end' not in ev:
                    continue
            qas.append(item)
        return qas 

    def repair(self, pack: Dict[str, Any], original_qa: Dict[str, Any], advice: str, mode: str = 'repair') -> List[Dict[str, Any]]:
        headers = flatten_headers(pack.get('headers') or [], pack.get('merged_headers'))
        rows = pack.get('rows') or []
        table_id = pack.get('table_id')
        paras = pack.get('paragraphs') or []
        para_context = [
            {
                'para_id': p.get('para_id'),
                'text': p.get('text', ''),
            }
            for p in paras
        ]
        prompt = lookup_repair_prompt(table_id, headers, rows, para_context, original_qa, advice, mode=mode)
        sysmsg = 'Repair or regenerate ONE lookup QA. Return a single-element JSON array.'
        response = self.agent.get_response(f"{sysmsg}\n\n{prompt}")
        data = extract_json_from_response(response)
        return data if isinstance(data, list) else []