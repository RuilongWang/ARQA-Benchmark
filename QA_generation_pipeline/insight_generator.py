import logging
from typing import Any, Dict, List

from myframework.agent import Agent
from myframework.models.openai import OpenAIChat
from myframework.models.openai.config import OpenAIConfig
from .prompts import INSIGHT_INSTRUCTIONS, insight_prompt, insight_repair_prompt

from .utils import extract_json_from_response, flatten_headers

logger = logging.getLogger(__name__)


class InsightQAGenerator:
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
            temperature=0.5,
        )
        instructions = INSIGHT_INSTRUCTIONS
        return Agent(model=model, instructions=instructions, markdown=False)

    def generate(self, pack: Dict[str, Any], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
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

        # Extract insight descriptions and planned count from planner
        insight_descriptions = plan.get('insight_items', []) or []
        # If planner items contain dicts with 'desc', normalize to a list of strings
        normalized_desc: List[str] = []
        for it in insight_descriptions:
            if isinstance(it, dict) and 'desc' in it:
                normalized_desc.append(str(it['desc']))
            elif isinstance(it, str):
                normalized_desc.append(it)
        planned_count = int(plan.get('family_counts', {}).get('insight', len(normalized_desc)))

        prompt = insight_prompt(table_id, headers, rows, para_context, normalized_desc, planned_count)

        sysmsg = 'Create insights per schema. Reply with JSON array only.'

        response = self.agent.get_response(f"{sysmsg}\n\n{prompt}")
        data = extract_json_from_response(response)
        return data if isinstance(data, list) else [] 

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
        prompt = insight_repair_prompt(table_id, headers, rows, para_context, original_qa, advice, mode=mode)
        sysmsg = 'Repair or regenerate ONE insight QA following the advice. Return a single-element JSON array.'
        response = self.agent.get_response(f"{sysmsg}\n\n{prompt}")
        data = extract_json_from_response(response)
        if isinstance(data, list):
            return data
        return []