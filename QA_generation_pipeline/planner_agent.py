import logging
from typing import Any, Dict, List, Tuple

from myframework.agent import Agent
from myframework.models.openai import OpenAIChat
from myframework.models.openai.config import OpenAIConfig

from .utils import extract_json_from_response
from .prompts import PLANNER_INSTRUCTIONS, planner_prompt

logger = logging.getLogger(__name__)


class PlannerAgent:
    def __init__(self, language: str = 'english'):
        # language kept for API compatibility, but only English prompts are used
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
            temperature=0.4,
        )
        instructions = PLANNER_INSTRUCTIONS
        return Agent(model=model, instructions=instructions, markdown=False)

    def _create_plan(self, pack: Dict[str, Any]) -> Dict[str, Any]:
        table_id = pack.get('table_id')
        section = pack.get('section_name') or pack.get('title')
        headers = pack.get('merged_headers') or pack.get('headers') or []
        rows = pack.get('rows') or []
        paras_text = [p.get('text', '') for p in pack.get('paragraphs') or []]

        limits = {'lookup': 3, 'numerical': 2, 'insight': 2}

        prompt = planner_prompt(table_id, section, headers, rows, paras_text)
        response = self.agent.get_response(prompt)
        plan = extract_json_from_response(response) or {}

        # Normalize counts to caps and clip item arrays
        family_counts = plan.get('family_counts') or {}
        lookup_n = int(max(0, min(3, family_counts.get('lookup', 0))))
        numerical_n = int(max(0, min(2, family_counts.get('numerical', 0))))
        insight_n = int(max(0, min(2, family_counts.get('insight', 0))))

        plan['family_counts'] = {'lookup': lookup_n, 'numerical': numerical_n, 'insight': insight_n}

        plan['lookup_items'] = list((plan.get('lookup_items') or []))[:lookup_n]
        plan['numerical_items'] = list((plan.get('numerical_items') or []))[:numerical_n]
        # Insight items from planner are description-only; clip to cap
        plan['insight_items'] = list((plan.get('insight_items') or []))[:insight_n]



        return plan

    def plan(self, pack: Dict[str, Any], relevance_threshold: float = 0.5) -> Dict[str, Any]:
        # If pack has relevance_score on paragraphs, filter by threshold; otherwise, use all
        paragraphs = pack.get('paragraphs') or []
        has_scores = any('relevance_score' in p for p in paragraphs)
        filtered_paragraphs: List[Dict[str, Any]] = []
        if has_scores:
            for p in paragraphs:
                score = p.get('relevance_score')
                try:
                    score_val = float(score)
                except Exception:
                    score_val = None
                if score_val is not None and score_val >= relevance_threshold:
                    filtered_paragraphs.append(p)
        else:
            filtered_paragraphs = paragraphs

        # Use a shallow copy of pack with filtered paragraphs for planning
        pack_for_plan = dict(pack)
        pack_for_plan['paragraphs'] = filtered_paragraphs

        plan = self._create_plan(pack_for_plan)

        return {
            'table_id': pack.get('table_id'),
            'filtered_paragraphs': [
                {'para_id': p.get('para_id'), 'relevance_score': p.get('relevance_score'), 'relevance_reason': p.get('relevance_reason')}
                for p in filtered_paragraphs
            ] if has_scores else None,
            'plan': plan,
        } 