import logging
from typing import Any, Dict, List

from myframework.agent import Agent
from myframework.models.openai import OpenAIChat
from myframework.models.openai.config import OpenAIConfig
from .prompts import NUMERICAL_INSTRUCTIONS, numerical_prompt, numerical_repair_prompt

from .utils import extract_json_from_response, flatten_headers

logger = logging.getLogger(__name__)


class NumericalQAGenerator:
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
            temperature=0.2,
        )
        instructions = NUMERICAL_INSTRUCTIONS
        return Agent(model=model, instructions=instructions, markdown=False)

    def generate(self, pack: Dict[str, Any], counts: Dict[str, int], plan: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        headers = flatten_headers(pack.get('headers') or [], pack.get('merged_headers'))
        rows = pack.get('rows') or []
        table_id = pack.get('table_id')
        # Accept broader set of arithmetic types; include any keys present in counts
        planned = {k: int(v or 0) for k, v in counts.items()}

        numerical_plans = []
        if plan:
            for it in (plan.get('numerical_items') or []):
                # Each item may have {'arith_type': '<type>', 'desc': '...'} from planner
                if isinstance(it, dict) and ('arith_type' in it or 'q_type' in it):
                    numerical_plans.append({'arith_type': it.get('arith_type') or it.get('q_type'), 'desc': it.get('desc', '')})

        prompt = numerical_prompt(table_id, headers, rows, planned, numerical_plans)

        sysmsg = 'Create numerical QAs as specified. Return JSON array only.'

        response = self.agent.get_response(f"{sysmsg}\n\n{prompt}")
        data = extract_json_from_response(response)
        return data if isinstance(data, list) else [] 

    def repair(self, pack: Dict[str, Any], original_qa: Dict[str, Any], advice: str, mode: str = 'repair') -> List[Dict[str, Any]]:
        headers = flatten_headers(pack.get('headers') or [], pack.get('merged_headers'))
        rows = pack.get('rows') or []
        table_id = pack.get('table_id')
        prompt = numerical_repair_prompt(table_id, headers, rows, original_qa, advice, mode=mode)
        sysmsg = 'Repair or regenerate ONE arithmetic QA. Return a single-element JSON array.'
        response = self.agent.get_response(f"{sysmsg}\n\n{prompt}")
        data = extract_json_from_response(response)
        return data if isinstance(data, list) else []