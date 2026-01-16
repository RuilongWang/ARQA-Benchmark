import json
from typing import Any, Dict, List
from myframework.agent import Agent
from myframework.models.openai import OpenAIChat
from myframework.models.openai.config import OpenAIConfig
from .utils import extract_json_from_response

class QAVerifier:
    def __init__(self, temperature: float = 0):
        self.config = OpenAIConfig.from_ini()
        self.agent = self._create_agent(temperature)

    def _create_agent(self, temperature: float) -> Agent:
        model = OpenAIChat(
            id='gpt-4o',
            client_id=self.config.client_id,
            client_secret=self.config.client_secret,
            llm_api_client_id=self.config.llm_api_client_id,
            api_base=self.config.api_base,
            temperature=temperature,
        )
        instructions = [
            'You are a strict QA verifier for annual-report QAs using table and paragraph context.',
            'Verify four families: lookup_table (cell match), lookup_text (substring span match), arithmatic (recompute from evidence), insight (fusion: must include both table and text claims).',
            "Convention: In prose like 'sales revenue €40,083 (40,530) million', the parenthesis denotes prior-year.",
            'Output JSON array only; for each input QA return {qa_id, verified: true|false, reason: string, action: "repair"|"regenerate"|"none", advice: string}.'
        ]
        return Agent(model=model, instructions=instructions, markdown=False)

    def verify(self, pack: Dict[str, Any], qas: List[Dict[str, Any]]) -> Dict[str, Any]:
        headers = pack.get('merged_headers') or pack.get('headers') or []
        rows = pack.get('rows') or []
        table_id = pack.get('table_id')
        paras = pack.get('paragraphs') or []
        para_context = [
            {'para_id': p.get('para_id'), 'text': p.get('text', '')}
            for p in paras
        ]

        payload = {
            'table': {'table_id': table_id, 'headers': headers, 'rows': rows},
            'paragraphs': para_context,
            'qas': qas,
            'schema': {
                'qa_fields': ['qa_id','q_type','question','answer_text','evidence'],
                'arithmatic': {
                    'required': ['arith_type','program','evidence'],
                    'notes': [
                        "For read steps, program.value must equal the exact cell string; for computed steps, include result.",
                        "Evidence cells must include exact cell values if provided by the generator."
                    ]
                },
                'insight': {
                    'required': ['gold_answer'],
                    'notes': [
                        "gold_answer.claim_object must include at least one TABLE claim and at least one TEXT claim.",
                        "TABLE claims: evidence.table_cells must be non-empty and reference valid row/col labels.",
                        "TEXT claims: evidence.text_spans must include substring with cue words and valid para_id/char_start/char_end/text.",
                    ]
                }
            }
        }

        prompt = json.dumps(payload, ensure_ascii=False)
        response = self.agent.get_response(prompt)
        verdicts = extract_json_from_response(response) or []
        if not isinstance(verdicts, list):
            verdicts = []

        verdict_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(verdicts, list):
            for v in verdicts:
                if isinstance(v, dict) and 'qa_id' in v:
                    verdict_map[v['qa_id']] = v

        # Attach verification flags to each QA (default false when missing)
        updated_qas: List[Dict[str, Any]] = []
        report_items: List[Dict[str, Any]] = []
        for qa in qas:
            qa_id = qa.get('qa_id') or ''
            v = verdict_map.get(qa_id, {})
            verified = bool(v.get('verified'))
            reason = v.get('reason') or ('ok' if verified else 'unverified')
            action = v.get('action') or ('none' if verified else 'repair')
            advice = v.get('advice') or ''
            qa_with_flag = {'qa_id': qa_id}
            for k, val in qa.items():
                if k == 'qa_id':
                    continue
                qa_with_flag[k] = val
            qa_with_flag['verified'] = verified
            if not verified:
                qa_with_flag['verification_reason'] = reason
                qa_with_flag['verification_action'] = action
                if advice:
                    qa_with_flag['verification_advice'] = advice
            updated_qas.append(qa_with_flag)
            report_items.append({'qa_id': qa_id, 'status': 'accepted' if verified else 'rejected', 'reason': reason})

        accepted = [q for q in updated_qas if q.get('verified')]
        return {'report': report_items, 'accepted_qas': accepted, 'qas': updated_qas, 'raw_response': response}