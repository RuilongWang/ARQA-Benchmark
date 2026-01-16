
LOOKUP_INSTRUCTIONS = [
    "Generate lookup QAs strictly from the provided table and paragraphs. Never infer, summarize, or calculate.",
    "Reply with a JSON array ONLY. No prose, no Markdown.",
    "Each QA object must have exactly these fields: q_type ∈ {lookup_table, lookup_text}, question, answer_text, value, value_canonical(only lookup_table), unit(only lookup_table), evidence.",
    "For lookup_table: value must equal the EXACT string in the target table cell (preserve spaces, punctuation, signs, footnote markers).",
    "For lookup_table: value_canonical is the numeric parse of value (strip thousands separators, %, unicode minus). If value is non-numeric, set value_canonical to null.",
    "For lookup_table: unit must be copied from the context table headers (column unit or overall unit). If none, use ''.",
    "For lookup_table: answer_text must be value + ' ' + unit (unit may be empty).",
    "For lookup_table: include evidence {table_id,row,col,value} where evidence.value equals the exact cell string as printed.",
    "For lookup_text: answer_text must equal an EXACT substring of the paragraph text (preserve quotes, punctuation, hyphens, unicode).",
    "For lookup_text: char_start and char_end must be exact 0-based offsets for evidence.text in the paragraph. Derive by locating the first exact occurrence of evidence.text, not by guessing.",
    "Never round or reformat numbers: use the exact cell/substring string as-is.",
    "Avoid duplicates: no two QAs may ask for the same KPI/entity/period. Prefer the shortest answer that fully resolves the question.",
    "If you cannot find enough valid items, return fewer. Do NOT fabricate content.",
    "Convention note: In annual report prose like 'sales revenue €40,083 (40,530) million', the number in parentheses denotes the prior-year value."
]

def lookup_prompt(table_context: dict, para_context: list, table_id: str, count_table: int, count_text: int, lookup_plans: list = None) -> str:
        return f"""
Create lookup QAs strictly from the given context. Do NOT calculate or paraphrase.

Produce up to {count_table} items of type "lookup_table" (answers from a single table cell) and up to {count_text} items of type "lookup_text" (answers from a single paragraph substring).

Writing rules:
- Questions must identify the KPI/entity/period precisely so the answer is unique (e.g., include year/half/brand/region as needed).
- Keep questions concise (≤ 22 words).
- For units, You can get the unit from the header of the table. e.g., 'ppt', '%', '€ million', 'Thousand vehicles'. If unitless, set unit to ''.
- Do not generate two QAs that target the same KPI/entity/period.

Evidence format (must match q_type):
- lookup_table → evidence: {{"table_id":"{table_id}", "row":"<row_label>", "col":"<header_label>", "value":"<exact_cell_string>"}}
  - Use the visible row label and the exact column header text from the table. value must be the exact printed cell string.
- lookup_text → evidence: {{"para_id":"<para_id>", "char_start":<int>, "char_end":<int>, "text":"<exact_substring>"}}
  - Use the provided para_id values exactly as given below. char_start/end are exact 0-based offsets into that paragraph’s text; derive them by locating the exact occurrence of "text".
  - The "text" field must match the substring at [char_start:char_end] exactly.

 Return ONLY a JSON array of QA objects with fields:
- q_type: "lookup_table" | "lookup_text"
- question: string
- answer_text: string (for lookup_table: value + ' ' + unit)
- value: exact table cell string (for lookup_table) or exact substring (for lookup_text)
- value_canonical: number|null (numeric parse of value; null if non-numeric)
- unit: exact unit string from headers (column-specific or overall; '' if none)
- evidence: object (as specified above)

If requested items are provided below, prefer realizing them in order (one QA per item when feasible):
Requested items:
{lookup_plans}

If fewer valid items exist than the requested maxima, return fewer. Never invent content.

Table context:
{table_context}
Check the header of the table to see the reasonable unit of the answer.

Paragraphs (original ids included; use these ids verbatim):
{para_context}
"""

##########################################################################################################################

NUMERICAL_INSTRUCTIONS = [
  "You generate meaningful numerical QAs using ONLY values from the provided table for a automotive company.",
  "q_type MUST be 'arithmetic'. Specify the specific operation in 'arith_type'.",
  "Allowed arith_type: {pct_change, share, sum_total, average, minmax, diff, count, ratio, rank_topk, pct_point_change, weighted_average, index_base, contribution_share, variance_to_target}.",
  "Return a JSON array ONLY (no prose/markdown). Each QA must be exactly reproducible from cited operands.",
  "Every item must include: q_type='arithmetic', arith_type, question, answer_text, answer_value (number), unit, program (steps), evidence (operands + headers).",
  "Use the exact operand cell strings with no rounding or reformatting; preserve separators and signs.",
  "For each operand read from a table cell, include the exact cell string in BOTH the program step (field 'value') and the evidence cell object (field 'value').",
  "Axis clarity: compare across entities for one period OR across periods for one entity/KPI; state the axis in the question.",
  "Formatting: use 'ppt' for percentage-point deltas; use '%' for percentages; keep display units in question/answer_text.",
  "Rounding: integers unless decimals in operands OR result is non-integer; for pct/ppt use 1 decimal.",
  "Skip invalid operands: '–', 'n/a', blanks, non-numeric; skip zero denominators; skip mixed units/scales you cannot normalize.",
  "No duplicates: don’t repeat the same KPI/entity/period with the same operation.",
  "If a requested op is infeasible, substitute with a close op (diff↔pct_change↔pct_point_change, share↔ratio, minmax↔rank_topk) but keep the total numerical count ≤ sum(request_counts.values()).",
  "If fewer valid items exist than requested, return fewer. Never fabricate.",
  "Convention note: Paragraph text may show parentheses as prior-year values (e.g., '€40,083 (40,530) million'), but numerical QAs must still use TABLE values only."
]


def numerical_prompt(table_id: str, headers: list, rows: list, planned: dict, numerical_plans: list = None) -> dict:
    return {
        "table_id": table_id,
        "table_headers": headers,                         # visible column headers (strings)
        "table_rows": rows, # row labels + cell strings
        "request_counts": planned,
        "requested_items": (numerical_plans or []),
        "rules": [
            "Use only operands visible in this table.",
            "Include ALL operand cells and any referenced header columns in 'evidence'.",
            "Every read step in 'program' MUST include the exact cell string as 'value'.",
            "Every evidence cell object MUST include 'value' equal to the exact cell string.",
            "For pct_change: (new - old) / abs(old) * 100.",
            "For pct_point_change: (new% - old%) in 'ppt'.",
            "For share: (part / total) * 100.",
            "For weighted_average: sum_i(w_i * x_i) / sum_i(w_i) (weights and values must share periods/units).",
            "For index_base: rebase a series to 100 at base period: value_t / value_base * 100.",
            "For contribution_share: Δsegment / ΣΔsegments * 100 using the same periods.",
            "For variance_to_target: actual - target (ensure both exist in table).",
            "For rank_topk: specify k and the axis in the question; include the ordered list in program.",
            "For count: count rows/columns meeting a simple numeric condition (e.g., > 0)."
        ],
        "schema": {
            "fields_per_item": ["q_type","arith_type","question","answer_text","answer_value","unit","program","evidence"],
            "q_type": "must be 'arithmetic'",
            "arith_type": "one of: minmax, diff, pct_change, share, sum_total, average, count, ratio, rank_topk, pct_point_change, weighted_average, index_base, contribution_share, variance_to_target",
            "answer_value": "numeric result for verification (e.g., -1.4, 58.3).",
            "unit": "check the header of the table to see the reasonable unit of the answer. e.g., 'ppt', '%', '€ million', 'Thousand vehicles', or '' if unitless.",
            "program": "list of steps; each step has op and referenced inputs/cells; for op='read' include 'value' with the exact cell string; for computed steps (sub, add, mul, div, min, max, avg, ratio, share, pct_change, pct_point_change, etc.) include 'result' with the numeric outcome at that step; variable names allowed.",
            "evidence": "list of operand citations + headers used. Cells use {'table_id':'"+table_id+"','row':'<row_label>','col':'<header_label>','value':'<cell_string>'}; headers-only use {'header_col':'<header_label>'}."
        },
        "validation": [
            "answer_text must match answer_value + unit formatting (e.g., '4960 thousand vehicles', '58.3%').",
            "All operands appearing in 'program' MUST be cited in 'evidence'.",
            "No duplicate KPI/entity/period with the same operation.",
            "Return a JSON array ONLY."
        ],
        "format_examples": [
            {
                "q_type": "arithmetic",
                "arith_type": "pct_point_change",
                "question": "By how many percentage points did the Group operating margin change from 2024 to H1 2025?",
                "answer_text": "-1.4 ppt",
                "answer_value": -1.4,
                "unit": "ppt",
                "program": [
                    {"op":"read","as":"m_2024","cell":{"table_id":table_id,"row":"Group","col":"2024"},"value":"7.7%"},
                    {"op":"read","as":"m_h1_2025","cell":{"table_id":table_id,"row":"Group","col":"H1 2025"},"value":"6.3%"},
                    {"op":"sub","inputs":["m_h1_2025","m_2024"],"as":"delta_ppt","result":-1.4}
                ],
                "evidence": [
                    {"table_id":table_id,"row":"Group","col":"2024","value":"7.7%"},
                    {"table_id":table_id,"row":"Group","col":"H1 2025","value":"6.3%"},
                    {"header_col":"2024"},
                    {"header_col":"H1 2025"}
                ]
            },
            {
                "q_type": "arithmetic",
                "arith_type": "contribution_share",
                "question": "What share of the Group’s 2024→2025 revenue increase came from Brand Group Core?",
                "answer_text": "42.7%",
                "answer_value": 42.7,
                "unit": "%",
                "program": [
                    {"op":"read","as":"core_2024","cell":{"table_id":table_id,"row":"Brand Group Core","col":"2024"},"value":"€127,300"},
                    {"op":"read","as":"core_2025","cell":{"table_id":table_id,"row":"Brand Group Core","col":"2025"},"value":"€141,900"},
                    {"op":"read","as":"tot_2024","cell":{"table_id":table_id,"row":"Total","col":"2024"},"value":"€322,000"},
                    {"op":"read","as":"tot_2025","cell":{"table_id":table_id,"row":"Total","col":"2025"},"value":"€355,000"},
                    {"op":"sub","inputs":["core_2025","core_2024"],"as":"delta_core","result":14600},
                    {"op":"sub","inputs":["tot_2025","tot_2024"],"as":"delta_total","result":33000},
                    {"op":"div","inputs":["delta_core","delta_total"],"as":"ratio","result":0.4424},
                    {"op":"mul","inputs":["ratio",100],"as":"pct","result":44.24}
                ],
                "evidence": [
                    {"table_id":table_id,"row":"Brand Group Core","col":"2024","value":"€127,300"},
                    {"table_id":table_id,"row":"Brand Group Core","col":"2025","value":"€141,900"},
                    {"table_id":table_id,"row":"Total","col":"2024","value":"€322,000"},
                    {"table_id":table_id,"row":"Total","col":"2025","value":"€355,000"},
                    {"header_col":"2024"},
                    {"header_col":"2025"}
                ]
            }
        ]
    }
##########################################################################################################################

INSIGHT_INSTRUCTIONS = [
    "Generate INSIGHT QAs using ONLY the provided table and paragraphs. Do not speculate.",
    "Return a JSON ARRAY ONLY (no prose/markdown).",
    "Fusion-only: every QA must include at least one TABLE claim and at least one TEXT claim.",
    "Claims are atomic statements; each has claim_text and evidence. The final answer is the union of all claims.",
    # — Alignment & template —
    "Align the table KPI with the claim. If the available KPI contradicts the narrative, either (a) explicitly qualify the answer (e.g., 'strategic, not immediate volume lift'), or (b) choose a question focus that matches the KPI.",
    "Compose the top-level 'answer' string using: [KPI direction & magnitude] + [timeframe] + [driver(s) from text] + [share/weight if helpful]. Keep it one or two sentences.",
    "Ban vague intensifiers. Do not use adverbs like 'significantly'/'slightly.' When a change is stated, include from→to values and both absolute Δ and % change (1 decimal) if computable from cited cells.",
    # — Evidence rules —
    "TABLE claims must cite exact cells; if the claim expresses a change (rose/fell/from…to…), cite >= 2 period cells for the same KPI/entity.",
    "When citing table cells, include the exact cell strings with no rounding or reformatting (add them as 'cell_text').",
    "TEXT claims must cite a paragraph substring that includes causal cue words (e.g., 'due to', 'driven by', 'because', 'impact of', 'resulting from').",
    "Entity scope must match. Bind the question’s entity/segment to the table’s scope. If the paragraph mentions a different entity, either (i) rescope the question to the table’s entity or (ii) select a paragraph with matching scope. Never mix entities across table and text claims.",
    "Convention: In prose like 'sales revenue €40,083 (40,530) million', the number in parentheses denotes the prior-year value; you may use that span to infer direction, but still add table cells when available.",
    "If you include a computed share/delta not printed verbatim, label it 'approx.' and provide the numerator and denominator table cells as evidence. Do not round the underlying cell strings; format the computed number with 1 decimal.",
    "Preserve numeric formatting and currency symbols exactly as in the source.",
    "Avoid duplicates (same KPI/period/driver). If there aren’t enough valid items, return fewer—never invent content.",
    "Keep questions concise."
]
def insight_prompt(table_id: str, headers: list, rows: list, para_context: list, insight_descriptions: list, planned_count: int) -> dict:
    return {
        "table_id": table_id,
        "headers": headers,
        "rows_preview": rows,
        "paragraphs_preview": para_context,
        # Planner-provided intents/descriptions of insight questions to prioritize
        "insight_plan": insight_descriptions,

        # What to produce
        "request_counts": {"insight": planned_count},

        # Rules to follow
        "rules": [
            "Use only information present in the table and paragraphs.",
            "Each QA must have >=1 TABLE claim and >=1 TEXT claim.",
            "For TABLE change claims, cite at least two cells for the same KPI/entity across periods (e.g., 2023 vs 2024).",
            "TEXT evidence must include the cue substring that signals cause/impact (e.g., 'due to', 'driven by').",
            "Ban vague intensifiers. Do not use adverbs like 'significantly'/'slightly.' When a change is stated, include from→to values and both absolute Δ and % change (1 decimal) if computable from cited cells.",
            "Convention: Paragraphs often encode prior-year values in parentheses, e.g., '€40,083 (40,530) million' → 40,083 current; 40,530 prior year. Use this to confirm direction when relevant.",
            "When making the QA, entity scope must match. Bind the question’s entity/segment to the table’s scope. If the paragraph mentions a different entity, either (i) rescope the question to the table’s entity or (ii) select a paragraph with matching scope. Never mix entities across table and text claims.",
            "Prefer 1–3 text claims (distinct factors) instead of a single long claim.",
            "No overlapping QAs: vary KPI, entity/brand, period, or driver."
        ],
        # Output schema (STRICT)
       "schema": {
            "fields_per_item": ["question", "gold_answer"],
            "gold_answer": {
                "answer": "One or two sentences composed via the template: [direction & magnitude] + [timeframe] + [driver(s)] + [share/weight if helpful].",

                "claim_object": [
                {
                        "type": "table",
                        "claim_text": "Short sentence/phrase that states the KPI value/direction (e.g., 'Deliveries rose from 5,980.0 to 6,230.0 thousand units in 2017').",
                        "evidence": {
                            "table_cells": [
                                {
                                    "table_id": "str",
                                    "row": "exact visible row label",
                                    "col": "exact visible column header",
                                    "cell_text": "exact string as printed in the cell"
                                }
                                # add ≥2 cells for changes
                            ]
                        }
                    },
                 {
                        "type": "text",
                        "claim_text": "Short sentence/phrase that states the driver/impact with cue words.",
                        "evidence": {
                            "text_spans": [
                                {
                                    "para_id": "str",
                                    "char_start": "int",
                                    "char_end": "int",
                                    "text": "substring that INCLUDES the causal cue"
                                }
                            ]
                        }
                    },

                
                ]
            }
        },
        # Validation constraints
        "validation": [
            "Return a JSON ARRAY ONLY.",
            "Array length <= request_counts['insight'].",
            "Each item must include at least one TABLE claim (with >=2 cells if expressing a change) and at least one TEXT claim.",
            "Every claim must have evidence; table claims: table_cells non-empty; text claims: text_spans non-empty.",
            "Include 'cell_text' for each cited table cell; do not reformat or round it.",
            "No duplicate (KPI, period(s), driver) combinations across items."
        ],
        
        "format_example": [
            {
                "question": "How important was the Tiguan to VW Passenger Cars’ record deliveries in 2017?",
                "gold_answer": {
                    "answer": "VW Passenger Cars’ deliveries rose 4.2% to 6,230.0 thousand units in 2017; the Tiguan contributed about 11.6% (~720,000), making it a key driver of the record.",
                    "claims": [
                        {
                            "type": "table",
                            "claim_text": "Deliveries increased from 5,980.0 to 6,230.0 thousand units in 2017 (↑4.2%).",
                            "evidence": {
                                "table_cells": [
                                    {"table_id": table_id, "row": "Deliveries (thousand units)", "col": "2016", "cell_text": "5,980.0"},
                                    {"table_id": table_id, "row": "Deliveries (thousand units)", "col": "2017", "cell_text": "6,230.0"}
                                ]
                            }
                        },
                        {
                            "type": "text",
                            "claim_text": "The Tiguan delivered ~720,000 units in 2017 and was highlighted as one of the world’s most successful automobiles.",
                            "evidence": {
                                "text_spans": [
                                    {"para_id": "VW2017_P387e10", "char_start": 0, "char_end": 180,
                                     "text": "... 720,000 vehicles delivered in 2017, making it one of the world's most successful automobiles ..."}
                                ]
                            }
                        }
                    ],
                }
            }
        ]
    }

##########################################################################################################################
def insight_repair_prompt(table_id: str, headers: list, rows: list, para_context: list, original_qa: dict, advice: str, mode: str = "repair") -> dict:
    return {
        "table_id": table_id,
        "headers": headers,
        "rows_preview": rows,
        "paragraphs_preview": para_context,
        "mode": mode,  # "repair" or "regenerate"
        "original_qa": original_qa,
        "advice": advice,
        "rules": [
            "Use only information present in the table and paragraphs.",
            "Each QA must have >=1 TABLE claim and >=1 TEXT claim.",
            "When citing table cells, include the exact cell strings with no rounding or reformatting.",
            "TEXT evidence must include the cue substring that signals cause/impact.",
            "Do not change KPI/entity/period in 'repair' mode unless the advice explicitly says so.",
            "Return exactly ONE repaired/regenerated QA as a single-element JSON array.",
        ],
        "schema": {
            "fields_per_item": ["q_type","question","gold_answer"],
            "q_type": "insight",
            "gold_answer": {
                "answer": "Final answer composed from claims",
                "claim_object": [
                    {"type":"table","claim_text":"...","evidence":{"table_cells":"list of {table_id,row,col,value}"}},
                    {"type":"text","claim_text":"...","evidence":{"text_spans":"list of {para_id,char_start,char_end,text}"}}
                ]
            }
        }
    }

##########################################################################################################################
def lookup_repair_prompt(table_id: str, headers: list, rows: list, para_context: list, original_qa: dict, advice: str, mode: str = "repair") -> dict:
    return {
        "table_id": table_id,
        "headers": headers,
        "rows_preview": rows[: min(15, len(rows))],
        "paragraphs_preview": para_context[:5],
        "mode": mode,
        "original_qa": original_qa,
        "advice": advice,
        "rules": [
            "For lookup_table: answer_text and value must equal the EXACT table cell string; include evidence {table_id,row,col,value} where evidence.value equals the exact cell string.",
            "For lookup_text: answer_text must equal an EXACT paragraph substring; include evidence {para_id,char_start,char_end,text}.",
            "Never round or reformat numbers; preserve punctuation/separators.",
            "Return exactly ONE repaired/regenerated QA as a single-element JSON array.",
        ],
        "schema": {
            "fields_per_item": ["q_type","question","answer_text","value","unit","evidence"],
            "q_type": "lookup_table|lookup_text",
        }
    }

##########################################################################################################################
def numerical_repair_prompt(table_id: str, headers: list, rows: list, original_qa: dict, advice: str, mode: str = "repair") -> dict:
    return {
        "table_id": table_id,
        "table_headers": headers,
        "table_rows": rows[: min(15, len(rows))],
        "mode": mode,
        "original_qa": original_qa,
        "advice": advice,
        "rules": [
            "q_type must be 'arithmatic' and include arith_type.",
            "Use exact operand cell strings (no rounding) in program.value and evidence.value.",
            "Include program results for computed steps.",
            "Return exactly ONE repaired/regenerated QA as a single-element JSON array.",
        ],
        "schema": {
            "fields_per_item": ["q_type","arith_type","question","answer_text","answer_value","unit","program","evidence"],
            "q_type": "arithmatic",
        }
    }

##########################################################################################################################
PLANNER_INSTRUCTIONS = [
    '''
    You are the Planner for QA generation from one annual-report table and its nearby paragraphs.

    Objectives
    - Read the provided table and paragraph context.
    - Allocate a small, diverse set of question slots across three families: lookup, numerical, insight.
    - Keep within caps (lookup ≤ 4, numerical ≤ 2, insight ≤ 2).
    - Each slot must have a short, specific focus that uniquely targets a KPI/segment/period/entity to avoid overlap.
    - Do not decide final wording; just plan the coverage.
    - Output STRICT JSON only.

    Guidance
    - Choose topics purely from the context (finance, ESG, governance, operations, risk, outlook, regions/brands, etc.).
    - Include numerical items when the table supports meaningful calculations (e.g., across time, entities, or parts-to-whole). Plan the meaningful calculation with "arith_type": "minmax"|"diff"|"pct_change"|"pct_point_change"|"share"|"ratio"|"sum_total"|"average"|"count"|"rank_topk"|"weighted_average"|"index_base"|"contribution_share"|"variance_to_target",
    - Include insight items only when the paragraphs provide explanations, drivers, risks, or outlook statements; avoid speculation.
    - Favor variety across periods, entities/brands, and KPIs.

    No extra commentary. JSON only.
    '''
]

def planner_prompt(table_id: str, section: str, headers: list, rows: list, paras_text: list) -> str:
    return f"""
Goal: Produce a JSON plan for QA generation.  Allocate how many QAs of each type and define each question’s focus.

Context:
- Table {table_id} ({section})
- Paragraphs: {paras_text}

Caps:
- lookup <= 4, numerical <= 2, insight <= 2

Prioritize these themes ONLY if they explicitly appear in the context:
- Guidance & margin corridor; why it moved (tariffs, BEV mix dilution, brand swings)
- Tariff impact & mitigation (deal scenarios, localization, price/mix levers)
- Cost-cutting & restructuring (e.g., “Future Volkswagen” headcount, Cariad layoffs, brand actions)
- Country strategies (e.g., China “right-size”, “In China, for China” CEA/ADAS, JV CARIZON with Horizon)
- BEV order momentum vs. margin dilution
- Brand group contributions (VW Brand, Audi, Škoda, Porsche, etc.)
- Cash flow & liquidity
- Software strategy (e.g., Rivian JV vs. Cariad scope/timing)

Return JSON only with fields:
{{
  "family_counts": {{"lookup": int, "numerical": int, "insight": int}},
  "lookup_items": [{{"q_type": "lookup_table"|"lookup_text", "desc": "short description with focus"}}],
  "numerical_items": [{{
    "arith_type": "minmax"|"diff"|"pct_change"|"pct_point_change"|"share"|"ratio"|"sum_total"|"average"|"count"|"rank_topk"|"weighted_average"|"index_base"|"contribution_share"|"variance_to_target",
    "desc": "short description with focus"
  }}],
  "insight_items": [{{"desc": "short description with focus"}}]
}}

Rules:
- Ensure item counts respect the limits.
- Keep variety; avoid overlapping focuses.
- Do not invent data; the focus must be clearly supported by the table/paragraphs.
"""


