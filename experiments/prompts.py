from __future__ import annotations

from typing import Any, Dict, List
try:
    from .cot_fewshot import lookup_table as FS_LOOKUP_TABLE  # type: ignore
    from .cot_fewshot import lookup_text as FS_LOOKUP_TEXT  # type: ignore
    from .cot_fewshot import arithmetic as FS_ARITHMETIC  # type: ignore
    from .cot_fewshot import insight as FS_INSIGHT  # type: ignore
except Exception as e:
    # No fallback in enhanced-enabled pipelines: fail fast so users can fix few-shot definitions.
    raise


SYSTEM = (
    "You are a finance QA assistant for enterprise annual reports. "
    "Reply with STRICTLY VALID JSON (no prose, no code fences). "
    "Use only the provided pack (one table + linked paragraphs). "
    "For TABLE evidence: always cite row and col by their display NAMES (no numeric indices). "
    "For TEXT evidence: always include para_id and the exact char_start and char_end offsets of the cited substring."
)


def user_prompt_s1(pack: dict, question: dict) -> str:
    return (
        "Task: Answer the question using ONLY the provided pack (table + paragraphs) which will be provided later.\n"
        "Infer the question family and return exactly ONE JSON object with this envelope:\n"
        "{\n"
        '  "predicted_family": "lookup_table|lookup_text|arithmetic|insight",\n'
        '  "prediction": { /* one family payload below */ }\n'
        "}\n\n"

        "==== FAMILY PAYLOAD SCHEMAS (choose exactly one) ====\n"
        "A) LOOKUP (table)\n"
        "{\n"
        '  "answer_text": "string",\n'
        '  "unit": "string|null",\n'
        '  "value_canonical": number|null,\n'
        '  "evidence": {\n'
        '    "table_id": "string",\n'
        '    "row": "string",        // display row name\n'
        '    "col": "string",        // display column name\n'
        '    "cell_text": "string"\n'
        "  }\n"
        "}\n\n"
        "B) LOOKUP (text)\n"
        "{\n"
        '  "answer_text": "string",\n'
        '  "evidence": {\n'
        '    "para_id": "string",\n'
        '    "char_start": number,  // start offset into paragraph text\n'
        '    "char_end": number,    // end offset (exclusive)\n'
        '    "text": "string"\n'
        "  }\n"
        "}\n\n"
        "C) ARITHMETIC\n"
        "{\n"
        '  "answer_text": "string",              // human-readable (may be rounded)\n'
        '  "answer_value": number,               // precise numeric for recompute\n'
        '  "unit": "string|null",\n'
        '  "program": [                          // explicit, recomputable steps\n'
        '    {"op":"read","as":"new","cell":{"table_id":"string","row":"string","col":"string","value":"string"}},  // row/col are NAMES\n'
        '    {"op":"read","as":"old","cell":{"table_id":"string","row":"string","col":"string","value":"string"}},  // row/col are NAMES\n'
        '    {"op":"sub","inputs":["new","old"],"as":"diff"},\n'
        '    {"op":"div","inputs":["diff","old"],"as":"ratio"},\n'
        '    {"op":"mul","inputs":["ratio",100],"as":"pct"}\n'
        "  ],\n"
        '  "evidence": [\n'
        '    {"table_id":"string","row":"string","col":"string","value":"string"},  // row/col are NAMES\n'
        '    {"table_id":"string","row":"string","col":"string","value":"string"}\n'
        "  ]\n"
        "}\n\n"
        "D) INSIGHT (fusion; must include ≥1 table-backed claim AND ≥1 text-backed claim)\n"
        "{\n"
        '  "answer": "string",                   // concise synthesis\n'
        '  "claims": [\n'
        '    {\n'
        '      "type": "table|text",\n'
        '      "claim_text": "string",\n'
        '      "evidence": {\n'
        '        "table_cells": [ {"table_id":"string","row":"string","col":"string","cell_text":"string"} ],  // row/col are NAMES\n'
        '        "text_spans":  [ {"para_id":"string","char_start":number,"char_end":number,"text":"string"} ]\n'
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n\n"

        "=== PACK (JSON) ===\n"
        f"{pack}\n\n"
        "=== QUESTION (JSON) ===\n"
        f"{question}\n\n"
        "- Return the JSON NOW."
    )

def user_prompt_s1_enhanced(pack: dict, question: dict) -> str:
    examples_block = (
        "\n=== FEW-SHOT CoT EXAMPLES (all families) ===\n"
        f"{FS_LOOKUP_TABLE}\n"
        f"{FS_LOOKUP_TEXT}\n"
        f"{FS_ARITHMETIC}\n"
        f"{FS_INSIGHT}\n"
    )
    return (
        "Task: Answer the question using ONLY the provided pack (table + paragraphs).\n"
        "Follow the enhanced few-shot examples below for format and rigor. Produce STRICT JSON only.\n"
        "{\n"
        '  "predicted_family": "lookup_table|lookup_text|arithmetic|insight",\n'
        '  "prediction": { /* follow the example schemas exactly, including evidence fields */ }\n'
        "}\n\n"
        "EVIDENCE RULES:\n"
        "- TABLE evidence must cite row and col by display NAMES; include cell_text/value.\n"
        "- TEXT evidence must include para_id and precise char_start/char_end offsets.\n"
        "- Arithmetic program must be recomputable; use read/add/sub/mul/div (and % via mul 100).\n"
        f"{examples_block}\n"
        "=== PACK (JSON) ===\n"
        f"{pack}\n\n"
        "=== QUESTION (JSON) ===\n"
        f"{question}\n\n"
        "- Return the JSON NOW."
    )


def user_prompt_lookup(pack: dict, question: dict) -> str:
    return (
        "Family: Lookup (table OR text).\n"
        "Emit exactly ONE JSON object with this envelope:\n"
        "{\n"
        '  "predicted_family": "lookup_table" OR "lookup_text",\n'
        '  "prediction": { /* one of the two schemas below */ }\n'
        "}\n\n"
        "Schemas (choose exactly one based on the best evidence type):\n"
        "- If the answer is grounded in a table cell (preferred when a precise numeric is in the table):\n"
        "{\n"
        '  "answer_text": "string",\n'
        '  "unit": "string|null",\n'
        '  "value_canonical": number|null,\n'
        '  "evidence": { "table_id":"string", "row":"string", "col":"string", "cell_text":"string" }  // row/col are NAMES\n'
        "}\n"
        "- If the answer is grounded in a paragraph span:\n"
        "{\n"
        '  "answer_text": "string",\n'
        '  "evidence": { "para_id":"string", "char_start":number, "char_end":number, "text":"string" }  // char offsets into paragraph\n'
        "}\n\n"
        "Hard rules:\n"
        "- Set predicted_family to 'lookup_table' when you cite a table cell; otherwise 'lookup_text'.\n"
        "- Always cite row and col by NAME (no numeric indices).\n"
        "- Always include para_id, char_start, char_end for text spans.\n"
        "- Units must be canonical (€, %, thousand/million/billion).\n"
        "- Cite exactly one best cell or one best span.\n"
        "=== PACK (JSON) ===\n"
        f"{pack}\n\n"
        "=== QUESTION (JSON) ===\n"
        f"{question}\n"
        "Return the JSON now."
    )

def user_prompt_lookup_enhanced(pack: dict, question: dict) -> str:
    base = user_prompt_lookup(pack, question)
    block = "\n=== FEW-SHOT CoT EXAMPLE (lookup) ===\n" + FS_LOOKUP_TABLE + "\n" + FS_LOOKUP_TEXT + "\n"
    return base + block

def user_prompt_arithmetic(pack: dict, question: dict) -> str:
    return (
        "Family: Arithmetic.\n"
        "Emit exactly ONE JSON object with this envelope:\n"
        "{\n"
        '  "predicted_family": "arithmetic",\n'
        '  "prediction": {\n'
        '    "answer_text": "string",            // display form; may be rounded\n'
        '    "answer_value": number,             // precise numeric for recompute\n'
        '    "unit": "string|null",\n'
        '    "program": [                        // explicit recomputable steps only\n'
        '      {"op":"read","as":"new","cell":{"table_id":"string","row":"string","col":"string","value":"string"}},  // row/col are NAMES\n'
        '      {"op":"read","as":"old","cell":{"table_id":"string","row":"string","col":"string","value":"string"}},  // row/col are NAMES\n'
        '      {"op":"sub","inputs":["new","old"],"as":"diff"},\n'
        '      {"op":"div","inputs":["diff","old"],"as":"ratio"},\n'
        '      {"op":"mul","inputs":["ratio",100],"as":"pct"}\n'
        "    ],\n"
        '    "evidence": [\n'
        '      {"table_id":"string","row":"string","col":"string","value":"string"},  // row/col are NAMES\n'
        '      {"table_id":"string","row":"string","col":"string","value":"string"}\n'
        "    ]\n"
        "  }\n"
        "}\n\n"
        "Hard rules:\n"
        "- Use only ops: read, add, sub, mul, div (and mul by 100 for %). No custom ops.\n"
        "- answer_value must recompute exactly from program (high precision); answer_text can be rounded.\n"
        "- Always cite row and col by NAME (no numeric indices) in program reads and evidence.\n"
        "- Units canonical (€, %, thousand/million/billion).\n"
        "=== PACK (JSON) ===\n"
        f"{pack}\n\n"
        "=== QUESTION (JSON) ===\n"
        f"{question}\n"
        "Return the JSON now."
    )

def user_prompt_arithmetic_enhanced(pack: dict, question: dict) -> str:
    base = user_prompt_arithmetic(pack, question)
    block = "\n=== FEW-SHOT CoT EXAMPLE (arithmetic) ===\n" + FS_ARITHMETIC + "\n"
    return base + block


def user_prompt_insight(pack: dict, question: dict) -> str:
    return (
        "Family: Insight (fusion-only).\n"
        "Emit exactly ONE JSON object with this envelope:\n"
        "{\n"
        '  "predicted_family": "insight",\n'
        '  "prediction": {\n'
        '    "answer": "string",                 // concise synthesis\n'
        '    "claims": [                         // >=1 table-backed AND >=1 text-backed claim\n'
        '      {\n'
        '        "type": "table|text",\n'
        '        "claim_text": "string",\n'
        '        "evidence": {\n'
        '          "table_cells": [ {"table_id":"string","row":"string","col":"string","cell_text":"string"} ],  // row/col are NAMES\n'
        '          "text_spans":  [ {"para_id":"string","char_start":number,"char_end":number,"text":"string"} ]  // char offsets into paragraph\n'
        "        }\n"
        "      }\n"
        "    ]\n"
        "  }\n"
        "}\n\n"
        "Hard rules:\n"
        "- Enforce dual evidence across claims: include at least one table claim AND one text claim.\n"
        "- Always cite row and col by NAME (no numeric indices) for table_cells; include para_id, char_start, char_end for text_spans; spans must be within bounds.\n"
        "- Keep claims atomic and factual; numbers must use correct units.\n"
        "=== PACK (JSON) ===\n"
        f"{pack}\n\n"
        "=== QUESTION (JSON) ===\n"
        f"{question}\n"
        "Return the JSON now."
    )

def user_prompt_insight_enhanced(pack: dict, question: dict) -> str:
    base = user_prompt_insight(pack, question)
    block = "\n=== FEW-SHOT CoT EXAMPLE (insight) ===\n" + FS_INSIGHT + "\n"
    return base + block


def planner_prompt(pack: dict, question: dict) -> str:
    return (
        "You are the Planner for a finance QA system that answers questions about enterprise annual reports. "
        "Your task is to decide which question family applies and where to focus inside the pack.\n\n"
        "Families:\n"
        "- lookup_table  → question asks for a numeric fact from a table cell\n"
        "- lookup_text   → question asks for a textual explanation directly from paragraphs\n"
        "- arithmetic    → question requires computing a numeric value from two or more table cells\n"
        "- insight       → question requires multi-sentence reasoning across table and text evidence\n\n"
        "Output STRICTLY VALID JSON only, with this schema:\n"
        "{\n"
        '  "family": "lookup_table|lookup_text|arithmetic|insight",\n'
        '  "focus": {\n'
        '     "table": {"table_id": "string|null", "rows": ["..."], "cols": ["..."]},\n'
        '     "text":  {"para_ids": ["..."]}\n'
        '  },\n'
        '  "reason": "short natural-language justification (1-2 sentences)"\n'
        "}\n\n"
        "Use the pack and question only—no outside knowledge.\n"
        "Return JSON directly (no prose, no code fences).\n\n"
        f"PACK:\n{pack}\n\nQUESTION:\n{question}\n"
    )


def verifier_prompt(family: str, pack: dict, question: dict, answer: dict) -> str:
    return (
        "You are the Verifier for a finance QA system on enterprise annual reports.\n"
        "Input includes PACK, QUESTION and the model ANSWER. "
        "Your job is to (1) check schema + grounding, and (2) minimally repair problems in ONE pass.\n\n"
        "Families and required payload fields:\n"
        "- lookup_table → prediction: {answer_text, unit|null, value_canonical|null, evidence{table_id,row,col,cell_text}}\n"
        "- lookup_text  → prediction: {answer_text, evidence{para_id,text}}\n"
        "- arithmetic   → prediction: {answer_text, answer_value, unit|null, program[read/add/sub/mul/div...], evidence[...]}\n"
        "- insight      → prediction: {answer, claims[{type(table|text), claim_text, evidence{table_cells[], text_spans[]}}]}; "
        "Checks:\n"
        "- All cited table_id/para_id exist in PACK; spans are in-bounds; use labeled row/col.\n"
        "- Units included and canonicalized.\n"
        "- Arithmetic: program recomputes answer_value (high precision). answer_text may be rounded.\n"
        "- Insight: keep claims atomic; no invented numbers; include at least one table claim and one text claim.\n\n"
        "If the answer is valid: return JSON with:\n"
        "{ \"final\": <the original answer unchanged>, \"repaired\": false}\n\n"
        "If fixes are needed: apply MINIMAL edits and return:\n"
        "{ \"final\": <corrected answer JSON>, \"repaired\": true}\n\n"
        "Return STRICTLY VALID JSON only (no prose, no code fences).\n\n"
        f"Family: {family}\n\nPACK:\n{pack}\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}\n"
    )


