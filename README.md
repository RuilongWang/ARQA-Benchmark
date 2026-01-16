# ARQA

## Introduction

Annual reports are a company’s definitive record of performance, combining audited numerical tables with narrative explanations of why key performance indicators (KPIs) changed. These hybrid documents inform investors, regulators, and corporate planners, yet their mixture of structured and unstructured evidence makes automated analysis challenging. Analysts rarely seek raw numbers alone—they require both the story and the supporting facts behind it: which KPI moved, by how much, and why (e.g., “driven by higher product mix”, “due to restructuring costs”). This task requires grounding in both tables and text, representing a frontier challenge for large language models (LLMs).

**ARQA** addresses this gap. Built from ten years of real-world annual reports in the automotive sector, ARQA contains ~2.5K high-quality QA pairs aligned with tables and their explanatory paragraphs, spanning three reasoning families:

- **Lookup** — direct factual retrieval  
- **Arithmetic** — recomputable numeric reasoning  
- **Insight** — causal, table–text fusion explanations  

Each QA is grounded in a specific table and its associated paragraph spans, with cell- and text-level evidence. Questions are proposed by coordinated LLM agents, checked deterministically, and reviewed by domain experts; only fully verified items are included.

The benchmark supports reproducible research and holistic evaluation of multimodal reasoning. We provide:  
1. **Benchmark data (`ARQA_bench/`)**  
2. **QA generation pipeline (`QA_generation_pipeline/`)**  
3. **Experiment scripts and results (`Experiment/`)**  
4. **Evaluation protocols and results (`Evaluation/`)**

---

## Repository Structure

#### `ARQA_bench/`
Contains all benchmark data, including:
- Context packs (tables + associated paragraphs)  
- Verified QA items with evidence annotations  

#### `QA_generation_pipeline/`
Scripts for:
- LLM-based QA proposal  
- Structured validation  
- Expert review integration  
- Final QA packaging  

#### `Experiment/`
- Experiment scripts for baseline and advanced prompting setups  
- Reproducibility-ready configurations  
- Model outputs and result summaries  

#### `Evaluation/`
- Evaluation protocol scripts  
- Metrics for lookup, arithmetic, and insight reasoning  
- Evidence attribution and grounding checks  
- Final evaluation results  

---

# Benchmark Data Description

ARQA data is organized into **packs**, each corresponding to a table and its connected explanatory paragraphs. Each pack contains:

- `table_id`: unique identifier for the source table  
- `paragraph_ids`: list of paragraph IDs associated with the table  
- `qas`: list of QA items grounded in this table–paragraph context  
- `year`: reporting year for the pack  

Each QA item belongs to one of the following families:
- `lookup_text`  
- `lookup_table`  
- `arithmetic`  
- `insight`  

Below we describe the core fields.

---

## Pack-Level Fields

`table_id`: Unique identifier of the table associated with this pack (e.g., `T2015_X1A2B3C`).

`paragraph_ids`: List of paragraph IDs containing explanatory text relevant to this table (e.g., `P2015_Y4Z7D8`).

`year`: The year of the annual report from which this pack was extracted.

---

# QA-Level Fields

Each QA inside `qas` includes:

qa_id: Unique identifier of the QA pair.

`q_type`:
Reasoning category:
- `lookup_text`  
- `lookup_table`  
- `arithmetic`  
- `insight`  

`question`: Natural language question.

`answer_text` / `gold_answer`
One of:
- direct string answer (`answer_text`)  
- structured answer object for insight questions (`gold_answer`) containing:
  - `answer`: canonical explanation  
  - `claims`: table-based or text-based evidence claims  

`verified`:Boolean indicating that the QA passed verifier relfection, all QA in the benchamrk is after deterministic check and expert audit.

`table_id`: The table ID associated with this question.

---

# Evidence Fields

Each QA includes gold evidence grounding. Evidence may come from:

### 1. Table Cells
```json
{
  "evidence": {
    "table_id": "T2015_X1A2B3C",
    "row": "Brand X",
    "col": "SALES REVENUE 2015",
    "cell_text": "106240"
  }
}
