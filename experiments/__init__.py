"""Experiments framework for VW Annual Report QA.

Modules:
- config: load YAML/ENV configuration for model keys and defaults
- schemas: runtime validators and canonical field names
- json_utils: JSON parsing and single-pass repair helpers
- model_adapters: backend-specific adapters with a uniform generate_json API
- prompts: system and task prompts for S1/S2/S3
- loader: sample packs/QAs and fetch full context from the aggregated SQLite
- dispatcher: orchestration for S1/S2/S3 flows
- runner: programmatic API for running an experiment
- cli: command-line entrypoints
"""

__all__ = [
    "config",
    "schemas",
    "json_utils",
    "model_adapters",
    "prompts",
    "loader",
    "dispatcher",
    "runner",
]


