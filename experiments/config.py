import os
from pathlib import Path
from typing import Any, Dict

try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # lazy optional


DEFAULTS: Dict[str, Any] = {
    "model": "myframework:openai:gpt-4o",
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 2000,
    "timeout": 120,
    "rate_limit_tps": 1.0,
    "packs_json": "data/merged_packs_after_validation.json",
    "agg_db": "data/pack_context.db",
}


def load_config(path: str | None = None) -> Dict[str, Any]:
    cfg: Dict[str, Any] = dict(DEFAULTS)
    if path:
        p = Path(path)
        if p.exists():
            if p.suffix.lower() in (".yaml", ".yml") and yaml is not None:
                cfg.update(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
            elif p.suffix.lower() == ".json":
                import json

                cfg.update(json.loads(p.read_text(encoding="utf-8")) or {})
    # env overrides
    for k in list(cfg.keys()):
        env_k = f"EXP_{k.upper()}"
        if env_k in os.environ:
            v = os.environ[env_k]
            if v.isdigit():
                cfg[k] = int(v)
            else:
                try:
                    cfg[k] = float(v)
                except Exception:
                    cfg[k] = v
    # API keys
    if os.getenv("OPENAI_API_KEY"):
        cfg.setdefault("openai_api_key", os.environ["OPENAI_API_KEY"])
    return cfg


