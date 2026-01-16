from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from .json_utils import parse_json_with_repair


class ModelAdapter:
    def generate_json(self, messages: List[Dict[str, str]], schema_hint: Optional[Dict[str, Any]] = None, temperature: float = 0.2, top_p: Optional[float] = None, max_tokens: int = 2000, timeout: int = 120) -> Dict[str, Any]:
        raise NotImplementedError


class OpenAIAdapter(ModelAdapter):
    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or ""

    def generate_json(self, messages: List[Dict[str, str]], schema_hint: Optional[Dict[str, Any]] = None, temperature: float = 0.2, top_p: Optional[float] = None, max_tokens: int = 2000, timeout: int = 120) -> Dict[str, Any]:
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:
            raise RuntimeError("OpenAI SDK not installed. pip install openai>=1.40") from e

        client = OpenAI(api_key=self.api_key)
        t0 = time.time()
        req_kwargs = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": messages,
            "timeout": timeout,
            "response_format": {"type": "json_object"},
        }
        if top_p is not None:
            req_kwargs["top_p"] = float(top_p)
        resp = client.chat.completions.create(**req_kwargs)
        text = (resp.choices[0].message.content or "").strip()
        obj, repaired = parse_json_with_repair(text)
        return {
            "raw": text,
            "json": obj,
            "repaired": repaired,
            "latency_s": time.time() - t0,
            "usage": {
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
                "completion_tokens": getattr(resp.usage, "completion_tokens", None),
                "total_tokens": getattr(resp.usage, "total_tokens", None),
            },
        }


class MyFrameworkOpenAIAdapter(ModelAdapter):
    """Adapter that uses myframework OpenAIChat and Agent with corporate auth.

    Mirrors initialization in QA_generation_pipeline/insight_generator.py
    """

    def __init__(self, model: str):
        # Map variants to myframework ids (e.g., gpt-4o-2025-08 -> gpt-4o)
        mf_id = "gpt-4o" if "gpt-4o" in model else model
        from myframework.models.openai.config import OpenAIConfig  # type: ignore
        from myframework.models.openai.chat import OpenAIChat  # type: ignore
        from myframework.agent import Agent  # type: ignore

        self._OpenAIChat = OpenAIChat
        self._Agent = Agent
        self._cfg = OpenAIConfig.from_ini()
        self._model_id = mf_id

    def _build_agent(self, temperature: float, max_tokens: Optional[int], system: str) -> Any:
        model = self._OpenAIChat(
            id=self._model_id,
            client_id=self._cfg.client_id,
            client_secret=self._cfg.client_secret,
            llm_api_client_id=self._cfg.llm_api_client_id,
            api_base=self._cfg.api_base,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return self._Agent(model=model, instructions=[system], markdown=False)

    def generate_json(self, messages: List[Dict[str, str]], schema_hint: Optional[Dict[str, Any]] = None, temperature: float = 0.2, top_p: Optional[float] = None, max_tokens: int = 2000, timeout: int = 120) -> Dict[str, Any]:
        # Extract system and concatenate user contents
        system_msg = "\n".join([m["content"] for m in messages if m.get("role") == "system"]) or "You are a helpful AI assistant."
        user_concat = "\n\n".join([m["content"] for m in messages if m.get("role") == "user"]) or ""

        agent = self._build_agent(temperature=temperature, max_tokens=max_tokens, system=system_msg)
        t0 = time.time()
        raw = agent.get_response(user_concat)
        obj, repaired = parse_json_with_repair(raw or "")
        return {
            "raw": raw,
            "json": obj,
            "repaired": repaired,
            "latency_s": time.time() - t0,
            "usage": None,
        }


def build_adapter(model_id: str, cfg: Dict[str, Any]) -> ModelAdapter:
    mid = (model_id or "").lower()
    # Transformers (Hugging Face) local/remote models
    if mid.startswith("transformers:"):
        return TransformersAdapter(model_id.split(":", 1)[1])
    # Prefer myframework adapter if explicitly requested or config exists
    if mid.startswith("myframework:"):
        # format: myframework:openai:gpt-4o
        model = model_id.split(":")[-1]
        return MyFrameworkOpenAIAdapter(model=model)
    # Auto-detect if openai.ini exists
    try:
        from pathlib import Path
        if Path("config/openai.ini").exists():
            model = model_id.split(":")[-1] if ":" in model_id else model_id
            return MyFrameworkOpenAIAdapter(model=model)
    except Exception:
        pass

    if mid.startswith("openai:") or mid.startswith("gpt"):
        # normalize like openai:gpt-4o-2025-08
        model = model_id.split(":", 1)[1] if ":" in model_id else model_id
        return OpenAIAdapter(model=model, api_key=cfg.get("openai_api_key"))
    # Placeholder for future providers
    raise ValueError(f"Unsupported model: {model_id}")


class TransformersAdapter(ModelAdapter):
    """Hugging Face Transformers adapter using chat templates.

    Usage via CLI: --model transformers:meta-llama/Llama-3.3-70B-Instruct
                   --model transformers:Qwen/Qwen3-30B-A3B-Instruct-2507
    """

    def __init__(self, hf_model_id: str):
        self.hf_model_id = hf_model_id
        # Lazy-load on first call to avoid import penalty if not used
        self._tok = None
        self._model = None
        self._torch = None

    def _ensure_loaded(self):
        if self._tok is not None and self._model is not None:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM  # type: ignore
            import torch  # type: ignore
        except Exception as e:
            raise RuntimeError("Please install transformers and torch to use TransformersAdapter") from e
        self._tok = AutoTokenizer.from_pretrained(self.hf_model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.hf_model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        # Stash torch for later use in generate_json
        self._torch = torch

    def generate_json(
        self,
        messages: List[Dict[str, str]],
        schema_hint: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
        top_p: Optional[float] = None,
        max_tokens: int = 2000,
        timeout: int = 120,
    ) -> Dict[str, Any]:
        import time
        from .json_utils import parse_json_with_repair

        self._ensure_loaded()
        tok = self._tok
        model = self._model
        assert tok is not None and model is not None

        # Build chat-formatted text using tokenizer's chat template
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(model.device)

        do_sample = temperature > 0.0
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(0.01, float(temperature))
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)

        t0 = time.time()
        assert self._torch is not None
        with self._torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        gen_only = out_ids[0][len(inputs.input_ids[0]) :].tolist()
        text_out = tok.decode(gen_only, skip_special_tokens=True)

        obj, repaired = parse_json_with_repair(text_out or "")
        return {
            "raw": text_out,
            "json": obj,
            "repaired": repaired,
            "latency_s": time.time() - t0,
            "usage": None,
        }


