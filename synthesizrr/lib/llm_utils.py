"""OpenAI-compatible LLM helpers for SynthesizRR."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

SEED_PREVIEW_MAX_LEN = 60
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})


@dataclass
class ChatResult:
    content: str
    reasoning: str | None = None


def _resolve_api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if value:
        return value
    raise RuntimeError("Set OPENAI_API_KEY before running.")


def _resolve_base_url() -> str:
    value = os.environ.get("OPENAI_BASE_URL", "").strip()
    return value or DEFAULT_OPENAI_BASE_URL


def _uses_openrouter_reasoning(base_url: str | None) -> bool:
    if not base_url:
        return False
    return "openrouter.ai" in base_url.lower()


def make_client() -> OpenAI:
    return OpenAI(api_key=_resolve_api_key(), base_url=_resolve_base_url())


def normalize_openrouter_reasoning(
    reasoning: Any,
) -> dict[str, Any] | None:
    """Normalize YAML reasoning values to OpenRouter's reasoning object."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return {"enabled": True} if reasoning else {"effort": "none"}
    if isinstance(reasoning, int):
        if reasoning < 0:
            raise ValueError("reasoning max_tokens must be non-negative")
        return {"max_tokens": reasoning}
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, dict):
        return reasoning
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def normalize_openai_reasoning_effort(reasoning: Any) -> str | None:
    """Map YAML reasoning values onto OpenAI's reasoning_effort when possible."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return None if reasoning else "none"
    if isinstance(reasoning, int):
        logger.warning(
            "Ignoring integer reasoning budget (%s); OpenAI uses reasoning_effort, "
            "not max_tokens. Prefer an effort string or use OpenRouter.",
            reasoning,
        )
        return None
    if isinstance(reasoning, str):
        if reasoning in OPENAI_REASONING_EFFORTS:
            return reasoning
        logger.warning(
            "Ignoring unsupported OpenAI reasoning_effort %r; "
            "supported: %s",
            reasoning,
            ", ".join(sorted(OPENAI_REASONING_EFFORTS)),
        )
        return None
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort in OPENAI_REASONING_EFFORTS:
            return effort
        if "max_tokens" in reasoning:
            logger.warning(
                "Ignoring reasoning.max_tokens on OpenAI-compatible endpoint; "
                "use effort or switch to OpenRouter."
            )
        return None
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def preview_text(text: str, *, max_len: int = SEED_PREVIEW_MAX_LEN) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def _extract_reasoning(message: Any) -> str | None:
    reasoning = getattr(message, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    if isinstance(reasoning, dict):
        for key in ("content", "text"):
            value = reasoning.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    model_extra = getattr(message, "model_extra", None) or {}
    if isinstance(model_extra, dict):
        for key in ("reasoning", "reasoning_content"):
            value = model_extra.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def chat(
    client: OpenAI,
    *,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    reasoning: Any,
    prompt: str,
    prompt_name: str,
    print_llm_io: bool,
    system: str | None = None,
) -> ChatResult:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    if system and print_llm_io:
        log_llm_io("SYSTEM", prompt_name, system, enabled=True)

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
    }
    base_url = str(getattr(client, "base_url", "") or "")
    if _uses_openrouter_reasoning(base_url):
        reasoning_payload = normalize_openrouter_reasoning(reasoning)
        if reasoning_payload is not None:
            kwargs["extra_body"] = {"reasoning": reasoning_payload}
    else:
        effort = normalize_openai_reasoning_effort(reasoning)
        if effort is not None:
            kwargs["reasoning_effort"] = effort

    response = client.chat.completions.create(**kwargs)
    text = ""
    native: str | None = None
    if response.choices:
        message = response.choices[0].message
        text = (message.content if message is not None else None) or ""
        if message is not None:
            native = _extract_reasoning(message)
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    if native:
        log_llm_io("REASONING", prompt_name, native, enabled=print_llm_io)
        return ChatResult(content=text, reasoning=native)
    return ChatResult(content=text, reasoning=None)
