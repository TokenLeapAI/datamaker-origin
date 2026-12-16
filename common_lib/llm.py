"""Tiny OpenAI-compatible LLM helpers (optional).

Packages stay independent and may keep inline copies. To opt in from a package
``run.py``, put the repo root on ``sys.path``:

    _PROJECT = Path(__file__).resolve().parent
    _ROOT = _PROJECT.parents[1]  # repo root (algorithms/<name>/..)
    sys.path.insert(0, str(_PROJECT))
    sys.path.insert(0, str(_ROOT))
    from common_lib.llm import make_client, chat, log_llm_io

Env:
  OPENAI_API_KEY   required
  OPENAI_BASE_URL  optional (default OpenRouter)
"""

from __future__ import annotations

import logging
import os
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_ATTEMPTS = 2


def resolve_api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if not value:
        raise RuntimeError("Set OPENAI_API_KEY before running.")
    return value


def resolve_base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL


def make_client() -> OpenAI:
    return OpenAI(api_key=resolve_api_key(), base_url=resolve_base_url())


def log_llm_io(kind: str, name: str, text: str, *, enabled: bool) -> None:
    """Emit prompt/response blocks when ``--print-llm-io`` is on."""
    if not enabled:
        return
    stage = name.upper()
    logger.info(
        "=== %s %s BEGIN ===\n%s\n=== %s %s END ===",
        stage,
        kind,
        text,
        stage,
        kind,
    )


def chat(
    client: OpenAI,
    *,
    prompt: str,
    name: str,
    model: str,
    temperature: float,
    max_tokens: int,
    print_llm_io: bool = False,
    attempts: int = DEFAULT_ATTEMPTS,
    top_p: float | None = None,
    reasoning: Any = None,
) -> str:
    """Single-turn chat completion with light retries on transport/API errors.

    ``reasoning`` is accepted for call-site compatibility with existing configs;
    attach OpenRouter/OpenAI reasoning in the package if the pipeline needs it.
    """
    del reasoning  # optional; packages that need it can wrap chat locally
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        log_llm_io("PROMPT", name, prompt, enabled=print_llm_io)
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if top_p is not None:
                kwargs["top_p"] = top_p
            response = client.chat.completions.create(**kwargs)
            raw = ""
            if response.choices:
                message = response.choices[0].message
                raw = (message.content if message is not None else None) or ""
            if not isinstance(raw, str):
                raw = str(raw)
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        log_llm_io("RESPONSE", name, raw, enabled=print_llm_io)
        return raw
    raise RuntimeError(f"{name}: {last}")
