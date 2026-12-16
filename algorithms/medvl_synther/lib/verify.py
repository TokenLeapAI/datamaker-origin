"""Verifier prompt / multimodal message builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lib.generate import build_generate_messages
from lib.io_utils import fill_prompt_template


def join_captions_verify(captions: list[str] | None) -> str:
    if not captions:
        return "Image(s) Public Caption: N/A"
    first = captions[0] if isinstance(captions, list) else captions
    text = (first or "").strip()
    if not text:
        return "Image(s) Public Caption: N/A"
    return f"Image(s) Public Caption: {text}"


def join_contexts_verify(contexts: list[list[str]] | None) -> str:
    if not contexts:
        return "No additional context is provided."
    lines = []
    for i, ctx_list in enumerate(contexts, start=1):
        if ctx_list:
            ctx_text = " ".join(s.strip() for s in ctx_list if s and str(s).strip())
            ctx_text = ctx_text if ctx_text else "(empty)"
        else:
            ctx_text = "(empty)"
        lines.append(f"[Image {i}] {ctx_text}")
    return "\n".join(lines)


def build_verify_prompt(template: str, record: dict[str, Any], mcq: dict[str, Any]) -> str:
    return fill_prompt_template(
        template,
        MCQ_JSON=json.dumps(mcq, ensure_ascii=False),
        CAPTION_BLOCK=join_captions_verify(record.get("caption")),
        CONTEXT_BLOCK=join_contexts_verify(record.get("context")),
    )


def build_verify_messages(
    prompt_text: str,
    record: dict[str, Any],
    *,
    project_dir: Path,
    figures_path: Path,
    ignore_image: bool,
) -> list[dict[str, Any]]:
    return build_generate_messages(
        prompt_text,
        record,
        project_dir=project_dir,
        figures_path=figures_path,
        ignore_image=ignore_image,
    )
