"""Generator prompt / multimodal message builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lib.io_utils import fill_prompt_template, image_to_data_url, resolve_image_path


def join_captions(captions: list[str] | None) -> str:
    if not captions:
        return "N/A"
    lines = []
    for i, cap in enumerate(captions, start=1):
        text = (cap or "").strip()
        lines.append(f"[Image {i}] {text}" if text else f"[Image {i}] (empty)")
    return "\n".join(lines)


def join_contexts(contexts: list[list[str]] | None) -> str:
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


def build_generate_prompt(template: str, record: dict[str, Any]) -> str:
    return fill_prompt_template(
        template,
        CAPTION_BLOCK=join_captions(record.get("caption")),
        CONTEXT_BLOCK=join_contexts(record.get("context")),
    )


def build_generate_messages(
    prompt_text: str,
    record: dict[str, Any],
    *,
    project_dir: Path,
    figures_path: Path,
    ignore_image: bool,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    if not ignore_image:
        for raw in record.get("image_paths") or []:
            path = resolve_image_path(raw, project_dir=project_dir, figures_path=figures_path)
            if not path.exists():
                continue
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_to_data_url(path)},
                }
            )
    return [{"role": "user", "content": content}]
