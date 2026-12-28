from __future__ import annotations

import re

TAG = re.compile(r"<[^>]+>")


def token_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def clean_paragraph(text: str) -> str:
    cleaned = TAG.sub(" ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def is_textual(text: str) -> bool:
    letters = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]", text or "")
    return len(letters) >= 20


def paragraphs_from_xml(xml_text: str) -> list[dict]:
    paragraphs = []
    for match in re.finditer(r"<p(?:\s[^>]*)?>(.*?)</p>", xml_text or "", flags=re.I | re.S):
        paragraphs.append({"section_title": "", "text": match.group(1)})
    return paragraphs
