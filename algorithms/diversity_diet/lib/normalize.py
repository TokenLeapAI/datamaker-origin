from __future__ import annotations

import re

URL = re.compile(r"https?://\S+|www\.\S+", re.I)
HTML = re.compile(r"<[^>]+>")
PATH = re.compile(r"(?:/|\\)[\w./\\-]+")
PHONE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
EMOTICON = re.compile(r"[:;=8][-^]?[)(DPpo/\\|]+")
PUNCT_SERIES = re.compile(r"([!?.,;:])\1+")
NON_FRENCH = re.compile(r"[^\w\sÀ-ÖØ-öø-ÿŒœŸÿ'’\[\].,;:!?-]", re.UNICODE)
ALNUM_SERIES = re.compile(r"\b(?:[A-Za-z]*\d+[A-Za-z0-9]*\s+){2,}[A-Za-z]*\d+[A-Za-z0-9]*\b")


def normalize_sentence(text: str) -> str:
    out = text or ""
    out = URL.sub("[URL]", out)
    out = HTML.sub("[TAG]", out)
    out = PATH.sub("[PATH]", out)
    out = PHONE.sub("[NUMBER]", out)
    out = re.sub(r"\d+(?:[.,]\d+)?", "[NUMBER]", out)
    out = EMOTICON.sub("[EMOTICON]", out)
    out = PUNCT_SERIES.sub(r"\1", out)
    out = ALNUM_SERIES.sub("[ALNUM]", out)
    out = NON_FRENCH.sub("[OTHER]", out)
    return re.sub(r"\s+", " ", out).strip()


def tokens(text: str) -> list[str]:
    return [tok.lower() for tok in re.findall(r"\[[A-Z]+\]|[A-Za-zÀ-ÖØ-öø-ÿŒœŸÿ']+", text or "")]
