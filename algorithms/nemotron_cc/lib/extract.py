from __future__ import annotations

import re

EN_STOP = {
    "the", "and", "of", "to", "in", "a", "is", "that", "for", "on", "with", "as", "are", "this",
}
FOOTER_LINE = re.compile(
    r"^(copyright|privacy policy|terms of use|cookie settings|contact us|follow us|home\s*\||subscribe)\b",
    re.I,
)


def strip_boilerplate_lines(text: str) -> str:
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if FOOTER_LINE.search(stripped) and len(stripped.split()) <= 16:
            continue
        kept.append(stripped)
    return "\n".join(kept).strip()


def extract_text(doc: dict) -> tuple[str, str]:
    html = str(doc.get("html") or "").strip()
    if html:
        try:
            import justext

            paragraphs = justext.justext(html, justext.get_stoplist("English"))
            kept = [p.text.strip() for p in paragraphs if not p.is_boilerplate and p.text.strip()]
            text = "\n".join(kept).strip()
            if text:
                return strip_boilerplate_lines(text), "justext"
        except Exception:
            pass
        stripped = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
        stripped = re.sub(r"(?s)<[^>]+>", " ", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        return strip_boilerplate_lines(stripped), "html_strip"
    return strip_boilerplate_lines(str(doc.get("text") or "")), "passthrough"


def detect_english(text: str) -> tuple[bool, str, float]:
    try:
        import pycld2

        _, _, details = pycld2.detect(text)
        lang = details[0][0]
        score = float(details[0][2]) / 100.0
        return lang.lower().startswith("english"), lang, score
    except Exception:
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        if not tokens:
            return False, "unknown", 0.0
        stop_ratio = sum(tok in EN_STOP for tok in tokens) / len(tokens)
        ascii_ratio = sum(ch.isascii() for ch in text) / max(len(text), 1)
        keep = stop_ratio >= 0.08 and ascii_ratio >= 0.85
        return keep, "en-heuristic" if keep else "non-en-heuristic", stop_ratio
