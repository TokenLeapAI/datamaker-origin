"""PII detect + replace with fictitious realistic values (Presidio stand-in)."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Paper entities: phone numbers, email addresses, IBANs, IP addresses, and URLs.
# Replacements are fictitious but realistic (paper prefers replace over tags).

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_URL_RE = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.IGNORECASE,
)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
_IBAN_RE = re.compile(
    r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"
)
# Custom phone patterns (paper: regex improved phone recall to ~85%).
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}(?!\w)"
)

_FAKE = {
    "email": "jane.doe@example.com",
    "url": "https://example.org/resource",
    "ip": "203.0.113.10",
    "iban": "DE89370400440532013000",
    "phone": "+1-555-0100",
}


@dataclass
class PiiResult:
    text: str
    replacements: int
    by_type: dict[str, int]


def replace_pii(text: str) -> PiiResult:
    counts: dict[str, int] = {key: 0 for key in _FAKE}
    out = text

    def _sub(pattern: re.Pattern[str], kind: str, current: str) -> str:
        def repl(_match: re.Match[str]) -> str:
            counts[kind] += 1
            return _FAKE[kind]

        return pattern.sub(repl, current)

    # Order: URLs before emails-ish fragments; emails; IPs; IBANs; phones last.
    out = _sub(_URL_RE, "url", out)
    out = _sub(_EMAIL_RE, "email", out)
    out = _sub(_IPV4_RE, "ip", out)
    out = _sub(_IBAN_RE, "iban", out)
    out = _sub(_PHONE_RE, "phone", out)

    return PiiResult(
        text=out,
        replacements=sum(counts.values()),
        by_type={k: v for k, v in counts.items() if v > 0},
    )
