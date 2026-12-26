from __future__ import annotations

import re

DOMAINS = [
    "Arts_and_Entertainment",
    "People_and_Society",
    "Health",
    "Shopping",
    "Sports",
    "Food_and_Drink",
    "Online_Communities",
    "Jobs_and_Education",
    "News",
    "Games",
    "Home_and_Garden",
    "Beauty_and_Fitness",
    "Sensitive_Subjects",
    "Computers_and_Electronics",
    "Hobbies_and_Leisure",
    "Pets_and_Animals",
    "Books_and_Literature",
    "Business_and_Industrial",
    "Internet_and_Telecom",
    "Science",
    "Finance",
    "Travel_and_Transportation",
    "Real_Estate",
    "Law_and_Government",
    "Autos_and_Vehicles",
    "Adult",
]

DOMAIN_KEYWORDS = {
    "Jobs_and_Education": ("student", "lesson", "school", "teacher", "homework", "curriculum"),
    "Food_and_Drink": ("tea", "steep", "chocolate", "flavor", "recipe", "cup"),
    "Books_and_Literature": ("haiku", "poem", "poetry", "novel"),
    "Science": ("binary", "encrypt", "ascii", "experiment"),
    "Computers_and_Electronics": ("computer", "software", "code"),
    "Health": ("health", "doctor", "patient"),
    "Finance": ("mortgage", "income", "budget"),
}


def word_count(text: str) -> int:
    return len((text or "").split())


def token_delta_ratio(raw: str, wiki: str) -> float:
    a = max(1, word_count(raw))
    b = word_count(wiki)
    return abs(b - a) / a


def strip_formatting(text: str) -> str:
    out = text or ""
    out = re.sub(r"^#{1,6}\s*", "", out, flags=re.MULTILINE)
    out = re.sub(r"^={2,}\s*(.*?)\s*={2,}\s*$", r"\1", out, flags=re.MULTILINE)
    out = re.sub(r"\*\*(.*?)\*\*", r"\1", out)
    out = re.sub(r"^\s*[\*\-]\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"`([^`]*)`", r"\1", out)
    out = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", out)
    out = re.sub(r"<https?://[^>]+>", "", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def keyword_domain(text: str) -> str:
    blob = (text or "").lower()
    best = "Online_Communities"
    best_hits = 0
    for domain, words in DOMAIN_KEYWORDS.items():
        hits = sum(1 for w in words if w in blob)
        if hits > best_hits:
            best = domain
            best_hits = hits
    return best
