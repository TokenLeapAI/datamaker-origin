"""Domain list and few-shot library map from upstream PretrainRL-pipeline."""

from __future__ import annotations

ALL_DOMAINS: list[str] = [
    "Math",
    "Technology & Engineering",
    "Coding",
    "Social Science",
    "Natural Science",
    "Travel & Lifestyle",
    "Commerce & Economics",
    "Medicine & Health",
    "Education",
    "Other",
]

# Basename under the configured fewshot directory (matches upstream names).
DOMAIN_FEWSHOT_FILES: dict[str, str] = {
    "Math": "math.jsonl",
    "Technology & Engineering": "tech.jsonl",
    "Coding": "coding.jsonl",
    "Social Science": "social_science.jsonl",
    "Natural Science": "natural_science.jsonl",
    "Travel & Lifestyle": "travel.jsonl",
    "Commerce & Economics": "commerce.jsonl",
    "Medicine & Health": "medicine.jsonl",
    "Education": "education.jsonl",
    "Other": "other.jsonl",
}

assert set(ALL_DOMAINS) == set(DOMAIN_FEWSHOT_FILES.keys())
