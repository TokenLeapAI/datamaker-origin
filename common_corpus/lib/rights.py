"""Rights / license verification (paper Appendix E + permissive license filters)."""

from __future__ import annotations

from datetime import datetime

# Paper § hyperparameters / Open artifacts: permissive open licenses.
PERMISSIVE_LICENSES = {
    "public-domain",
    "publicdomain",
    "cc0",
    "cc-by",
    "cc-by-4.0",
    "cc-by-sa",
    "cc-by-sa-4.0",
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "pd",
}

# Universal cultural fallback: publications after 1884 when author unknown
# (paper: 70 years prior to current term of author's life + 70).
UNIVERSAL_PUBLIC_DOMAIN_AFTER_YEAR = 1884

# Current-year stand-in for "author life + 70" checks in the quick run.
_CURRENT_YEAR = datetime.now().year


def normalize_license(license_name: str) -> str:
    return license_name.strip().lower().replace("_", "-").replace(" ", "-")


def is_permissive_license(license_name: str) -> bool:
    return normalize_license(license_name) in PERMISSIVE_LICENSES


def verify_cultural_rights(doc: dict) -> tuple[bool, str]:
    """Apply Open Culture public-domain rules from paper Appendix E.

    Returns (ok, reason).
    """
    death = doc.get("author_death_year")
    pub = doc.get("publication_year")
    region = str(doc.get("author_region", "unknown")).strip().lower()

    if isinstance(death, int):
        # Author life + 70 (Berne / non-US default; also used when region unknown).
        if death + 70 <= _CURRENT_YEAR:
            return True, "author_life_plus_70"
        return False, f"author_life_plus_70_not_met death={death}"

    if isinstance(pub, int):
        if region == "us":
            # Publication + 95 for US authors.
            if pub + 95 <= _CURRENT_YEAR:
                return True, "us_publication_plus_95"
            return False, f"us_publication_plus_95_not_met pub={pub}"
        # Fallback universal rule: publications after 1884 treated carefully —
        # paper: for unidentified authors / collective works, use ~70y prior to
        # life+70 term. We keep docs with publication_year <= (current - 140)
        # OR publication_year <= UNIVERSAL cutoff interpretation: works old
        # enough that life+70 would have expired under simplified rule.
        # Paper text: "All publications after 1884" as universal PD rule based
        # on 70 years prior to current term — meaning publications *before*
        # the modern cutoff. Interpreting as: publication_year <= 1884 → PD.
        if pub <= UNIVERSAL_PUBLIC_DOMAIN_AFTER_YEAR:
            return True, "universal_publication_cutoff"
        # Also accept if publication is old enough under life+70 simplified:
        # publication + 140 ≈ anonymous life+70 proxy.
        if pub + 140 <= _CURRENT_YEAR:
            return True, "anonymous_publication_plus_140"
        return False, f"cultural_publication_not_pd pub={pub}"

    return False, "missing_author_death_year_and_publication_year"


def verify_rights(doc: dict) -> tuple[bool, str]:
    """Return (keep, reason) for a seed document."""
    license_name = str(doc.get("license", ""))
    if not is_permissive_license(license_name):
        return False, f"non_permissive_license:{normalize_license(license_name)}"

    collection = doc.get("collection")
    if collection == "open_culture":
        return verify_cultural_rights(doc)

    # Digitization itself confers no extra rights (paper); metadata license is enough
    # for non-culture collections in this minimal stand-in.
    return True, f"permissive_license:{normalize_license(license_name)}"
