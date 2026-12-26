from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)
_LIVE = {"nhs": True, "snowstorm": True}

FALLBACK = {
    "headache": [{"preferredTerm": "Headache", "conceptId": "25064002", "fsn": "Headache (finding)"}],
    "sakit kepala": [{"preferredTerm": "Headache", "conceptId": "25064002", "fsn": "Headache (finding)"}],
    "fever": [{"preferredTerm": "Fever", "conceptId": "386661006", "fsn": "Fever (finding)"}],
    "demam": [{"preferredTerm": "Fever", "conceptId": "386661006", "fsn": "Fever (finding)"}],
    "nocturnal fever": [{"preferredTerm": "Fever", "conceptId": "386661006", "fsn": "Fever (finding)"}],
    "night fever": [{"preferredTerm": "Fever", "conceptId": "386661006", "fsn": "Fever (finding)"}],
    "cough": [{"preferredTerm": "Cough", "conceptId": "49727002", "fsn": "Cough (finding)"}],
    "batuk": [{"preferredTerm": "Cough", "conceptId": "49727002", "fsn": "Cough (finding)"}],
    "productive cough": [{"preferredTerm": "Productive cough", "conceptId": "28743005", "fsn": "Productive cough (finding)"}],
    "pain": [{"preferredTerm": "Pain", "conceptId": "22253000", "fsn": "Pain (finding)"}],
    "nyeri": [{"preferredTerm": "Pain", "conceptId": "22253000", "fsn": "Pain (finding)"}],
    "diabetes": [{"preferredTerm": "Diabetes mellitus", "conceptId": "73211009", "fsn": "Diabetes mellitus (disorder)"}],
    "diabetes mellitus": [{"preferredTerm": "Diabetes mellitus", "conceptId": "73211009", "fsn": "Diabetes mellitus (disorder)"}],
    "kencing manis": [{"preferredTerm": "Diabetes mellitus", "conceptId": "73211009", "fsn": "Diabetes mellitus (disorder)"}],
    "paracetamol": [{"preferredTerm": "Paracetamol", "conceptId": "387517004", "fsn": "Paracetamol (substance)"}],
    "metformin": [{"preferredTerm": "Metformin", "conceptId": "109081006", "fsn": "Metformin (substance)"}],
    "polydipsia": [{"preferredTerm": "Polydipsia", "conceptId": "17173007", "fsn": "Polydipsia (finding)"}],
    "thirsty": [{"preferredTerm": "Polydipsia", "conceptId": "17173007", "fsn": "Polydipsia (finding)"}],
    "haus": [{"preferredTerm": "Polydipsia", "conceptId": "17173007", "fsn": "Polydipsia (finding)"}],
    "polyuria": [{"preferredTerm": "Polyuria", "conceptId": "56574000", "fsn": "Polyuria (finding)"}],
    "buang air kecil": [{"preferredTerm": "Polyuria", "conceptId": "56574000", "fsn": "Polyuria (finding)"}],
    "hyperglycemia": [{"preferredTerm": "Hyperglycemia", "conceptId": "80394007", "fsn": "Hyperglycemia (disorder)"}],
    "high blood sugar": [{"preferredTerm": "Hyperglycemia", "conceptId": "80394007", "fsn": "Hyperglycemia (disorder)"}],
    "gula darah tinggi": [{"preferredTerm": "Hyperglycemia", "conceptId": "80394007", "fsn": "Hyperglycemia (disorder)"}],
    "weight loss": [{"preferredTerm": "Weight loss", "conceptId": "89362005", "fsn": "Weight loss finding (finding)"}],
    "unintentional weight loss": [{"preferredTerm": "Weight loss", "conceptId": "89362005", "fsn": "Weight loss finding (finding)"}],
    "chest x-ray": [{"preferredTerm": "Plain chest X-ray", "conceptId": "399208008", "fsn": "Plain chest X-ray (procedure)"}],
    "chest radiography": [{"preferredTerm": "Plain chest X-ray", "conceptId": "399208008", "fsn": "Plain chest X-ray (procedure)"}],
    "rontgen dada": [{"preferredTerm": "Plain chest X-ray", "conceptId": "399208008", "fsn": "Plain chest X-ray (procedure)"}],
    "dizziness": [{"preferredTerm": "Dizziness", "conceptId": "404640003", "fsn": "Dizziness (finding)"}],
    "vertigo": [{"preferredTerm": "Vertigo", "conceptId": "399153001", "fsn": "Vertigo (finding)"}],
    "severe vertigo": [{"preferredTerm": "Vertigo", "conceptId": "399153001", "fsn": "Vertigo (finding)"}],
    "pusing": [{"preferredTerm": "Dizziness", "conceptId": "404640003", "fsn": "Dizziness (finding)"}],
    "dysarthria": [{"preferredTerm": "Dysarthria", "conceptId": "8011004", "fsn": "Dysarthria (finding)"}],
    "slurred speech": [{"preferredTerm": "Dysarthria", "conceptId": "8011004", "fsn": "Dysarthria (finding)"}],
    "bicara pelo": [{"preferredTerm": "Dysarthria", "conceptId": "8011004", "fsn": "Dysarthria (finding)"}],
    "hemiparesis": [{"preferredTerm": "Hemiparesis", "conceptId": "20022000", "fsn": "Hemiparesis (finding)"}],
    "right hemiparesis": [{"preferredTerm": "Hemiparesis", "conceptId": "20022000", "fsn": "Hemiparesis (finding)"}],
    "cerebrovascular accident": [{"preferredTerm": "Cerebrovascular accident", "conceptId": "230690007", "fsn": "Cerebrovascular accident (disorder)"}],
    "stroke": [{"preferredTerm": "Cerebrovascular accident", "conceptId": "230690007", "fsn": "Cerebrovascular accident (disorder)"}],
}


def _fallback(term: str) -> list[dict]:
    key = (term or "").lower().strip()
    if not key:
        return []
    if key in FALLBACK:
        return [{**row, "source": "fallback"} for row in FALLBACK[key]]
    best_name = ""
    for name in FALLBACK:
        if name in key or key in name:
            if len(name) > len(best_name):
                best_name = name
    if not best_name:
        return []
    return [{**row, "source": "fallback", "relevance": 0.7} for row in FALLBACK[best_name]]


def _http_json(url: str, timeout: int, headers: dict) -> dict | None:
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.info("SNOMED HTTP fail %s: %s", url.split("?", 1)[0], exc)
        return None


def _search_nhs(query: str, timeout: int) -> list[dict]:
    url = (
        "https://termbrowser.nhs.uk/sct-browser-api/snomed/uk-edition/v20251119/descriptions?"
        + urllib.parse.urlencode(
            {
                "query": query,
                "limit": 5,
                "searchMode": "partialMatching",
                "lang": "english",
                "statusFilter": "activeOnly",
            }
        )
    )
    if not _LIVE["nhs"]:
        return []
    data = _http_json(url, timeout, {"Accept": "application/json", "User-Agent": "annohid-quick"})
    if not data:
        _LIVE["nhs"] = False
        return []
    out = []
    for match in data.get("matches", [])[:5]:
        cid = str(match.get("conceptId", "")).strip()
        if not cid:
            continue
        out.append(
            {
                "preferredTerm": match.get("term", ""),
                "conceptId": cid,
                "fsn": match.get("fsn", ""),
                "source": "nhs",
            }
        )
    if not out:
        logger.info("NHS SNOMED empty for %r; disabling live NHS for this run", query)
        _LIVE["nhs"] = False
    return out


def _search_snowstorm(query: str, timeout: int) -> list[dict]:
    url = "https://snowstorm.ihtsdotools.org/snowstorm/snomed-ct/MAIN/concepts?" + urllib.parse.urlencode(
        {"term": query, "limit": 5, "activeFilter": "true"}
    )
    if not _LIVE["snowstorm"]:
        return []
    data = _http_json(url, timeout, {"Accept": "application/json"})
    if not data:
        _LIVE["snowstorm"] = False
        return []
    out = []
    for item in data.get("items", [])[:5]:
        cid = str(item.get("conceptId", "")).strip()
        preferred = (item.get("pt") or {}).get("term") or ""
        fsn = (item.get("fsn") or {}).get("term") or preferred
        if cid and preferred:
            out.append({"preferredTerm": preferred, "conceptId": cid, "fsn": fsn, "source": "snowstorm"})
    return out


def search_snomed(term: str, timeout: int = 8) -> list[dict]:
    query = (term or "").strip()
    if not query:
        return []
    hits = _search_nhs(query, timeout)
    if hits:
        return hits
    hits = _search_snowstorm(query, timeout)
    if hits:
        return hits
    hits = _fallback(query)
    if hits:
        logger.info("SNOMED fallback hit for %r -> %s", query, hits[0].get("conceptId"))
    return hits


def search_snomed_candidates(*terms: str, timeout: int = 8) -> list[dict]:
    seen = set()
    out = []
    for term in terms:
        for hit in search_snomed(term, timeout=timeout):
            cid = hit.get("conceptId")
            if cid and cid not in seen:
                seen.add(cid)
                out.append(hit)
        if out:
            return out
    return out
