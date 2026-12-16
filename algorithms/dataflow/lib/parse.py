"""Parse LLM outputs for DataFlow quick-run pipelines."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|sql)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(
    r"<(?:think|thinking|redacted_reasoning)>[\s\S]*?</(?:think|thinking|redacted_reasoning)>",
    re.IGNORECASE,
)
_CLEANED_RE = re.compile(
    r"<cleaned_start>(.*?)(?:</cleaned_end>|<cleaned_end>)",
    re.IGNORECASE | re.DOTALL,
)
_RATING_RE = re.compile(r"Rating:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_IMPROVED_RE = re.compile(
    r"\[Improved Answer Start\]([\s\S]*?)\[Improved Answer End\]",
    re.IGNORECASE,
)
_CONDOR_Q_RE = re.compile(
    r"\[(Easy|Medium|Hard)\]\s*\[Question Start\]([\s\S]*?)\[Question End\]",
    re.IGNORECASE,
)


def strip_think_blocks(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def extract_json_payload(text: str) -> Any:
    cleaned = strip_think_blocks(text)
    if not cleaned:
        raise ValueError("empty LLM output")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = _FENCE_RE.search(cleaned)
    if match:
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise ValueError(f"failed to parse fenced JSON: {exc}") from exc

    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    starts = [s for s in (start_obj, start_arr) if s != -1]
    if not starts:
        raise ValueError("no JSON object/array found in LLM output")
    start = min(starts)
    end_obj = cleaned.rfind("}")
    end_arr = cleaned.rfind("]")
    end = max(end_obj, end_arr)
    if end <= start:
        raise ValueError("incomplete JSON in LLM output")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"failed to parse JSON slice: {exc}") from exc


def parse_cleaned_text(text: str) -> str:
    cleaned = strip_think_blocks(text)
    match = _CLEANED_RE.search(cleaned)
    if match:
        value = match.group(1).strip()
        if value:
            return value
    # Fallback: treat whole response as cleaned if tags missing but non-empty.
    if cleaned:
        return cleaned
    raise ValueError("empty cleaned text")


def parse_multihop_qa(text: str) -> dict[str, Any]:
    payload = extract_json_payload(text)
    if not isinstance(payload, dict):
        raise ValueError("multi-hop QA response is not a JSON object")
    question = payload.get("question")
    answer = payload.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("multi-hop QA missing question")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("multi-hop QA missing answer")
    steps = payload.get("reasoning_steps", [])
    if not isinstance(steps, list):
        steps = []
    facts = payload.get("supporting_facts", [])
    if not isinstance(facts, list):
        facts = []
    qtype = payload.get("type", "")
    if not isinstance(qtype, str):
        qtype = str(qtype)
    return {
        "question": question.strip(),
        "answer": answer.strip(),
        "reasoning_steps": steps,
        "supporting_facts": facts,
        "type": qtype.strip(),
    }


def parse_condor_questions(text: str) -> dict[str, str]:
    cleaned = strip_think_blocks(text)
    found: dict[str, str] = {}
    for match in _CONDOR_Q_RE.finditer(cleaned):
        level = match.group(1).capitalize()
        if level == "Easy" or level == "Medium" or level == "Hard":
            question = match.group(2).strip()
            if question:
                found[level] = question
    # Fallback line-oriented parse (upstream CondorGenerator style).
    if not found:
        for line in cleaned.splitlines():
            stripped = line.strip()
            if stripped.startswith("[Easy]"):
                q = (
                    stripped.replace("[Easy][Question Start]", "")
                    .replace("[Question End]", "")
                    .strip()
                )
                if q:
                    found["Easy"] = q
            elif stripped.startswith("[Medium]"):
                q = (
                    stripped.replace("[Medium][Question Start]", "")
                    .replace("[Question End]", "")
                    .strip()
                )
                if q:
                    found["Medium"] = q
            elif stripped.startswith("[Hard]"):
                q = (
                    stripped.replace("[Hard][Question Start]", "")
                    .replace("[Question End]", "")
                    .strip()
                )
                if q:
                    found["Hard"] = q
    if not found:
        raise ValueError("no Condor Easy/Medium/Hard questions parsed")
    return found


def parse_improved_answer(text: str) -> str:
    cleaned = strip_think_blocks(text)
    match = _IMPROVED_RE.search(cleaned)
    if match:
        value = match.group(1).strip()
        if value:
            return value
    if cleaned:
        return cleaned
    raise ValueError("empty refined answer")


def parse_alpagasus_score(text: str) -> float:
    cleaned = strip_think_blocks(text)
    if not cleaned:
        raise ValueError("empty Alpagasus response")
    # Prefer first line numeric score.
    first_line = cleaned.splitlines()[0].strip()
    match = re.search(r"([0-5](?:\.\d+)?)", first_line)
    if match:
        score = float(match.group(1))
        return max(0.0, min(5.0, score))
    match = re.search(r"([0-5](?:\.\d+)?)", cleaned)
    if not match:
        raise ValueError(f"unable to parse Alpagasus score from: {cleaned[:200]}")
    score = float(match.group(1))
    return max(0.0, min(5.0, score))


def parse_sft_seed(text: str) -> dict[str, str]:
    payload = extract_json_payload(text)
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if not isinstance(payload, dict):
        raise ValueError("SFT seed response is not a JSON object")
    instruction = payload.get("instruction")
    output = payload.get("output")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("SFT seed missing instruction")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("SFT seed missing output")
    return {"instruction": instruction.strip(), "output": output.strip()}


def parse_difficulty_rating(text: str) -> float:
    cleaned = strip_think_blocks(text)
    match = _RATING_RE.search(cleaned)
    if not match:
        raise ValueError("difficulty Rating not found")
    value = float(match.group(1))
    if value < 1.0 or value > 10.0:
        raise ValueError(f"difficulty rating out of range: {value}")
    return value


def parse_category(text: str) -> dict[str, str]:
    payload = extract_json_payload(text)
    if not isinstance(payload, dict):
        raise ValueError("category response is not a JSON object")
    primary = payload.get("primary_category")
    secondary = payload.get("secondary_category")
    if not isinstance(primary, str) or not primary.strip():
        raise ValueError("missing primary_category")
    if not isinstance(secondary, str) or not secondary.strip():
        raise ValueError("missing secondary_category")
    return {
        "primary_category": primary.strip(),
        "secondary_category": secondary.strip(),
    }


def extract_boxed_or_final_number(text: str) -> str:
    cleaned = strip_think_blocks(text)
    match = _BOXED_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    # Last standalone number-like token.
    numbers = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if numbers:
        return numbers[-1]
    return cleaned.strip()


def golden_answer_matches(generated: str, golden: str) -> bool:
    g = golden.strip()
    if not g:
        return True
    extracted = extract_boxed_or_final_number(generated)
    return g in extracted or g in generated or extracted in g


def parse_content_identifier(text: str) -> str:
    payload = extract_json_payload(text)
    if isinstance(payload, dict):
        value = payload.get("content_identifier")
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("missing content_identifier")


def parse_conclusions(text: str, *, max_items: int) -> list[dict[str, str]]:
    payload = extract_json_payload(text)
    if isinstance(payload, dict):
        for key in ("conclusions", "items", "results", "data"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            if "conclusion" in payload and "R" in payload:
                payload = [payload]
    if not isinstance(payload, list):
        raise ValueError("conclusions response is not a JSON array")
    results: list[dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        conclusion = item.get("conclusion")
        relation = item.get("R", item.get("r"))
        if not isinstance(conclusion, str) or not conclusion.strip():
            continue
        if not isinstance(relation, str) or not relation.strip():
            continue
        results.append({"conclusion": conclusion.strip(), "R": relation.strip()})
        if len(results) >= max_items:
            break
    if not results:
        raise ValueError("no valid conclusions parsed")
    return results


def parse_generated_question(text: str) -> str:
    payload = extract_json_payload(text)
    if isinstance(payload, dict):
        for key in ("Q", "q", "question"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    raise ValueError("missing generated question Q")


def parse_cleaned_qa(text: str) -> dict[str, str]:
    payload = extract_json_payload(text)
    if not isinstance(payload, dict):
        raise ValueError("clean QA response is not a JSON object")
    question = payload.get("question")
    refined = payload.get("refined_answer")
    original = payload.get("original_answer", "")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("clean QA missing question")
    if not isinstance(refined, str) or not refined.strip():
        raise ValueError("clean QA missing refined_answer")
    if not isinstance(original, str):
        original = str(original)
    return {
        "question": question.strip(),
        "original_answer": original.strip(),
        "refined_answer": refined.strip(),
    }


def parse_recall_score(text: str) -> int:
    payload = extract_json_payload(text)
    if isinstance(payload, dict):
        raw = payload.get("answer_score", payload.get("score"))
        if isinstance(raw, bool):
            raise ValueError("invalid recall score type")
        if isinstance(raw, (int, float)):
            score = int(raw)
        elif isinstance(raw, str) and raw.strip().isdigit():
            score = int(raw.strip())
        else:
            raise ValueError("missing answer_score")
        # Map upstream 0/1/2 to keep semantics: treat 2 as full match (=1 for keep filters).
        if score >= 2:
            return 1
        if score <= 0:
            return 0
        return 1 if score >= 1 else 0
    match = re.search(r"\b([012])\b", strip_think_blocks(text))
    if not match:
        raise ValueError("unable to parse recall score")
    score = int(match.group(1))
    return 1 if score >= 1 else 0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common: dict[str, int] = {}
    for token in pred_tokens:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in ref_tokens:
        count = common.get(token, 0)
        if count > 0:
            overlap += 1
            common[token] = count - 1
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def heuristic_sql_difficulty(sql: str) -> str:
    upper = sql.upper()
    joins = len(re.findall(r"\bJOIN\b", upper))
    subqueries = upper.count("SELECT") - 1
    aggregates = len(
        re.findall(r"\b(COUNT|SUM|AVG|MIN|MAX|GROUP BY|HAVING)\b", upper)
    )
    score = joins + max(0, subqueries) + (1 if aggregates else 0)
    if score <= 0:
        return "easy"
    if score <= 2:
        return "medium"
    return "hard"
