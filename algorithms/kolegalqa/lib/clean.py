from __future__ import annotations

import html
import re
from collections import deque

FOOTER = re.compile(r"\n?저장\n페이스북\n트위터\n카카오톡")
MOLEG_HEADER = re.compile(r"법령해석 사례.*?인쇄", re.DOTALL)
MOLEG_FOOTER = re.compile(r"※ 법제처 법령해석의 효력 등에 대한 안내.*?$", re.DOTALL)
MOLEG_EXTRACT = re.compile(
    r"(?P<title>.+?)"
    r"안건번호\s*(?P<case_id>[0-9]{2}-[0-9]{4})\s*"
    r"회신일자\s*(?P<reply_date>[0-9]{4}-[0-9]{2}-[0-9]{2})\s*"
    r"1\.\s*질의요지\s*(?P<question>.+?)"
    r"2\.\s*(?:회답|회신)\s*(?P<answer>.+?)"
    r"3\.\s*이유\s*(?P<reason>.+)",
    re.DOTALL,
)

UNICODE_MAP = {
    "①": "(1)", "②": "(2)", "③": "(3)", "④": "(4)", "⑤": "(5)",
    "「": "<LAW>", "」": "</LAW>", "｢": "<LAW>", "｣": "</LAW>",
    "“": '"', "”": '"', "‘": "'", "’": "'",
    "ㆍ": "·", "‧": "·", "∼": "~", "～": "~",
    "㎡": "m^2", "℃": "°C", "→": "→", "->": "→",
    "\xa0": " ", "％": "%",
}

EFPL_MAP = {
    "가정법률": "민사법",
    "교통_운전": "형사법",
    "국가_지자체": "행정법",
    "국방_보훈": "행정법",
    "근로_노동": "노동법",
    "금융_금전": "상법",
    "무역_출입국": "국제법",
    "문화_여가생활": "행정법",
    "민형사_소송": "민사소송법",
    "복지": "행정법",
    "부동산_임대차": "민사법",
    "사업": "상법",
    "사회안전_범죄": "형사법",
    "소비자": "상법",
    "아동청소년_교육": "행정법",
    "정보통신_기술": "행정법",
    "창업": "상법",
    "환경_에너지": "환경법",
    "Family Law": "Civil Law",
}


def strip_html(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"(?is)<(script|style|table|img)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?is)<img[^>]*>", " ", text)
    text = re.sub(r"(?is)<br\s*/?>", "\n", text)
    text = re.sub(r"(?is)</p>", "\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_unicode(text: str) -> str:
    for src, dst in UNICODE_MAP.items():
        text = text.replace(src, dst)
    return text


def infer_hierarchy(text: str) -> str:
    stack = deque()
    result = []
    number_dot = re.compile(r"^(\d+\.\s)")
    number_paren = re.compile(r"^(\(\d+\))")
    symbols = "◇☞▪•·⦁・√-⁃□￭◈"
    symbol_pat = re.compile(r"^([" + re.escape(symbols) + "])")
    bullets = ["-", "*", "+"]
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        marker_type = "text"
        marker = ""
        content = line
        m_dot = number_dot.match(line)
        m_par = number_paren.match(line)
        m_sym = symbol_pat.match(line)
        if m_dot:
            marker_type, marker, content = "num_dot", m_dot.group(1).strip(), line[m_dot.end():].strip()
        elif m_par:
            marker_type, marker, content = "num_par", m_par.group(1).strip(), line[m_par.end():].strip()
        elif m_sym:
            marker_type, marker, content = "symbol", m_sym.group(1), line[m_sym.end():].strip()
        key = marker if marker_type == "symbol" else marker_type
        if marker_type != "text":
            if key in stack:
                while stack and stack[-1] != key:
                    stack.pop()
            else:
                stack.append(key)
        level = max(len(stack) - 1, 0)
        if marker_type == "text":
            result.append(content)
        elif marker_type == "symbol":
            result.append(f"{'  ' * level}{bullets[level % len(bullets)]} {content}")
        else:
            result.append(f"{'  ' * level}{marker} {content}")
    return "\n".join(result)


def parse_moleg(content: str) -> dict:
    text = MOLEG_HEADER.sub("", content)
    text = MOLEG_FOOTER.sub("", text)
    match = MOLEG_EXTRACT.search(text)
    if not match:
        return {}
    parsed = {k: v.strip() for k, v in match.groupdict().items()}
    return parsed


def map_category(source: str, original: str, current: str) -> str:
    if current and current not in {"-", ""}:
        return current
    if source == "EFPL":
        return EFPL_MAP.get(original, original or "기타")
    if source == "KLAC":
        return original or "기타"
    return current or original or "-"
