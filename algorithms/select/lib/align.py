"""Longest-matching-segments alignment from SELECT Appendix B."""

from __future__ import annotations

from typing import Iterable


Match = tuple[int, int, int, int]  # s, e, hat_s, hat_e  (end exclusive)


def longest_match_len(source: str, target: str) -> int:
    n = min(len(source), len(target))
    i = 0
    while i < n and source[i] == target[i]:
        i += 1
    return i


def find_longest_match_segments(source: str, target: str, l_min: int) -> list[Match]:
    """Algorithm 1. Indices are 0-based; ends are exclusive."""
    matches: list[Match] = []
    i = 0
    j = 0
    while i < len(target) and j < len(source):
        starts = [p for p in range(j, len(source)) if source[p] == target[i]]
        best_len = 0
        best_p = -1
        for p in starts:
            length = longest_match_len(source[p:], target[i:])
            if length > best_len:
                best_len = length
                best_p = p
        if best_len >= l_min and best_p >= 0:
            matches.append((best_p, best_p + best_len, i, i + best_len))
            i += best_len
            j = best_p + best_len
        else:
            i += 1
    return matches


def _covers_target(matches: list[Match], target_len: int) -> bool:
    if target_len == 0:
        return True
    if not matches:
        return False
    covered = [False] * target_len
    for _, _, hs, he in matches:
        for k in range(max(0, hs), min(target_len, he)):
            covered[k] = True
    return all(covered)


def classify_alignment(
    source: str,
    target: str,
    matches: list[Match],
    delta_max: int,
) -> tuple[str, str, list[Match]]:
    """Return (case, adjusted_target, adjusted_matches)."""
    if _covers_target(matches, len(target)):
        return "aligned", target, matches

    if len(matches) < 2:
        return "unaligned", target, matches

    adjusted = list(target)
    new_matches: list[Match] = [matches[0]]
    for prev, cur in zip(matches, matches[1:]):
        src_gap = cur[0] - prev[1]
        tgt_gap = cur[2] - prev[3]
        if abs(src_gap - tgt_gap) > delta_max or src_gap < 0 or tgt_gap < 0:
            return "unaligned", target, matches
        replacement = source[prev[1] : cur[0]]
        # Rewrite the target gap in-place only when lengths match; otherwise
        # rebuild from pieces after the scan.
        new_matches.append(cur)

    # Rebuild adjusted target: original matched spans plus source gap text.
    pieces: list[str] = []
    rebuilt: list[Match] = []
    cursor_src = matches[0][0]
    first = True
    for idx, (s, e, hs, he) in enumerate(matches):
        if not first:
            prev = matches[idx - 1]
            pieces.append(source[prev[1] : s])
        pieces.append(source[s:e])
        first = False
        cursor_src = e
    adjusted_text = "".join(pieces)
    # Recompute exclusive target indices on the adjusted string.
    pos = 0
    rebuilt = []
    first = True
    for idx, (s, e, _, _) in enumerate(matches):
        if not first:
            prev = matches[idx - 1]
            pos += len(source[prev[1] : s])
        start = pos
        pos += e - s
        rebuilt.append((s, e, start, pos))
        first = False
    if not _covers_target(rebuilt, len(adjusted_text)):
        return "unaligned", target, matches
    return "adjusted", adjusted_text, rebuilt


def kept_char_spans(matches: Iterable[Match]) -> list[tuple[int, int]]:
    return [(s, e) for s, e, _, _ in matches]
