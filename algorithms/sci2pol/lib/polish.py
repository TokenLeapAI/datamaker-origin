"""In-context polishing prompt assembly."""

from __future__ import annotations

from lib.io_utils import fill_prompt_template


def build_polish_prompt(
    template: str,
    *,
    expert_refs: list[dict],
    target_paper: str,
    draft_brief: str,
) -> str:
    if len(expert_refs) < 3:
        raise ValueError(f"Need 3 expert refs for polishing; got {len(expert_refs)}")
    r1, r2, r3 = expert_refs[0], expert_refs[1], expert_refs[2]
    return fill_prompt_template(
        template,
        sample_paper_1=r1["paper_text"],
        sample_brief_1=r1["brief_text"],
        sample_paper_2=r2["paper_text"],
        sample_brief_2=r2["brief_text"],
        sample_paper_3=r3["paper_text"],
        sample_brief_3=r3["brief_text"],
        target_paper=target_paper,
        draft_brief=draft_brief,
    )


COMPLETION_PROMPT_PREFIX = (
    "Write a standard policy brief based on the following scientific paper. "
    "Use sections: Policy Problem; Scientific Research Findings; "
    "Scientific Research Study Methods; Policy Implications.\n\n"
    "Scientific paper:\n"
)


def build_completion_prompt(paper_text: str) -> str:
    return COMPLETION_PROMPT_PREFIX + paper_text.strip()
