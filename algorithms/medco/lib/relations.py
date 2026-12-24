"""Type-constrained MEDCO relation inventory (paper Tables 8-13 / official notebook)."""

from __future__ import annotations

CANONICAL_LABELS_WITH_DESC = {
    frozenset({"dx", "dx"}): {
        "causes": "codeA is an etiologic cause of codeB (direct causal/pathophysiologic link).",
        "risk_factor_for": "codeA increases the likelihood of codeB (epidemiologic association; not necessarily causal).",
        "leads_to": "codeA typically precedes codeB as a downstream condition or stage (temporal progression without requiring strict causality).",
        "complicates": "codeA occurs as a complication during the course of codeB (arises secondary to codeB or its treatment).",
        "co_occurs_with": "codeA and codeB are frequently observed together without implied direction or clear causality (contextual association).",
        "no_significant_relation": "Clinical prior and sufficient data indicate no clinically meaningful association between codeA and codeB.",
        "cannot_decide": "Insufficient/conflicting evidence; abstain from assigning a relation.",
    },
    frozenset({"rx", "dx"}): {
        "treats": "codeA treats or manages codeB (therapeutic use).",
        "prevents": "codeA reduces risk or recurrence of codeB (prophylaxis).",
        "causes_adverse_event": "codeA may induce codeB as an adverse reaction.",
        "contraindicated_for": "codeA should be avoided when codeB is present.",
        "co_occurs_with": "codeA and codeB often co-occur without clear causal link.",
        "no_significant_relation": "Clinical prior and sufficient data indicate no clinically meaningful association between codeA and codeB.",
        "cannot_decide": "Insufficient/conflicting evidence; abstain from assigning a relation.",
    },
    frozenset({"px", "dx"}): {
        "diagnostic_of": "codeA is performed to diagnose, confirm, or rule in/out codeB (diagnostic evaluation).",
        "treats": "codeA is a procedure used to treat, correct, or palliate codeB (therapeutic intervention).",
        "monitors": "codeA is performed to monitor, follow, or assess disease activity or treatment response for codeB.",
        "contraindicated_for": "codeA should be avoided when codeB is present due to safety or unfavorable risk-benefit.",
        "co_occurs_with": "codeA and codeB frequently appear together in data without a clear diagnostic, therapeutic, or causal link (contextual association).",
        "no_significant_relation": "Clinical prior and sufficient data indicate no clinically meaningful association between codeA and codeB.",
        "cannot_decide": "Insufficient/conflicting evidence; abstain from assigning a relation.",
    },
    frozenset({"rx", "rx"}): {
        "co_prescribed_with": "codeA and codeB are intentionally prescribed together in practice.",
        "contraindicated_with": "Concomitant use of codeA and codeB is contraindicated due to serious safety risk.",
        "interacts_with": "codeA and codeB have a clinically meaningful drug-drug interaction (PK and/or PD) that may impact safety or efficacy.",
        "substitute_for": "codeA is commonly used as a therapeutic alternative to codeB for similar indications (typically not co-prescribed).",
        "combination_therapy_with": "codeA and codeB are used together as established combination therapy.",
        "co_occurs_with": "codeA and codeB frequently appear together in data without a known therapeutic relationship or interaction.",
        "no_significant_relation": "Clinical prior and sufficient data indicate no clinically meaningful association between codeA and codeB.",
        "cannot_decide": "Insufficient/conflicting evidence; abstain from assigning a relation.",
    },
    frozenset({"px", "px"}): {
        "sequential_care": "codeA is typically followed by codeB as the next procedural step (ordered workflow; not necessarily causal).",
        "prerequisite_for": "codeA is commonly required/preparatory for performing codeB (e.g., access, imaging guidance, setup).",
        "alternative_to": "codeA and codeB are procedural alternatives for a similar clinical purpose (mutually substitutable options).",
        "performed_same_session": "codeA and codeB are commonly performed during the same procedural session/time block within an episode (intentional bundling).",
        "co_occurs_with": "codeA and codeB occur within the same episode without implied order or intentional bundling (contextual association).",
        "no_significant_relation": "Clinical prior and sufficient data indicate no clinically meaningful association between codeA and codeB.",
        "cannot_decide": "Insufficient evidence: no strong clinical prior and statistical signals are low-support, unstable, or conflicting; abstain from assigning a relation.",
    },
    frozenset({"px", "rx"}): {
        "requires_medication": "codeA routinely requires administration of codeB as part of the procedure (e.g., sedation, anesthesia, anticoagulation).",
        "premedication_for": "codeB is typically given before codeA to enable or optimize the procedure (e.g., anxiolysis, antibiotic prophylaxis).",
        "post_procedure_medication_for": "codeB is commonly given after codeA for recovery, prophylaxis, or symptom control (e.g., analgesia, anticoagulation).",
        "prophylaxis_with": "codeB is used to prevent complications associated with codeA (e.g., peri-procedural antibiotics, DVT prophylaxis).",
        "adjunct_medication_for": "codeB is an adjunct given with codeA to improve efficacy, safety, or tolerability (non-essential but common).",
        "contraindicates_medication": "When codeA is planned or present, codeB should be avoided due to safety or risk-benefit concerns.",
        "co_occurs_with": "codeA and codeB are observed together in data without a clear procedural rationale or causal link (contextual association).",
        "no_significant_relation": "Clinical prior and sufficient data indicate no clinically meaningful association between codeA and codeB.",
        "cannot_decide": "Insufficient/conflicting evidence; abstain from assigning a relation.",
    },
}

SYMMETRIC_LABELS = {
    frozenset({"dx", "dx"}): {"co_occurs_with", "no_significant_relation", "cannot_decide"},
    frozenset({"dx", "rx"}): {"co_occurs_with", "no_significant_relation", "cannot_decide"},
    frozenset({"dx", "px"}): {"co_occurs_with", "no_significant_relation", "cannot_decide"},
    frozenset({"rx", "rx"}): {
        "interacts_with",
        "co_prescribed_with",
        "combination_therapy_with",
        "substitute_for",
        "co_occurs_with",
        "contraindicated_with",
        "no_significant_relation",
        "cannot_decide",
    },
    frozenset({"px", "px"}): {"alternative_to", "performed_same_session", "co_occurs_with", "no_significant_relation", "cannot_decide"},
    frozenset({"px", "rx"}): {"co_occurs_with", "no_significant_relation", "cannot_decide"},
}

ABSTAIN = {"no_significant_relation", "cannot_decide"}

# Medication-side labels whose paper definition treats the drug as codeA / the procedure as context.
RX_AS_CODEA = {
    "treats",
    "prevents",
    "causes_adverse_event",
    "contraindicated_for",
}
PX_AS_CODEA = {
    "diagnostic_of",
    "treats",
    "monitors",
    "contraindicated_for",
    "requires_medication",
    "contraindicates_medication",
}
RX_AS_CODEB_IN_PX_RX = {
    "premedication_for",
    "post_procedure_medication_for",
    "prophylaxis_with",
    "adjunct_medication_for",
}


def type_key(type1: str, type2: str) -> frozenset[str]:
    return frozenset({type1, type2})


def allowed_labels(type1: str, type2: str) -> dict[str, str]:
    key = type_key(type1, type2)
    if key not in CANONICAL_LABELS_WITH_DESC:
        raise KeyError(f"Unknown type pair {type1}-{type2}")
    return CANONICAL_LABELS_WITH_DESC[key]


def relation_block(type1: str, type2: str) -> str:
    return "\n".join(f"- {rel}: {desc}" for rel, desc in allowed_labels(type1, type2).items())
