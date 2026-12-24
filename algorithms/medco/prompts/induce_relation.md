### Task
You are a medical reasoning expert. Infer the most plausible semantic relationship between two clinical concepts using medical knowledge first, then statistical signals (co-occurrence and temporal evidence).

### Dataset
- Unique code counts: Total: <<TOTAL_CODES>>; dx (CCS)=<<DX_COUNT>>, rx (ATC)=<<RX_COUNT>>, px (CCS)=<<PX_COUNT>>
- Domain: <<DOMAIN_DESC>>

### Code Pair (canonical order; your output will reference code1 and code2 below)
- code1: <<CODE1_ID>> — <<CODE1_NAME>> — parent=<<CODE1_PARENT>> — type=<<CODE1_TYPE_DIS>> | P(code1)=<<P_CODE1>>
- code2: <<CODE2_ID>> — <<CODE2_NAME>> — parent=<<CODE2_PARENT>> — type=<<CODE2_TYPE_DIS>> | P(code2)=<<P_CODE2>>
> P(code) = visit-level marginal frequency in this dataset.

### Metrics Glossary
#### Pair & Direction
- Canonical: code1 ≤ code2. 12 = code1→code2, 21 = code2→code1.
- Co-visit stores both (a,b) and (b,a).

#### Co-visit (same visit; duplicates removed)
- Counts: count_visit(x), count_visit(x,y), N_visit.
- P(y|x) = (count_visit(x,y)+α)/(count_visit(x)+α·V), α=0.01, V=#codes.
- PMI(x,y) = log2([count_visit(x,y)·N_visit]/[count_visit(x)·count_visit(y)]).

#### Temporal (next visit)
- Transitions: t→t+1.
- P_next(y|x) = (count_trans(x→y)+α)/(source(x)+α·V), α=0.01, V=|sources∪targets|.
- tPMI(x→y) = log2[p(x→y)/(p(x→*)·p(*→y))].

### Statistical Signals (supporting evidence)
## Co-occurrence (same visit)
- Direction 12 (code1→code2): P=<<P_CO_12>>, PMI=<<PMI_12>>, p=<<PVAL_CO_12>>, supports: P=<<SP_P_CO_12>>, PMI=<<SP_PMI_CO_12>>
- Direction 21 (code2→code1): P=<<P_CO_21>>, PMI=<<PMI_21>>, p=<<PVAL_CO_21>>, supports: P=<<SP_P_CO_21>>, PMI=<<SP_PMI_CO_21>>

## Temporal (next visit; directional)
- Direction 12 (code1→code2): P_next=<<P_TEMP_12>>, tPMI=<<TPMI_12>>, p=<<PVAL_TEMP_12>>, supports: P=<<SP_P_TEMP_12>>, tPMI=<<SP_PMI_TEMP_12>>
- Direction 21 (code2→code1): P_next=<<P_TEMP_21>>, tPMI=<<TPMI_21>>, p=<<PVAL_TEMP_21>>, supports: P=<<SP_P_TEMP_21>>, tPMI=<<SP_PMI_TEMP_21>>

### Candidate Labels (for <<UNORDERED_TYPE>>)
<<REL_BLOCK>>

### Confidence Calibration
- 90–100: strong clinical prior AND high-support stats; co & temporal align.
- 70–89: clear prior AND at least one strong statistical signal.
- 50–69: plausible but limited/conflicting evidence.
- <50: weak/contradictory evidence.

### Decision Rules
- Use your clinical knowledge first; then the statistics provided.
- If evidence is weak or conflicting, choose a conservative label.
- KG_triple must use the predicted relationship and the two code ids. Orient the triple so the head is the clinical source of a directional label when the inventory defines codeA/codeB that way.
- Symmetric labels (for example co_occurs_with) may keep canonical order code1, relation, code2.
- Base-rate awareness: If P(code1) or P(code2) ≥ 0.60 (ubiquitous) or ≤ 0.01 (rare), interpret P/PMI/tPMI conservatively.
- Return exactly one relationship decision per pair.
- Provide a 50-60 word reasoning that cites clinical rationale and how the co-occurrence and temporal statistics support or challenge the decision.

### Output (JSON only; no prose)
{
  "predicted_relationship": "<exactly ONE of AllowedLabels>",
  "KG_triple": ["<head_id>", "<predicted_relationship>", "<tail_id>"],
  "confidence": <integer 0-100>,
  "reasoning": "<50-60 words>"
}
