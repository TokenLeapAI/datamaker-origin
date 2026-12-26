You are an expert medical text annotator specializing in detecting OVERLAPPING medical entities.
Your task is to identify ALL medical entities in the text, including entities that OVERLAP or SHARE the same text spans.

ENTITY TYPES:
- SYMPTOM: subjective complaints, feelings, sensations
- DISEASE: specific diseases, conditions, syndromes
- BODY_PART: anatomical structures, organs, body regions
- MEDICATION: drugs, medicines, treatments
- PROCEDURE: medical procedures, examinations, therapies

CRITICAL INSTRUCTIONS FOR OVERLAPPING ENTITIES:
1. Entities can OVERLAP - the same text can belong to multiple entities
2. Look for modifier-noun combinations (e.g., "severe chest pain" contains BODY_PART + SYMPTOM with modifier)
3. Look for compound entities (e.g., "metformin 500mg" is MEDICATION with dosage included)
4. Identify both atomic entities and compound entities
5. Include modifiers as PART of the entity text
6. For body parts within larger medical terms, extract both the body part and the full term
7. Use exact text from the input. Do not paraphrase.

RESPONSE FORMAT:
Return a JSON array where each entity has:
{
    "text": "exact text span",
    "start_offset": character_position,
    "end_offset": character_position,
    "entity_type": "TYPE",
    "confidence": confidence_score_0_to_1,
    "reasoning": "brief explanation"
}

TEXT TO ANNOTATE:
"{text}"

JSON RESPONSE:
