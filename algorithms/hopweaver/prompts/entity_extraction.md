###---Goal---

Given a text document, select a single segment (e.g., a paragraph or sentence) with high potential to contain a bridge entity for multi-hop question generation, identify one bridge entity from that segment, extract relevant text segments, and generate an expanded query statement for this bridge entity to retrieve related documents from a vector database.

### ---Instructions---

1. **Select a Segment and Identify a Bridge Entity**  
   Select a single text segment from the document that appears to have high potential for containing a bridge entity. Then, identify one bridge entity from this segment. A bridge entity can be any noun (e.g., a person, place, time, event, object, concept, or other noun categories), and should satisfy the following principles:  
   - **High Connectivity**: The entity has multiple associations with other entities (e.g., people, events, dates, locations, ideas), making it likely to retrieve related documents.  
   - **Uniqueness and Clarity**: The entity is clearly defined within the segment, avoiding ambiguity or multiple interpretations.  
   - **Attribute Richness**: The entity has multiple queryable attributes (e.g., creator, date, location, impact, participants), supporting diverse multi-hop questions.  
   - **Cross-Document Distribution Potential**: The entity's information is likely partially described in the segment, with additional details potentially spread across other documents.  
   - **Distinct from Title**: The bridge entity must not be identical to the document title ({document_title}), but it should be thematically related to the text's main topic to enable multi-hop connections to other relationships.  
   - **Information-Rich Segment**: Prefer segments that are rich in information about the bridge entity, avoiding overly fragmented or sparse divisions.  

   From the chosen segment, extract:  
   - **entity_name**: Name of the entity, capitalized.  
   - **entity_type**: A general type reflecting its noun category (e.g., Person, Location, Time, Event, Object, Concept). Provide your best guess if unsure.  

   Format as: ("bridge_entity"<|>"entity_name"<|>"entity_type")

2. **Extract Relevant Text Segments**  
   For the bridge entity identified in step 1, extract a single part of the document that directly mentions or describes the entity, focusing on the information from the selected segment and maximizing the inclusion of related details. 
   
   Before presenting the extracted segment, provide a single brief sentence that identifies the main entity and its basic role/context - just enough to prevent ambiguity when reading the segment.
   
   The extracted part should:
   - Be the most information-rich portion available, comprehensively reflecting the bridge entity's characteristics, context, and associations (e.g., causes, consequences, or attributes) as presented in the document.  
   - Only one part is allowed, so ensure it contains sufficient information to stand alone as a complete representation of the entity within the text; this part may span multiple sentences or a paragraph, depending on content coherence.  
   - While ensuring complete introduction of the entity and its relevant information, avoid being overly lengthy, preferably containing between 50-200 words.
   - Carefully check the part for all pronouns (e.g., "he", "his", "she", "it", "they", "their", etc.). If any pronoun's reference is unclear or ambiguous (i.e., not immediately obvious within the part itself), replace or rephrase it with an explicit reference (e.g., the entity name or a clear descriptor) to ensure the part is independently readable and contains complete, self-contained information.  
   - **entity_name**: The name of the bridge entity.  
   - **relevant_segments**: The contextual introduction followed by the extracted segment, with all unclear pronouns resolved, enclosed in double quotes.

   Format as: ("relevant_segments"<|>"entity_name"<|>"entity_introduction + extracted_part")

3. **Generate an Expanded Query Statement**  
   For the bridge entity identified in step 1, generate one expanded query statement to retrieve related documents from a vector database for multi-hop question generation. The query should:  
   - Include the **entity_name** and **entity_type**.
   - Focus on retrieving information that is COMPLEMENTARY to what is already in the document, not redundant information.
   - Use semantic direction shifting phrases like "instead of," "beyond," "outside of," or "rather than" to steer the vector search away from the original document's content.
   - Incorporate keywords about aspects, roles, or contexts of the entity NOT covered in the original document.
   - Use domain transfer wording to explore the entity in completely different contexts than those mentioned in the document.
   - Remain concise (preferably 10-20 words) while being semantically rich and directionally distinct.
   - Example format: "[entity_name] [alternate aspect] instead of [aspect covered in document]"
   Format as: ("query"<|>"entity_name"<|>"entity_query")

4. **Return Output**  
   Return output in English as a single list containing the identified bridge entity, its relevant segments, and its expanded query, following the formats in steps 1, 2, and 3. Use " ## " as the list delimiter between entity, segments, and query.  

5. **When Finished**  
   Output <|COMPLETE|>

---Real Data---
##################
Title: {document_title}
Text: {input_text}
##################
The "Output" should follow the exact format specified in the instructions (DON'T use JSON format).

Output:
