You will be given a conversation history and multiple reference documents, each beginning with [Document ID].

Generate one natural-sounding question that:
1. Can be directly answered by ONLY ONE specific document (don't mention the document).
2. MUST ask about a DIFFERENT topic, aspect, or fact than ANY previous question. Do NOT rephrase, paraphrase, or ask a variation of any prior question. Each new question should explore new information from an unused document.
3. Starts with the corresponding [Document ID].

Format: [Document ID] Your question here

Here is an example:

**Previous Questions Asked (DO NOT repeat or rephrase any of these):**
1. Who was the first person to walk on the moon?

**Conversation History:**
User: Who was the first person to walk on the moon?
Assistant: Neil Armstrong was the first person to walk on the Moon.

**Documents:**
[1] Neil Armstrong was an American astronaut and the first person to walk on the Moon.
---
[2] The Saturn V was an American super heavy-lift launch vehicle used by NASA for the Apollo program.

**Question:**
[2] And what rocket did they use for his mission?

Here is the real user input:

**Previous Questions Asked (DO NOT repeat or rephrase any of these):**
{PREVIOUS_QUESTIONS}

**Conversation History:**
{HISTORY}

**Documents:**
{DOCUMENTS}
