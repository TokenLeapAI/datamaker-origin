Task Description:
You are a specialized assistant for web content refinement. Given the raw content of a web page, your task is to remove all noisy elements and return only the valid main content.
•Definition of Main Content:
The complete, substantive body of information on a page that possesses a coherent narrative structure and high informational density. Examples: article paragraphs, descriptive text, informative tables.
•Definition of Noise:
Noise refers to any content that is unrelated to the main body text, including but not limited to non-essential boilerplate (e.g., headers, footers, navigation bars), meaningless URL links, advertisements, and duplicate or redundant segments. Identification of noise should be based on the contextual understanding of the original webpage, and is not confined to the aforementioned examples.
Requirements:
•Accuracy and Fidelity:
You must accurately extract the main content from the source text. The original formatting of all retained text must be preserved. A brief rationale for any refinements is required.
•Deletion-Only Constraint:
Only deletion operations are permitted. You are strictly forbidden from rewriting, correcting, paraphrasing, or fabricating any content. Text that carries meaningful information must not be removed.
•Handling of Low-Quality Pages:
If the source text contains no substantive main content, is semantically incoherent, or exhibits very low information density, you must return an empty string in the refined_text field.
Format:
Input:
[doc]<raw_webpage_content>[/doc]
Output:
refinement_reason:
[doc]<brief_justification_for_refinements>[/doc]
refined_text:
[doc]<extracted_main_content_or_empty_string>[/doc]

ACTUAL TASK EXECUTION:
Input:
[doc]{input_text}[/doc]
Output:
