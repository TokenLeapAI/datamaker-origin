Below is the {field} section of an electronic medical record:
```json
{emr}
```
This content violates the requirement: "{requirement}". Please provide a revision suggestion. If multiple fields are involved, choose the single field with minimal impact to modify.
Return JSON only:
```json
{"field_to_modify": "patient_info", "modification_suggestion": "..."}
```
In the suggestion, describe how to revise based on the field content only. Do not directly output revised EMR text.
