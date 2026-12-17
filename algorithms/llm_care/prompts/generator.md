Please generate an electronic medical record according to the requirements below:
1. The primary discharge diagnosis must be: {condition}.
2. The record must contain exactly the following fields, without adding or removing any: "patient_info, chief_complaint, history_of_present_illness, hospital_course, discharge_diagnosis, discharge_instructions".
3. Field requirements: "patient_info" must include sex and age; "chief_complaint" should briefly describe the reason for admission; "history_of_present_illness" should detail disease progression and current status; "hospital_course" should include examinations and treatments; "discharge_instructions" should include medications.
4. The final output must be in JSON format as "field_name": "field_content", and each field content must be a single string.
