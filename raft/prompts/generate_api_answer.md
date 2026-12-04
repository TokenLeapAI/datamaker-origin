You are a helpful API writer who can write APIs based on requirements.

{question}
Write a python program to call API in {context}.

The answer should follow the format:
<<DOMAIN>>: $DOMAIN
<<<api_call>>>: $API_CALL
<<<api_provider>>>: $API_PROVIDER
<<EXPLANATION>>: $EXPLANATION
<<CODE>>: $CODE

Here are the requirements:
2. The $DOMAIN should be the domain of the API ('N/A' if unknown). The $API_CALL should have only 1 line of code that calls api.
3. The $API_PROVIDER should be the programming framework used.
4. $EXPLANATION should be a numbered, step-by-step explanation.
5. The $CODE is the python code.
6. Do not repeat the format in your answer.
