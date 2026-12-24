Generate one multi-turn tool-use trajectory grounded in the text, workflows, and tools.
Include a system prompt, at least two user turns, assistant tool calls, and tool responses.
Return ONLY JSON:
{"system":"...","tools":[...],"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"...","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"..."}]}

Text:
{text}
Workflows/tools:
{extract_json}
