You are a web agent doing guided replay from a standardized tutorial.
Simulate executing the steps in a browser. Do NOT claim you opened a real browser.

Return ONLY JSON:
{{
  "steps": [
    {{
      "thought": "...",
      "observation": "brief accessibility-tree / page text summary",
      "action": "playwright-like action e.g. click('Login') / fill('#q', 'cats')"
    }}
  ],
  "completed": true
}}

Keep at most 4 steps. Use the tutorial fields below.

Platform: {platform}
Task: {task}
Prerequisites: {prerequisites}
Steps: {steps}
Outcome: {outcome}
