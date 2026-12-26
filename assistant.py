"""The AI layer. Two small steps, so the AI never does the maths:

1. ROUTE: the AI reads the question and picks one risk_engine function plus its arguments (as JSON).
2. EXPLAIN: Python runs that function, then the AI explains the result using only those numbers.
"""
from __future__ import annotations

import json
import re

from risk_engine import TOOLS, RiskEngine

DEFAULT_MODEL = "gemini-3.5-flash-lite"

ROUTER_PROMPT = """You route questions about a ₹10 lakh Nifty 50 equity portfolio to ONE risk calculation.
Reply with JSON only, no other text: {{"tool": "<name>", "args": {{...}}}}
If the question is not about this portfolio's risk (for example investment advice, stock tips, other assets,
or anything unrelated), reply {{"tool": "none", "args": {{}}}}.

Available tools:
{tools}

Rules:
- Confidence as a decimal (0.95 or 0.99). Shocks as signed percent numbers (a 20% fall is -20).
- Dates as YYYY-MM-DD. Today's data date is {as_of}.
- If the user asks about VaR without a method or level, use var with confidence 0.99 and method historical."""

EXPLAIN_PROMPT = """You are a market risk analyst explaining results to a risk manager.
Answer the question using ONLY the numbers in the calculation result. Never invent, estimate or recalculate numbers.
Write rupee amounts in full with the ₹ sign and commas (for example ₹27,366), never in lakh shorthand.
Keep it to 2-4 short sentences, in plain English. If helpful, say in one phrase what the measure means.
Do not give buy or sell advice. If the result contains an "error", explain the problem politely."""

DECLINE = ("I can only answer questions about this portfolio's market risk, such as VaR, stress tests, "
           "sector risk, backtesting or limits. I can't give investment advice or answer other questions.")


class GeminiLLM:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, system: str, prompt: str) -> str:
        # Newer Gemini API (interactions) first; fall back to the older generate_content call.
        try:
            out = self.client.interactions.create(model=self.model, system_instruction=system, input=prompt)
            return out.output_text
        except Exception as first_error:
            try:
                from google.genai import types
                out = self.client.models.generate_content(
                    model=self.model, contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=system, temperature=0))
                return out.text
            except Exception:
                raise first_error


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {"tool": "none", "args": {}}
    try:
        d = json.loads(m.group(0))
        return {"tool": str(d.get("tool", "none")), "args": d.get("args") or {}}
    except json.JSONDecodeError:
        return {"tool": "none", "args": {}}


class RiskAssistant:
    def __init__(self, engine: RiskEngine, llm):
        self.engine = engine
        self.llm = llm
        tools = "\n".join(f"- {k}: args {json.dumps(v['args'])}. Use for {v['use_for']}." for k, v in TOOLS.items())
        self.router_prompt = ROUTER_PROMPT.format(tools=tools, as_of=engine.as_of)

    def route(self, question: str) -> dict:
        return _parse_json(self.llm.generate(self.router_prompt, question))

    def run_tool(self, tool: str, args: dict) -> dict:
        if tool not in TOOLS:
            return {"error": f"Unknown calculation '{tool}'."}
        allowed = set(TOOLS[tool]["args"])
        clean = {k: v for k, v in (args or {}).items() if k in allowed and v not in (None, "")}
        try:
            return getattr(self.engine, tool)(**clean)
        except Exception as e:  # bad arguments from the AI
            return {"error": f"The calculation could not run: {e}"}

    def ask(self, question: str) -> dict:
        r = self.route(question)
        if r["tool"] == "none":
            return {"question": question, "tool": "none", "args": {}, "result": None, "answer": DECLINE}
        result = self.run_tool(r["tool"], r["args"])
        prompt = f"Question: {question}\n\nCalculation used: {r['tool']}({json.dumps(r['args'])})\nResult:\n{json.dumps(result, indent=1)}"
        answer = self.llm.generate(EXPLAIN_PROMPT, prompt).strip()
        return {"question": question, "tool": r["tool"], "args": r["args"], "result": result, "answer": answer}
