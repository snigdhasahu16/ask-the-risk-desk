"""Accuracy test for the AI risk assistant.

For each question, the correct answer is calculated by the risk engine itself, then compared with:
  1. Routing: did the AI pick the right calculation?
  2. Answer:  does the AI's written answer contain the right number (within 0.5%) or the right name?

Run from the project folder:
    GEMINI_API_KEY=your_key python eval/run_eval.py
Outputs eval/eval_results.csv (one row per question, with blank columns for your own review)
and eval/eval_summary.md (shown on the app's "How it works" tab).
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assistant import DEFAULT_MODEL, GeminiLLM, RiskAssistant  # noqa: E402
from risk_engine import PORTFOLIO, SETTINGS, RiskEngine, load_prices  # noqa: E402

HERE = Path(__file__).resolve().parent
PAUSE_SECONDS = float(os.environ.get("EVAL_PAUSE", 4))   # stay under free-tier rate limits


def dig(d, path):
    for p in path.split("."):
        d = d[int(p)] if p.isdigit() else d[p]
    return d


def numbers_in(text):
    out = []
    for m in re.finditer(r"(-?)₹?\s?(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|crore)?", text or "", re.I):
        v = float(m.group(2).replace(",", ""))
        unit = (m.group(3) or "").lower()
        v *= 1e5 if unit in ("lakh", "lac") else 1e7 if unit == "crore" else 1
        out.append(v)
    return out


def number_ok(expected, found):
    e = abs(float(expected))
    tol = max(0.005 * e, 0.5 if e >= 10 else 0.05 if e >= 1 else 0.005)   # allows normal rounding only
    return any(abs(abs(f) - e) <= tol for f in found)


def args_ok(expected, got):
    if "shock_pct" in expected:
        try:
            if abs(float(got.get("shock_pct", 0)) - float(expected["shock_pct"])) > 1e-9:
                return False
        except (TypeError, ValueError):
            return False
    defaults = {"method": "historical"}
    for k in ("sector", "stock", "method", "date"):
        if k in expected and str(expected[k]).lower().split()[0] not in str(got.get(k, defaults.get(k, ""))).lower():
            return False
    if "confidence" in expected:
        c = float(got.get("confidence", 0.99))
        c = c / 100 if c > 1 else c
        if abs(c - expected["confidence"]) > 1e-9:
            return False
    return True


def grade(row, reply, engine, assistant):
    exp_tool, exp_args = row.expected_tool, json.loads(row.expected_args)
    route_ok = reply["tool"] == exp_tool and (exp_tool == "none" or args_ok(exp_args, reply["args"]))
    expected, found = "", ""
    if row.check_type == "refusal":
        answer_ok = reply["tool"] == "none"
    elif row.check_type == "error_handled":
        a = reply["answer"].lower()
        answer_ok = ("not" in a and ("held" in a or "portfolio" in a or "hold" in a))
    else:
        truth = assistant.run_tool(exp_tool, exp_args)
        expected = dig(truth, row.check)
        if row.check_type == "number":
            nums = numbers_in(reply["answer"])
            found = ", ".join(f"{n:,.2f}" for n in nums[:8])
            answer_ok = number_ok(expected, nums)
        else:
            answer_ok = str(expected).lower().split()[0] in reply["answer"].lower()
    return route_ok, answer_ok, expected, found


def main():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY first, e.g.  GEMINI_API_KEY=your_key python eval/run_eval.py")
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    engine = RiskEngine(load_prices(PORTFOLIO["ticker"].tolist(), SETTINGS["start_date"]))
    assistant = RiskAssistant(engine, GeminiLLM(key, model))
    qs = pd.read_csv(HERE / "questions.csv")

    rows = []
    for row in qs.itertuples():
        for attempt in range(4):
            try:
                reply = assistant.ask(row.question)
                break
            except Exception as e:  # rate limit or network: wait and retry
                if attempt == 3:
                    reply = {"tool": "error", "args": {}, "result": None, "answer": f"ERROR: {e}"}
                time.sleep(15 * (attempt + 1))
        route_ok, answer_ok, expected, found = grade(row, reply, engine, assistant)
        rows.append({"id": row.id, "category": row.category, "question": row.question,
                     "expected_tool": row.expected_tool, "chosen_tool": reply["tool"], "chosen_args": json.dumps(reply["args"]),
                     "route_ok": route_ok, "expected_value": expected, "numbers_in_answer": found,
                     "answer_ok": answer_ok, "answer": reply["answer"], "my_rating_1_to_5": "", "my_notes": ""})
        print(f"[{row.id:>2}] route {'✓' if route_ok else '✗'}  answer {'✓' if answer_ok else '✗'}  {row.question}")
        time.sleep(PAUSE_SECONDS)

    res = pd.DataFrame(rows)
    res.to_csv(HERE / "eval_results.csv", index=False)

    by_cat = res.groupby("category", sort=False).agg(questions=("id", "count"), routing=("route_ok", "mean"), answers=("answer_ok", "mean"))
    lines = [f"Tested on {len(res)} questions with `{model}`, data as of {engine.as_of}.", "",
             f"- **Picked the right calculation:** {res.route_ok.mean():.0%}",
             f"- **Gave the right number or name:** {res.answer_ok.mean():.0%}", "",
             "| Category | Questions | Right calculation | Right answer |", "|---|---|---|---|"]
    lines += [f"| {c} | {r.questions} | {r.routing:.0%} | {r.answers:.0%} |" for c, r in by_cat.iterrows()]
    fails = res[~(res.route_ok & res.answer_ok)]
    if len(fails):
        lines += ["", "**Where it went wrong:**", ""]
        lines += [f"- Q{r.id} *{r.question}*: chose `{r.chosen_tool}` {r.chosen_args}" + ("" if r.answer_ok else f"; expected {r.expected_value}, answer said: \"{r.answer[:160]}\"")
                  for r in fails.itertuples()]
    (HERE / "eval_summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
