# Ask the Risk Desk

**An AI assistant for market risk.** Type a question like *"What if bank stocks fall 20%?"* and get an answer about a ₹10 lakh Nifty 50 portfolio in plain English. Every number comes from a Python calculation, never from the AI. I then tested how often the AI got its answers right.

**Live app:** (https://ask-the-risk-desk-app.streamlit.app/)

**Tools:** Python (pandas, NumPy, SciPy), Streamlit, Plotly, Gemini API, yfinance

---

## Why I built it
Risk teams at banks get the same questions every day: *How much could we lose? Are we within limits? What if a sector crashes?* Answering them means opening a dashboard or waiting for an analyst. I wanted a desk where a risk manager can just ask.

The danger with AI in risk is that it can make up numbers. So I split the work: **Python calculates, and the AI only chooses the calculation and explains it.** Then I measured whether that design actually works.

## How a question is answered
1. **Route:** Gemini reads the question and picks one of 11 calculations, with its inputs (for example, `stress_test(shock_pct=-20, sector="Banking")`).
2. **Calculate:** the risk engine runs it on real market data.
3. **Explain:** Gemini writes 2–4 sentences using only the numbers returned.
4. **Check:** every answer has a *Calculation used* panel that shows the exact function and raw result.

Questions outside the portfolio's risk, like stock tips, other assets or anything unrelated, are politely declined.

## What the risk engine calculates
| Calculation | What it answers |
|---|---|
| VaR and Expected Shortfall | How much could we lose in a day at 95% or 99%, by the historical, parametric or Monte Carlo method? |
| Sector and stock risk | Where does the risk come from? Component VaR and the diversification benefit |
| Stress tests | What if a sector, a stock or the whole market moves by X%? |
| Historical scenarios | The 2020 COVID crash replayed, and the worst single day since 2018 |
| Backtesting | Does the VaR model work? Breaches, Basel traffic light and the Kupiec test |
| Limit monitoring | How much of the ₹20,000 daily VaR limit is used? |
| Day explainer | What happened on a given date, and which stocks drove it? |

## Accuracy test
`eval/questions.csv` holds 30 questions across lookups, what-ifs, specific days, comparisons, edge cases and out-of-scope requests. For each one, the right answer is calculated by the engine, and the AI is scored on:
- **Routing:** did it pick the right calculation and inputs?
- **Answer:** does its written answer contain the right number (within rounding) or the right name?

The results go to `eval/eval_results.csv`, which has blank columns for my own 1–5 rating and notes, and to `eval/eval_summary.md`, which shows on the app's *How it works* tab.

**Results:** *paste eval_summary.md here after running the test*

## Run it yourself
```bash
pip install -r requirements.txt
streamlit run app.py
```
Paste a free Gemini API key from [Google AI Studio](https://aistudio.google.com) into the sidebar.

Run the accuracy test:
```bash
GEMINI_API_KEY=your_key python eval/run_eval.py
```

## Deploy free on Streamlit Community Cloud
1. Push this folder to a public GitHub repo. Include the hidden `.streamlit/config.toml` file, which holds the colour theme.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, pick the repo, and set the main file to `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_key"
   ```
4. Deploy, then put the link at the top of this README and on your resume.

## Files
| File | What it does |
|---|---|
| `app.py` | The Streamlit app: KPI cards, chat and dashboard |
| `risk_engine.py` | Every risk calculation |
| `assistant.py` | The route → calculate → explain logic and the Gemini connection |
| `eval/questions.csv` | 30 test questions with the expected calculation |
| `eval/run_eval.py` | Scores the AI and writes the results |

## Limits and next steps
- Equities only, 1-day horizon, equal weights. Next: bonds (DV01), options (Greeks), FX and a 10-day VaR.
- The free Gemini tier has rate limits, so the accuracy test pauses between questions.
- Free-tier prompts may be used by Google to improve its products. The data here is public market data only.

---
*Built by Snigdha Sahu · [LinkedIn](https://www.linkedin.com/in/snigdha-sahu-362b29285/) · [GitHub](https://github.com/snigdhasahu16)*
