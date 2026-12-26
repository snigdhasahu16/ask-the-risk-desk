import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from assistant import DEFAULT_MODEL, GeminiLLM, RiskAssistant
from risk_engine import PORTFOLIO, SETTINGS, RiskEngine, load_prices

st.set_page_config(page_title="Ask the Risk Desk", page_icon="📉", layout="wide")


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets file
        return default

ORANGE, INK, INK2, PEACH, PEACH2, GREY, GRID, BREACH = "#F8901D", "#1A1A1A", "#5F5F5F", "#FEF0E3", "#FDE5CB", "#F4F4F4", "#ECECEC", "#C62828"

st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.2rem; max-width: 1200px; }}
  h1, h2, h3, .serif {{ font-family: Georgia, 'Times New Roman', serif !important; color: {INK}; }}
  .hero {{ background: linear-gradient(180deg, {PEACH2} 0%, {PEACH} 70%, #fff 100%); border-radius: 14px; padding: 26px 30px 20px; margin-bottom: 18px; }}
  .hero h1 {{ font-size: 2.3rem; margin: 0 0 6px; }}
  .hero p {{ color: {INK2}; margin: 0; font-size: 1.02rem; }}
  .kpi {{ background: #fff; border: 1px solid {GRID}; border-top: 4px solid {ORANGE}; border-radius: 10px; padding: 12px 16px; }}
  .kpi .lab {{ color: {INK2}; font-size: .82rem; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ color: {INK}; font-size: 1.6rem; font-weight: 700; font-family: Georgia, serif; }}
  .kpi .sub {{ color: {INK2}; font-size: .82rem; }}
  .stButton > button {{ border-radius: 999px; border: 1px solid {ORANGE}; color: {INK}; background: #fff; }}
  .stButton > button:hover {{ background: {ORANGE}; color: #fff; border-color: {ORANGE}; }}
  .stTabs [aria-selected="true"] {{ color: {ORANGE} !important; }}
  .stTabs [data-baseweb="tab-highlight"] {{ background-color: {ORANGE} !important; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(ttl=6 * 3600, show_spinner="Loading market data…")
def get_engine():
    prices = load_prices(PORTFOLIO["ticker"].tolist(), SETTINGS["start_date"])
    return RiskEngine(prices)


def inr(x):
    return f"-₹{abs(x):,.0f}" if x < 0 else f"₹{x:,.0f}"


def style(fig, title, height=330):
    fig.update_layout(title=dict(text=title, font=dict(family="Georgia, serif", size=16, color=INK)), height=height,
                      plot_bgcolor="#fff", paper_bgcolor="#fff", font=dict(color=INK2, size=12),
                      margin=dict(l=10, r=10, t=50, b=10), showlegend=False, hoverlabel=dict(bgcolor="#fff"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


eng = get_engine()
v99, lim, bt, sec = eng.var(0.99), eng.limit_status(), eng.backtest(), eng.sector_risk()

st.markdown(f"""<div class="hero"><h1>Ask the Risk Desk</h1>
<p>An AI assistant for a ₹10 lakh Nifty 50 portfolio. <b>Python calculates every number</b>, and the AI only explains it.
Data as of {eng.as_of}.</p></div>""", unsafe_allow_html=True)

cards = [("1-day 99% VaR", inr(v99["var_inr"]), f"{v99['var_pct_of_portfolio']}% of the portfolio"),
         ("99% Expected Shortfall", inr(v99["expected_shortfall_inr"]), "average loss on the worst 1% of days"),
         ("Backtest", f"{bt['basel_zone']} zone", f"{bt['breaches']} breaches in {bt['days']} days"),
         ("Limit used", f"{lim['utilisation_pct']:.0f}%", f"{lim['status']} · limit {inr(lim['limit_inr'])}")]
for col, (lab, val, sub) in zip(st.columns(4), cards):
    col.markdown(f'<div class="kpi"><div class="lab">{lab}</div><div class="val">{val}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)
st.write("")

with st.sidebar:
    st.markdown("### Settings")
    key = secret("GEMINI_API_KEY")
    if not key:
        key = st.text_input("Gemini API key", type="password", help="Free from Google AI Studio. It is only kept for this session.")
    model = st.text_input("Gemini model", value=secret("GEMINI_MODEL", DEFAULT_MODEL))
    st.markdown("### Portfolio")
    st.caption("₹10 lakh, ₹1,25,000 in each stock")
    st.dataframe(pd.DataFrame(eng.portfolio_summary()["holdings"])[["stock", "sector"]], hide_index=True, width="stretch")

tab_chat, tab_dash, tab_how = st.tabs(["Ask a question", "Dashboard", "How it works"])

with tab_chat:
    st.session_state.setdefault("history", [])
    examples = ["What's our 1-day 99% VaR?", "What if bank stocks fall 20%?", "Which sector is the riskiest?",
                "Are we within the VaR limit?", "Did the VaR model pass its backtest?", "What happened on our worst day?"]
    picked = None
    for col, q in zip(st.columns(3) * 2, examples):
        if col.button(q, width="stretch"):
            picked = q
    typed = st.chat_input("Ask about this portfolio's risk, e.g. 'What if IT stocks fall 15%?'")
    question = typed or picked

    if question:
        if not key:
            st.warning("Add your Gemini API key in the sidebar to ask questions.")
        else:
            with st.spinner("Working it out…"):
                try:
                    reply = RiskAssistant(eng, GeminiLLM(key, model)).ask(question)
                except Exception as e:
                    reply = {"question": question, "tool": "error", "args": {}, "result": None,
                             "answer": f"Sorry, the AI service returned an error: {e}"}
            st.session_state.history.append(reply)

    for r in reversed(st.session_state.history):
        with st.chat_message("user"):
            st.write(r["question"])
        with st.chat_message("assistant"):
            st.write(r["answer"])
            if r["result"] is not None:
                with st.expander(f"Calculation used: {r['tool']}"):
                    st.code(f"{r['tool']}({json.dumps(r['args'])})", language="python")
                    st.json(r["result"])

with tab_dash:
    c1, c2 = st.columns(2)
    pnl = eng.pnl
    f = go.Figure(go.Histogram(x=pnl, nbinsx=70, marker=dict(color=ORANGE, line=dict(color="#fff", width=1)),
                               hovertemplate="P&L ₹%{x:,.0f}<br>%{y} days<extra></extra>"))
    f.add_vline(x=-v99["var_inr"], line=dict(color=INK, width=2))
    f.add_annotation(x=-v99["var_inr"], y=1, yref="paper", text=f"99% VaR {inr(v99['var_inr'])}", showarrow=False, xanchor="right", font=dict(color=INK))
    c1.plotly_chart(style(f, f"Daily P&L, last {len(pnl)} days").update_xaxes(title="₹ per day"), width="stretch")

    s = pd.DataFrame(sec["sectors"]).sort_values("risk_share_pct")
    f = go.Figure(go.Bar(x=s["risk_share_pct"], y=s["sector"], orientation="h", marker_color=ORANGE,
                         text=[f"{v:.1f}%" for v in s["risk_share_pct"]], textposition="outside",
                         customdata=s["money_pct"], hovertemplate="%{y}: %{x:.1f}% of risk, %{customdata:.0f}% of money<extra></extra>"))
    f.add_vline(x=25, line=dict(color=INK2, width=1, dash="dash"))
    c2.plotly_chart(style(f, "Share of risk by sector (dashed line = equal share of money)").update_xaxes(title="% of 95% VaR", range=[0, max(32, s["risk_share_pct"].max() * 1.25)]), width="stretch")

    rows = eng.historical_scenarios()["scenarios"] + [eng.stress_test(-15, sector="Banking"), eng.stress_test(-10, sector="IT"), eng.stress_test(-10)]
    st_df = pd.DataFrame(rows).sort_values("loss_inr")
    f = go.Figure(go.Bar(x=st_df["loss_inr"], y=st_df["scenario"], orientation="h", marker_color=ORANGE,
                         text=[inr(v) for v in st_df["loss_inr"]], textposition="outside", hovertemplate="%{y}<br>Loss ₹%{x:,.0f}<extra></extra>"))
    f.add_vline(x=v99["var_inr"], line=dict(color=INK, width=2))
    f.add_annotation(x=v99["var_inr"], y=1.02, yref="paper", text="99% VaR", showarrow=False, xanchor="left", font=dict(color=INK))
    st.plotly_chart(style(f, "Stress test losses", 300).update_xaxes(title="₹ loss", range=[0, st_df["loss_inr"].max() * 1.3]), width="stretch")

    b = eng.bt
    f = go.Figure()
    f.add_bar(x=b.index, y=b["pnl_inr"], marker_color=ORANGE, opacity=.75, name="Daily P&L", hovertemplate="%{x|%d %b %Y}<br>P&L ₹%{y:,.0f}<extra></extra>")
    f.add_scatter(x=b.index, y=-b["VaR99_inr"], mode="lines", line=dict(color=INK, width=2), name="−99% VaR", hovertemplate="−VaR ₹%{y:,.0f}<extra></extra>")
    br = b[b["breach_99"]]
    f.add_scatter(x=br.index, y=br["pnl_inr"], mode="markers", marker=dict(color=BREACH, size=10, line=dict(color="#fff", width=2)), name="Breach",
                  hovertemplate="Breach %{x|%d %b %Y}<br>₹%{y:,.0f}<extra></extra>")
    st.plotly_chart(style(f, f"Backtest: daily P&L vs. 99% VaR, {bt['breaches']} breaches, {bt['basel_zone']} zone").update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15)),
                    width="stretch")

    f = go.Figure(go.Scatter(x=b.index, y=b["utilisation_pct"], mode="lines", line=dict(color=ORANGE, width=2), hovertemplate="%{x|%d %b %Y}: %{y:.0f}% of limit<extra></extra>"))
    for lvl, lab in [(100, "Limit"), (80, "Amber")]:
        f.add_hline(y=lvl, line=dict(color=INK2, width=1, dash="dash"))
        f.add_annotation(x=b.index[0], y=lvl, text=lab, showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=INK2, size=11))
    st.plotly_chart(style(f, f"Daily 95% VaR as % of the {inr(lim['limit_inr'])} limit", 280), width="stretch")

with tab_how:
    st.markdown("""
### How a question is answered
1. **Route:** Gemini reads the question and picks one calculation, such as VaR, a stress test, sector risk, a backtest, the limit or one day's P&L.
2. **Calculate:** Python runs that calculation on real market data. The AI never does maths.
3. **Explain:** Gemini writes a short answer using only those numbers. Open *Calculation used* under any answer to check it.

### Methods
- **VaR:** historical simulation, parametric (variance-covariance) and Monte Carlo, at 95% and 99%, over 1 day.
- **Expected Shortfall:** the average loss beyond VaR.
- **Risk contribution:** component VaR by stock and sector, plus the diversification benefit.
- **Stress tests:** the 2020 COVID crash replayed, the worst single day, and custom what-if shocks.
- **Backtesting:** rolling 250-day VaR, the Basel traffic light and the Kupiec test.
""")
    summary = Path("eval/eval_summary.md")
    if summary.exists():
        st.markdown("### Accuracy test of the AI")
        st.markdown(summary.read_text())
