"""Risk engine: every number the app shows or the AI quotes is calculated here, in Python.

The AI never does maths. It only picks which function below to run and explains the result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

PORTFOLIO = pd.DataFrame({
    "ticker": ["HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
               "HINDUNILVR.NS", "ITC.NS", "RELIANCE.NS", "NTPC.NS"],
    "name": ["HDFC Bank", "ICICI Bank", "Infosys", "TCS",
             "Hindustan Unilever", "ITC", "Reliance Industries", "NTPC"],
    "sector": ["Banking", "Banking", "IT", "IT", "FMCG", "FMCG", "Energy", "Energy"],
    "weight": [0.125] * 8,
})

SETTINGS = {
    "portfolio_value": 1_000_000,   # ₹10 lakh
    "start_date": "2018-01-01",     # long history so the 2020 crash can be replayed
    "var_window": 750,              # ~3 years of trading days for VaR
    "backtest_days": 250,           # ~1 trading year, as Basel uses
    "var_limit_95": 20_000,         # desk's daily 95% VaR limit (₹)
}


def load_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """Daily adjusted closing prices from Yahoo Finance."""
    import yfinance as yf
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    return raw["Close"][tickers].ffill().dropna()


def _r(x, nd=0):
    return round(float(x), nd) if nd else int(round(float(x)))


class RiskEngine:
    def __init__(self, prices: pd.DataFrame, portfolio: pd.DataFrame = PORTFOLIO, settings: dict = SETTINGS):
        self.s = dict(settings)
        self.pf = portfolio.copy()
        self.V = self.s["portfolio_value"]
        self.pf["position_inr"] = self.pf["weight"] * self.V
        self.tickers = self.pf["ticker"].tolist()
        self.pos = self.pf.set_index("ticker")["position_inr"]
        self.sector_of = self.pf.set_index("ticker")["sector"]
        self.name_of = self.pf.set_index("ticker")["name"]

        self.prices = prices[self.tickers]
        self.returns = self.prices.pct_change().dropna()
        self.pnl_all = self.returns.dot(self.pos)
        self.ret_win = self.returns.iloc[-self.s["var_window"]:]
        self.pnl = self.pnl_all.iloc[-self.s["var_window"]:]
        self.as_of = self.pnl.index[-1].date()

        self.cov = self.ret_win.cov().loc[self.tickers, self.tickers]
        self.sigma_p = float(np.sqrt(self.pos.values @ self.cov.values @ self.pos.values))
        rng = np.random.default_rng(42)
        self.sims = rng.multivariate_normal(np.zeros(len(self.tickers)), self.cov.values, size=100_000) @ self.pos.values

        n = self.s["backtest_days"]
        v99 = (-self.pnl_all.rolling(n).quantile(0.01)).shift(1)
        v95 = (-self.pnl_all.rolling(n).quantile(0.05)).shift(1)
        bt = pd.DataFrame({"pnl_inr": self.pnl_all, "VaR99_inr": v99, "VaR95_inr": v95}).dropna().iloc[-n:]
        bt["breach_99"] = bt["pnl_inr"] < -bt["VaR99_inr"]
        bt["utilisation_pct"] = bt["VaR95_inr"] / self.s["var_limit_95"] * 100
        self.bt = bt

    # ---------- helpers ----------
    @staticmethod
    def _hist_var(x, cl):
        return -np.percentile(x, (1 - cl) * 100)

    def _tail_mean(self, x, cl):
        v = self._hist_var(x, cl)
        return -x[x <= -v].mean()

    def _resolve_stock(self, stock: str | None):
        if not stock:
            return None
        s = stock.strip().lower()
        for t, nm in self.name_of.items():
            if s in (t.lower(), t.lower().replace(".ns", ""), nm.lower()) or s in nm.lower():
                return t
        return "UNKNOWN"

    SECTOR_WORDS = {"bank": "Banking", "banks": "Banking", "banking": "Banking", "it": "IT", "tech": "IT",
                    "technology": "IT", "fmcg": "FMCG", "consumer": "FMCG", "energy": "Energy", "power": "Energy", "oil": "Energy"}

    def _resolve_sector(self, sector: str | None):
        if not sector:
            return None
        word = sector.strip().lower().replace(" stocks", "").replace(" sector", "")
        return self.SECTOR_WORDS.get(word, "UNKNOWN")

    # ---------- tools the AI can call ----------
    def portfolio_summary(self) -> dict:
        """Holdings, sectors, total value and the date of the latest data."""
        return {
            "as_of": str(self.as_of), "portfolio_value_inr": self.V,
            "holdings": [{"stock": r.name, "sector": r.sector, "position_inr": _r(r.position_inr), "weight_pct": _r(r.weight * 100, 1)}
                         for r in self.pf.itertuples()],
        }

    def var(self, confidence: float = 0.99, method: str = "historical") -> dict:
        """1-day Value at Risk and Expected Shortfall at a confidence level, by one method."""
        cl = float(confidence)
        cl = cl / 100 if cl > 1 else cl
        method = method.lower().replace(" ", "_").replace("-", "_")
        z = norm.ppf(cl)
        if method in ("historical", "hist"):
            v, es = self._hist_var(self.pnl.values, cl), self._tail_mean(self.pnl.values, cl)
            method = "historical"
        elif method in ("parametric", "variance_covariance", "normal"):
            v, es = z * self.sigma_p, self.sigma_p * norm.pdf(z) / (1 - cl)
            method = "parametric"
        elif method in ("monte_carlo", "montecarlo", "mc", "simulation"):
            v, es = self._hist_var(self.sims, cl), self._tail_mean(self.sims, cl)
            method = "monte_carlo"
        else:
            return {"error": f"Unknown method '{method}'. Use historical, parametric or monte_carlo."}
        return {"as_of": str(self.as_of), "confidence_pct": _r(cl * 100, 1), "method": method, "horizon": "1 day",
                "var_inr": _r(v), "var_pct_of_portfolio": _r(v / self.V * 100, 2),
                "expected_shortfall_inr": _r(es), "es_pct_of_portfolio": _r(es / self.V * 100, 2)}

    def var_comparison(self) -> dict:
        """VaR and ES for all three methods at 95% and 99%, side by side."""
        rows = [self.var(cl, m) for cl in (0.95, 0.99) for m in ("historical", "parametric", "monte_carlo")]
        return {"as_of": str(self.as_of), "table": rows}

    def sector_risk(self) -> dict:
        """Share of money vs share of 95% risk (component VaR) for each sector, plus diversification benefit."""
        z = norm.ppf(0.95)
        marginal = (self.cov.values @ self.pos.values) / self.sigma_p
        comp = pd.Series(self.pos.values * marginal * z, index=self.tickers)
        standalone = z * self.pos.values * np.sqrt(np.diag(self.cov.values))
        by_sec = comp.groupby(self.sector_of).sum()
        money = self.pos.groupby(self.sector_of).sum()
        rows = [{"sector": s, "money_pct": _r(money[s] / self.V * 100, 1), "component_var95_inr": _r(by_sec[s]),
                 "risk_share_pct": _r(by_sec[s] / comp.sum() * 100, 1)} for s in by_sec.sort_values(ascending=False).index]
        return {"as_of": str(self.as_of), "total_var95_inr": _r(comp.sum()), "sectors": rows,
                "riskiest_sector": rows[0]["sector"],
                "diversification_benefit_pct": _r((1 - comp.sum() / standalone.sum()) * 100, 1)}

    def stock_risk(self) -> dict:
        """Share of 95% risk (component VaR) and daily volatility for each stock."""
        z = norm.ppf(0.95)
        marginal = (self.cov.values @ self.pos.values) / self.sigma_p
        comp = self.pos.values * marginal * z
        vol = np.sqrt(np.diag(self.cov.values))
        rows = [{"stock": self.name_of[t], "sector": self.sector_of[t], "component_var95_inr": _r(c),
                 "risk_share_pct": _r(c / comp.sum() * 100, 1), "daily_volatility_pct": _r(v * 100, 2)}
                for t, c, v in zip(self.tickers, comp, vol)]
        rows.sort(key=lambda r: -r["risk_share_pct"])
        return {"as_of": str(self.as_of), "stocks": rows, "riskiest_stock": rows[0]["stock"]}

    def stress_test(self, shock_pct: float, sector: str | None = None, stock: str | None = None) -> dict:
        """What-if: loss if a sector, one stock, or every stock moves by shock_pct (e.g. -20)."""
        shock = float(shock_pct) / 100
        sec, tk = self._resolve_sector(sector), self._resolve_stock(stock)
        if sec == "UNKNOWN":
            return {"error": f"'{sector}' is not a sector in this portfolio. Sectors: {sorted(self.sector_of.unique())}."}
        if tk == "UNKNOWN":
            return {"error": f"'{stock}' is not held in this portfolio. Holdings: {sorted(self.name_of.values)}."}
        mask = (self.sector_of == sec) if sec else (self.sector_of.index == tk) if tk else np.ones(len(self.tickers), bool)
        pnl = float((self.pos * shock * np.asarray(mask, float)).sum())
        v99 = self.var(0.99)["var_inr"]
        target = sec or (self.name_of[tk] if tk else "Every stock")
        return {"scenario": f"{target} moves {float(shock_pct):+g}%", "pnl_inr": _r(pnl), "loss_inr": _r(max(-pnl, 0)),
                "pnl_pct_of_portfolio": _r(pnl / self.V * 100, 2), "times_99_var": _r(-pnl / v99, 2) if pnl < 0 else 0}

    def historical_scenarios(self) -> dict:
        """Replays of real events: the 2020 COVID crash and the worst single day since 2018."""
        p = self.prices.loc["2020-01-17":"2020-03-23"]
        covid = p.iloc[-1] / p.iloc[0] - 1
        worst = self.pnl_all.idxmin()
        v99 = self.var(0.99)["var_inr"]
        out = []
        for name, r in [("COVID crash replay (17 Jan to 23 Mar 2020)", covid), (f"Worst single day since 2018 ({worst.date()})", self.returns.loc[worst])]:
            loss = -float(r[self.tickers] @ self.pos)
            out.append({"scenario": name, "loss_inr": _r(loss), "loss_pct_of_portfolio": _r(loss / self.V * 100, 2), "times_99_var": _r(loss / v99, 2)})
        return {"scenarios": out}

    def backtest(self) -> dict:
        """99% VaR backtest over the last 250 days: breaches, Basel traffic-light zone, Kupiec test."""
        b = self.bt
        x, T, p = int(b["breach_99"].sum()), len(b), 0.01
        ph = x / T
        ll0 = (T - x) * np.log(1 - p) + x * np.log(p)
        ll1 = ((T - x) * np.log(1 - ph) + (x * np.log(ph) if x else 0.0)) if ph < 1 else 0.0
        pval = float(1 - chi2.cdf(-2 * (ll0 - ll1), df=1))
        zone = "Green" if x <= 4 else ("Yellow" if x <= 9 else "Red")
        return {"period": f"{b.index[0].date()} to {b.index[-1].date()}", "days": T, "breaches": x,
                "expected_breaches": _r(p * T, 1), "basel_zone": zone, "kupiec_p_value": _r(pval, 3),
                "model_accepted": bool(pval > 0.05),
                "breach_dates": [str(d.date()) for d in b.index[b["breach_99"]]]}

    def limit_status(self) -> dict:
        """Today's 95% VaR against the desk limit, and how often the limit was breached in the last 250 days."""
        b = self.bt
        u = b["utilisation_pct"]
        return {"as_of": str(b.index[-1].date()), "limit_inr": self.s["var_limit_95"], "var95_inr": _r(b["VaR95_inr"].iloc[-1]),
                "utilisation_pct": _r(u.iloc[-1], 1),
                "status": "Breach" if u.iloc[-1] >= 100 else ("Amber" if u.iloc[-1] >= 80 else "Within limit"),
                "breach_days_last_250": int((u >= 100).sum()), "amber_days_last_250": int(((u >= 80) & (u < 100)).sum()),
                "peak_utilisation_pct": _r(u.max(), 1), "peak_date": str(u.idxmax().date())}

    def explain_day(self, date: str) -> dict:
        """P&L on one date and which stocks drove it. Uses the nearest earlier trading day if needed."""
        try:
            d = pd.Timestamp(date)
        except Exception:
            return {"error": f"Could not read the date '{date}'. Use a format like 2025-09-25."}
        idx = self.returns.index
        if d < idx[0] or d > idx[-1] + pd.Timedelta(days=5):
            return {"error": f"No data for {d.date()}. Data covers {idx[0].date()} to {idx[-1].date()}."}
        pos = idx.searchsorted(d, side="right") - 1
        day = idx[max(pos, 0)]
        contrib = (self.returns.loc[day] * self.pos).sort_values()
        rank = int((self.pnl_all < self.pnl_all.loc[day]).sum()) + 1
        return {"date": str(day.date()), "requested_date": str(d.date()), "pnl_inr": _r(self.pnl_all.loc[day]),
                "pnl_pct_of_portfolio": _r(self.pnl_all.loc[day] / self.V * 100, 2),
                "rank_among_worst_days_since_2018": rank, "trading_days_since_2018": len(idx),
                "stocks": [{"stock": self.name_of[t], "sector": self.sector_of[t], "pnl_inr": _r(v), "return_pct": _r(self.returns.loc[day, t] * 100, 2)}
                           for t, v in contrib.items()]}

    def worst_days(self, n: int = 5) -> dict:
        """The n worst daily P&L days since 2018."""
        n = max(1, min(int(n), 20))
        w = self.pnl_all.nsmallest(n)
        return {"days": [{"date": str(d.date()), "pnl_inr": _r(v), "pnl_pct_of_portfolio": _r(v / self.V * 100, 2)} for d, v in w.items()]}


TOOLS = {
    "portfolio_summary": {"args": {}, "use_for": "what the portfolio holds, its value, sectors, data date"},
    "var": {"args": {"confidence": "0.95 or 0.99 (default 0.99)", "method": "historical | parametric | monte_carlo (default historical)"},
            "use_for": "VaR or Expected Shortfall for one confidence level and method"},
    "var_comparison": {"args": {}, "use_for": "comparing VaR/ES across methods or confidence levels"},
    "sector_risk": {"args": {}, "use_for": "which sector is riskiest, risk share vs money share, concentration, diversification benefit"},
    "stock_risk": {"args": {}, "use_for": "which stock is riskiest, each stock's share of risk or volatility"},
    "stress_test": {"args": {"shock_pct": "number, e.g. -20 for a 20% fall", "sector": "optional: Banking | IT | FMCG | Energy", "stock": "optional: a stock name"},
                    "use_for": "what-if questions about a sector, stock or the whole market moving by some %"},
    "historical_scenarios": {"args": {}, "use_for": "replaying the 2020 COVID crash or the worst day since 2018"},
    "backtest": {"args": {}, "use_for": "VaR backtesting, breaches, Basel traffic-light zone, Kupiec test, whether the model works"},
    "limit_status": {"args": {}, "use_for": "the desk's VaR limit, utilisation, amber or breach status"},
    "explain_day": {"args": {"date": "YYYY-MM-DD"}, "use_for": "what happened on a specific date and which stocks drove it"},
    "worst_days": {"args": {"n": "how many days, default 5"}, "use_for": "listing the worst loss days"},
}
