"""The committee members. Each agent reads the shared state and returns an update."""
from __future__ import annotations
import re
from typing import Any
from . import metrics as m
from .llm import llm_available, complete

DEFAULT_LIMITS = {"max_weight": 0.35, "max_risk_share": 0.40, "var_95": 0.025,
                  "max_drawdown": -0.25, "corr": 0.80}


def data_agent(state: dict) -> dict:
    """Checks the price table and turns it into daily returns."""
    prices = state["prices"]
    missing = [t for t in state["weights"] if t not in prices.columns]
    if missing:
        raise ValueError(f"No prices for: {missing}")
    rets = m.daily_returns(prices[list(state["weights"])])
    return {"returns": rets, "trace": state["trace"] + [f"data: {len(rets)} days, {rets.shape[1]} assets"]}


def quant_agent(state: dict) -> dict:
    """Computes portfolio metrics with deterministic tools."""
    rets, w = state["returns"], state["weights"]
    pr = m.portfolio_returns(rets, w)
    metrics = {
        "annual_return": m.annual_return(pr), "annual_volatility": m.annual_volatility(pr),
        "sharpe": m.sharpe(pr), "max_drawdown": m.max_drawdown(pr),
        "var_95": m.historical_var(pr), "es_95": m.expected_shortfall(pr),
        "risk_contributions": m.risk_contributions(rets, w),
        "correlated_pairs": m.high_correlation_pairs(rets, state["limits"]["corr"]),
    }
    return {"metrics": metrics, "trace": state["trace"] + ["quant: metrics computed"]}


def risk_agent(state: dict) -> dict:
    """Compares the metrics with the risk limits and raises findings."""
    lim, mt = state["limits"], state["metrics"]
    total = sum(state["weights"].values())
    findings: list[dict[str, Any]] = []
    for t, wt in state["weights"].items():
        if wt / total > lim["max_weight"]:
            findings.append({"severity": "high", "rule": "concentration",
                             "detail": f"{t} weight {wt / total:.1%} > limit {lim['max_weight']:.0%}"})
    for t, share in mt["risk_contributions"].items():
        if share > lim["max_risk_share"]:
            findings.append({"severity": "medium", "rule": "risk_budget",
                             "detail": f"{t} drives {share:.1%} of portfolio variance"})
    if mt["var_95"] > lim["var_95"]:
        findings.append({"severity": "high", "rule": "VaR",
                         "detail": f"1-day 95% VaR {mt['var_95']:.2%} > limit {lim['var_95']:.2%}"})
    if mt["max_drawdown"] < lim["max_drawdown"]:
        findings.append({"severity": "medium", "rule": "drawdown",
                         "detail": f"max drawdown {mt['max_drawdown']:.1%} worse than {lim['max_drawdown']:.0%}"})
    for a, b, c in mt["correlated_pairs"]:
        findings.append({"severity": "low", "rule": "correlation", "detail": f"{a}/{b} correlation {c:.2f}"})
    return {"findings": findings, "trace": state["trace"] + [f"risk: {len(findings)} finding(s)"]}


def _template_report(state: dict) -> str:
    mt = state["metrics"]
    lines = ["# Portfolio risk review", "",
             "| Metric | Value |", "|---|---|",
             f"| Annual return | {mt['annual_return']:.2%} |",
             f"| Annual volatility | {mt['annual_volatility']:.2%} |",
             f"| Sharpe ratio | {mt['sharpe']:.2f} |",
             f"| Max drawdown | {mt['max_drawdown']:.2%} |",
             f"| 1-day VaR 95% | {mt['var_95']:.2%} |",
             f"| 1-day ES 95% | {mt['es_95']:.2%} |", "",
             "## Risk contributions", ""]
    lines += [f"- {t}: {s:.1%}" for t, s in sorted(mt["risk_contributions"].items(), key=lambda x: -x[1])]
    lines += ["", "## Findings", ""]
    lines += [f"- **{f['severity'].upper()}** ({f['rule']}): {f['detail']}" for f in state["findings"]] or ["- No limit breached."]
    return "\n".join(lines)


def writer_agent(state: dict) -> dict:
    """Writes the committee memo: LLM if configured, template otherwise."""
    base = _template_report(state)
    if not llm_available() or state.get("attempts", 0) >= 1:
        return {"report": base, "report_source": "template",
                "trace": state["trace"] + ["writer: template report"]}
    text = complete(
        "You are a risk analyst. Rewrite the facts below as a short committee memo with "
        "recommendations. Use ONLY numbers that appear in the facts; never invent figures.", base)
    return {"report": text, "report_source": "llm", "attempts": state.get("attempts", 0) + 1,
            "trace": state["trace"] + ["writer: LLM report"]}


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def critic_agent(state: dict) -> dict:
    """Guardrail: every number in the memo must exist in the computed facts."""
    allowed = set(_NUM.findall(_template_report(state)))
    unknown = [n for n in _NUM.findall(state["report"]) if n not in allowed]
    ok = not unknown
    return {"report_ok": ok, "unsupported_numbers": unknown,
            "trace": state["trace"] + [f"critic: {'pass' if ok else 'unsupported ' + ', '.join(unknown[:5])}"]}
