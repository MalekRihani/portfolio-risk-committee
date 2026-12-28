# Portfolio Risk Committee — multi-agent risk review with LangGraph

A small multi-agent system that reviews an investment portfolio the way a risk committee would:
one agent prepares the data, one computes the risk numbers, one checks them against limits,
one writes the memo, and a critic checks that the memo does not invent figures.

```
data ─▶ quant ─▶ risk ─▶ writer ─▶ critic ──pass──▶ report
                           ▲          │
                           └─ retry ──┘  (unsupported number → template fallback)
```

| Agent | Role | Tools |
|---|---|---|
| **Data** | validates tickers, builds daily returns | CSV / Yahoo Finance loader |
| **Quant** | annual return & volatility, Sharpe, max drawdown, 1-day VaR / Expected Shortfall (95%), risk contributions, correlated pairs | `metrics.py` (pure, tested functions) |
| **Risk** | compares metrics with limits (concentration, risk budget, VaR, drawdown, correlation) and raises findings | rule set in `agents.py` |
| **Writer** | writes the committee memo — with an LLM if configured, otherwise from a template | OpenAI-compatible API (OpenAI, Ollama…) |
| **Critic** | guardrail: every number in the memo must exist in the computed facts; otherwise the writer retries and falls back to the template | regex check |

**Design choice:** the LLM never computes a number. All figures come from deterministic,
unit-tested functions; the LLM only rewrites them, and the critic rejects any memo that
contains a figure not present in the facts.

## Quick start

```bash
pip install -r requirements.txt
# offline demo on synthetic prices (no API key, no network)
python -m riskcommittee.cli --demo --weights A=0.45,B=0.25,C=0.15,D=0.15
# your own prices: CSV with a Date column and one close-price column per ticker
python -m riskcommittee.cli --csv prices.csv --weights AAPL=0.4,MSFT=0.3,XOM=0.3
# real prices from Yahoo Finance
pip install yfinance && python -m riskcommittee.cli --yahoo --weights AAPL=0.4,MSFT=0.3,XOM=0.3
```

LLM memo (optional): set `OPENAI_API_KEY` (and `LLM_MODEL`), or `OPENAI_BASE_URL=http://localhost:11434/v1`
for a local Ollama model, and `pip install openai`.

API:

```bash
uvicorn riskcommittee.api:app --reload
curl -X POST localhost:8000/review -H 'Content-Type: application/json' \
     -d '{"weights": {"A": 0.6, "B": 0.4}}'
```

Example output (synthetic data): [`examples/demo_report.md`](examples/demo_report.md)

## Tests

```bash
pytest -q   # 10 tests: metrics on known cases, full graph run, critic fallback, API
```

CI runs the tests on every push (GitHub Actions).

## Limits

- Historical VaR assumes the past window represents future risk; no stress scenarios yet.
- Default limits are illustrative, not a recommendation. This is not investment advice.
- The synthetic generator exists only for the offline demo and tests.

## Note

Built with the help of AI coding tools. MIT licence.
