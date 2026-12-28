"""Command line: python -m riskcommittee.cli --csv prices.csv --weights AAPL=0.4,MSFT=0.3,XOM=0.3"""
from __future__ import annotations
import argparse
from .data import load_csv, load_yahoo, synthetic_prices
from .graph import run_committee


def parse_weights(s: str) -> dict[str, float]:
    return {k.strip(): float(v) for k, v in (p.split("=") for p in s.split(","))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Multi-agent portfolio risk review")
    ap.add_argument("--weights", required=True, help="e.g. AAPL=0.4,MSFT=0.3,XOM=0.3")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--csv", help="CSV with Date + one close-price column per ticker")
    src.add_argument("--yahoo", action="store_true", help="download prices (needs yfinance)")
    src.add_argument("--demo", action="store_true", help="synthetic prices, no network")
    ap.add_argument("--out", help="write the report to this Markdown file")
    a = ap.parse_args(argv)
    w = parse_weights(a.weights)
    prices = (load_csv(a.csv) if a.csv else load_yahoo(list(w)) if a.yahoo
              else synthetic_prices(list(w)))
    res = run_committee(prices, w)
    print(res["report"])
    print("\nTrace:", " -> ".join(res["trace"]))
    if a.out:
        open(a.out, "w").write(res["report"] + "\n")


if __name__ == "__main__":
    main()
