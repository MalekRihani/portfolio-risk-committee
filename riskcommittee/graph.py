"""LangGraph wiring: data -> quant -> risk -> writer -> critic, with a retry loop
that falls back to the template if the LLM memo contains unsupported numbers."""
from __future__ import annotations
from typing import Any, TypedDict
from langgraph.graph import StateGraph, END
from .agents import (DEFAULT_LIMITS, data_agent, quant_agent, risk_agent,
                     writer_agent, critic_agent)


class CommitteeState(TypedDict, total=False):
    prices: Any
    weights: dict
    limits: dict
    returns: Any
    metrics: dict
    findings: list
    report: str
    report_source: str
    report_ok: bool
    unsupported_numbers: list
    attempts: int
    trace: list


def _after_critic(state: CommitteeState) -> str:
    return END if state["report_ok"] else "writer"


def build_graph():
    g = StateGraph(CommitteeState)
    for name, fn in [("data", data_agent), ("quant", quant_agent), ("risk", risk_agent),
                     ("writer", writer_agent), ("critic", critic_agent)]:
        g.add_node(name, fn)
    g.set_entry_point("data")
    g.add_edge("data", "quant")
    g.add_edge("quant", "risk")
    g.add_edge("risk", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", _after_critic, {"writer": "writer", END: END})
    return g.compile()


def run_committee(prices, weights: dict, limits: dict | None = None) -> dict:
    state = {"prices": prices, "weights": weights,
             "limits": {**DEFAULT_LIMITS, **(limits or {})}, "trace": [], "attempts": 0}
    return build_graph().invoke(state)
