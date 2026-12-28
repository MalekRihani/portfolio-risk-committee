import pytest
from riskcommittee.data import synthetic_prices
from riskcommittee.graph import run_committee
from riskcommittee import agents


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)


def test_full_run_offline():
    w = {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2}
    res = run_committee(synthetic_prices(list(w)), w)
    assert res["report_source"] == "template" and res["report_ok"]
    assert any(f["rule"] == "concentration" for f in res["findings"])   # 50% > 35% limit
    assert [t.split(":")[0] for t in res["trace"]] == ["data", "quant", "risk", "writer", "critic"]


def test_missing_ticker_raises():
    with pytest.raises(ValueError):
        run_committee(synthetic_prices(["AAA"]), {"AAA": 0.5, "ZZZ": 0.5})


def test_critic_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(agents, "complete", lambda s, u: "Return was 99.99% guaranteed.")
    w = {"AAA": 0.3, "BBB": 0.3, "CCC": 0.4}
    res = run_committee(synthetic_prices(list(w)), w)
    assert res["report_source"] == "template" and res["report_ok"]
    assert "llm" not in res["report_source"]
    assert "critic: unsupported 99.99" in " ".join(res["trace"])
