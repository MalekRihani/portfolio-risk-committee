"""Optional LLM for the writer agent. Uses any OpenAI-compatible endpoint
(OpenAI, Ollama, vLLM) when OPENAI_API_KEY or OPENAI_BASE_URL is set; otherwise
the report is rendered from a template so the pipeline runs fully offline."""
from __future__ import annotations
import os


def llm_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL"))


def complete(system: str, user: str) -> str:
    from openai import OpenAI  # optional dependency
    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY", "ollama"))
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0.2,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return resp.choices[0].message.content
