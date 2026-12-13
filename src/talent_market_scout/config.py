"""Central config: env loading, LLM factory (OpenAI / Ollama) and MetricAI observability."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("scout")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama").lower())
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3-4b-40k:latest"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    metricai_key: str = field(default_factory=lambda: os.getenv("METRICAI_API_KEY", ""))
    adzuna_id: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_ID", ""))
    adzuna_key: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_KEY", ""))
    # agent tuning
    target_postings: int = int(os.getenv("TARGET_POSTINGS", "60"))
    min_postings: int = int(os.getenv("MIN_POSTINGS", "15"))
    max_postings: int = int(os.getenv("MAX_POSTINGS", "300"))   # hard cap on analysed postings
    batch_size: int = int(os.getenv("BATCH_SIZE", "12"))        # postings per LLM batch
    max_broaden: int = 2                                         # spec: at most 2 retries
    max_clarify_rounds: int = 2
    approve_plan: bool = os.getenv("APPROVE_PLAN", "0") == "1"   # optional 2nd pause


def settings() -> Settings:
    return Settings()


_observability_ready = False


def init_observability() -> str:
    """Initialise MetricAI once. Never raises: observability must not break the agent.

    MetricAI does not support Ollama (its proxy cannot reach localhost and it rewrites ChatOllama's
    base_url), so it is only wired when LLM_PROVIDER=openai."""
    global _observability_ready
    s = settings()
    if _observability_ready:
        return "enabled"
    if s.llm_provider != "openai":
        return f"disabled (not supported for provider '{s.llm_provider}'; use LLM_PROVIDER=openai)"
    if not s.metricai_key:
        return "disabled (no METRICAI_API_KEY)"
    try:
        import metricai

        metricai.init(
            api_key=s.metricai_key, auto_instrument=True,  # patches ChatOpenAI -> routed via MetricAI proxy
            default_agent_id="talent-market-scout", graph_id="talent-market-scout",
            environment=os.getenv("METRICAI_ENVIRONMENT", "sandbox"),
            llm_keys={"openai": os.getenv("OPENAI_API_KEY", "")})
        _observability_ready = True
        return "enabled"
    except Exception as e:  # noqa: BLE001
        log.warning("MetricAI init failed: %s", e)
        return f"failed: {e}"


@lru_cache(maxsize=1)
def get_llm():
    """Return the chat model chosen by LLM_PROVIDER (temperature 0 for stable structured output)."""
    s = settings()
    if s.llm_provider == "openai":
        init_observability()  # must run before the model is built so it gets instrumented
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=s.openai_model, temperature=0)
    from langchain_ollama import ChatOllama

    return ChatOllama(model=s.ollama_model, base_url=s.ollama_base_url, temperature=0, num_ctx=16384, num_predict=3000,
                      reasoning=os.getenv("OLLAMA_REASONING", "0") == "1")  # thinking off: faster, JSON-safe
