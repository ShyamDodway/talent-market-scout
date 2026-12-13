"""Reliable structured output: schema-bound call, one repair retry, then raise so callers can fall back."""
from __future__ import annotations

import json
import logging
import re
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from .config import get_llm

log = logging.getLogger("scout")
T = TypeVar("T", bound=BaseModel)


def _extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in model output")
    return json.loads(m.group(0))


def structured(schema: type[T], system: str, user: str, attempts: int = 2) -> T:
    """Ask the model for `schema`. Attempt 1: native structured output. Attempt 2+: plain JSON + manual parse."""
    llm = get_llm()
    msgs = [SystemMessage(system), HumanMessage(user)]
    last: Exception | None = None
    for i in range(attempts):
        try:
            if i == 0:
                out = llm.with_structured_output(schema).invoke(msgs)
                if out is None:
                    raise ValueError("empty structured output")
                return out if isinstance(out, schema) else schema.model_validate(out)
            hint = (f"Reply with ONLY one JSON object matching this JSON schema, no prose:\n"
                    f"{json.dumps(schema.model_json_schema())}")
            raw = llm.invoke(msgs + [HumanMessage(hint)]).content
            return schema.model_validate(_extract_json(raw if isinstance(raw, str) else str(raw)))
        except (ValidationError, ValueError, json.JSONDecodeError, Exception) as e:  # noqa: BLE001
            last = e
            log.warning("structured(%s) attempt %d failed: %s", schema.__name__, i + 1, str(e)[:200])
    raise RuntimeError(f"structured output failed for {schema.__name__}: {last}")
