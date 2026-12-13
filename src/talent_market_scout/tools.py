"""Jobs API access exposed to the model as a LangChain tool.

Sources (all public APIs):
  * Adzuna  - used when ADZUNA_APP_ID/KEY are set (best: salaries, many countries, India included).
  * Arbeitnow + Remotive - keyless fallbacks (mostly EU / remote roles, thin salary data).
Every posting is normalised to one dict shape so downstream code is source-agnostic.
"""
from __future__ import annotations

import html
import re
import time
from datetime import datetime, timezone

import httpx
from langchain_core.tools import tool

from .config import settings

TIMEOUT = httpx.Timeout(15.0)
CURRENCY = {"us": "USD", "gb": "GBP", "in": "INR", "ca": "CAD", "au": "AUD", "de": "EUR", "fr": "EUR",
            "nl": "EUR", "sg": "SGD", "nz": "NZD", "za": "ZAR", "br": "BRL", "pl": "PLN", "it": "EUR",
            "es": "EUR", "at": "EUR", "mx": "MXN", "ch": "CHF"}


class JobsAPIError(Exception):
    pass


def _get(url: str, params: dict | None = None, tries: int = 3) -> dict:
    """GET with retry/backoff on 429, 5xx and timeouts."""
    last: Exception | None = None
    for i in range(tries):
        try:
            r = httpx.get(url, params=params, timeout=TIMEOUT, headers={"User-Agent": "talent-market-scout/0.1"})
            if r.status_code == 429 or r.status_code >= 500:
                raise JobsAPIError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (httpx.TimeoutException, httpx.TransportError, JobsAPIError) as e:
            last = e
            time.sleep(1.5 * (2 ** i))
        except httpx.HTTPStatusError as e:  # 4xx other than 429: not retryable
            raise JobsAPIError(f"HTTP {e.response.status_code} from {url.split('?')[0]}") from e
    raise JobsAPIError(f"gave up after {tries} tries: {last}")


def _clean(text: str, limit: int = 1500) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(text or "")))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _iso(ts) -> str:
    try:
        if isinstance(ts, (int, float)):
            return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        return str(ts or "")
    except Exception:  # noqa: BLE001
        return ""


def _adzuna(query: str, location: str, country: str, max_results: int, max_age_days: int) -> list[dict]:
    s = settings()
    country = (country or "us").lower()
    out: list[dict] = []
    for page in range(1, 1 + max(1, -(-max_results // 50))):
        data = _get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}", {
            "app_id": s.adzuna_id, "app_key": s.adzuna_key, "results_per_page": 50, "what": query,
            "where": location, "max_days_old": max_age_days, "content-type": "application/json"})
        rows = data.get("results", [])
        for r in rows:
            predicted = str(r.get("salary_is_predicted", "0")) == "1"
            out.append({
                "id": f"adzuna:{r.get('id')}", "title": r.get("title", ""),
                "company": (r.get("company") or {}).get("display_name", ""),
                "location": (r.get("location") or {}).get("display_name", ""),
                "description": _clean(r.get("description", "")), "url": r.get("redirect_url", ""),
                "created": r.get("created", ""),
                "salary_min": None if predicted else r.get("salary_min"),
                "salary_max": None if predicted else r.get("salary_max"),
                "salary_period": "" if predicted or not r.get("salary_min") else "year",
                "currency": CURRENCY.get(country, ""), "source": "Adzuna",
            })
        if len(rows) < 50:
            break
    return out[:max_results]


def _arbeitnow(query: str, location: str, max_results: int) -> list[dict]:
    terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 2]
    out: list[dict] = []
    for page in range(1, 6):
        data = _get("https://www.arbeitnow.com/api/job-board-api", {"page": page})
        for r in data.get("data", []):
            hay = f"{r.get('title','')} {' '.join(r.get('tags', []))}".lower()
            if terms and not any(t in hay for t in terms):
                continue
            loc = r.get("location", "")
            if location and not (location.lower() in loc.lower() or (r.get("remote") and "remote" in location.lower())):
                continue
            out.append({"id": f"arbeitnow:{r.get('slug')}", "title": r.get("title", ""),
                        "company": r.get("company_name", ""), "location": loc,
                        "description": _clean(r.get("description", "")), "url": r.get("url", ""),
                        "created": _iso(r.get("created_at")), "salary_min": None, "salary_max": None,
                        "salary_period": "", "currency": "", "source": "Arbeitnow"})
        if len(out) >= max_results or not data.get("links", {}).get("next"):
            break
    return out[:max_results]


_SAL = re.compile(r"(\d[\d,\.]*)\s*([kK])?")


def _parse_salary_text(txt: str) -> tuple[float | None, float | None, str, str]:
    """Best-effort parse of free text like '$50k - $70k' or '€60,000'. Returns min,max,period,currency."""
    if not txt:
        return None, None, "", ""
    cur = "USD" if "$" in txt else "EUR" if "€" in txt else "GBP" if "£" in txt else ""
    nums = []
    for m in _SAL.finditer(txt):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        nums.append(v * 1000 if m.group(2) else v)
    nums = [n for n in nums if n > 0]
    if not nums:
        return None, None, "", cur
    period = "hour" if re.search(r"hour|/hr|\bph\b", txt, re.I) else "year"
    return min(nums), max(nums), period, cur


def _remotive(query: str, max_results: int) -> list[dict]:
    data = _get("https://remotive.com/api/remote-jobs", {"search": query, "limit": max_results})
    out = []
    for r in data.get("jobs", []):
        lo, hi, per, cur = _parse_salary_text(r.get("salary", ""))
        out.append({"id": f"remotive:{r.get('id')}", "title": r.get("title", ""),
                    "company": r.get("company_name", ""), "location": r.get("candidate_required_location", "Remote"),
                    "description": _clean(r.get("description", "")), "url": r.get("url", ""),
                    "created": r.get("publication_date", ""), "salary_min": lo, "salary_max": hi,
                    "salary_period": per, "currency": cur, "source": "Remotive"})
    return out[:max_results]


@tool
def search_jobs(query: str, location: str = "", country: str = "", max_results: int = 50,
                max_age_days: int = 30) -> dict:
    """Search real job postings from public jobs APIs.

    Args:
        query: job title or keywords, e.g. "data analyst".
        location: city/state/region, e.g. "Bangalore". Empty for whole country.
        country: lowercase ISO-2 code like "in", "us", "gb" (needed for best results).
        max_results: max postings to return (1-300).
        max_age_days: only postings newer than this many days.
    Returns a dict: {"postings": [...], "errors": [...], "source": str}.
    """
    s = settings()
    max_results = max(1, min(int(max_results), s.max_postings))
    errors: list[str] = []
    postings: list[dict] = []
    sources = []
    try:
        if s.adzuna_id and s.adzuna_key:
            sources.append("Adzuna")
            postings += _adzuna(query, location, country, max_results, max_age_days)
        else:
            for name, fn in (("Arbeitnow", lambda: _arbeitnow(query, location, max_results)),
                             ("Remotive", lambda: _remotive(query, max_results))):
                try:
                    sources.append(name)
                    postings += fn()
                except JobsAPIError as e:
                    errors.append(f"{name}: {e}")
    except JobsAPIError as e:
        errors.append(str(e))
    except Exception as e:  # noqa: BLE001 - tool must never crash the graph
        errors.append(f"unexpected: {type(e).__name__}: {e}")
    return {"postings": postings, "errors": errors, "source": "+".join(sources)}
