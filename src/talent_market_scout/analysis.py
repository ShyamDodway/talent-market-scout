"""Deterministic, auditable statistics. Every number in the brief is computed here from raw postings."""
from __future__ import annotations

import re
import statistics as st
from collections import Counter
from datetime import datetime, timezone

HOURS_PER_YEAR = 2080
MONTHS_PER_YEAR = 12

# canonical skill names; keys are normalised (lowercase, no punctuation/spaces)
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript", "nodejs": "Node.js", "node": "Node.js",
    "reactjs": "React", "react": "React", "py": "Python", "python3": "Python", "python": "Python",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "tableau": "Tableau",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "sql": "SQL", "k8s": "Kubernetes", "kubernetes": "Kubernetes", "aws": "AWS", "amazonwebservices": "AWS",
    "gcp": "GCP", "googlecloud": "GCP", "googlecloudplatform": "GCP", "azure": "Azure", "microsoftazure": "Azure",
    "ml": "Machine Learning", "machinelearning": "Machine Learning", "ai": "AI",
    "pyspark": "Spark", "apachespark": "Spark", "spark": "Spark", "golang": "Go", "go": "Go",
    "csharp": "C#", "c#": "C#", "cpp": "C++", "c++": "C++", "dotnet": ".NET", "net": ".NET",
    "rest": "REST APIs", "restapi": "REST APIs", "restapis": "REST APIs", "restfulapis": "REST APIs",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "git": "Git", "github": "Git", "docker": "Docker",
    "datavisualization": "Data Visualization", "datavisualisation": "Data Visualization",
    "looker": "Looker", "lookerstudio": "Looker", "dbt": "dbt", "airflow": "Airflow", "apacheairflow": "Airflow",
    "statistics": "Statistics", "statisticalanalysis": "Statistics", "r": "R", "pandas": "Pandas", "numpy": "NumPy",
}


def canon_skill(raw: str) -> str | None:
    raw = (raw or "").strip()
    if not raw or len(raw) > 40:
        return None
    key = re.sub(r"[^a-z0-9#+/]", "", raw.lower())
    if not key:
        return None
    return SKILL_ALIASES.get(key) or (raw[0].upper() + raw[1:] if raw.islower() else raw)


def annual_salary(p: dict) -> tuple[float | None, str]:
    """Return (annual midpoint, note) or (None, reason). Converts hourly/monthly, rejects outliers."""
    lo, hi = p.get("salary_min"), p.get("salary_max")
    vals = [v for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None, "no salary"
    mid = sum(vals) / len(vals)
    per = (p.get("salary_period") or "").lower()
    if per == "hour" or (not per and mid < 500):
        mid *= HOURS_PER_YEAR
    elif per == "month":
        mid *= MONTHS_PER_YEAR
    if mid < 3000 or mid > 5_000_000:
        return None, "implausible salary"
    return mid, "ok"


def pct(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * q
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def salary_stats(postings: list[dict], currency_hint: str = "") -> dict:
    by_cur: dict[str, list[float]] = {}
    skipped = 0
    for p in postings:
        mid, _ = annual_salary(p)
        if mid is None:
            continue
        cur = p.get("currency") or currency_hint or "UNKNOWN"
        by_cur.setdefault(cur, []).append(mid)
    if not by_cur:
        return {"currency": currency_hint, "n": 0, "disclosed_share": 0.0, "other_currency_excluded": 0}
    cur = max(by_cur, key=lambda c: len(by_cur[c]))  # one currency only: the most common
    v = by_cur[cur]
    skipped = sum(len(x) for c, x in by_cur.items() if c != cur)
    n_total = max(len(postings), 1)
    return {"currency": cur, "period": "year", "n": len(v), "median": round(st.median(v)),
            "p25": round(pct(v, .25)), "p75": round(pct(v, .75)),
            "disclosed_share": round(len(v) / n_total, 3), "other_currency_excluded": skipped}


def recency(postings: list[dict]) -> dict:
    now = datetime.now(timezone.utc)
    ages = []
    for p in postings:
        try:
            d = datetime.fromisoformat(str(p.get("created", "")).replace("Z", "+00:00"))
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)
            ages.append((now - d).days)
        except ValueError:
            continue
    if not ages:
        return {"n_dated": 0}
    return {"n_dated": len(ages), "median_age_days": int(st.median(ages)),
            "within_7d": sum(a <= 7 for a in ages), "within_30d": sum(a <= 30 for a in ages)}


def top_employers(postings: list[dict], k: int = 8) -> list[tuple[str, int]]:
    c = Counter((p.get("company") or "").strip() for p in postings if (p.get("company") or "").strip())
    return c.most_common(k)


def count_skills(per_posting: dict[str, list[str]]) -> list[tuple[str, int]]:
    """Each skill counted at most once per posting, after alias merging."""
    c: Counter = Counter()
    for skills in per_posting.values():
        c.update({s for s in (canon_skill(x) for x in skills) if s})
    return c.most_common(15)


def confidence(n: int, total: int) -> str:
    """High: >=30 postings behind it; Medium: 10-29; Low: <10 (also Low if the whole sample is tiny)."""
    if n >= 30 and total >= 30:
        return "High"
    if n >= 10:
        return "Medium"
    return "Low"
