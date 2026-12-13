from __future__ import annotations

from .schemas import MarketBrief


def to_markdown(b: MarketBrief) -> str:
    r, n, band = b.recommendations, b.run_notes, b.recommendations.salary_band
    L = [f"# Talent Market Brief: {b.role} - {b.location}", "", "## Summary", b.summary, "", "## Insights"]
    for i in b.insights:
        L.append(f"- **[{i.confidence}]** {i.text} _(based on {i.postings_behind} postings)_")
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.suggested_job_title}"]
    if band.median:
        L.append(f"- **Salary band:** {band.currency} {band.p25:,.0f} - {band.p75:,.0f} per {band.period} "
                 f"(median {band.median:,.0f}; n={band.n_with_salary})")
    else:
        L.append("- **Salary band:** not available (no usable disclosed pay)")
    L.append(f"- **Skills to lead the JD with:** {', '.join(r.top_skills) or 'n/a'}")
    if r.rationale:
        L.append(f"- **Why:** {r.rationale}")
    L += ["", f"## Hiring outlook: {b.hiring_outlook.label}", b.hiring_outlook.reason, "", "## Run notes"]
    L.append(f"- Questions asked: {'; '.join(n.questions_asked) or 'none'}")
    L.append(f"- Answers given: {'; '.join(n.answers_given) or 'none'}")
    L.append(f"- Postings fetched/analysed: {n.postings_fetched}/{n.postings_analysed} "
             f"(sources: {', '.join(n.sources) or 'n/a'}; broadening retries: {n.broaden_rounds})")
    for a in n.assumptions:
        L.append(f"- Assumption: {a}")
    for w in n.warnings:
        L.append(f"- Warning: {w}")
    return "\n".join(L) + "\n"
