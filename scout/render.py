"""MarketBrief (as a dict) -> readable Markdown."""


def to_markdown(b: dict) -> str:
    notes, rec = b["run_notes"], b["recommendations"]
    out = [f"# Talent market brief: {b['role']}, {b['location']}", "",
           f"**Hiring outlook: {b['hiring_outlook']}.** {b['outlook_reason']}", "",
           "## Summary", b["summary"], "", "## Insights"]
    for i in b["insights"]:
        links = " ".join(f"[{n}]({u})" for n, u in enumerate(i["evidence"], 1))
        out.append(f"- **[{i['confidence']} · {i['postings_count']} postings]** {i['finding']} {i['so_what']}"
                   + (f" Evidence: {links}" if links else ""))
    out += ["", "## Recommendations",
            f"- **Job title:** {rec['job_title']}",
            f"- **Salary band:** {rec['salary_band']}",
            f"- **Lead the job description with:** {', '.join(rec['top_skills']) or 'not enough skill data'}",
            "", "## Run notes",
            f"- Postings fetched: {notes['postings_fetched']}; analysed as relevant: {notes['postings_analysed']}",
            f"- Broadening retries used: {notes['broadening_retries']} of 2"]
    out += [f"- Asked: {qa['question']} Answered: {qa['answer']}" for qa in notes["questions_and_answers"]] \
        or ["- No clarifying questions were needed."]
    out += [f"- Search: {s}" for s in notes["searches_run"]]
    out += [f"- Assumption: {a}" for a in notes["assumptions"]]
    out += [f"- Problem: {e}" for e in notes["errors"]]
    return "\n".join(out) + "\n"
