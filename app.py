"""Web UI. Run: streamlit run app.py"""
import json
import os
import uuid
from html import escape

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from scout import stats
from scout.graph import build_graph

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", layout="centered")

CSS = """
<style>
.block-container {max-width: 880px; padding-top: 2.6rem;}
#MainMenu, footer, [data-testid="stDecoration"] {display: none;}
.sans, .kpi, .tag, .trace, .ev, .eyebrow {font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;}
.masthead {border-bottom: 2px solid #1b1f27; padding-bottom: .7rem; margin-bottom: 1.4rem;}
.masthead h1 {font-size: 2.1rem; font-weight: 600; letter-spacing: -.02em; margin: 0; padding: 0;}
.eyebrow {font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; color: #6b6f78;}
.outlook {border-left: 5px solid var(--c); background: #fff; padding: .9rem 1.1rem; margin: .4rem 0 1.2rem;}
.outlook b {font-size: 1.5rem; color: var(--c); font-weight: 600;}
.outlook p {margin: .2rem 0 0; color: #3a3f4a;}
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid #1b1f27; border-bottom: 1px solid #cfcabd; margin-bottom: 1.4rem;}
.kpi {padding: .8rem .9rem .8rem 0;}
.kpi + .kpi {border-left: 1px solid #cfcabd; padding-left: .9rem;}
.kpi .v {font-size: 1.45rem; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.2;}
.kpi .l {font-size: .72rem; color: #6b6f78; margin-top: .15rem;}
.insight {display: grid; grid-template-columns: 92px 1fr; gap: .9rem; padding: .8rem 0; border-bottom: 1px solid #dcd7ca;}
.tag {font-size: .66rem; letter-spacing: .1em; text-transform: uppercase; font-weight: 600; color: var(--c);}
.tag span {display: block; color: #6b6f78; font-weight: 400; letter-spacing: 0; text-transform: none; font-size: .72rem; margin-top: .15rem;}
.insight .f {font-weight: 600;}
.insight .s {color: #3a3f4a;}
.ev {font-size: .72rem; color: #6b6f78; margin-top: .25rem;}
.ev a {color: #1f3a5f; margin-right: .5rem;}
.rec {display: grid; grid-template-columns: 150px 1fr; padding: .45rem 0; border-bottom: 1px solid #dcd7ca;}
.rec .k {font-family: "Segoe UI", Arial, sans-serif; font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: #6b6f78; padding-top: .2rem;}
.trace {font-size: .8rem; color: #3a3f4a; padding: .18rem 0;}
.trace b {display: inline-block; min-width: 118px; color: #1b1f27; font-weight: 600;}
.note {padding: .25rem 0; color: #3a3f4a;}
h3 {font-size: 1.05rem !important; margin-top: 1.6rem !important;}
</style>
"""
OUTLOOK_COLOUR = {"Favourable": "#1f6b45", "Competitive": "#9a5b00", "Hard to fill": "#a3271f", "Not enough evidence": "#6b6f78"}
CONFIDENCE_COLOUR = {"High": "#1f6b45", "Medium": "#9a5b00", "Low": "#6b6f78"}


@st.cache_resource
def graph():
    # One graph and one checkpointer for the whole server, so a paused run survives Streamlit reruns.
    return build_graph()


def describe(node: str, update: dict) -> str:
    """One trace line per graph step, written from what that node returned."""
    if node == "check_clarity":
        q = update.get("pending_questions") or []
        return f"Not clear enough to search. {len(q)} question(s) for the user." if q else \
            f"Request is clear: {update['request'].role}, {update['request'].location}."
    if node == "clarify":
        return "Paused for the user, then resumed with the answers."
    if node == "plan":
        p = update["plan"]
        return f"Titles {', '.join(p.titles)} in {p.location} ({p.country}), last {p.max_days_old} days."
    if node == "approve_plan":
        return "; ".join(update.get("assumptions") or ["Search plan confirmed."])
    if node == "search":
        calls = getattr(update["messages"][-1], "tool_calls", [])
        return f"Model requested {len(calls)} jobs API call(s)." if calls else "Model finished searching."
    if node == "tools":
        return " | ".join(str(m.content).split(". Sample")[0] for m in update["messages"])
    if node == "collect":
        return f"{len(update['postings'])} postings after removing duplicates."
    if node == "broaden":
        return update["assumptions"][0]
    if node == "analyse_batch":
        return f"Read {len(update.get('extractions', []))} postings for skills." if update.get("extractions") else update["errors"][0]
    if node == "aggregate":
        return f"Statistics computed in Python from {update['stats']['n_relevant']} relevant postings."
    if node == "write_brief":
        return "Wording written and number-checked against the evidence."
    return "Done."


def advance(payload):
    """Run the graph until it finishes or pauses, showing each step as it happens."""
    ss = st.session_state
    config = {"configurable": {"thread_id": ss.thread}, "recursion_limit": 60}
    pause = None
    with st.status("Working", expanded=True) as status:
        for chunk in graph().stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    pause = update[0].value
                elif node != "render":
                    ss.trace.append((node, describe(node, update or {})))
                    status.markdown(f'<div class="trace"><b>{node}</b>{escape(ss.trace[-1][1])}</div>', unsafe_allow_html=True)
        status.update(label="Waiting for you" if pause else "Brief ready", state="complete")
    ss.pause = pause
    ss.result = None if pause else graph().get_state(config).values
    st.rerun()


def link(url: str, label) -> str:
    return f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener">{label}</a>' if url.startswith("http") else ""


def show_notes(b: dict):
    notes = b["run_notes"]
    with st.expander("Run notes: questions, searches and assumptions"):
        lines = [f"Asked: {qa['question']} Answered: {qa['answer']}" for qa in notes["questions_and_answers"]] \
            or ["No clarifying questions were needed."]
        lines += notes["searches_run"] + notes["assumptions"] + [f"Problem: {e}" for e in notes["errors"]]
        st.markdown("".join(f'<div class="note">{escape(x)}</div>' for x in lines), unsafe_allow_html=True)
    with st.expander("How the agent routed this run"):
        st.markdown("".join(f'<div class="trace"><b>{n}</b>{escape(t)}</div>' for n, t in st.session_state.trace),
                    unsafe_allow_html=True)


def show_brief(result: dict):
    b, s = result["brief"], result["stats"]
    sal = s["salary"]
    st.markdown(f'<div class="eyebrow">Talent market brief</div><h2 style="margin:.1rem 0 .6rem;padding:0">'
                f'{escape(b["role"])}, {escape(b["location"])}</h2>'
                f'<div class="outlook" style="--c:{OUTLOOK_COLOUR[b["hiring_outlook"]]}"><div class="eyebrow">Hiring outlook</div>'
                f'<b>{b["hiring_outlook"]}</b><p>{escape(b["outlook_reason"])}</p></div>', unsafe_allow_html=True)

    if b["run_notes"]["errors"]:
        st.warning("Some steps failed during this run:\n\n" + "\n".join(f"- {e}" for e in dict.fromkeys(b["run_notes"]["errors"])))
    if not s["n_relevant"]:
        st.write(b["summary"])
        show_notes(b)
        return

    kpis = [(s["n_relevant"], "postings analysed"), (f'{s["market_count"]:,}', "open matches reported"),
            (f'{sal["currency"]} {stats.money(sal["median"])}' if sal else "n/a", "median advertised pay, yearly"),
            (f'{s["pay_share"]:.0%}', "of ads disclose pay")]
    st.markdown('<div class="kpis">' + "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
                                               for v, l in kpis) + "</div>", unsafe_allow_html=True)
    st.write(b["summary"])

    st.markdown("### Insights")
    rows = ""
    for i in b["insights"]:
        ev = "".join(link(u, f"posting {n}") for n, u in enumerate(i["evidence"], 1))
        rows += (f'<div class="insight"><div class="tag" style="--c:{CONFIDENCE_COLOUR[i["confidence"]]}">{i["confidence"]}'
                 f'<span>{i["postings_count"]} postings</span></div><div><div class="f">{escape(i["finding"])}</div>'
                 f'<div class="s">{escape(i["so_what"])}</div><div class="ev">{ev}</div></div></div>')
    st.markdown(rows, unsafe_allow_html=True)

    if s["top_skills"]:
        st.markdown("### Skills named in postings")
        st.dataframe([{"Skill": t["skill"], "Postings": t["count"]} for t in s["top_skills"]], hide_index=True,
                     column_config={"Postings": st.column_config.ProgressColumn(
                         format="%d", min_value=0, max_value=max(s["with_skills"], 1))})
        st.caption(f"Out of the {s['with_skills']} postings that name any skill. The jobs API returns only the start of each ad.")

    rec = b["recommendations"]
    st.markdown("### Recommendations")
    st.markdown("".join(f'<div class="rec"><div class="k">{k}</div><div>{escape(v)}</div></div>' for k, v in [
        ("Job title", rec["job_title"]), ("Salary band", rec["salary_band"]),
        ("Lead the ad with", ", ".join(rec["top_skills"]) or "Not enough skill data")]), unsafe_allow_html=True)

    show_notes(b)

    left, right, _ = st.columns([1, 1, 2])
    left.download_button("Download JSON", json.dumps(b, indent=2, ensure_ascii=False), "brief.json", "application/json")
    right.download_button("Download Markdown", result["markdown"], "brief.md", "text/markdown")


# --- Page ---------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="masthead"><div class="eyebrow">Evidence-backed hiring research</div>'
            '<h1>Talent Market Scout</h1></div>', unsafe_allow_html=True)
try:  # when deployed, the keys come from Streamlit's Secrets box instead of .env
    os.environ.update({k: v for k, v in st.secrets.items() if isinstance(v, str)})
except FileNotFoundError:
    pass
missing = [k for k in ("GROQ_API_KEY", "GROQ_MODEL", "ADZUNA_APP_ID", "ADZUNA_APP_KEY") if not os.getenv(k)]
if missing:
    st.error(f"Missing settings: {', '.join(missing)}. Add them to .env, or to Secrets if the app is deployed.")
    st.stop()

ss = st.session_state
for key, default in [("thread", ""), ("trace", []), ("pause", None), ("result", None)]:
    ss.setdefault(key, default)

with st.form("request"):
    text = st.text_input("Hiring request", placeholder="Role, location. For example: Data Analyst, Bangalore")
    review = st.checkbox("Let me review the search plan before any postings are fetched", value=True)
    if st.form_submit_button("Research this role", type="primary") and text.strip():
        ss.thread, ss.trace = str(uuid.uuid4()), []  # a new thread id starts a fresh run in the checkpointer
        advance({"raw_request": text, "review_plan": review})

if ss.pause and ss.pause["type"] == "questions":
    st.markdown("### The agent needs a few details")
    with st.form("answers"):
        answers = [st.text_input(q) for q in ss.pause["questions"]]
        if st.form_submit_button("Continue", type="primary"):
            advance(Command(resume=answers))

elif ss.pause and ss.pause["type"] == "plan":
    p = ss.pause["plan"]
    st.markdown("### Review the search plan")
    with st.form("plan"):
        titles = st.text_input("Job titles to search (up to 3, separated by commas)", ", ".join(p["titles"]))
        a, b_ = st.columns(2)
        location = a.text_input(f"Location (country: {p['country']})", p["location"])
        days = b_.number_input("Posted within the last (days)", 7, 180, p["max_days_old"])
        if st.form_submit_button("Approve and fetch postings", type="primary"):
            picked = [t.strip() for t in titles.split(",") if t.strip()][:3]
            advance(Command(resume={"titles": picked or p["titles"], "location": location.strip(), "max_days_old": int(days)}))

elif ss.result:
    show_brief(ss.result)
