"""Graph nodes. Each takes the state and returns only the fields it changes."""
import json
import os

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.types import interrupt

from . import stats
from .render import to_markdown
from .schemas import (BatchExtraction, BriefDraft, ClarityCheck, HiringRequest, Insight, MarketBrief,
                      Recommendations, RunNotes, SearchPlan)
from .state import BatchState, ScoutState
from .tools import search_jobs

MAX_CLARIFY_ROUNDS = 2
MAX_RETRIES = 2            # broadening attempts
MIN_POSTINGS = 20          # fewer than this triggers broadening
MAX_CALLS_PER_ROUND = 4    # jobs API calls the model may make per search round
BATCH_SIZE = 15            # postings per LLM analysis call


def llm(build):
    """Apply `build` (bind tools or a schema) to the main model, with the fallback model behind it if one is set."""
    names = [os.environ["GROQ_MODEL"]] + [m for m in [os.getenv("GROQ_FALLBACK_MODEL")] if m]
    chains = [build(ChatGroq(model=m, temperature=0, max_retries=6, reasoning_effort="low")) for m in names]
    return chains[0].with_fallbacks(chains[1:]) if len(chains) > 1 else chains[0]


def structured(schema, system: str, user: str):
    """Ask the LLM for a Pydantic object. One retry on malformed output, then the caller's fallback applies."""
    model = llm(lambda m: m.with_structured_output(schema, method="json_schema"))
    messages = [SystemMessage(system), HumanMessage(user)]
    try:
        return model.invoke(messages)
    except Exception:
        return model.invoke(messages)


# --- 1. Intake ------------------------------------------------------------
def intake(state: ScoutState) -> dict:
    return {"raw_request": state.get("raw_request", "").strip(), "clarify_rounds": 0, "retries": 0}


# --- 2. Clarify -----------------------------------------------------------
CLARITY_PROMPT = """You screen hiring requests before a job-market search.

A request is CLEAR when both are true:
- The role names one profession. "Data Analyst", "Registered Nurse", "Software Developer" and "Civil Engineer" are clear. "Engineer", "Manager" and "Analyst" alone are not: they span unrelated professions. A profession that merely has specialisms (frontend or backend, ICU or paediatric) is still clear: never ask which specialism.
- The location is one labour market: a city or metro area, or a whole country. A large state or region with several very different cities ("Texas", "South India") is not clear. A missing location is not clear.

Seniority, work mode and currency are optional. Never ask about them; record them only if the user stated them.

If the request is not clear, write 1 to 3 short questions, one per missing thing, each offering examples the user can pick from.
If the user has already answered questions, use the answers. An answer like "any" or "whatever" for the location means the whole state or country: accept it and record that as an assumption.
List every choice you made that the user did not state under assumptions."""

FORCE_PROMPT = """

The user has been asked enough. You MUST set is_clear to true and ask nothing. Pick the most common reading of the role and the widest sensible location, and list each choice under assumptions."""


def check_clarity(state: ScoutState) -> dict:
    forced = state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS
    user = f"Hiring request: {state['raw_request'] or '(empty)'}\n"
    for qa in state.get("qa", []):
        user += f"Asked: {qa['question']}\nAnswered: {qa['answer']}\n"
    try:
        check = structured(ClarityCheck, CLARITY_PROMPT + (FORCE_PROMPT if forced else ""), user)
    except Exception as e:
        # LLM unavailable: read "role, location" literally and carry on.
        role, _, location = state["raw_request"].partition(",")
        return {"request": HiringRequest(role=role.strip(), location=location.strip()), "pending_questions": [],
                "errors": [f"Clarity check failed ({type(e).__name__}); request used as typed."]}
    ask = not check.is_clear and check.questions and not forced
    return {"request": check.request,
            "pending_questions": check.questions[:3] if ask else [],
            # Assumptions made while still asking are not final, so they are not recorded yet.
            "assumptions": [] if ask else check.assumptions}


def clarify(state: ScoutState) -> dict:
    # The graph stops here. On resume this node runs again from the top and interrupt() returns the answer,
    # so nothing may come before this line that should not run twice.
    answer = interrupt({"type": "questions", "questions": state["pending_questions"]})
    questions = state["pending_questions"]
    if isinstance(answer, str):
        pairs = [{"question": " / ".join(questions), "answer": answer.strip() or "(no answer)"}]
    else:
        pairs = [{"question": q, "answer": str(a).strip() or "(no answer)"} for q, a in zip(questions, answer)]
    return {"qa": pairs, "pending_questions": [], "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# --- 3. Plan and search -----------------------------------------------------
PLAN_PROMPT = """You plan a job-postings search for a talent market brief.

- titles: 2-3 job titles employers really put on ads for this exact role. Include the seniority only if the user asked for one. Searches match on the job title, so keep each title short.
- extra_titles: 2-3 looser or adjacent titles. They are used only if the first search finds too few postings.
- location: the place name as a jobs site would index it (use current official city names, e.g. "Bengaluru" may be searched as "Bangalore").
- wider_location: the surrounding state or region, or "" for the whole country.
- country: the two-letter code of the country the location is in."""

SEARCH_PROMPT = f"""You gather job postings using the search_jobs tool.

Follow the search plan in the latest user message. Search every title in the plan: make one call per job title, all in your first reply, using the plan's location, country and max_days_old.
You may make at most {MAX_CALLS_PER_ROUND} calls in this round. Ask for page 2 of a title only if page 1 returned a full 50 postings and the target is not yet met.
Do not repeat a search you have already run with the same arguments. If a search fails, do not retry it more than once.
When the planned searches are done, reply with one short sentence and no tool call."""


def plan_text(plan: SearchPlan) -> str:
    return (f"titles: {plan.titles}; location: \"{plan.location}\"; country: {plan.country}; "
            f"max_days_old: {plan.max_days_old}; target postings: {plan.target}")


def plan(state: ScoutState) -> dict:
    req = state["request"]
    try:
        p = structured(SearchPlan, PLAN_PROMPT, req.model_dump_json(exclude_none=True))
        errors = []
    except Exception as e:
        p = SearchPlan(titles=[req.role], extra_titles=[], location=req.location, wider_location="", country="us")
        errors = [f"Planning failed ({type(e).__name__}); searched the role as typed, assuming the US."]
    return {"plan": p, "errors": errors}


def approve_plan(state: ScoutState) -> dict:
    """Optional second pause: the user approves the plan or sends back edited fields."""
    p, notes = state["plan"], []
    if state.get("review_plan"):
        edit = interrupt({"type": "plan", "plan": p.model_dump()})
        if isinstance(edit, dict) and edit:
            try:
                edited = SearchPlan(**{**p.model_dump(), **edit})  # re-validated: this is user input
                if edited != p:
                    p, notes = edited, [f"The user edited the search plan to: {plan_text(edited)}."]
            except ValueError:
                notes = ["The user's edit to the search plan was not valid, so the original plan was used."]
    return {"plan": p, "assumptions": notes, "messages": [HumanMessage(f"Search plan: {plan_text(p)}")]}


def calls_this_round(messages: list) -> int:
    n = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        n += isinstance(m, ToolMessage)
    return n


def search(state: ScoutState) -> dict:
    messages = state["messages"]
    round_start = isinstance(messages[-1], HumanMessage)
    budget = MAX_CALLS_PER_ROUND - calls_this_round(messages)
    try:
        # A new round must start with a tool call; after that the model decides when it is done.
        model = llm(lambda m: m.bind_tools([search_jobs], tool_choice="any" if round_start else "auto"))
        reply = model.invoke([SystemMessage(SEARCH_PROMPT)] + messages)
        if len(reply.tool_calls) > budget:
            reply = AIMessage(content="", tool_calls=reply.tool_calls[:budget], id=reply.id)
        return {"messages": [reply]}
    except Exception as e:
        if not round_start:
            return {"messages": [AIMessage("Search stopped early.")], "errors": [f"Search model failed ({type(e).__name__})."]}
        # Fallback: run the plan directly so a model failure does not end the run.
        p = state["plan"]
        calls = [{"name": "search_jobs", "id": f"fallback_{state.get('retries', 0)}_{i}", "type": "tool_call",
                  "args": {"title": t, "location": p.location, "country": p.country, "max_days_old": p.max_days_old}}
                 for i, t in enumerate(p.titles[-MAX_CALLS_PER_ROUND:])]
        return {"messages": [AIMessage(content="", tool_calls=calls)],
                "errors": [f"Search model failed ({type(e).__name__}); the plan was run directly."]}


def collect(state: ScoutState) -> dict:
    """Rebuild the deduped posting set from every tool result so far."""
    postings, seen, searches, market_count, errors = {}, set(), [], 0, []
    current_round = calls_this_round(state["messages"])
    tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    for i, m in enumerate(tool_messages):
        art = m.artifact or {"query": "malformed tool call", "error": str(m.content)[:200], "postings": [], "count": 0}
        if art.get("error"):
            if i >= len(tool_messages) - current_round:  # report each failure once
                errors.append(f"Jobs API: {art['query']} failed: {art['error']}")
            continue
        new = 0
        for p in art["postings"]:
            # The same ad is often listed twice under different ids.
            twin = (p["title"].lower(), p["company"].lower(), p["location"].lower())
            if p["id"] and p["id"] not in postings and twin not in seen:
                postings[p["id"]] = p
                seen.add(twin)
                new += 1
        market_count = max(market_count, art["count"])
        searches.append(f"{art['query']}: {art['count']} matches, {new} new postings kept")
    return {"postings": postings, "searches": searches, "market_count": market_count, "errors": errors}


def broaden(state: ScoutState) -> dict:
    """Widen the plan one fixed step. Step 1: more titles, longer date range. Step 2: wider location."""
    p, step = state["plan"], state.get("retries", 0) + 1
    if step == 1:
        p = p.model_copy(update={"titles": p.extra_titles or p.titles, "max_days_old": p.max_days_old * 2})
        note = f"added titles {p.titles} and extended the date range to {p.max_days_old} days"
    else:
        where = p.wider_location if p.wider_location.lower() != p.location.lower() else ""
        p = p.model_copy(update={"location": where})
        note = f"widened the location to {where or 'the whole country'}"
    found = len(state.get("postings", {}))
    return {"plan": p, "retries": step,
            "assumptions": [f"Only {found} postings found, so the search was broadened (retry {step} of {MAX_RETRIES}): {note}."],
            "messages": [HumanMessage(f"Only {found} postings so far. Broadened search plan: {plan_text(p)}")]}


# --- 4. Analyse -------------------------------------------------------------
EXTRACT_PROMPT = """You read job postings and extract facts. You do not count or summarise.

For each posting return:
- id: exactly as given.
- relevant: false only if the posting is clearly a different profession from the requested role (e.g. a "Sales Engineer" ad when the role is "Civil Engineer"). Seniority differences are still relevant.
- skills: the hard skills, tools, technologies and required qualifications named in the title or description. Rules:
  - Only what the text names. Never add skills that are merely typical for the role.
  - Canonical names: "PostgreSQL" not "Postgres", "JavaScript" not "JS", "Excel" not "MS Excel", "Power BI", "SQL".
  - One entry per skill, no duplicates. No soft skills ("communication"), no benefits, no job titles.
  - If the text names none, return an empty list.

Return one item for every posting given, and no others."""


def analyse_batch(state: BatchState) -> dict:
    batch = state["batch"]
    lines = "\n".join(json.dumps({"id": p["id"], "title": p["title"], "description": p["description"][:600]},
                                 ensure_ascii=False) for p in batch)
    try:
        result = structured(BatchExtraction, EXTRACT_PROMPT, f"Requested role: {state['role']}\n\nPostings:\n{lines}")
    except Exception as e:
        return {"errors": [f"Skill analysis failed for a batch of {len(batch)} postings ({type(e).__name__}); "
                           "they are counted for demand and pay but not for skills."]}
    ids = {p["id"] for p in batch}
    return {"extractions": [item.model_dump() for item in result.items if item.id in ids]}


def aggregate(state: ScoutState) -> dict:
    postings, req, p = state.get("postings", {}), state["request"], state["plan"]
    s = stats.compute(postings, state.get("extractions", []), state.get("market_count", 0), p.country)
    notes = []
    if len(postings) < MIN_POSTINGS:
        notes.append(f"Only {len(postings)} postings were found after {state.get('retries', 0)} broadening retries; "
                     "treat every finding as directional.")
    if s["n_fetched"] > s["n_relevant"]:
        notes.append(f"{s['n_fetched'] - s['n_relevant']} posting(s) were judged a different profession and left out.")
    if s["n_relevant"]:
        notes.append(f"The jobs API returns only the first 500 characters of each ad. {s['with_skills']} of {s['n_relevant']} "
                     "postings named a skill in that text, so skill shares are computed over those and undercount the full ads.")
    conv = {k: v for k, v in s["pay_converted"].items() if k != "annual"}
    if conv:
        notes.append(f"Pay that looked {' or '.join(conv)} was converted to annual ({conv}); hourly uses {stats.HOURS_PER_YEAR} hours a year.")
    if s["salary"] and req.currency and req.currency.upper() != s["salary"]["currency"]:
        notes.append(f"Pay is reported in {s['salary']['currency']} as advertised; it was not converted to {req.currency}.")
    notes.append("Estimated salaries supplied by the jobs API were excluded; only pay stated in the ad counts.")
    return {"stats": s, "assumptions": notes}


# --- 5. Write the brief -------------------------------------------------------
BRIEF_PROMPT = """You write the wording of a talent market brief for a customer success manager to hand to a client.

You are given facts that were computed from real job postings, and a hiring outlook that was decided by a rule. You add wording only:
- summary: 2-3 plain sentences on the market for this role and location.
- suggested_job_title: the title to advertise, chosen from the titles seen in the postings.
- outlook_reason: one line explaining the given outlook using the given signals. Do not change the outlook.
- implications: for each fact key, one sentence on what it means for the hiring team.

Postings measure employer demand only. Never say anything about candidates: not how many there are, nor whether they are available or actively looking. Talk about employers and ads.
Hard rule: every number you write must appear in the facts or signals exactly as given. Do not calculate, round or estimate new numbers. If a fact has Low confidence, say it is directional. Do not mention facts you were not given."""


def write_brief(state: ScoutState) -> dict:
    s, req = state["stats"], state["request"]
    facts, errors = s["facts"], []
    payload = json.dumps({"role": req.role, "location": req.location, "seniority": req.seniority,
                          "hiring_outlook": s["outlook"], "outlook_signals": s["outlook_signals"],
                          "titles_seen": s["top_titles"],
                          "facts": [{k: f[k] for k in ("key", "finding", "confidence")} for f in facts]}, ensure_ascii=False)
    allowed = stats.numbers_in(payload)
    draft = None
    if s["n_relevant"]:
        try:
            draft = structured(BriefDraft, BRIEF_PROMPT, payload)
            written = " ".join([draft.summary, draft.outlook_reason] + [i.so_what for i in draft.implications])
            invented = stats.numbers_in(written) - allowed
            if invented:  # number guard: one corrective retry, then fall back to template text
                draft = structured(BriefDraft, BRIEF_PROMPT, payload + f"\n\nYour last draft used numbers that are not in the facts: {sorted(invented)}. Rewrite without them.")
                written = " ".join([draft.summary, draft.outlook_reason] + [i.so_what for i in draft.implications])
                if stats.numbers_in(written) - allowed:
                    draft = None
                    errors.append("The model's wording contained numbers not found in the evidence; template wording was used instead.")
        except Exception as e:
            errors.append(f"Brief wording failed ({type(e).__name__}); template wording was used instead.")

    so_what = {i.key: i.so_what for i in draft.implications} if draft else {}
    sal = s["salary"]
    if s["n_relevant"] == 0:
        if state.get("errors"):
            summary = (f"This run could not measure the market for {req.role} in {req.location}: some steps failed, "
                       "so finding no postings says nothing about demand. See the problems in the run notes.")
        else:
            summary = f"No relevant postings were found for {req.role} in {req.location}, even after broadening the search."
        reason = "No postings were analysed, so no outlook is given."
    else:
        summary = draft.summary if draft else " ".join(f["finding"] for f in facts[:3])
        reason = draft.outlook_reason if draft else s["outlook_signals"] + "."
        if s["n_relevant"] < stats.MEDIUM_N:  # the caveat is added by code so it cannot be left out
            reason += f" This rests on only {s['n_relevant']} postings, so it is directional: few ads can mean low demand or a scarce, niche profile."

    brief = MarketBrief(
        role=req.role, location=req.location, summary=summary,
        insights=[Insight(finding=f["finding"], so_what=so_what.get(f["key"], ""), confidence=f["confidence"],
                          postings_count=f["postings_count"], evidence=f["evidence"]) for f in facts],
        recommendations=Recommendations(
            job_title=draft.suggested_job_title if draft else (s["top_titles"] or [req.role])[0],
            salary_band=(f"{sal['currency']} {stats.money(sal['q1'])} to {stats.money(sal['q3'])} a year "
                         f"(median {stats.money(sal['median'])}; {stats.confidence(sal['n'])} confidence, {sal['n']} postings)") if sal else "Not enough disclosed pay to recommend a band.",
            top_skills=[t["skill"] for t in s["top_skills"][:5] if t["count"] >= 2]),
        hiring_outlook=s["outlook"], outlook_reason=reason,
        run_notes=RunNotes(
            questions_and_answers=state.get("qa", []), searches_run=state.get("searches", []),
            broadening_retries=state.get("retries", 0), postings_fetched=s["n_fetched"],
            postings_analysed=s["n_relevant"], assumptions=state.get("assumptions", []),
            errors=state.get("errors", []) + errors))
    return {"brief": brief.model_dump(), "errors": errors}


def render(state: ScoutState) -> dict:
    return {"markdown": to_markdown(state["brief"])}
