# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed market brief: how many jobs are open, what they pay, which skills employers want, and how hard the role is to fill.

**Live app:** https://talent-market-scout1.streamlit.app

## Setup

Needs Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Fill in `.env`: a [Groq](https://console.groq.com) API key and model, and an [Adzuna](https://developer.adzuna.com) app id and key.

## Run

```
streamlit run app.py                                      # web UI
python main.py "Data Analyst, Bangalore"                  # or the terminal
python main.py "Data Analyst, Bangalore" --review-plan    # also pause to approve the search plan
python main.py "Engineer, Texas" --save samples/my-run    # asks questions, then saves JSON + Markdown
python main.py --graph                                    # prints the graph as a Mermaid diagram
python tests/test_stats.py                                # checks the statistics
```

If the request is ambiguous the agent pauses and asks 1-3 questions in the terminal, then resumes. Two finished runs are in [samples/](samples/).

## The one idea that makes this different

**The LLM reads; Python counts.**

The model is used only for what needs language understanding: judging whether a request is clear, choosing searches, and reading each posting to pull out skills and relevance. Every number in the brief (counts, medians, percentages, confidence tags) is computed in plain Python from those per-posting records.

What that buys:

- **Every number is traceable.** Each insight carries the IDs and links of the postings behind it. A reviewer can click through and check.
- **No invented statistics.** The model never sees a chance to make up a median.
- **Confidence tags are rules, not opinions.** The same evidence always gets the same tag.
- **Honest briefs.** Estimated salaries are excluded, thin data is labelled thin, and the run notes say what was assumed.

## Requirements

### Must have

| # | Requirement | Where it lives |
|---|---|---|
| 1 | `StateGraph` with typed state | `state.py`, `graph.py` |
| 2 | Pause with `interrupt()`, resume with `Command(resume=...)` | `clarify` node |
| 3 | Checkpointer (`MemorySaver`), resume on the same thread | `graph.py` |
| 4 | Conditional edge: clarify or skip | after `check_clarity` |
| 5 | Conditional edge: enough postings or fetch again (max 2 retries) | after `collect` |
| 6 | Jobs API as a `@tool` bound to the model | `tools.py`, `search` node |
| 7 | Brief produced through Pydantic models | `schemas.py`, `write_brief` node |
| 8 | Brief as JSON and Markdown | `render.py`, `main.py --save` |
| 9 | Edge cases do not crash the run | see "Edge cases" |

### Extras

| Extra | Status |
|---|---|
| Parallel batch analysis with `Send` | Built; it is part of the core design |
| Retry on malformed LLM output, then a fallback model (`GROQ_FALLBACK_MODEL`), then a non-LLM fallback in every LLM node | Built |
| Web UI that handles both pauses and shows each graph step live (`app.py`, Streamlit) | Built |
| Second pause: approve or edit the search plan before fetching (`approve_plan` node) | Built; on by default in the UI, `--review-plan` in the terminal |
| Deployed link | Live at https://talent-market-scout1.streamlit.app |
| `Store` for user preferences | Not built |

## Architecture

```
START
  |
intake ----------- parse request into state
  |
check_clarity ---- LLM, structured output: clear? + 1-3 questions
  |
  +-- unclear --> clarify (interrupt) --> back to check_clarity   [max 2 rounds]
  |
plan ------------- title variants, location, country, max age, target count
  |
approve_plan ----- optional second interrupt: user approves or edits the plan
  |
search <-> tools -- model with the search_jobs tool bound  <---+
  |                 (it chooses the calls; max 4 per round)    |
collect ---------- dedupe, drop irrelevant titles              |
  |                                                            |
  +-- too few and retries < 2 --> broaden ---------------------+
  |
  +-- enough, or retries used up
  |
fan out with Send -> analyse_batch x N   (LLM: skills + seniority per posting)
  |
aggregate -------- pure Python: counts, median, quartiles, skill tallies, confidence
  |
write_brief ------ LLM, structured output: wording only, numbers passed in
  |
render ----------- JSON + Markdown
  |
END
```

### Nodes

| Node | Uses LLM? | Job |
|---|---|---|
| `intake` | no | Store role, location and optional details |
| `check_clarity` | yes | Decide if the request can be searched as-is; write questions if not |
| `clarify` | no | `interrupt()` with the questions; save the answers |
| `plan` | yes | Build the search plan |
| `approve_plan` | no | Optional `interrupt()` with the plan; the user's edits are re-validated through `SearchPlan` |
| `search` | yes | Model decides which `search_jobs` calls to make; if the model fails, the plan is run directly |
| `tools` | no | `ToolNode` that executes the calls |
| `collect` | no | Rebuild the deduped posting set from all tool results |
| `broaden` | no | Widen the plan one step and count the retry |
| `analyse_batch` | yes | Extract skills per posting, one batch at a time |
| `aggregate` | no | All statistics and confidence tags |
| `write_brief` | yes | Summary, insights wording, recommendations, outlook reason |
| `render` | no | Markdown from the Pydantic brief |

### State

| Field | Type | Purpose |
|---|---|---|
| `request` | `HiringRequest` | Role, location, seniority, work mode, currency |
| `raw_request` | `str` | What the user typed |
| `review_plan` | `bool` | Whether to pause for plan approval |
| `pending_questions` | `list[str]` | Questions waiting for the user |
| `qa` | `list[dict]` (add reducer) | Every question asked and answer given |
| `clarify_rounds` | `int` | Stops the clarify loop after 2 rounds |
| `assumptions` | `list[str]` | Anything the agent decided on its own; goes into run notes |
| `plan` | `SearchPlan` | Titles, location, country, max age, target count |
| `messages` | `list` (add reducer) | Tool-calling conversation for the `search` node |
| `postings` | `dict[id, dict]` | Deduped postings |
| `searches` | `list[str]` | Log of every search run, for run notes |
| `market_count` | `int` | Total matches the API reports, beyond what was fetched |
| `retries` | `int` | Broadening attempts used (max 2) |
| `extractions` | `list` (add reducer) | Per-posting skills from parallel batches |
| `stats` | `dict` | Everything `aggregate` computed |
| `errors` | `list[str]` (add reducer) | API and LLM failures, reported in run notes |
| `brief` | `dict` | Final `MarketBrief`, dumped for JSON |
| `markdown` | `str` | The same brief, readable |

### The two routing decisions

**Request clear?** Unclear means the role spans unrelated professions ("Engineer") or the location spans very different markets ("Texas"). After 2 rounds of still-vague answers the agent stops asking, picks the most common reading, and records it as an assumption.

**Enough postings?** Target 50, minimum 20 postings after removing duplicates. Below 20, broaden in a fixed order:

1. Retry 1: search the looser titles from the plan and double the date range
2. Retry 2: widen the location (city to region, or region to country)

After 2 retries the agent continues with what it has and the brief says so.

### Confidence tags (computed in `aggregate`)

| Tag | Rule |
|---|---|
| High | 30 or more postings behind the insight |
| Medium | 10 to 29 |
| Low | under 10 |

The count is the postings behind that one insight: for pay, postings with a *disclosed* salary; for a skill, postings naming that skill. Below 5 disclosed salaries no band is given. The reasoning: under 10 postings a single employer can swing the result, and from 30 the median and shares stop moving much when a few postings change. All thresholds are constants at the top of `scout/stats.py`.

### Hiring outlook

A point score over three signals the data can support: total open matches (300+ is 1 point, 2,000+ is 2), many different employers (at least 70% of postings from distinct employers), and ads staying open (30%+ older than 30 days). 0 points is Favourable, 1-2 Competitive, 3+ Hard to fill. If no postings were analysed, the brief says "Not enough evidence" instead of picking one of the three, because any verdict would be invented. The rule lives in code; the LLM only writes the one-line reason.

### Number guard

After the LLM writes the summary, the code extracts every number from its text and checks each one appears in the computed facts. If not, it retries once with the offending numbers named, then falls back to template wording.

## Trade-offs

| Decision | Chosen | Given up | Why |
|---|---|---|---|
| Who does the maths | Python | Simpler single-prompt design | Numbers must trace to postings; LLMs miscount |
| Search node | Model chooses tool calls from the plan | Fully deterministic fetching | The spec asks for the model to decide how to use tools; call cap and plan keep it bounded |
| Broadening | Fixed order in code | LLM-invented broadening | Predictable, explainable live, cannot loop |
| Clarify loop | Max 2 rounds, then assume | Asking until perfect | A vague user should still get a brief |
| Salary | Disclosed pay only; estimated pay excluded | Larger salary sample | An estimate is not evidence |
| Hourly vs annual | Convert to annual at 2,080 hours | Exactness for part-time roles | Simple and stated in run notes |
| Skill merging | LLM normalises names per batch, then a small alias map in code | Perfect merging | Good enough; misses are listed as a limitation |
| LLM | Groq free tier, model name in `.env` | Strongest models | Free; swapping provider is a one-line change |
| Checkpointer | `MemorySaver` | Runs surviving a restart | Enough for the assessment; SQLite is the upgrade |
| UI | CLI first, Streamlit after | Polish | The core is 95% of the score |

## Edge cases

| Case | Handling |
|---|---|
| More than 200 postings | Batches of 15, analysed in parallel with `Send`, merged by the state reducer |
| Very few postings | Two broadening retries, then a brief with Low confidence tags and a note |
| Vague request or answer | Clarify loop with a 2-round cap, then recorded assumptions |
| No salary data | Pay section says "not enough disclosed pay"; no invented band |
| Hourly, monthly and annual mixed | Normalised to annual by magnitude, per country; conversions are listed in run notes |
| API rate limit, timeout, error | Tool retries with backoff, then returns an error message the model and run notes can see |
| Malformed LLM output | One retry; then each node has a non-LLM fallback and the failure is listed in run notes |

## Known limitations (to be honest about in the write-up)

- **Skill data is thin.** Adzuna returns only the first 500 characters of each ad. In the sample runs about a quarter of postings named any skill, so skill insights are mostly Low confidence. Skill shares are computed over the postings that name a skill, and the run notes say so.
- **The outlook is demand-side only.** Postings do not show how many candidates exist, so the outlook is a rule of thumb, not a measurement.
- **Few ads disclose pay** (about 15% in the samples), and the hourly/monthly/annual detection is a magnitude guess.
- **Employer names are not merged** ("Oracle" and "Oracle Corporation" count separately).
- **The market count is the largest single search's total**, not a deduplicated total across titles.
- **The broadening loop and API-failure paths were tested with simulated API responses, not live ones**, because the free Adzuna plan allows very few calls.
- **Very few postings can still read as Favourable.** The outlook rule treats low demand as easy hiring, but for a niche role it may mean scarce talent. Below 10 postings the code appends a fixed caveat to the outlook reason saying so.
- A paused run lives in memory, so it is lost if the process stops.
- Free-tier LLM rate limits make large runs slow. API responses are cached in `.cache/` for 24 hours to save calls.

## Project layout

```
scout/
  state.py      typed state
  schemas.py    Pydantic models
  tools.py      search_jobs @tool
  nodes.py      node functions
  stats.py      pure-Python statistics
  graph.py      StateGraph, edges, checkpointer
  render.py     brief to Markdown
main.py         CLI that handles the pauses
app.py          Streamlit UI
tests/
  test_stats.py
samples/        two sample runs
```

## Deploy

The UI runs on Streamlit Community Cloud: create an app from this repository with `app.py` as the entry file, and paste the contents of `.env` into the app's Secrets box (TOML format, values in quotes). Streamlit exposes those secrets as environment variables, which is what the code reads.

## Original build plan

| Day | Goal | Done when |
|---|---|---|
| 1 | Skeleton end to end | Graph runs; "Engineer, Texas" pauses and resumes; one real Adzuna fetch |
| 2 | Analysis and brief | Batched analysis, statistics, confidence tags, retry loop, JSON and Markdown brief |
| 3 | Finish and submit | Edge cases, two sample runs, final README, write-up, demo video; then extras |

## Stack

Python, LangGraph, LangChain, `langchain-groq`, Pydantic, `httpx`, Adzuna API.
