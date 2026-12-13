# Talent Market Scout Agent: write-up

Repository: https://github.com/abhayjeet5465/joveo · Live app: https://talent-market-scout1.streamlit.app

## Architecture

The agent is one LangGraph `StateGraph` with thirteen nodes. The design rule behind it is **the LLM reads, Python counts**. The model does the language work: judging whether a request is clear, planning the search, choosing the jobs API calls, and reading each posting for skills. Every number in the brief (counts, median, quartiles, shares, confidence tags, the outlook) is computed in plain Python in `scout/stats.py`, and each insight carries links to the postings behind it. The model then writes the wording around those facts, and a number guard rejects any figure in its text that is not in the computed facts.

I chose this split because the brief is only useful to a client if its numbers can be checked, and an LLM asked to "summarise 100 postings" will produce plausible numbers that cannot.

The state is a `TypedDict`. Fields written by parallel nodes (`extractions`, `errors`, `assumptions`) use an `add` reducer so batches analysed with `Send` merge safely. Both routing decisions are conditional edges, not logic hidden inside a node:

- **Request clear?** `check_clarity` to `clarify` or `plan`.
- **Enough postings?** `collect` to `broaden` (at most twice) or to the parallel analysis.

Broadening follows a fixed order in code (looser titles and a longer date range, then a wider location), so it is predictable and cannot loop.

## Human-in-the-loop

There are two pauses, both using `interrupt()` and resumed with `Command(resume=...)` on the same thread through a `MemorySaver` checkpointer.

1. **Clarify.** If the role spans unrelated professions ("Engineer") or the location spans several markets ("Texas"), the graph pauses with 1-3 questions. The answers are appended to state and the request is re-checked, so a vague answer earns one more round. After two rounds the agent stops asking, picks the most common reading, and records it as an assumption in the run notes.
2. **Approve the plan** (optional). The user can edit the titles, location and date range before any API call is spent. Edits are re-validated through the same Pydantic model.

On resume LangGraph re-runs the paused node from its first line, so both pause nodes call `interrupt()` before doing anything else.

## Failure modes

- **Skill data is thin.** Adzuna returns the first 500 characters of each ad. About a quarter of postings name any skill, so skill insights are mostly Low confidence. The brief states the denominator it used.
- **The outlook is a rule of thumb.** Postings show employer demand, not candidate supply. Few postings can mean low demand or a scarce profile; the agent cannot tell which, and says so when fewer than 10 postings back the verdict.
- **Pay is sparse and guessed at.** About 15% of ads disclose pay. Hourly, monthly and annual figures are told apart by magnitude, which will misread unusual salaries.
- **Small things:** employer name variants are not merged ("Oracle", "Oracle Corporation"); the market count is the largest single search's total; relevance is one LLM judgement per posting.
- **Testing gap.** The broadening loop and API-failure handling were tested with simulated API responses, because the free jobs API plan allows very few calls. A paused run lives in memory and is lost on restart.

## What's next

1. A jobs source with full descriptions, which fixes the weakest part of the brief. The API sits behind one tool function.
2. A supply-side signal (for example, how long ads stay open across repeated runs) to ground the outlook.
3. A persistent checkpointer (SQLite or Postgres) and a LangGraph `Store` to remember preferences such as currency.
4. An evaluation set of hand-labelled postings to measure skill extraction and tune the confidence thresholds, which are currently reasoned, not measured.
