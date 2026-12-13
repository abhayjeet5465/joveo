"""The graph state: everything the agent knows during one run."""
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from .schemas import HiringRequest, SearchPlan


class ScoutState(TypedDict, total=False):
    raw_request: str                            # what the user typed
    review_plan: bool                           # pause for the user to approve the search plan?
    request: HiringRequest                      # current best reading of it
    pending_questions: list[str]                # questions waiting for the user
    qa: Annotated[list[dict], add]              # every question asked and answer given
    clarify_rounds: int                         # pauses used so far (max 2)
    assumptions: Annotated[list[str], add]      # things the agent decided on its own
    plan: SearchPlan                            # titles, location, date range, target
    messages: Annotated[list, add_messages]     # tool-calling conversation of the search node
    postings: dict[str, dict]                   # deduped postings by id
    searches: list[str]                         # human-readable log of every search run
    market_count: int                           # total matches the API reports
    retries: int                                # broadening attempts used (max 2)
    extractions: Annotated[list[dict], add]     # per-posting skills, merged from parallel batches
    errors: Annotated[list[str], add]           # API and LLM failures, shown in run notes
    stats: dict                                 # everything stats.compute() produced
    brief: dict                                 # the final MarketBrief
    markdown: str                               # the same brief, readable


class BatchState(TypedDict):
    """Private input of one analyse_batch run, sent with Send."""
    role: str
    batch: list[dict]
