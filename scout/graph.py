"""The agent as an explicit LangGraph graph: nodes, edges and the two routing decisions."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

from . import nodes
from .state import ScoutState
from .tools import search_jobs


def route_clarity(state: ScoutState) -> str:
    """Decision 1: request clear? Pause and ask, or go straight to planning."""
    return "clarify" if state.get("pending_questions") else "plan"


def route_search(state: ScoutState) -> str:
    """Tool loop: run the model's tool calls, or stop when it has none left or the call budget is spent."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None) and nodes.calls_this_round(state["messages"]) < nodes.MAX_CALLS_PER_ROUND:
        return "tools"
    return "collect"


def route_postings(state: ScoutState):
    """Decision 2: enough postings? Broaden (at most twice), or fan out the analysis in parallel batches."""
    postings = list(state["postings"].values())
    if len(postings) < nodes.MIN_POSTINGS and state.get("retries", 0) < nodes.MAX_RETRIES:
        return "broaden"
    if not postings:
        return "aggregate"
    role = state["request"].role
    return [Send("analyse_batch", {"role": role, "batch": postings[i:i + nodes.BATCH_SIZE]})
            for i in range(0, len(postings), nodes.BATCH_SIZE)]


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    g.add_node("intake", nodes.intake)
    g.add_node("check_clarity", nodes.check_clarity)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("search", nodes.search)
    g.add_node("tools", ToolNode([search_jobs]))
    g.add_node("collect", nodes.collect)
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("render", nodes.render)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_clarity, ["clarify", "plan"])
    g.add_edge("clarify", "check_clarity")  # re-check: a vague answer earns one more question
    g.add_edge("plan", "approve_plan")  # second, optional pause
    g.add_edge("approve_plan", "search")
    g.add_conditional_edges("search", route_search, ["tools", "collect"])
    g.add_edge("tools", "search")
    g.add_conditional_edges("collect", route_postings, ["broaden", "analyse_batch", "aggregate"])
    g.add_edge("broaden", "search")
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "render")
    g.add_edge("render", END)
    # The checkpointer saves state after every step, which is what lets a paused run resume on its thread.
    # The serializer is told which of our Pydantic classes it may rebuild when a paused run is loaded.
    serde = JsonPlusSerializer(allowed_msgpack_modules=[("scout.schemas", "HiringRequest"), ("scout.schemas", "SearchPlan")])
    return g.compile(checkpointer=checkpointer or MemorySaver(serde=serde))
