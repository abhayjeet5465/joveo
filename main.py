"""Command-line runner. Usage: python main.py "Data Analyst, Bangalore" [--save samples/clear]"""
import argparse
import json
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scout.graph import build_graph


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--save", help="folder to write brief.json, brief.md and questions.md into")
    parser.add_argument("--graph", action="store_true", help="print the graph as a Mermaid diagram and exit")
    args = parser.parse_args()

    load_dotenv()
    graph = build_graph()
    if args.graph:
        print(graph.get_graph().draw_mermaid())
        return
    if not args.request:
        parser.error("a hiring request is required")

    # One thread id per run: the checkpointer stores the paused state under it.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 60}
    result = graph.invoke({"raw_request": args.request}, config)
    while result.get("__interrupt__"):
        questions = result["__interrupt__"][0].value["questions"]
        print("\nThe agent needs a few details:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)

    print("\n" + result["markdown"])
    if args.save:
        folder = Path(args.save)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
        (folder / "brief.md").write_text(result["markdown"], encoding="utf-8")
        qa = result["brief"]["run_notes"]["questions_and_answers"]
        (folder / "questions.md").write_text(
            f"# Request: {args.request}\n\n" + ("\n".join(f"- **Q:** {x['question']}\n  **A:** {x['answer']}" for x in qa)
                                                 or "No clarifying questions were asked.") + "\n", encoding="utf-8")
        print(f"Saved to {folder}/")


if __name__ == "__main__":
    main()
