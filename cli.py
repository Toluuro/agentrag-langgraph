"""Chat with the agent in the terminal and watch each graph step.

    python cli.py
    python cli.py --graph      # print the graph as Mermaid and exit
"""

from __future__ import annotations

import argparse
import uuid

from langchain_core.messages import HumanMessage

from agentrag.build import build_agent


def describe(node: str, update: dict) -> str:
    if node == "route":
        return f"route → {update['route']} ({update['route_reason']})"
    if node == "retrieve":
        return f"retrieve → {len(update['docs'])} passages (attempt {update['doc_attempts']})"
    if node == "grade_docs":
        return f"grade_docs → kept {len(update['docs'])}"
    if node == "rewrite_query":
        return f"rewrite_query → {update['doc_query']!r}"
    if node == "write_sql":
        return f"write_sql (attempt {update['sql_attempts']}) → {update['sql_query']}"
    if node == "run_sql":
        return f"run_sql → error: {update['sql_error']}" if update.get("sql_error") else "run_sql → ok"
    if node == "check":
        return "check → grounded" if update["grounded"] else f"check → NOT grounded: {update['feedback']}"
    if node == "contextualize":
        return f"contextualize → {update['question']!r}"
    return node


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()

    agent = build_agent()
    if args.graph:
        print(agent.get_graph().draw_mermaid())
        return

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print("AgentRAG — ask about Brightcart policies or sales data. Empty line to quit.")
    while (q := input("> ").strip()):
        answer = ""
        for chunk in agent.stream({"messages": [HumanMessage(q)]}, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "finalize":
                    continue
                if node == "generate":
                    answer = update["answer"]
                    continue
                print(f"  · {describe(node, update)}")
        print(f"\n{answer}\n")


if __name__ == "__main__":
    main()
