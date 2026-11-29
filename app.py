"""Streamlit UI: chat with the agent and see the path it took through the graph.

    streamlit run app.py
"""

from __future__ import annotations

import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from agentrag.build import build_agent

st.set_page_config(page_title="AgentRAG", page_icon="🧭", layout="wide")


@st.cache_resource
def get_agent():
    return build_agent()


agent = get_agent()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.turns = []

with st.sidebar:
    st.header("AgentRAG")
    st.caption("LangGraph agent over Brightcart policies (vector search) and sales data (SQLite).")
    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.turns = []
        st.rerun()
    st.markdown("""**Try:**
- What's the return window for gold members?
- What were our top 5 products by revenue in 2026?
- And which city bought the most of the top one?
- How many orders were returned in Q3 2026, and how fast are refunds issued?
- Hi!""")
    with st.expander("Graph (Mermaid)"):
        st.code(agent.get_graph().draw_mermaid(), language="text")

st.title("🧭 AgentRAG")


def render(turn: dict) -> None:
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        with st.expander(f"Agent trace · route: {turn.get('route', '?')} · {len(turn['steps'])} steps"):
            for node, update in turn["steps"]:
                st.markdown(f"**{node}**")
                if node == "route":
                    st.caption(f"{update['route']}: {update['route_reason']}")
                elif node == "contextualize":
                    st.caption(f"Standalone question: {update['question']}")
                elif node == "retrieve":
                    st.caption(f"Attempt {update['doc_attempts']}: "
                               + ", ".join(f"{d.metadata['source']} § {d.metadata['section']}" for d in update["docs"]))
                elif node == "grade_docs":
                    st.caption("Kept: " + (", ".join(d.metadata["section"] for d in update["docs"]) or "none"))
                elif node == "rewrite_query":
                    st.caption(f"New query: {update['doc_query']}")
                elif node == "write_sql":
                    st.code(update["sql_query"], language="sql")
                elif node == "run_sql":
                    if update.get("sql_error"):
                        st.error(update["sql_error"])
                    else:
                        st.markdown(update["sql_result"])
                elif node == "check":
                    st.caption("Grounded ✓" if update["grounded"] else f"Not grounded: {update['feedback']}")


for t in st.session_state.turns:
    render(t)

if q := st.chat_input("Ask about policies or sales data"):
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    turn = {"question": q, "answer": "", "steps": []}
    with st.status("Agent working…", expanded=False) as status:
        for chunk in agent.stream({"messages": [HumanMessage(q)]}, config, stream_mode="updates"):
            for node, update in chunk.items():
                status.update(label=f"Agent working… ({node})")
                if node == "finalize":
                    continue
                if node == "generate":
                    turn["answer"] = update["answer"]
                if node == "route":
                    turn["route"] = update["route"]
                if node != "generate":
                    turn["steps"].append((node, update))
        status.update(label="Done", state="complete")
    st.session_state.turns.append(turn)
    render(turn)
