"""The agent, as an explicit LangGraph state machine.

    contextualize  rewrite follow-ups as standalone questions
    route          docs | sql | both | direct   (structured output)
    retrieve       vector search over policy sections
    grade_docs     LLM keeps only relevant passages
      -> none left and retries remain: rewrite_query -> retrieve again
      -> route == both: continue to write_sql
    write_sql      LLM drafts a SELECT from the schema (+ previous error, if any)
    run_sql        validated, read-only, row-capped execution
      -> error and retries remain: back to write_sql with the error message
    generate       grounded answer citing [P1].. and [SQL]
    check          is every claim supported by the context?
      -> not grounded and retries remain: generate again with the checker's feedback
    finalize       append the answer to the conversation

Why an explicit graph instead of a free-form ReAct tool loop: every path is
bounded (retry counters), each decision is a typed structured output you can
log and test, and the trace is easy to show and explain. The trade-off is less
flexibility for unusual multi-hop questions.

Conversation memory comes from the checkpointer: each thread_id keeps its
`messages`, so follow-ups like "and in Nairobi?" work.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .sql import ReadOnlyDB

Route = Literal["docs", "sql", "both", "direct"]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    route: Route
    route_reason: str
    doc_query: str
    docs: list[Document]
    doc_attempts: int
    sql_query: str
    sql_result: str
    sql_error: str | None
    sql_attempts: int
    answer: str
    feedback: str | None
    gen_attempts: int
    grounded: bool | None


# ---------------------------------------------------------------- structured outputs

class RouteDecision(BaseModel):
    route: Route = Field(description="Which knowledge source(s) are needed")
    reason: str = Field(description="One short sentence")


class DocGrades(BaseModel):
    relevant: list[int] = Field(description="Numbers of the passages that help answer the question")


class SQLDraft(BaseModel):
    sql: str = Field(description="One SQLite SELECT query")


class GroundingCheck(BaseModel):
    grounded: bool = Field(description="True if every factual claim is supported by the context")
    issue: str = Field(default="", description="If not grounded, which claim is unsupported")


# ---------------------------------------------------------------- prompts

CONTEXTUALIZE = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's latest message as a standalone question, resolving references to the "
               "conversation. Keep names, numbers, cities and dates exactly. If it is already standalone, "
               "return it unchanged. Output only the question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

ROUTER = ChatPromptTemplate.from_messages([
    ("system", """You route questions for Brightcart, an online electronics retailer.
Sources:
- docs: written policies (returns, refunds, shipping fees and times, warranty, loyalty tiers, points, payment methods).
- sql: the sales database (customers, products, orders, order items): counts, revenue, top products, trends, specific orders or customers.
- both: needs numbers from the database AND a policy rule (e.g. "how many returned orders were express, and is express shipping refunded on returns?").
- direct: greetings, thanks, or questions unrelated to Brightcart.
Pick exactly one."""),
    ("human", "{question}"),
])

GRADER = ChatPromptTemplate.from_messages([
    ("system", "Decide which passages contain information useful for answering the question. "
               "Return their numbers. Return an empty list if none are useful."),
    ("human", "Question: {question}\n\nPassages:\n{passages}"),
])

REWRITER = ChatPromptTemplate.from_messages([
    ("system", "The search below found no useful policy passages. Rewrite the query to use the words a "
               "retailer's policy document would use (e.g. 'refund', 'return window', 'warranty claim', "
               "'shipping fee'). Output only the new query."),
    ("human", "Original question: {question}\nPrevious query: {query}"),
])

SQL_WRITER = ChatPromptTemplate.from_messages([
    ("system", """Write ONE SQLite SELECT query that answers the question.
Schema:
{schema}

Rules:
- Revenue = SUM(order_items.quantity * order_items.unit_price). Exclude orders with status 'cancelled' from revenue unless asked.
- Dates are ISO strings: use strftime('%Y-%m', order_date) or date ranges.
- "Now" is {latest_date}, the date of the latest order in the data.
- Return readable columns (names, not only IDs) and round money to 2 decimals.
- Return only the SQL."""),
    ("human", "{question}{previous}"),
])

GENERATOR = ChatPromptTemplate.from_messages([
    ("system", """You are Brightcart's internal assistant. Answer the question using ONLY the context.
- Cite policy passages as [P1], [P2] and database results as [SQL].
- Give exact numbers from the SQL result; don't recompute them unless asked.
- If the context doesn't contain the answer, say what is missing. Don't guess.
- Be concise.{feedback}

Context:
{context}"""),
    ("human", "{question}"),
])

DIRECT = ChatPromptTemplate.from_messages([
    ("system", "You are Brightcart's internal assistant. You can answer questions about store policies "
               "(returns, shipping, warranty, loyalty) and sales data (orders, revenue, products, customers). "
               "Reply briefly and, for unrelated requests, say what you can help with."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

CHECKER = ChatPromptTemplate.from_messages([
    ("system", "You verify answers. Check whether every factual claim in the ANSWER is supported by the "
               "CONTEXT. Saying information is missing counts as supported."),
    ("human", "CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:\n{answer}"),
])


def format_passages(docs: list[Document]) -> str:
    return "\n\n".join(f"[P{i}] ({d.metadata.get('source')} § {d.metadata.get('section')})\n{d.page_content}"
                       for i, d in enumerate(docs, 1))


def build_context(state: AgentState) -> str:
    parts = []
    if state.get("docs"):
        parts.append("POLICY PASSAGES:\n" + format_passages(state["docs"]))
    elif state.get("route") in ("docs", "both"):
        parts.append("POLICY PASSAGES: none relevant were found.")
    if state.get("route") in ("sql", "both"):
        if state.get("sql_error"):
            parts.append(f"DATABASE: the query failed after retries: {state['sql_error']}")
        else:
            parts.append(f"DATABASE [SQL]:\nQuery: {state.get('sql_query')}\nResult:\n{state.get('sql_result')}")
    return "\n\n".join(parts) or "(no context)"


# ---------------------------------------------------------------- graph

def build_graph(llm: BaseChatModel, retriever: BaseRetriever, db: ReadOnlyDB,
                settings: Settings | None = None, checkpointer: BaseCheckpointSaver | None = None):
    s = settings or get_settings()
    schema = db.schema()
    latest_date = db.run("SELECT MAX(order_date) AS d FROM orders").rows[0][0]
    text = StrOutputParser()

    def contextualize(state: AgentState) -> dict:
        msgs = state["messages"]
        question = str(msgs[-1].content)
        history = msgs[:-1][-8:]
        if history:
            question = (CONTEXTUALIZE | llm | text).invoke({"history": history, "question": question}).strip()
        # Reset per-turn fields: the checkpointer keeps state across turns.
        return {"question": question, "doc_query": question, "docs": [], "doc_attempts": 0,
                "sql_query": "", "sql_result": "", "sql_error": None, "sql_attempts": 0,
                "answer": "", "feedback": None, "gen_attempts": 0, "grounded": None}

    def route(state: AgentState) -> dict:
        d: RouteDecision = (ROUTER | llm.with_structured_output(RouteDecision)).invoke({"question": state["question"]})
        return {"route": d.route, "route_reason": d.reason}

    def retrieve(state: AgentState) -> dict:
        return {"docs": retriever.invoke(state["doc_query"]), "doc_attempts": state.get("doc_attempts", 0) + 1}

    def grade_docs(state: AgentState) -> dict:
        docs = state.get("docs", [])
        if not docs:
            return {"docs": []}
        g: DocGrades = (GRADER | llm.with_structured_output(DocGrades)).invoke(
            {"question": state["question"], "passages": format_passages(docs)})
        keep = sorted({i for i in g.relevant if 1 <= i <= len(docs)})
        return {"docs": [docs[i - 1] for i in keep]}

    def rewrite_query(state: AgentState) -> dict:
        q = (REWRITER | llm | text).invoke({"question": state["question"], "query": state["doc_query"]})
        return {"doc_query": q.strip()}

    def write_sql(state: AgentState) -> dict:
        previous = ""
        if state.get("sql_error"):
            previous = (f"\n\nYour previous query failed.\nQuery: {state.get('sql_query')}\n"
                        f"Error: {state['sql_error']}\nFix it.")
        d: SQLDraft = (SQL_WRITER | llm.with_structured_output(SQLDraft)).invoke(
            {"schema": schema, "latest_date": latest_date, "question": state["question"], "previous": previous})
        return {"sql_query": d.sql, "sql_attempts": state.get("sql_attempts", 0) + 1}

    def run_sql(state: AgentState) -> dict:
        try:
            result = db.run(state["sql_query"])
            return {"sql_query": result.sql, "sql_result": result.to_markdown(), "sql_error": None}
        except Exception as exc:  # validation and sqlite3 errors are fed back to the writer
            return {"sql_result": "", "sql_error": f"{type(exc).__name__}: {exc}"}

    def generate(state: AgentState) -> dict:
        attempts = state.get("gen_attempts", 0) + 1
        if state["route"] == "direct":
            history = state["messages"][:-1][-8:]
            answer = (DIRECT | llm | text).invoke({"history": history, "question": state["question"]})
            return {"answer": answer.strip(), "gen_attempts": attempts}
        fb = state.get("feedback")
        feedback = f"\n- A reviewer rejected your previous draft: {fb} Fix this." if fb else ""
        answer = (GENERATOR | llm | text).invoke(
            {"context": build_context(state), "question": state["question"], "feedback": feedback})
        return {"answer": answer.strip(), "gen_attempts": attempts}

    def check(state: AgentState) -> dict:
        c: GroundingCheck = (CHECKER | llm.with_structured_output(GroundingCheck)).invoke(
            {"context": build_context(state), "question": state["question"], "answer": state["answer"]})
        return {"grounded": c.grounded, "feedback": None if c.grounded else (c.issue or "unsupported claim")}

    def finalize(state: AgentState) -> dict:
        return {"messages": [AIMessage(state["answer"])]}

    # --- conditional edges
    def after_route(state: AgentState) -> str:
        return {"docs": "retrieve", "both": "retrieve", "sql": "write_sql", "direct": "generate"}[state["route"]]

    def after_grade(state: AgentState) -> str:
        if not state.get("docs") and state.get("doc_attempts", 0) < s.max_retrieval_attempts:
            return "rewrite_query"
        return "write_sql" if state["route"] == "both" else "generate"

    def after_sql(state: AgentState) -> str:
        if state.get("sql_error") and state.get("sql_attempts", 0) < s.max_sql_attempts:
            return "write_sql"
        return "generate"

    def after_generate(state: AgentState) -> str:
        return "finalize" if state["route"] == "direct" else "check"

    def after_check(state: AgentState) -> str:
        return "generate" if not state.get("grounded") and state.get("gen_attempts", 0) < 2 else "finalize"

    g = StateGraph(AgentState)
    for name, fn in [("contextualize", contextualize), ("route", route), ("retrieve", retrieve),
                     ("grade_docs", grade_docs), ("rewrite_query", rewrite_query), ("write_sql", write_sql),
                     ("run_sql", run_sql), ("generate", generate), ("check", check), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "route")
    g.add_conditional_edges("route", after_route, ["retrieve", "write_sql", "generate"])
    g.add_edge("retrieve", "grade_docs")
    g.add_conditional_edges("grade_docs", after_grade, ["rewrite_query", "write_sql", "generate"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("write_sql", "run_sql")
    g.add_conditional_edges("run_sql", after_sql, ["write_sql", "generate"])
    g.add_conditional_edges("generate", after_generate, ["check", "finalize"])
    g.add_conditional_edges("check", after_check, ["generate", "finalize"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
