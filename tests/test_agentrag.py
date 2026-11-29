"""Offline tests: a scripted fake LLM drives the graph down each path."""

from __future__ import annotations

import sqlite3
import sys
from collections import defaultdict
from dataclasses import replace

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from agentrag.config import ROOT, get_settings
from agentrag.docs import build_policy_store, load_policies
from agentrag.graph import DocGrades, GroundingCheck, RouteDecision, SQLDraft, build_graph
from agentrag.sql import ReadOnlyDB, UnsafeSQLError, validate_sql

sys.path.insert(0, str(ROOT / "scripts"))
from make_db import build_database  # noqa: E402


class ScriptedLLM(FakeListChatModel):
    """Plain-text calls pop from `responses`; with_structured_output(Schema) pops from
    the queue for that schema, so a test spells out every decision the agent makes."""

    structured: dict = {}
    calls: dict = {}

    def with_structured_output(self, schema, **kwargs):
        queue = self.structured[schema.__name__]
        self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
        return RunnableLambda(lambda _: queue.pop(0))


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return build_database(tmp_path_factory.mktemp("db") / "store.db")


@pytest.fixture
def settings(tmp_path, db_path):
    return replace(get_settings(), store_root=tmp_path, provider="fake", db_path=db_path)


@pytest.fixture
def parts(settings):
    store = build_policy_store(DeterministicFakeEmbedding(size=32), settings)
    return store.as_retriever(search_kwargs={"k": 4}), ReadOnlyDB(settings.db_path)


def make_agent(parts, settings, text, structured):
    llm = ScriptedLLM(responses=text or ["unused"], structured=defaultdict(list, structured), calls={})
    retriever, db = parts
    return build_graph(llm, retriever, db, settings, checkpointer=InMemorySaver()), llm


def run(agent, question, thread="t1"):
    cfg = {"configurable": {"thread_id": thread}}
    nodes = []
    for chunk in agent.stream({"messages": [HumanMessage(question)]}, cfg, stream_mode="updates"):
        nodes.extend(chunk.keys())
    return agent.get_state(cfg).values, nodes


# ------------------------------------------------------------------ SQL safety

@pytest.mark.parametrize("bad", [
    "DROP TABLE orders",
    "SELECT 1; DELETE FROM orders",
    "UPDATE orders SET status='x'",
    "PRAGMA table_info(orders)",
    "ATTACH DATABASE 'x.db' AS x",
    "WITH t AS (SELECT 1) DELETE FROM orders",
])
def test_validate_rejects_writes(bad):
    with pytest.raises(UnsafeSQLError):
        validate_sql(bad)


def test_validate_accepts_selects_and_strips_fences():
    assert validate_sql("```sql\nSELECT * FROM products;\n```") == "SELECT * FROM products"
    # keywords inside string literals are fine
    assert validate_sql("SELECT * FROM products WHERE name = 'Drop; Delete'")


def test_db_is_read_only_and_row_capped(db_path):
    db = ReadOnlyDB(db_path, row_limit=10)
    r = db.run("SELECT order_id FROM orders")
    assert len(r.rows) == 10 and r.truncated
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM orders")
    assert "CREATE TABLE orders" in db.schema()


def test_policies_chunked_by_section(settings):
    sections = {(c.metadata["source"], c.metadata["section"]) for c in load_policies(settings.policies_dir)}
    assert ("returns.md", "Return window") in sections


# ------------------------------------------------------------------ graph paths

def test_docs_path(parts, settings):
    agent, llm = make_agent(parts, settings, ["Gold members get 45 days [P1]."], {
        "RouteDecision": [RouteDecision(route="docs", reason="policy question")],
        "DocGrades": [DocGrades(relevant=[1, 2])],
        "GroundingCheck": [GroundingCheck(grounded=True)],
    })
    state, nodes = run(agent, "Return window for gold members?")
    assert nodes == ["contextualize", "route", "retrieve", "grade_docs", "generate", "check", "finalize"]
    assert len(state["docs"]) == 2
    assert state["messages"][-1].content == "Gold members get 45 days [P1]."


def test_irrelevant_docs_trigger_query_rewrite(parts, settings):
    agent, _ = make_agent(parts, settings, ["refund timeline", "Refunds take 5 business days [P1]."], {
        "RouteDecision": [RouteDecision(route="docs", reason="policy")],
        "DocGrades": [DocGrades(relevant=[]), DocGrades(relevant=[1])],
        "GroundingCheck": [GroundingCheck(grounded=True)],
    })
    state, nodes = run(agent, "when do I get my cash back?")
    assert nodes.count("retrieve") == 2 and "rewrite_query" in nodes
    assert state["doc_query"] == "refund timeline"


def test_sql_error_is_fed_back_and_retried(parts, settings):
    agent, _ = make_agent(parts, settings, ["There were 188 returned orders [SQL]."], {
        "RouteDecision": [RouteDecision(route="sql", reason="count")],
        "SQLDraft": [SQLDraft(sql="SELECT COUNT(*) FROM order"),           # typo -> sqlite error
                     SQLDraft(sql="SELECT COUNT(*) AS n FROM orders WHERE status = 'returned'")],
        "GroundingCheck": [GroundingCheck(grounded=True)],
    })
    state, nodes = run(agent, "How many orders were returned?")
    assert nodes.count("write_sql") == 2
    assert state["sql_error"] is None and state["sql_attempts"] == 2
    assert "| n |" in state["sql_result"]


def test_unsafe_sql_never_runs(parts, settings):
    agent, _ = make_agent(parts, settings, ["I couldn't query the database."], {
        "RouteDecision": [RouteDecision(route="sql", reason="x")],
        "SQLDraft": [SQLDraft(sql="DELETE FROM orders")] * 3,
        "GroundingCheck": [GroundingCheck(grounded=True)],
    })
    state, nodes = run(agent, "delete everything")
    assert nodes.count("write_sql") == settings.max_sql_attempts
    assert "Only SELECT" in state["sql_error"]
    assert ReadOnlyDB(settings.db_path).run("SELECT COUNT(*) FROM orders").rows[0][0] == 3000


def test_both_route_uses_docs_then_sql(parts, settings):
    agent, _ = make_agent(parts, settings, ["188 returns [SQL]; refunds in 5 days [P1]."], {
        "RouteDecision": [RouteDecision(route="both", reason="data + policy")],
        "DocGrades": [DocGrades(relevant=[1])],
        "SQLDraft": [SQLDraft(sql="SELECT COUNT(*) FROM orders WHERE status='returned'")],
        "GroundingCheck": [GroundingCheck(grounded=True)],
    })
    _, nodes = run(agent, "How many returns and how fast are refunds?")
    assert nodes.index("grade_docs") < nodes.index("write_sql") < nodes.index("generate")


def test_ungrounded_answer_is_regenerated_once(parts, settings):
    agent, _ = make_agent(parts, settings, ["Refunds take 1 hour [P1].", "Refunds take 5 business days [P1]."], {
        "RouteDecision": [RouteDecision(route="docs", reason="policy")],
        "DocGrades": [DocGrades(relevant=[1])],
        "GroundingCheck": [GroundingCheck(grounded=False, issue="'1 hour' is not in the context"),
                           GroundingCheck(grounded=True)],
    })
    state, nodes = run(agent, "How fast are refunds?")
    assert nodes.count("generate") == 2
    assert state["answer"] == "Refunds take 5 business days [P1]."
    assert len(state["messages"]) == 2  # only the final answer is stored


def test_direct_route_and_follow_up_memory(parts, settings):
    agent, llm = make_agent(parts, settings, [
        "Hi! I can help with policies and sales data.",         # turn 1 direct answer
        "What is the warranty on the Swift 14 Laptop?",           # turn 2 contextualize
        "24 months [P1].",                                        # turn 2 answer
    ], {
        "RouteDecision": [RouteDecision(route="direct", reason="greeting"),
                          RouteDecision(route="docs", reason="warranty")],
        "DocGrades": [DocGrades(relevant=[1])],
        "GroundingCheck": [GroundingCheck(grounded=True)],
    })
    _, nodes1 = run(agent, "hello")
    assert "check" not in nodes1 and "retrieve" not in nodes1
    state, _ = run(agent, "what about the laptop warranty?")
    assert state["question"] == "What is the warranty on the Swift 14 Laptop?"
    assert len(state["messages"]) == 4
    # a different thread starts fresh
    state3, _ = run(make_agent(parts, settings, ["hey"], {
        "RouteDecision": [RouteDecision(route="direct", reason="g")]})[0], "hi", thread="t2")
    assert len(state3["messages"]) == 2
