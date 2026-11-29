# AgentRAG — An agentic RAG system with LangGraph

An internal assistant for a fictional electronics retailer, **Brightcart**. It answers questions from two very different sources:

- **Policies** (returns, shipping, warranty, loyalty), retrieved with vector search
- **Sales data** in SQLite (customers, products, orders), queried with LLM-written SQL

A **LangGraph** state machine decides which source a question needs, checks its own retrieval, repairs failing SQL, verifies the final answer is grounded, and remembers the conversation. It runs on **Google Gemini** or a **local Ollama model**.

![AgentRAG demo](docs/demo.png)

> Project 3 of 4 in a RAG portfolio:
> **DocuChat** (core RAG) → **HybridRAG** (hybrid search, reranking, evaluation) → **AgentRAG** (this one).

## The graph

```mermaid
flowchart TD
    S([start]) --> CX[contextualize<br/>standalone question]
    CX --> RT{route<br/>structured output}
    RT -- docs / both --> RV[retrieve]
    RT -- sql --> WS[write_sql]
    RT -- direct --> GN[generate]
    RV --> GD{grade_docs}
    GD -- nothing relevant,<br/>retries left --> RW[rewrite_query] --> RV
    GD -- route = both --> WS
    GD -- otherwise --> GN
    WS --> RS{run_sql<br/>validated, read-only}
    RS -- error, retries left --> WS
    RS -- ok --> GN
    GN -- direct --> FN[finalize]
    GN --> CK{check<br/>grounded?}
    CK -- no, retry once --> GN
    CK -- yes --> FN
    FN --> E([end])
```

| Node | What it does | Pattern |
|---|---|---|
| `contextualize` | Rewrites "and in Nairobi?" as a full question using the thread's history | Conversational memory via checkpointer |
| `route` | Chooses `docs`, `sql`, `both` or `direct`, with a reason | **Adaptive RAG** (routing) |
| `grade_docs` → `rewrite_query` | Drops irrelevant passages; if none are left, rewrites the query in policy language and searches again | **Corrective RAG (CRAG)** |
| `write_sql` → `run_sql` | Drafts a SELECT from the schema and sample rows. On failure, the database error goes back to the writer | Self-repairing text-to-SQL |
| `check` | Verifies every claim is supported by the context; one regeneration with the reviewer's feedback | **Self-RAG** style grounding check |
| `finalize` | Appends only the final answer to the conversation, so rejected drafts never enter memory | |

Every loop has a retry limit (`MAX_RETRIEVAL_ATTEMPTS`, `MAX_SQL_ATTEMPTS`, one regeneration), so the agent always terminates.

## SQL safety (defence in depth)

LLM-written SQL is treated as untrusted input:

1. **Validation**: exactly one statement, must start with `SELECT`/`WITH`, no `INSERT/UPDATE/DELETE/DROP/ATTACH/PRAGMA…`. String literals and comments are stripped before the check.
2. **Row cap**: every query is wrapped as `SELECT * FROM (…) LIMIT n` so a careless query can't flood the prompt.
3. **Read-only connection**: SQLite is opened with `mode=ro`. Even a query that slipped past validation cannot write.

The tests confirm that `DELETE FROM orders` is rejected on every retry and the table is unchanged.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add GOOGLE_API_KEY

python scripts/make_db.py         # optional: the app builds the DB if it's missing
streamlit run app.py              # chat + agent trace (route, SQL, results, grounding)
python cli.py                     # terminal version, prints each graph step
python cli.py --graph             # print the compiled graph as Mermaid
```

Local models:

```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
LLM_PROVIDER=ollama streamlit run app.py
```

Small local models are noticeably weaker at structured output and SQL than Gemini. Use `qwen2.5:7b` or `llama3.1:8b` (set `OLLAMA_CHAT_MODEL`) if `llama3.2` (3B) struggles.

## Try these

| Question | Expected path |
|---|---|
| What's the return window for gold members? | docs → 45 days |
| What were our top 5 products by revenue in 2026? | sql → Swift 16 Pro Laptop first (≈223,501 USD excl. cancelled) |
| …and which city bought the most of it? | contextualize → sql |
| How many orders were returned in Q3 2026, and how quickly are refunds issued? | both → 31 orders; refunds within 5 business days after inspection |
| Do I get my delivery money back if I send something back? | docs (paraphrase → may trigger rewrite) |
| Hi! | direct |

The database is generated with a fixed seed, so these numbers are reproducible.

## Design decisions and trade-offs

- **Explicit graph instead of a ReAct tool loop.** Bounded, testable and easy to explain: every decision is a typed Pydantic object, and every path has a test. The cost is less flexibility for unusual multi-hop questions. A `create_agent` tool-calling loop would be the next step for open-ended ones.
- **`both` runs docs, then SQL, in sequence.** Parallel fan-out is possible in LangGraph, but it needs join logic for the single-source routes. Sequential keeps the graph simple; the cost is a few hundred milliseconds.
- **Schema + sample rows in the SQL prompt.** Sample rows show the model real value formats (status strings, ISO dates), which removes a whole class of wrong-filter bugs. For a large schema I'd retrieve only the relevant tables.
- **"Now" is the latest order date**, passed into the SQL prompt, so "last month" means something in a static dataset.
- **Grounding check costs one extra LLM call** per answer. That's worth it for an internal tool where wrong numbers are expensive; it can be switched off for low-stakes chat.
- **`InMemorySaver` checkpointer** keeps memory per `thread_id`. For production, swap in `SqliteSaver` or `PostgresSaver` (one line) so conversations survive restarts.

## Tests

```bash
pytest -q
```

16 offline tests. A scripted fake LLM returns pre-set structured decisions, so each test drives the real compiled graph down one path: docs, query rewrite, SQL error repair, unsafe SQL, both, regeneration after a failed grounding check, direct, follow-up memory and thread isolation. Plus SQL validator and read-only tests.

## Layout

```
agentrag/
  config.py      settings from .env
  providers.py   Gemini / Ollama factory
  docs.py        policy chunks + synced Chroma index
  sql.py         validator, read-only DB, result formatting
  graph.py       state, prompts, nodes, edges
  build.py       wiring (DB, vector store, LLM, checkpointer)
app.py           Streamlit chat with an agent trace
cli.py           terminal chat, --graph
scripts/make_db.py  seeded sample database
data/policies    Brightcart policies (fictional)
```
