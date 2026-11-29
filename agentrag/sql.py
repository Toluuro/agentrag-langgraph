"""Read-only SQL access for the agent, with layered safety.

LLM-written SQL is untrusted input, so it is checked three times:
1. Validation: exactly one statement, starting with SELECT or WITH, with no
   write or admin keywords (INSERT, DROP, ATTACH, PRAGMA, ...).
2. Row cap: the query is wrapped as SELECT * FROM (...) LIMIT n, so a bad
   query can't return millions of rows into the prompt.
3. Read-only connection: SQLite is opened with mode=ro, so even a query that
   got past validation cannot modify the database.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate|grant)\b",
    re.IGNORECASE,
)


class UnsafeSQLError(ValueError):
    pass


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple]
    truncated: bool

    def to_markdown(self, max_rows: int | None = None) -> str:
        if not self.rows:
            return "(query returned no rows)"
        rows = self.rows[:max_rows] if max_rows else self.rows
        fmt = lambda v: f"{v:,.2f}" if isinstance(v, float) else str(v)  # noqa: E731
        lines = ["| " + " | ".join(self.columns) + " |", "|" + "---|" * len(self.columns)]
        lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
        if self.truncated:
            lines.append(f"(showing first {len(rows)} rows; result was truncated)")
        return "\n".join(lines)


def strip_code_fences(sql: str) -> str:
    sql = sql.strip()
    m = re.match(r"^```(?:sql)?\s*(.*?)\s*```$", sql, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else sql).strip()


def validate_sql(sql: str) -> str:
    """Return a cleaned single SELECT statement or raise UnsafeSQLError."""
    cleaned = strip_code_fences(sql).rstrip().rstrip(";").strip()
    # Remove string literals before keyword checks so WHERE name = 'Drop Zone' is fine.
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", cleaned)
    no_comments = re.sub(r"--[^\n]*|/\*.*?\*/", " ", no_strings, flags=re.DOTALL)
    if not cleaned:
        raise UnsafeSQLError("Empty query.")
    if ";" in no_comments:
        raise UnsafeSQLError("Only one SQL statement is allowed.")
    if not re.match(r"^\s*(select|with)\b", no_comments, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    if m := FORBIDDEN.search(no_comments):
        raise UnsafeSQLError(f"Keyword not allowed: {m.group(1).upper()}")
    return cleaned


class ReadOnlyDB:
    def __init__(self, path: Path, row_limit: int = 50):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found. Run: python scripts/make_db.py")
        self.path = Path(path)
        self.row_limit = row_limit

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)

    def schema(self, sample_rows: int = 2) -> str:
        """CREATE statements plus a few sample rows per table: what the LLM needs to write SQL."""
        with self._connect() as con:
            tables = con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            parts = []
            for name, ddl in tables:
                cur = con.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}')
                cols = [d[0] for d in cur.description]
                samples = "\n".join("  " + str(dict(zip(cols, r))) for r in cur.fetchall())
                parts.append(f"{ddl.strip()};\n-- sample rows:\n{samples}")
        return "\n\n".join(parts)

    def run(self, sql: str) -> QueryResult:
        safe = validate_sql(sql)
        wrapped = f"SELECT * FROM ({safe}) LIMIT {self.row_limit + 1}"
        with self._connect() as con:
            cur = con.execute(wrapped)
            columns = [d[0] for d in cur.description]
            rows = cur.fetchall()
        truncated = len(rows) > self.row_limit
        return QueryResult(safe, columns, rows[: self.row_limit], truncated)
