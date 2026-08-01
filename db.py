"""
SQLite storage for recipes + their embedding vectors, scoped per user_id
(e.g. a LINE userId) so one person can never retrieve or search over
another person's recipes.

Why SQLite instead of a dedicated vector DB (Chroma/FAISS/etc.):
at 500-5000 recipes PER USER, a brute-force cosine similarity search over
vectors held in memory as a numpy matrix takes low-single-digit
milliseconds. That's "efficient enough" without adding a heavier
dependency. If this ever grows into the tens of thousands per user,
swapping the search in embeddings.py for a proper ANN index (e.g. Chroma,
FAISS, sqlite-vec) is a contained change -- the schema here doesn't need
to change.
"""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS recipes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    url TEXT,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    ingredients_json TEXT NOT NULL,
    steps_json TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    raw_transcript TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(user_id, url)
);

CREATE INDEX IF NOT EXISTS idx_recipes_user ON recipes(user_id);

CREATE TABLE IF NOT EXISTS embeddings (
    recipe_id INTEGER PRIMARY KEY REFERENCES recipes(id) ON DELETE CASCADE,
    vector BLOB NOT NULL,
    dim INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_history_user_time ON conversation_history(user_id, created_at);
"""


@dataclass
class Recipe:
    id: int
    user_id: str
    url: str | None
    title: str
    summary: str
    ingredients: list
    steps: list
    tags: list
    raw_transcript: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Recipe":
        return cls(
            id=row["id"],
            user_id=row["user_id"],
            url=row["url"],
            title=row["title"],
            summary=row["summary"],
            ingredients=json.loads(row["ingredients_json"]),
            steps=json.loads(row["steps_json"]),
            tags=json.loads(row["tags_json"]),
            raw_transcript=row["raw_transcript"],
        )


@contextmanager
def get_conn():
    conn = sqlite3.connect('recipes.db')
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def insert_recipe(
    recipe_json: dict,
    user_id: str,
    url: str | None = None,
    raw_transcript: str | None = None,
) -> int:
    """Insert a recipe scoped to user_id.

    Returns the new recipe's id. If this user already ingested this
    exact url, updates the existing row instead of duplicating -- but a
    *different* user ingesting the same url gets their own independent
    row (see UNIQUE(user_id, url) in the schema).
    """
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO recipes (user_id, url, title, summary, ingredients_json, steps_json, tags_json, raw_transcript)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, url) DO UPDATE SET
                title=excluded.title,
                summary=excluded.summary,
                ingredients_json=excluded.ingredients_json,
                steps_json=excluded.steps_json,
                tags_json=excluded.tags_json,
                raw_transcript=excluded.raw_transcript
            """,
            (
                user_id,
                url,
                recipe_json["title"],
                recipe_json["summary"],
                json.dumps(recipe_json["ingredients"], ensure_ascii=False),
                json.dumps(recipe_json["steps"], ensure_ascii=False),
                json.dumps(recipe_json["tags"], ensure_ascii=False),
                raw_transcript,
            ),
        )
        if cur.lastrowid:
            return cur.lastrowid
        # ON CONFLICT UPDATE path: look up the id by (user_id, url)
        row = conn.execute(
            "SELECT id FROM recipes WHERE user_id = ? AND url = ?", (user_id, url)
        ).fetchone()
        return row["id"]


def insert_embedding(recipe_id: int, vector: np.ndarray) -> None:
    vector = np.asarray(vector, dtype=np.float32)
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO embeddings (recipe_id, vector, dim)
            VALUES (?, ?, ?)
            ON CONFLICT(recipe_id) DO UPDATE SET vector=excluded.vector, dim=excluded.dim
            """,
            (recipe_id, vector.tobytes(), vector.shape[0]),
        )


def get_recipe_by_id(recipe_id: int, user_id: str) -> Recipe | None:
    """Fetch a recipe by id, but ONLY if it belongs to user_id.

    Requiring user_id here (not just at search time) is a deliberate
    defense-in-depth check: even if a recipe_id from the wrong user ever
    made it this far (a bug elsewhere, a stale id, etc.), this is the
    last line stopping cross-user data from being returned.
    """
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM recipes WHERE id = ? AND user_id = ?", (recipe_id, user_id)
        ).fetchone()
        return Recipe.from_row(row) if row else None


def load_embedding_matrix(user_id: str) -> tuple[list[int], np.ndarray]:
    """Load embeddings belonging ONLY to user_id into one (N, D) matrix,
    L2-normalized row-wise so a plain dot product with a normalized query
    gives cosine similarity directly (see embeddings.search).

    Returns (recipe_ids, matrix). matrix is empty (0, 0) if this user has
    nothing stored yet.
    """
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT e.recipe_id, e.vector, e.dim
            FROM embeddings e
            JOIN recipes r ON e.recipe_id = r.id
            WHERE r.user_id = ?
            """,
            (user_id,),
        ).fetchall()

    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32)

    ids = [r["recipe_id"] for r in rows]
    matrix = np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8  # avoid div-by-zero for a degenerate zero vector
    matrix = matrix / norms
    return ids, matrix


def recipe_count(user_id: str | None = None) -> int:
    with get_conn() as conn:
        if user_id is None:
            return conn.execute("SELECT COUNT(*) AS c FROM recipes").fetchone()["c"]
        return conn.execute(
            "SELECT COUNT(*) AS c FROM recipes WHERE user_id = ?", (user_id,)
        ).fetchone()["c"]


def add_turn(user_id: str, question: str, answer: str) -> None:
    """Save one Q&A turn so future questions from this user can reference it."""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO conversation_history (user_id, question, answer) VALUES (?, ?, ?)",
            (user_id, question, answer),
        )


def get_recent_turns(user_id: str, limit: int = 5) -> list[dict]:
    """Most recent turns for this user, oldest first (natural reading order
    for dropping into a prompt). Scoped to user_id, same as everything else.
    """
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT question, answer FROM conversation_history
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [{"question": r["question"], "answer": r["answer"]} for r in reversed(rows)]


def clear_history(user_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM conversation_history WHERE user_id = ?", (user_id,))

init_db()