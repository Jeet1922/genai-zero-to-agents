"""05.04: Vector databases: Chroma (embedded, on disk) and pgvector (vectors inside Postgres).

Part A stores the company passages in a persistent Chroma collection using embeddings we compute
ourselves, runs similarity queries, filters by metadata, upserts a changed passage, deletes a
retired document, and reopens the database from disk to show the data survived.
Part B does the same core work with pgvector: a vector column, bulk insert, an HNSW index, a
parameterized nearest-neighbor query, an ordinary WHERE filter combined with vector order, and
EXPLAIN to see the index in the plan. If no database is running, Part B is skipped (exit code 0).
Part C compares in-memory NumPy, FAISS, Chroma, and pgvector.

Run it with:
    docker compose -f modules/05-embeddings-vector-search/04-vector-databases/docker-compose.yml up -d
    uv run python modules/05-embeddings-vector-search/04-vector-databases/main.py

(The docker command is optional; it only enables Part B.)
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import exit_missing, run_main
from common.config import get_settings
from common.docs import QA, Passage, load_documents, load_golden_qa, split_passages
from common.llm import EmbeddingProvider, get_embedder
from common.utils import banner, show, step, table

try:
    import chromadb
    import numpy as np
    import psycopg
    from chromadb.config import Settings as ChromaSettings
    from pgvector.psycopg import register_vector
    from psycopg import sql
except ImportError as exc:
    exit_missing(exc, "vector")

COLLECTION = "company_docs"
DEFAULT_DSN = "postgresql://genai:genai@localhost:5432/genai"
COMPOSE_FILE = "modules/05-embeddings-vector-search/04-vector-databases/docker-compose.yml"
DEMO_QUESTIONS = ["q01", "q15", "q22"]  # returns window, water filter cartridge, tent in snow
RETIRED_DOC = "holiday-returns-2026.md"  # a seasonal policy that expires: we delete it in step 5
INDEX_NAME = "passages_embedding_hnsw"


@dataclass(frozen=True)
class Hit:
    id: str
    doc: str
    similarity: float  # 1 - cosine distance, so 1.0 = same direction
    text: str


def doc_type(doc: str) -> str:
    return "html" if doc.endswith(".html") else "md"


def embedding_text(passage: Passage) -> str:
    """What we embed: the section heading adds context the paragraph alone may lack."""
    return f"{passage.section}: {passage.text}" if passage.section else passage.text


def short(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def mask_dsn(dsn: str) -> str:
    """Never print a password, even the course's default one."""
    return re.sub(r"//([^:/@]+):[^@]*@", r"//\1:***@", dsn)


# ---------------------------------------------------------------------------------------------
# Part A: Chroma
# ---------------------------------------------------------------------------------------------
def open_chroma(path: Path) -> Any:
    """A PersistentClient keeps everything (an SQLite file plus index files) under `path`."""
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )


def collection_names(client: Any) -> list[str]:
    # Some releases return names, others return Collection objects: accept both.
    return [getattr(c, "name", c) for c in client.list_collections()]


def create_collection(client: Any, name: str = COLLECTION) -> Any:
    """A fresh collection that ranks by cosine distance.

    Chroma's default distance is squared L2. For unit-length vectors L2 and cosine give the same
    order, but cosine is the convention for text embeddings and makes distances readable:
    cosine distance = 1 - cosine similarity.

    embedding_function=None: we always pass vectors ourselves, so Chroma never needs (or
    downloads) its own embedding model. Same embedder for documents and queries, by design.
    """
    if name in collection_names(client):
        client.delete_collection(name)  # start clean so the lesson gives the same output every run
    try:
        return client.create_collection(
            name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
    except (TypeError, ValueError):
        # Newer releases also accept a typed configuration; fall back to it if the
        # metadata form is ever rejected.
        return client.create_collection(
            name=name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )


def get_collection(client: Any, name: str = COLLECTION) -> Any:
    try:
        return client.get_collection(name=name, embedding_function=None)
    except TypeError:
        return client.get_collection(name=name)


def passage_metadata(passage: Passage) -> dict[str, str]:
    # Metadata values must be str, int, float, or bool. Store what you will want to filter on.
    return {"doc": passage.doc, "section": passage.section, "doc_type": doc_type(passage.doc)}


def add_passages(collection: Any, passages: list[Passage], vectors: list[list[float]]) -> None:
    collection.add(
        ids=[p.id for p in passages],
        embeddings=vectors,  # pre-computed: Chroma stores them as given
        documents=[p.text for p in passages],
        metadatas=[passage_metadata(p) for p in passages],
    )


def chroma_query(
    collection: Any, vector: list[float], n_results: int = 3, where: dict[str, Any] | None = None
) -> list[Hit]:
    kwargs: dict[str, Any] = {
        "query_embeddings": [vector],  # a batch of one query
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where  # the filter runs inside the database, before results come back
    result = collection.query(**kwargs)
    # Results are lists of lists: one inner list per query in the batch.
    return [
        Hit(id=i, doc=str(meta["doc"]), similarity=1.0 - float(dist), text=str(doc))
        for i, dist, meta, doc in zip(
            result["ids"][0],
            result["distances"][0],
            result["metadatas"][0],
            result["documents"][0],
            strict=True,
        )
    ]


def print_hits(hits: list[Hit], expected_docs: list[str] | None = None) -> None:
    rows = []
    for rank, h in enumerate(hits, 1):
        mark = "" if expected_docs is None else ("yes" if h.doc in expected_docs else "no")
        rows.append([rank, h.id, f"{h.similarity:.3f}", mark, short(h.text, 44)])
    table(["rank", "passage id", "cosine", "right doc", "text"], rows)


def disk_usage(path: Path) -> str:
    files = [p for p in path.rglob("*") if p.is_file()]
    size_kb = sum(p.stat().st_size for p in files) / 1024
    return f"{len(files)} files, {size_kb:,.0f} KB"


def drop_cached_chroma_clients() -> None:
    """Chroma shares one in-process system per path. Clearing it forces a real reopen from disk,
    like a second process (or tomorrow's run) would do."""
    try:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except (ImportError, AttributeError):
        pass  # older/newer layout: reopening still reads the same files on disk


def part_a_chroma(
    embedder: EmbeddingProvider,
    passages: list[Passage],
    vectors: list[list[float]],
    questions: dict[str, QA],
    chroma_dir: Path,
) -> None:
    step(2, "Chroma: create a persistent collection with cosine distance and add passages")
    client = open_chroma(chroma_dir)
    collection = create_collection(client)
    add_passages(collection, passages, vectors)
    show("storage folder", chroma_dir)
    show("collection", f"{collection.name}  metadata={collection.metadata}")
    show("records", collection.count())

    step(3, "Chroma: query three golden questions (n_results=3)")
    demo = [questions[qid] for qid in DEMO_QUESTIONS if qid in questions]
    query_vectors = embedder.embed([qa.question for qa in demo])
    for qa, qvec in zip(demo, query_vectors, strict=True):
        print(f"\n  {qa.id}: {qa.question}")
        print(f"  expected source: {', '.join(qa.source_docs)}")
        print_hits(chroma_query(collection, qvec, n_results=3), qa.source_docs)

    step(4, "Chroma: metadata filters narrow the search before ranking")
    question = "Do I pay for the return shipping label?"
    qvec = embedder.embed([question])[0]
    print(f'\n  "{question}"  where={{"doc": "returns-policy.md"}}')
    print_hits(chroma_query(collection, qvec, where={"doc": "returns-policy.md"}))
    question = "How should I wash it so it does not shrink?"
    qvec = embedder.embed([question])[0]
    # Operators: $eq $ne $gt $gte $lt $lte $in $nin, combined with $and / $or.
    where = {
        "$and": [{"doc_type": "html"}, {"doc": {"$in": ["care-guide-merino.html", "faq.html"]}}]
    }
    print(f'\n  "{question}"  where={where}')
    print_hits(chroma_query(collection, qvec, where=where))

    step(5, "Chroma: upsert a changed passage, delete a retired document")
    # A policy change: the returns window is shortened. Re-embed the new text and upsert under
    # the SAME id. Upsert = insert if new, replace if the id exists. Never leave a stale vector
    # next to new text: the vector must always be computed from the stored document.
    target = next(p for p in passages if p.doc == "returns-policy.md" and "60 days" in p.text)
    revised = Passage(
        target.doc, target.section, target.text.replace("60 days", "45 days"), target.id
    )
    collection.upsert(
        ids=[revised.id],
        embeddings=embedder.embed([embedding_text(revised)]),
        documents=[revised.text],
        metadatas=[passage_metadata(revised)],
    )
    stored = collection.get(ids=[revised.id], include=["documents"])
    show("upserted id", revised.id)
    show("stored text now", short(stored["documents"][0], 70))
    before = collection.count()
    collection.delete(where={"doc": RETIRED_DOC})  # delete by filter; ids=[...] also works
    show(f"deleted {RETIRED_DOC}", f"{before} -> {collection.count()} records")

    step(6, "Chroma: reopen the database from disk")
    expected_count = collection.count()
    del collection, client
    drop_cached_chroma_clients()
    reopened = get_collection(open_chroma(chroma_dir))
    show("on disk", disk_usage(chroma_dir))
    show("records after reopen", f"{reopened.count()} (expected {expected_count})")
    text = reopened.get(ids=[revised.id], include=["documents"])["documents"][0]
    show("update survived", "45 days" in text)
    show("delete survived", not reopened.get(where={"doc": RETIRED_DOC})["ids"])


# ---------------------------------------------------------------------------------------------
# Part B: pgvector
# ---------------------------------------------------------------------------------------------
def connect_pg(dsn: str) -> Any | None:
    """Return an open connection, or None (with a clear message) if no database is reachable."""
    try:
        # autocommit: each statement commits on its own; we open explicit transactions below.
        return psycopg.connect(dsn, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError as err:
        reason = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        show("database", mask_dsn(dsn))
        show("skipped", "no pgvector database reachable")
        print(f"  reason: {reason}")
        print(f"  skipped: start it with docker compose -f {COMPOSE_FILE} up -d")
        return None


def create_table(conn: Any, dim: int) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute("DROP TABLE IF EXISTS passages")
        # A type modifier like vector(384) cannot be a bound parameter, so the dimension is
        # composed with psycopg.sql from a validated int. Every VALUE below is a parameter.
        cur.execute(
            sql.SQL(
                "CREATE TABLE passages ("
                " id text PRIMARY KEY,"
                " doc text NOT NULL,"
                " section text NOT NULL,"
                " body text NOT NULL,"
                " embedding vector({dim}) NOT NULL)"
            ).format(dim=sql.SQL(str(int(dim))))
        )
    # Teach psycopg to send NumPy arrays as `vector` and read `vector` back as arrays.
    # It looks up the type in the database, so it must run after CREATE EXTENSION.
    register_vector(conn)


def insert_passages(conn: Any, passages: list[Passage], vectors: list[list[float]]) -> None:
    rows = [
        (p.id, p.doc, p.section, p.text, np.asarray(v, dtype=np.float32))
        for p, v in zip(passages, vectors, strict=True)
    ]
    # One transaction for the whole batch: all rows land, or none do.
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO passages (id, doc, section, body, embedding) VALUES (%s, %s, %s, %s, %s)",
            rows,
        )


def create_index(conn: Any) -> None:
    with conn.cursor() as cur:
        # HNSW = a layered "small world" graph: approximate nearest neighbors in roughly
        # log(n) hops. vector_cosine_ops matches the <=> (cosine distance) operator; an index
        # built for one operator is not used by queries that sort by another (<-> is L2).
        cur.execute(
            f"CREATE INDEX {INDEX_NAME} ON passages USING hnsw (embedding vector_cosine_ops)"
        )
        cur.execute("ANALYZE passages")  # fresh statistics for the planner


def pg_search(
    conn: Any, vector: list[float], doc_pattern: str | None = None, k: int = 3
) -> list[Hit]:
    """Nearest neighbors by cosine distance, optionally restricted by an ordinary WHERE clause."""
    params: dict[str, Any] = {"q": np.asarray(vector, dtype=np.float32), "k": k}
    where = ""
    if doc_pattern is not None:
        where = "WHERE doc LIKE %(pattern)s"
        params["pattern"] = doc_pattern
    # <=> is cosine DISTANCE (0 = same direction), so ORDER BY ascending = most similar first.
    query = (
        "SELECT id, doc, 1 - (embedding <=> %(q)s) AS similarity, body"
        f" FROM passages {where}"
        " ORDER BY embedding <=> %(q)s LIMIT %(k)s"
    )
    with conn.cursor() as cur:
        cur.execute(query, params)
        return [Hit(i, d, float(s), b) for i, d, s, b in cur.fetchall()]


def explain_plan(conn: Any, vector: list[float]) -> list[str]:
    query = "EXPLAIN SELECT id FROM passages ORDER BY embedding <=> %(q)s LIMIT 3"
    params = {"q": np.asarray(vector, dtype=np.float32)}
    with conn.cursor() as cur:
        # With only a few hundred rows a full scan is cheaper, so the planner would ignore the
        # index. Disabling sequential scans for this one session shows the plan it uses at scale.
        cur.execute("SET enable_seqscan = off")
        try:
            cur.execute(query, params)
            lines = [row[0] for row in cur.fetchall()]
        except psycopg.Error:
            # Fallback if the server refuses bound parameters in EXPLAIN: client-side binding
            # still escapes the value safely (it is never pasted into the string by hand).
            with psycopg.ClientCursor(conn) as client_cur:
                client_cur.execute(query, params)
                lines = [row[0] for row in client_cur.fetchall()]
        finally:
            cur.execute("RESET enable_seqscan")
    return lines


def part_b_pgvector(
    embedder: EmbeddingProvider,
    passages: list[Passage],
    vectors: list[list[float]],
    questions: dict[str, QA],
) -> None:
    step(7, "pgvector: connect")
    dsn = os.environ.get("GENAI_PGVECTOR_DSN", DEFAULT_DSN)
    conn = connect_pg(dsn)
    if conn is None:
        return
    with conn:
        show("database", mask_dsn(dsn))
        show("server version", conn.info.server_version)

        step(8, "pgvector: create the table, bulk insert, build an HNSW index")
        create_table(conn, dim=len(vectors[0]))
        insert_passages(conn, passages, vectors)
        create_index(conn)
        show("column type", f"vector({len(vectors[0])})")
        show("index", f"{INDEX_NAME} USING hnsw (embedding vector_cosine_ops)")

        step(9, "pgvector: nearest neighbors with a parameterized query")
        demo = [questions[qid] for qid in DEMO_QUESTIONS if qid in questions]
        for qa, qvec in zip(demo, embedder.embed([qa.question for qa in demo]), strict=True):
            print(f"\n  {qa.id}: {qa.question}")
            print_hits(pg_search(conn, qvec), qa.source_docs)

        step(10, "pgvector: an ordinary SQL filter combined with vector order")
        question = "How do I dry it after a wet trip?"
        qvec = embedder.embed([question])[0]
        print(f"\n  \"{question}\"  WHERE doc LIKE 'care-guide-%'")
        print_hits(pg_search(conn, qvec, doc_pattern="care-guide-%"))
        # The filter could equally be a JOIN to an orders table, a tenant_id, or a date range:
        # it is just SQL, inside the same transaction as the rest of your data.

        step(11, "pgvector: EXPLAIN shows the index in the plan")
        plan = explain_plan(conn, qvec)
        for line in plan[:4]:
            print(f"  {line}")
        show("uses the HNSW index", any(INDEX_NAME in line for line in plan))

        step(12, "pgvector: row count and storage")
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*), pg_size_pretty(pg_total_relation_size('passages')),"
                " pg_size_pretty(pg_relation_size(%s::regclass)) FROM passages",
                (INDEX_NAME,),
            )
            count, total, index_size = cur.fetchone()
        show("rows", count)
        show("table + indexes + TOAST", total)
        show("HNSW index alone", index_size)


# ---------------------------------------------------------------------------------------------
# Part C: trade-offs
# ---------------------------------------------------------------------------------------------
TRADE_OFFS = [
    ["setup", "none", "pip package", "pip package", "a Postgres server + extension"],
    [
        "persistence",
        "you save files",
        "you save index files",
        "built in (local folder)",
        "built in, WAL, backups",
    ],
    ["filtering", "your own code", "by id ranges only", "metadata where", "any SQL: WHERE, JOIN"],
    ["transactions/joins", "no", "no", "no", "yes, with your other tables"],
    ["scale (one machine)", "~1M exact", "100M+ (IVF/PQ/HNSW)", "~millions", "~10M+ with HNSW"],
    ["ops burden", "none", "low (a library)", "low (embedded)", "medium (a database to run)"],
]


def part_c_trade_offs() -> None:
    step(13, "Choosing a vector store")
    table(["", "NumPy in memory", "FAISS", "Chroma", "pgvector"], TRADE_OFFS)
    print("\n  Rule of thumb: if your data already lives in Postgres, start with pgvector.")
    print(
        "  For a prototype or a single-user tool, an embedded store (Chroma) or even NumPy is enough."
    )


def main(embedder: EmbeddingProvider | None = None, chroma_dir: Path | None = None) -> None:
    banner("05.04 Vector databases: Chroma and pgvector")

    step(1, "Load passages and embed them once")
    embedder = embedder or get_embedder("sentence-transformers")
    chroma_dir = chroma_dir or get_settings().cache_dir / "chroma"
    passages = split_passages(load_documents())
    questions = {qa.id: qa for qa in load_golden_qa()}
    # Embeddings are computed by OUR embedder and handed to each database. Both stores then
    # rank with the same vectors, and neither silently downloads a different model.
    vectors = embedder.embed([embedding_text(p) for p in passages])
    show("passages", len(passages))
    show("embedder", getattr(embedder, "model", embedder.name))
    show("dimensions", len(vectors[0]))

    part_a_chroma(embedder, passages, vectors, questions, chroma_dir)
    part_b_pgvector(embedder, passages, vectors, questions)
    part_c_trade_offs()


if __name__ == "__main__":
    run_main(main)
