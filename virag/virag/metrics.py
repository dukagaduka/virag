"""Prometheus metrics (exposed at /metrics).

Labels are routes, stages and backend names — a closed set each; never a doc_id, a
model, a key or anything a request carries. The process's own memory, CPU and file
descriptors come with the client's default collectors.
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest


# From a Valkey command to a long VLM answer.
SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)

# --- requests virag answers ---
REQUESTS = Counter("virag_requests_total", "Requests answered", ["route", "status"])
REQUEST_SECONDS = Histogram(
    "virag_request_seconds", "Wall time of a request, to the end of its response", ["route"], buckets=SECONDS,
)
INFLIGHT = Gauge("virag_inflight_requests", "Requests in flight", ["route"])
SHED = Counter(
    "virag_shed_total",
    "Requests turned away at once (503 OVERLOADED) because the process served as many of their kind as it may",
    ["kind"],
)

# --- chat with RAG ---
RAG_STAGE_SECONDS = Histogram(
    "virag_rag_stage_seconds",
    "Wall time of one RAG stage: embed, search, tiles, rerank, names",
    ["stage"],
    buckets=SECONDS,
)
RAG_TILES = Counter(
    "virag_rag_tiles_total",
    "Tiles RAG queries found, by what became of them: injected | refused (by the tiler) | "
    "unverified (no hash to check) | mismatch (hash differs) | dropped (by the reranker)",
    ["outcome"],
)
RAG_RERANK_FALLBACKS = Counter(
    "virag_rag_rerank_fallbacks_total",
    "Queries answered with the retriever's order: the reranker failed (outage | refusal) "
    "or was not called while being given a rest (resting)",
    ["reason"],
)
VLM_FIRST_CHUNK_SECONDS = Histogram(
    "virag_vlm_first_chunk_seconds", "Streamed chat: from the call to the VLM to its first chunk", buckets=SECONDS,
)

# --- upstreams over HTTP: tiler, retriever, reranker, vlm ---
UPSTREAM_REQUESTS = Counter(
    "virag_upstream_requests_total",
    "Calls to an upstream by how they ended: ok | client_error (4xx) | server_error (5xx) | "
    "timeout | unreachable | aborted (given up from this side: the caller left, or the body "
    "being relayed ended in an error)",
    ["upstream", "outcome"],
)
UPSTREAM_SECONDS = Histogram(
    "virag_upstream_seconds",
    "Wall time of one upstream call, replays included (a streamed answer: up to its headers)",
    ["upstream"],
    buckets=SECONDS,
)
UPSTREAM_RETRIES = Counter("virag_upstream_retries_total", "Replays of a call after a transient failure", ["upstream"])
UPSTREAM_INFLIGHT = Gauge("virag_upstream_inflight", "Calls to an upstream in flight", ["upstream"])
UPSTREAM_WAITING = Gauge("virag_upstream_waiting", "Calls waiting for a concurrency slot of an upstream", ["upstream"])
UPSTREAM_WAIT_SECONDS = Histogram(
    "virag_upstream_wait_seconds", "Time a call waited for a concurrency slot of an upstream", ["upstream"], buckets=SECONDS,
)
UPSTREAM_RESTING = Gauge(
    "virag_upstream_resting",
    "1 while an upstream that kept failing is given a rest and no call is made to it (the reranker)",
    ["upstream"],
)

# --- Qdrant and Valkey ---
BACKEND_SECONDS = Histogram("virag_backend_seconds", "Wall time of one Qdrant / Valkey operation", ["backend", "op"], buckets=SECONDS)
BACKEND_UNAVAILABLE = Counter(
    "virag_backend_unavailable_total", "Qdrant / Valkey operations that found the backend unavailable", ["backend", "op"],
)
LOCK_RENEW_FAILURES = Counter(
    "virag_lock_renew_failures_total", "Rounds in which this process could not renew what it holds: Valkey does not answer",
)
LOCKS_LOST = Counter(
    "virag_locks_lost_total",
    "Times work of this process was stopped because its lock could not be kept (Valkey away, or the process "
    "stalled, for too long): an enroll, a reconcile batch, a revision job",
)

# --- enroll ---
ENROLLS = Counter(
    "virag_enrolls_total",
    "Enrolls by how they ended: enrolled | refused (the caller's document or request) | "
    "in_progress (held by another enroll) | failed",
    ["result"],
)
ENROLL_POINTS = Counter("virag_enroll_points_total", "Points written by enrolls")
ENROLL_SECONDS = Histogram("virag_enroll_seconds", "Wall time of one enroll", buckets=SECONDS)

# --- reconcile ---
RECONCILE_LEADER = Gauge("virag_reconcile_leader", "1 while this process leads reconcile")
RECONCILE_SECONDS = Histogram("virag_reconcile_seconds", "Wall time of a reconcile pass this process led", buckets=SECONDS)
RECONCILE_DOCS = Counter(
    "virag_reconcile_docs_total",
    "Documents a reconcile pass acted on: deleted (the tiler no longer serves them) | "
    "indexed (from scratch, from the stored tiles) | busy (left to the enroll holding them) | failed",
    ["action"],
)

# --- revision ---
REVISION_RUNNING = Gauge("virag_revision_running", "1 while this process runs a revision / rollback job", ["kind"])
REVISION_JOBS = Counter(
    "virag_revision_jobs_total",
    "Jobs this process ran, by the state they ended in: succeeded | degraded (the alias moved, "
    "the pass after it fell short) | failed (nothing changed)",
    ["kind", "state"],
)
REVISION_DOCS = Counter(
    "virag_revision_docs_total",
    "Documents of this process's jobs: reembedded (into the build) | reembed_failed | "
    "skipped (the tiler cannot serve them) | synced (indexed after the alias move) | sync_failed",
    ["result"],
)


def render_latest() -> tuple[bytes, str]:
    """The current exposition and its content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
