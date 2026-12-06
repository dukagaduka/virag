# Configuration

All application configuration is read from environment variables at startup by
`Settings.from_env()` (`virag/settings.py`). Four variables are **required** and abort
startup if unset — `QDRANT_VECTOR_SIZE`, `VLM_BASE_URL`, `VLM_MODEL_NAME`, `VALKEY_URL`;
everything else has a default. A ready-to-edit template lives at
[`deploy/service/virag.env.example`](../deploy/service/virag.env.example); the Compose
variables are in [`deploy/service/.env.example`](../deploy/service/.env.example) (see
[DEPLOYMENT.md](DEPLOYMENT.md) for which file holds what). Each template begins with
what a deployment sets — keys, addresses, models, how RAG behaves — and keeps the rest,
at its defaults, under `ADVANCED`.

Every variable, its default and its bounds are declared once, as pydantic-settings
fields in `virag/settings.py`: each section reads its own prefix and a field's name is
the variable's suffix (`RetrieverSettings.batch_size` ← `RETRIEVER_BATCH_SIZE`). An
**empty** variable counts as unset (so it takes the default, or fails if required).
Invalid values fail fast with a `SettingsError` naming the variable (wrong type, out of
range, unknown enum, a concurrency cap above its pool) rather than surfacing later as a
runtime error.

The Qdrant image is pinned (`QDRANT_DEPLOY_IMAGE=qdrant/qdrant:v1.20.0`) together with
`qdrant-client` in `pyproject.toml`: the client refuses a server more than one minor
version apart, so bump both at once. Valkey must be 9.0+ (`SET IFEQ`, `DELIFEQ`); virag
checks the version at startup.

---

## Service

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `VIRAG_API_KEY` | no | `""` | Bearer key for `/v1/*`; clients use it as if it were the LLM's key. Empty = open (a startup `WARNING`). See [SECURITY.md](SECURITY.md). |
| `VIRAG_ADMIN_API_KEY` | no | `""` | Bearer key for `/enroll` and `/revision*` (and `/v1/*` too). Empty = open (a startup `WARNING`). |
| `LOG_LEVEL` | no | `INFO` | Logging level (read in `configure_logging`). |

## RAG defaults

These are the fallbacks when a request sends `rag: true`; a `rag` **object** overrides
them per request (see [API.md](API.md)). How many tiles a query takes and how close
they must be are set with the retriever (`RETRIEVER_TOP_K`, `RETRIEVER_THRESHOLD`) and
the reranker (`RERANKER_TOP_N`, `RERANKER_THRESHOLD`) — see
[Retriever](#retriever-openai-compatible-embeddings-eg-vllm) and
[Reranker](#reranker-optional).

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `VIRAG_FRAMING_TEXT` | no | built-in prompt | Text prepended to retrieved tiles. Empty falls back to the built-in default ("The following image tiles are retrieved document context. Use them to answer the question."). |

## Enroll

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `VIRAG_ENROLL_BATCH_SIZE` | no | `32` | Tiles gathered per embed+upsert step in `/enroll` and in a reconcile pass (so in `/revision` too) (≥ 1). Independent of how the retriever batches its requests. |

## Reconcile (enroll self-repair)

A reconcile pass runs at startup and then on a fixed interval, in the process leading
it: the serving collection is brought to what the tiler holds — what the tiler no longer
serves is deleted, what it holds and the search does not see whole is indexed. See
[ARCHITECTURE.md](ARCHITECTURE.md) §9.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `VIRAG_RECONCILE_INTERVAL_SEC` | no | `3600` | Seconds between reconcile passes over the serving collection (≥ 0): it is compared with the tiler, what the tiler no longer serves is deleted, what it holds and the search does not see whole is indexed from the stored tiles. A pass has something to do only after a document was deleted in the tiler, or put there past virag, or an enroll was cut short by the death of its process — hence an hour; it also runs at every start, and a revision runs its own. On the same beat a process picks up a revision / rollback job left after its alias move. `0` disables the loop — the startup pass still runs. |

## Render version & revision

Chat answers `409 RENDER_VERSION_MISMATCH` for a tile the tiler renders by another
`render_version` than it was embedded from. See [ARCHITECTURE.md](ARCHITECTURE.md) §9.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `VIRAG_REVISION_ON_RENDER_MISMATCH` | no | `false` | At startup, when the collection was embedded from another `render_version` than the tiler's, start `/revision` right away. `false` → log a warning and wait for `POST /revision`. |
| `VIRAG_REVISION_DRAIN_TIMEOUT_SEC` | no | `3600` | The longest a rollback waits, after its repoint, for the enrolls still writing into the collection it abandons, before it drops that collection (≥ 1). An enroll outliving it fails when its collection goes; send the document again. A revision waits for no enroll. |

## Overload

| Variable | Required | Default | Description |
|---|---|---|---|
| `VIRAG_MAX_CONCURRENT_CHATS` | no | `64` | `/v1/chat/completions` requests one process answers at once, streams included (≥ 1). One more is answered `503 OVERLOADED` with `Retry-After: 1` at once, before its body is read. Keep it at or below `VLM_MAX_CONNECTIONS`, or the rest wait for a connection instead. |
| `VIRAG_MAX_CONCURRENT_ENROLLS` | no | `8` | `/enroll` requests one process serves at once (≥ 1); one more is `503 OVERLOADED`. |

Per process, like the other caps: N processes serve N times as many. Every other route
is never turned away — the status of a revision, a rollback, `/v1/models`, the probes and
the metrics answer under any load. What these two do not bound is how long a request that
was let in takes: that is the backends' speed.

At startup virag compares the open-file limit of its process with what the settings can
make it need — the two numbers above, every `*_MAX_CONNECTIONS`, `VALKEY_MAX_CONNECTIONS`
and a reserve of 64 (about 600 by default) — and **refuses to start** below it: a process
out of descriptors drops connections and logs nothing. The Compose file sets the limit to
65536 (`ulimits: nofile`).

## Coordination (Valkey)

Any number of virag processes — replicas, uvicorn workers — share one Valkey for their
the documents being enrolled, the revision job and the reconcile lead. See
[ARCHITECTURE.md](ARCHITECTURE.md) §10.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `VALKEY_URL` | **yes** | — | `redis://[:password@]host:port/db`. The password is Valkey's `requirepass` and a secret; a wrong one fails startup (`Valkey rejects the password in VALKEY_URL`). |
| `VALKEY_PREFIX` | no | `virag` | Prefix of every key. Deployments sharing one Valkey need distinct prefixes (or databases). |
| `VALKEY_TIMEOUT_SEC` | no | `2` | Connect and per-command deadline (> 0); past it the call is a `503`. |
| `VALKEY_MAX_CONNECTIONS` | no | `64` | Connection pool size (≥ 1). |
| `VIRAG_LOCK_TTL_SEC` | no | `60` | How long what a process holds — a document being enrolled, the revision job, the reconcile lead — lasts after its last renewal (≥ 4); it is renewed every quarter of that. Two things follow from it. Work whose lock went unrenewed for four fifths of it (48 s) is stopped and rolled back with a `503`: that is how long Valkey may be away before anything running is lost. And what a process that died was holding stays held that long: its document answers `409`, and no revision starts. Keep a quarter of it well above `VALKEY_TIMEOUT_SEC`. |

The bulk concurrency caps (`RETRIEVER_MAX_CONCURRENCY`, `TILER_MAX_CONCURRENCY`),
`VLM_MAX_CONCURRENCY` and `RERANKER_MAX_CONCURRENCY` are per process: N processes allow
N times as much.

## Qdrant

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `QDRANT_BASE_URL` | no | `http://qdrant-service:6333` | Qdrant host and REST port. virag's data path uses gRPC on this host (`QDRANT_GRPC_PORT`); REST serves the client's version check. |
| `QDRANT_GRPC_PORT` | no | `6334` | Qdrant gRPC port. |
| `QDRANT_API_KEY` | no | `""` | Qdrant's `service.api_key`; empty = no key sent. A wrong one fails startup with `grpc_status: UNAUTHENTICATED`. |
| `QDRANT_TIMEOUT_SEC` | no | `60` | Per-call gRPC deadline (≥ 1). |
| `QDRANT_MAX_RETRIES` | no | `3` | Replays on `UNAVAILABLE` (0–4; gRPC caps a call at 5 attempts), with the shared `HTTP_RETRY_BACKOFF_*` backoff. Only idempotent calls: every point op and the collection reads/metadata update — never create/delete/alias changes. A still-unreachable Qdrant surfaces as `503`. |
| `QDRANT_COLLECTION_NAME` | no | `store-collection` | Collection to enroll into / query. |
| `QDRANT_VECTOR_SIZE` | **yes** | — | Embedding dimensionality (≥ 1). Must match the embedding model. |
| `QDRANT_DISTANCE_TYPE` | no | `Cosine` | One of `Cosine`, `Dot`, `Euclid`, `Manhattan`. |
| `QDRANT_CHUNK_SIZE` | no | `24` | Per-upsert message budget, in **megabytes** (≥ 1). `upsert` splits into sub-batches so no single request exceeds this. Over gRPC a vector float costs ~4 B, so `QDRANT_MAX_BATCH_CHUNKS` usually binds first (1024 × 2048-d ≈ 8 MB); Qdrant's 32 MB body limit is a REST limit (a 35 MB gRPC upsert was accepted in testing). |
| `QDRANT_MAX_BATCH_CHUNKS` | no | `1024` | Hard cap on points per upsert request (≥ 1), applied on top of the byte budget. |

The configured `QDRANT_COLLECTION_NAME` is the name of a stable serving **alias**; virag
serves through it while the physical collection it points to is versioned (`__v1`, `__v2`,
…) so a `/revision` can blue-green swap it. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Upstream HTTP retries

Every upstream client (retriever, tiler, VLM) holds one long-lived pooled connection
per upstream and replays transient failures — connection errors and `429`/`502`/`503`/`504`
replies — with full-jitter exponential backoff. Read timeouts are never replayed (a slow
upstream only gets slower under extra load), and neither are tiler ingests.

Every connection has TCP keepalive on (10 s of silence, then 3 probes 5 s apart; not
configurable): an upstream that vanished without closing its connections — its host or
the network went down — fails the request waiting on it in about 25 s, whatever the
read timeout. The `*_TIMEOUT_SEC` deadlines below are for an upstream that is alive and
silent. The clients take no HTTP proxy from the environment.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `HTTP_RETRY_BACKOFF_BASE_SEC` | no | `0.25` | Backoff base (≥ 0). Each wait is uniform over `[0, min(CAP, BASE · 2^attempt)]`. |
| `HTTP_RETRY_BACKOFF_CAP_SEC` | no | `8` | Backoff ceiling (≥ 0); also caps a numeric `Retry-After` from the upstream. |

## Retriever (OpenAI-compatible embeddings, e.g. vLLM)

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `RETRIEVER_BASE_URL` | no | `http://retriever-vllm-virag:8000/v1` | Retriever endpoint. The `/v1` suffix is required. The retriever server runs in a separate stack, so the default container name only resolves if you attach both stacks to one Docker network; the shipped `deploy/service/virag.env.example` uses `http://host.docker.internal:48004/v1` instead. |
| `RETRIEVER_MODEL_NAME` | no | `retriever-model` | Retriever model name (must match `SERVED_MODEL_NAME` in `serve_retriever.sh`). |
| `RETRIEVER_API_KEY` | no | `dummy` | Bearer key for the retriever server (must match `RETRIEVER_DEPLOY_API_KEY` in `deploy/retriever/.env`). |
| `RETRIEVER_BATCH_SIZE` | no | `32` | Items per embedding request (≥ 1): always for texts, for images only when image batching is on. |
| `RETRIEVER_MAX_CONCURRENCY` | no | `32` | Max concurrent **bulk** requests — enroll, reconcile, revision (≥ 0; `0` = unlimited; must be ≤ `RETRIEVER_MAX_CONNECTIONS`). Chat queries bypass it, so keep it below the pool size to leave them headroom. |
| `RETRIEVER_BULK_PRIORITY` | no | `0` | `0` = never send `priority` (portable to any OpenAI-compatible API). `> 0` tags bulk requests with this vLLM priority (lower = served earlier; queries stay at the default `0`), so the server schedules chat queries ahead of queued bulk work. Requires the retriever to run with `--scheduling-policy priority`; verified at startup. |
| `RETRIEVER_IMAGE_BATCHING` | no | `auto` | `auto` — probe at startup whether the upstream accepts several images per request (a vLLM batch of chat conversations) and fall back to one per request if not; `on` — require it (startup fails otherwise); `off` — always one image per request. |
| `RETRIEVER_TIMEOUT_SEC` | no | `60` | Per-read deadline: max silence between bytes (≥ 1). |
| `RETRIEVER_CONNECT_TIMEOUT_SEC` | no | `10` | Connect deadline (≥ 1). |
| `RETRIEVER_MAX_CONNECTIONS` | no | `100` | Pooled keep-alive connections to the retriever server (≥ 1). |
| `RETRIEVER_MAX_RETRIES` | no | `3` | Retries for a transient failure (≥ 0). |
| `RETRIEVER_TOP_K` | no | `5` | Candidate tiles a RAG query takes from Qdrant (≥ 1). Without a reranker all of them reach the VLM; with one, it picks `RERANKER_TOP_N` of them. Request override: `rag.top_k`. |
| `RETRIEVER_MAX_TOP_K` | no | `50` | The most a request's `rag.top_k` may ask for (≥ 1; `RETRIEVER_TOP_K` must not exceed it). Every candidate is a tile the tiler renders and, with a reranker, a tile it scores: this bounds what one request can cost. A request above it is a `422`. |
| `RETRIEVER_SIGNATURE_THRESHOLD` | no | `0.01` | How far (cosine distance, > 0) the retriever's signature may be from the one kept with the collection and still be the same retriever. The signature is the pair of vectors the retriever gives for a fixed page and a fixed question; one retriever's own vectors move by up to ~0.002 between calls, another model's are far off. Farther than this, `/enroll` and a chat with RAG answer `409 RETRIEVER_MISMATCH` until `POST /revision`. Startup logs the distance it found (`retriever signature: …`) — raise the threshold only if one and the same retriever is seen above it; lower it if a fine-tuned checkpoint of the same model slips under it. |
| `RETRIEVER_THRESHOLD` | no | *(none)* | Minimum Qdrant score of a candidate; empty/unset = no threshold. Must parse as a float. Passed to Qdrant as `score_threshold`, so it follows `QDRANT_DISTANCE_TYPE`: a floor for `Cosine`/`Dot`, a ceiling for `Euclid`/`Manhattan`. Request override: `rag.retriever_threshold`. |

## Reranker (optional)

Picks the tiles for the VLM out of the retriever's candidates. It scores each
(query, tile) pair on its own, so the `RETRIEVER_TOP_K` candidates go
`RERANKER_BATCH_SIZE` per request, all at once, and the cut to `RERANKER_TOP_N` is made
over all their scores. With `RERANKER_BASE_URL` unset it is off, and startup logs a
warning (naming any `RERANKER_*` variable set anyway, as ignored). It never blocks
startup or a chat: a reranker failing its startup check is logged; one failing a request
is logged — a warning for an outage, an error for a refusal or an unreadable reply (a
contract mismatch to fix) — and that request goes on with the retriever's order, cut to
`RERANKER_TOP_N`.

A request that falls back has first waited for the reranker — up to `RERANKER_TIMEOUT_SEC`
when it is alive and silent. So a reranker that fails 5 queries in a row by being down,
silent or overloaded is given a rest: for 30 s the process does not call it and its
chats take the retriever's order at once (`rag rerank skipped` in the log at `INFO`);
then one query tries it, and it is called as before once it answers, or rests another
30 s. Both numbers are fixed in the code (`RerankerClient.FAILURES_BEFORE_REST`,
`REST_SEC`); each process counts for itself. The rest begins and ends with a warning in
the log, and shows as `virag_upstream_resting{upstream="reranker"}`. A reranker that
refuses (a 4xx, an unreadable reply) answers at once and is never given a rest.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `RERANKER_BASE_URL` | no | *(none)* | Reranker server root, **without** `/v1` (e.g. `http://host.docker.internal:48005`); unset = no reranker. |
| `RERANKER_MODEL_NAME` | no | `reranker-model` | Must match `SERVED_MODEL_NAME` in `serve_reranker.sh`; checked at startup via `/v1/models`. |
| `RERANKER_API_KEY` | no | `dummy` | Bearer key (must match `RERANKER_DEPLOY_API_KEY` in `deploy/reranker/.env`). |
| `RERANKER_API` | no | `score` | Wire format. `score` — vLLM's `/score`: scores only, in input order. `rerank` — the Cohere/Jina-style `/v1/rerank` (`query`, `documents`, `return_documents: false`) that SGLang and others implement too; vLLM serves it but echoes every image back, so use `score` against vLLM. |
| `RERANKER_BATCH_SIZE` | no | `8` | Tiles per request (≥ 1). Not for speed — a vLLM reranker queues the pairs itself — but to keep each request short of `RERANKER_TIMEOUT_SEC`, to replay only one batch on a failure, and to let concurrent chats interleave on the server. |
| `RERANKER_TOP_N` | no | `5` | Tiles the VLM gets, best first (≥ 1; ≤ `RETRIEVER_TOP_K` while the reranker is on, else startup fails). Request override: `rag.top_n`. |
| `RERANKER_THRESHOLD` | no | *(none)* | Minimum relevance of a tile, `0`–`1`; empty/unset = no threshold. Request override: `rag.reranker_threshold`. |
| `RERANKER_TIMEOUT_SEC` | no | `30` | Per-read deadline: max silence between bytes (≥ 1). |
| `RERANKER_CONNECT_TIMEOUT_SEC` | no | `10` | Connect deadline (≥ 1). |
| `RERANKER_MAX_CONNECTIONS` | no | `100` | Pooled keep-alive connections to the reranker (≥ 1). |
| `RERANKER_MAX_CONCURRENCY` | no | `0` | Max concurrent reranker requests from this process; `0` = unlimited (≥ 0; must be ≤ `RERANKER_MAX_CONNECTIONS`). |
| `RERANKER_MAX_RETRIES` | no | `3` | Retries for a transient failure (≥ 0). |

## Tiler (doc-tiler)

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `TILER_BASE_URL` | no | `http://tiler-virag:8080` | doc-tiler endpoint. |
| `TILER_API_KEY` | no | `""` | The tiler's own `TILER_API_KEY`, sent as a bearer token; empty = none. A wrong one fails startup (`the tiler rejects TILER_API_KEY`). |
| `TILER_TIMEOUT_SEC` | no | `120` | Per-read deadline (≥ 1): for the tile stream, the max gap between events, not the whole render. It is for a tiler that is alive and silent; one that vanished is found dead in about 25 s (TCP keepalive). |
| `TILER_CONNECT_TIMEOUT_SEC` | no | `10` | Connect deadline (≥ 1). |
| `TILER_MAX_CONNECTIONS` | no | `100` | Pooled keep-alive connections to the tiler (≥ 1). |
| `TILER_MAX_RETRIES` | no | `3` | Retries for a transient failure on idempotent calls (≥ 0); an ingest is never replayed. |
| `TILER_MAX_CONCURRENCY` | no | `32` | Max concurrent **bulk** tile fetches — a revision's build (≥ 0; `0` = unlimited; must be ≤ `TILER_MAX_CONNECTIONS`). Chat RAG tile fetches bypass it. Size it to the tiler's parallel render capacity; it also sizes how many re-embed batches are kept in flight. |

## Upstream VLM (OpenAI-compatible; external)

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `VLM_BASE_URL` | **yes** | — | Vision model endpoint. The `/v1` suffix is required. |
| `VLM_MODEL_NAME` | **yes** | — | Model name; used for the startup vision probe. Callers still pass their own `model` in the request body (passed through). |
| `VLM_API_KEY` | no | `dummy` | Bearer key for the VLM (sent with chat completions and the `/v1/models` lookup). |
| `VLM_TIMEOUT_SEC` | no | `480` | Per-read deadline on the VLM stream (max silence between chunks; covers a long prefill/TTFT on big pixel-RAG prompts), not total generation time (≥ 1). A VLM that vanished is found dead in about 25 s (TCP keepalive). |
| `VLM_CONNECT_TIMEOUT_SEC` | no | `10` | Connect deadline (≥ 1). |
| `VLM_MAX_CONNECTIONS` | no | `100` | Pooled keep-alive connections to the VLM (≥ 1); must be ≥ `VLM_MAX_CONCURRENCY`. |
| `VLM_MAX_CONCURRENCY` | no | `0` | Max concurrent upstream chat-completion calls; `0` = unlimited (≥ 0). Cap it to shield a fragile/remote VLM from concurrent multimodal load; excess calls queue. Held for the whole stream. |
| `VLM_MAX_RETRIES` | no | `3` | Retries for a transient failure (connection error or `429`/`502`/`503`/`504`) while *opening* an upstream call, before any bytes stream (≥ 0). Never replays a partially-streamed response; once retries run out the last upstream reply is passed through as-is. |

---

## Deploy variables

For the Compose-only orchestration variables (`*_DEPLOY_*` image tags, host ports,
volume paths), see [`deploy/service/.env.example`](../deploy/service/.env.example) and
[`deploy/retriever/.env.example`](../deploy/retriever/.env.example). The vLLM serving
parameters are set in `deploy/retriever/serve_retriever.sh` (template:
`serve_retriever.example.sh`). See [DEPLOYMENT.md](DEPLOYMENT.md) — none of these are read
by `Settings.from_env()`.
