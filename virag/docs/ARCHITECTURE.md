# Architecture

virag is an **OpenAI-compatible `/v1` proxy** that turns on pixel-RAG *on demand*. A
request that looks like an ordinary chat completion is forwarded untouched to an
upstream vision model (VLM); a request that carries a `rag` field is first augmented
with document-image tiles retrieved from a Qdrant + [doc-tiler](../../doc-tiler)
backend, then forwarded. The client keeps talking to one OpenAI-shaped endpoint and
opts into retrieval per request.

- **Stack:** Python 3.14, FastAPI, pydantic-settings (configuration), async `httpx2` (one pooled client per upstream, see `clients/http_service.py`), `qdrant-client` (async, over gRPC).
- **Backends (all external):** a retriever server (vLLM, OpenAI-compatible), the
  doc-tiler service, a Qdrant instance, the upstream VLM, and a Valkey the virag
  processes coordinate through; optionally a reranker server (vLLM).
- **Scope:** the gateway only. Tiling/rendering lives in doc-tiler; embedding lives in
  the vLLM server; reranking in its own server; vector storage lives in Qdrant;
  generation lives in the VLM. virag
  itself keeps no state: any number of processes (replicas, uvicorn workers) serve
  side by side (§10).

---

## 1. Request routing

Routers are mounted in `include_routers` (`main.py`), each with the key it needs (§5):

1. `ops` — `/health`, `/ready`, `/metrics` (open).
2. `enroll` — `POST /enroll` (admin key).
3. `revision` — `/revision`, `/revision/rollback` (admin key).
4. `chat_completions` — `POST /v1/chat/completions`, the RAG entry point (user key).
5. `models` — `GET /v1/models`: the upstream VLM's entry for `VLM_MODEL_NAME` (user key).

There is no passthrough: any other path is a `404`. See [API.md](API.md) for the surface.

## 2. The RAG trigger

RAG is off by default: without a `rag` field, `/v1/chat/completions` is a plain
passthrough — functionally identical to calling the VLM directly. The trigger lives in
the request **body** (not a header or query param) so it rides through any
OpenAI-compatible SDK via `extra_body`, which flattens to top-level JSON.

`rag` is normalized (`RagConfig.from_request`, `rag.py`) into a config or `None`:

- absent / `false` → RAG off.
- `true` → RAG on with server defaults (`RETRIEVER_TOP_K`, `RETRIEVER_THRESHOLD`,
  `RERANKER_TOP_N`, `RERANKER_THRESHOLD`, `VIRAG_FRAMING_TEXT`), `include_sources=false`.
- an object → per-request overrides: `top_k`, `retriever_threshold`, `top_n`,
  `reranker_threshold`, `framing_text`, `include_sources`. Each is validated; a bad
  type, or a `top_n` above `top_k` while a reranker is on, is a `422`.

## 3. The retrieval pipeline

When RAG is on, `Rag.augment` (`rag.py`) runs before the upstream call:

1. **Build the query.** Take the text of the *last user message* — concatenating the
   text parts of multimodal content. No user text → `422` (RAG was asked for but there
   is nothing to retrieve on).
2. **Embed.** One text embedding via the retriever client (`embed_texts`).
3. **Search.** Qdrant top-`K` (`top_k`) among the points marked `completed` — the
   points of documents written whole. The filter is part of the search, not a pass over
   its result: the points of a document still being enrolled take no place among the
   `K`, so the result is not silently shorter because of them. A `retriever_threshold`
   goes into the same query as Qdrant's `score_threshold`, so Qdrant applies it by the
   collection's distance (a floor for `Cosine`/`Dot`, a ceiling for
   `Euclid`/`Manhattan`).
4. **Fetch tiles.** For each hit, call doc-tiler `GET /doc/{doc_id}/tiles/{tile_num}`
   (concurrently) and base64-encode the JPEG. A tile the tiler refuses (`404`, `410`,
   its own hash `409`, …) is logged and **skipped**, not fatal. A tiler that is
   unreachable or not serving (`503`) fails the request with `503 NOT_READY`, and one
   that refuses virag itself (`401`, `403` — its key was changed under a running virag,
   so no tile would come) with `502 UPSTREAM_FAILURE` — virag does not answer without
   its context.
5. **Integrity check.** Each hit's Qdrant payload carries the `render_version` and the
   `image_hash` recorded at enroll time. A tile whose `X-Render-Version` differs from
   the payload's fails the whole request with `409 RENDER_VERSION_MISMATCH` (the first
   one cancels the other fetches): the collection is stale, and answering without its
   tiles would hide that. Otherwise the regenerated tile's sha256 must match the
   `image_hash`; a mismatch — or a point without `image_hash` — is logged and the tile
   **skipped**. This is what guarantees
   the model sees the exact bytes that were embedded, not a drifted re-render.
6. **Rerank** (only with `RERANKER_BASE_URL` set). The surviving tiles — the very bytes
   just fetched, no second render — are scored against the query text by the reranker
   (`RerankerClient.score`). It scores each (query, tile) pair on its own, so a score
   does not depend on the other tiles of its request: the tiles go
   `RERANKER_BATCH_SIZE` per request, all at once, and the scores of every batch are
   merged before the cut. Tiles below `reranker_threshold` are dropped, the rest sorted
   best first and cut to `top_n`. A failing reranker (down, overloaded, or refusing the
   request) does not fail the chat: it is logged — a refusal or an unreadable reply as
   an error, being a contract mismatch, an outage as a warning — and the tiles keep the
   retriever's order, cut to `top_n`. A reranker that fails 5 queries in a row by being
   down, silent or overloaded is given a rest (a circuit breaker, `clients/breaker.py`,
   kept by each process for itself): for 30 s it is not called at all, so a chat takes
   the retriever's order at once instead of waiting out `RERANKER_TIMEOUT_SEC`; then one
   query tries it — answered, the reranker is called as before; failed, it rests
   another 30 s. A refusal is an answer and never gives it a rest. Without a reranker
   all `top_k` tiles go on.
7. **Inject.** Prepend, into the last user message, a `framing_text` text part followed
   by one `image_url` part per surviving tile (`data:image/jpeg;base64,…`), then the
   caller's original content. Structure preserved for both string and multimodal
   messages.
8. **Passthrough.** The augmented body goes to the VLM unchanged otherwise.

If retrieval yields zero usable tiles, the request still goes upstream — just without
injected context (logged as `rag injected: 0 tiles`).

## 4. Sources

When `rag.include_sources` is true, the response carries a `sources` array — one entry
per injected tile, in prompt order: `{name, doc_id, tile_num, score}` (`name` is read
from the tiler — the document's `metadata.name`, one request per distinct document, its
`doc_id` when it has none; `score` the Qdrant one), plus `rerank_score` for a tile the
reranker scored.

- **Non-streaming:** the upstream JSON is parsed and `sources` is added as a top-level
  key (only on a `200` with a JSON body; otherwise the upstream response passes
  through verbatim).
- **Streaming (SSE):** upstream chunks are relayed as-is, and a synthetic
  `chat.completion.chunk` carrying `sources` is spliced in **just before** the `data:
  [DONE]` sentinel — mirroring how the `usage` chunk is delivered. The sentinel is looked
  for as a line, not as a chunk: it may arrive cut between two chunks (only bytes that
  could be its beginning are held back, so no token waits for the next one), and the
  same characters inside an answer's text are not it. If `[DONE]` never appears, the
  sources chunk is appended at the end.

## 5. Authentication

virag's own clients present a bearer key (`api/auth.py`, a router dependency):
`VIRAG_API_KEY` for `/v1/*`, `VIRAG_ADMIN_API_KEY` for `/enroll` and `/revision*` (and
`/v1/*` too). A missing or wrong key is a `401`, the user key on an admin route a `403`;
an empty key leaves its routes open (a startup `WARNING`). virag in turn holds every
backend's key — `VLM_API_KEY`, `RETRIEVER_API_KEY`, `RERANKER_API_KEY`, `TILER_API_KEY`,
`QDRANT_API_KEY`, the password in `VALKEY_URL` — and never hands one out. See
[SECURITY.md](SECURITY.md).

## 6. Clients

Five typed async clients, each built from its settings block and given a
`check_connection()` used at startup. Each is an API to its backend and nothing more;
the rules that span virag processes live in the Coordinator (§10).

The HTTP ones share `HttpService`: one pooled client per upstream, retries with jittered
backoff, one mapping of transport and status errors to `ApiError` (unreachable, timed
out, 5xx / 408 / 429 → `503`: it may yet answer; any other 4xx → `502`: it refuses what
virag sent, and waiting changes nothing), and TCP keepalive on
every connection — an upstream that vanished without closing its connections is found
dead by the kernel in about 25 s, so a request waiting on it (an enroll reading the
tiler's stream, a chat waiting for the VLM) fails then and not at its read timeout,
which has to cover the upstream's longest silence.

- **`RetrieverClient`** — the retrieval embedding model behind any OpenAI-compatible
  `/embeddings` API. Text goes through the standard `input` field, `RETRIEVER_BATCH_SIZE`
  per request; images go through chat-style `messages`/`image_url` with a `data:` URI (a
  vLLM extension) — several per request as a batch of conversations when the upstream
  supports it, otherwise one per request (`RETRIEVER_IMAGE_BATCHING`). All batches of a
  call fire concurrently; a batch the upstream rejects on content (`400`/`413`/`422`) is
  retried once as single-item requests, while transient failures retry the batch as-is.
  *Bulk* calls (enroll, reconcile, revision) are capped by `RETRIEVER_MAX_CONCURRENCY`
  and may carry a vLLM `priority`; chat queries bypass both, so an ingest never queues a
  user's query. `check_connection()` also learns the vector size (the size of the
  collection's vectors, §7), resolves image batching and verifies the bulk priority.
- **`TilerClient`** — doc-tiler client, and everything virag knows about the tiler.
  `ingest_stream()` (the ingest `/enroll` consumes) yields typed events — `Begin`, a
  `Tile` per tile, `Committed`; an `error` event the tiler ends a stream with is raised
  (502). `docs()` lists the tiler's documents as `TilerDoc` (`embeddable`: complete and
  not quarantined). `render_version()` is the one a revision may build from (409 while
  the tiler is not serving); `get_tile()`, `get_info()` (for binding), `get_metadata()`
  / `patch_metadata()` (document names). `check_connection()` also proves
  `TILER_API_KEY`. virag keeps nothing of its own in the tiler.
- **`QdrantStore`** — speaks **gRPC** to Qdrant: one multiplexed HTTP/2 channel (no pool
  of idle HTTP/1.1 connections to race the server's keep-alive), retries done by the
  channel's service config (`UNAVAILABLE`, idempotent methods only), an unreachable
  Qdrant surfaced as `503`. Collection lifecycle behind a serving alias over versioned physical
  collections (`ensure_collection` at startup). A point is a `TilePoint` — one tile of a
  document: its deterministic id and its payload (`doc_id`, `tile_num`, `image_hash`,
  `render_version`) are described there and nowhere else. `upsert` takes points
  (byte-budget sub-batching) and writes them without the `completed` mark;
  `mark_completed` puts it on every point of a document at once, by a filter, when the
  document is written whole; `query` searches the marked points only and returns `Hit`s
  (a point and its score),
  `delete_by_doc` / `doc_ids` (reconcile), the revision blue-green swap
  (`create_revision_collection` / `swap_alias` / `rollback_alias`), and collection-level
  metadata (used by the binding). The alias is never cached: `resolve()` reads the
  serving collection and the rollback target from Qdrant, since another process may
  swap it at any time.
- **`ValkeyStore`** — plain and JSON values, conditional writes (`SET NX`, `SET XX` with a
  TTL, `SET IFEQ`, `DELIFEQ` — Valkey 9.0+, checked at startup), sets, names listed by
  pattern, every key under `VALKEY_PREFIX`; an unreachable Valkey surfaced as `503`. It knows nothing of
  what the keys mean.
- **`VLMClient`** — the upstream generator: `complete()` (buffered passthrough,
  any status) and `stream()` (an async context manager yielding the live SSE
  response). `check_connection()` also probes vision support with a 1×1 PNG.

## 7. Startup & integrity

`lifespan` wires everything and refuses to serve a half-working system:

- Build all five clients from `Settings.from_env()`.
- `check_connection()` on the retriever, then `ensure_collection()` on Qdrant; then
  `check_connection()` on tiler (which also proves `TILER_API_KEY` and the metadata
  schema, below), VLM and Valkey. **Every dependency is fatal** — the service is useless
  without any one of them, so a failed check aborts startup. No setting says how long
  the vectors are: the retriever is asked first, an empty Qdrant gets a collection of
  that size (logged), and a collection that holds vectors of another size was built
  with another model — startup refuses it. Two processes starting on one empty Qdrant both try to create
  `<name>__v1` and to point the alias at it; whoever finds either step done by the other
  goes on to the next, so both start whichever is first at which.
- **Binding** (`Binding.enforce`) — see [SECURITY.md](SECURITY.md): the Qdrant
  collection must have been embedded from the tiler's volume (its `volume_id`), or
  startup fails. A fresh collection is bound on first run (`tiler_volume_id` + the
  tiler's `render_version`).
- **The retriever's signature** (`Binding`, same check). A collection also remembers the
  retriever that embedded it — not by its name, which is whatever the server was
  started with, but by what it does: the vectors it gives for a fixed page of a
  document and a fixed question (`RetrieverClient.signature`; the page ships with the
  package, `clients/retriever_probe.jpg`). They are kept in the collection's metadata
  (`retriever_signature`, with `retriever_model` for the messages). At startup the
  retriever is asked for its signature again and the two are compared by cosine
  distance — never for equality: one retriever's vectors move a little from call to
  call, because the upstream batches a request with whatever else arrives (measured on
  one model behind vLLM: up to 0.002 for a page, 0.0001 for a text). Within
  `RETRIEVER_SIGNATURE_THRESHOLD` (0.01) it is the same retriever. Farther, it is
  another one — another model, another image size or pooling, another prompt — and its
  vectors do not compare with the stored ones: startup goes on and logs it, `/enroll`
  and a chat with RAG answer `409 RETRIEVER_MISMATCH`, a reconcile pass touches nothing,
  a rollback to such a collection is refused. `POST /revision` is the remedy:
  the build is stamped with the signature of the retriever that made it. A process
  that was refusing looks at the collection again on every refused request, so it goes
  on by itself once the collection is rebuilt, here or in another process.
- **Locks** — the process starts the task that renews whatever it holds in Valkey
  (§10).
- **Upkeep** — before serving, a process runs one reconcile pass over the serving
  collection (`Reconciler.run`, in the process leading reconcile): whatever an earlier
  crash left — an enroll cut short, a job stopped after its alias move — is found by
  looking; a background task in every process repeats it on
  `VIRAG_RECONCILE_INTERVAL_SEC`. See §9.
- **render_version check** (`RevisionManager.revise_if_stale`) — a collection embedded
  from another `render_version` than the tiler's is logged; with
  `VIRAG_REVISION_ON_RENDER_MISMATCH=true` the revision starts right away, unless
  another process already runs it. See §9.

The tiler is as essential as the VLM: its `check_connection` hits `/readyz`, so a tiler
that is down — or still revising its own corpus — refuses virag's startup (the
container restarts until the tiler is ready). Once a process serves, `/ready` asks its
backends on demand (`Readiness`, `readiness.py`): `200` while Qdrant, the tiler, the
retriever and the VLM answer, `503` otherwise, the answer kept for 5 s; `/health` is a
bare liveness probe (the `HEALTHCHECK`).

Shutdown runs the same stack in reverse: the periodic reconcile and this process's
revision job are cancelled (the job publishes `failed: cancelled (shutdown)` and
releases the lock), the renewals stop, the reconcile lead is handed back, then the
clients close. uvicorn's `--timeout-graceful-shutdown` keeps a long
open stream from holding this past compose's `stop_grace_period`.

## 8. Enrollment & the Qdrant ⊆ Tiler invariant

`/enroll` (`api/enroll.py`) is **streaming** both ways. The upload is relayed: the form
is the tiler's own, so the request body goes on to the tiler's `POST /doc?tiles=true` chunk
by chunk as it arrives (`EnrollUpload`) — virag holds nothing of the document, in memory
or on disk, and reads only the `metadata` field on the way (`utils.MultipartFields`), for
the name policy and the tiler's metadata patch. The handler then hands the tiler's
NDJSON event stream to the **`Enroller`**
(`enroll.py`) — the procedure that writes a document's points — which accumulates tiles into
batches of `VIRAG_ENROLL_BATCH_SIZE`, embedding each batch, and upserting its
vectors to Qdrant as it goes — bounded memory, never the whole document at once. The HTTP
contract is unchanged (see [API.md](API.md)); what changed is that it no longer buffers a
whole multi-MB manifest and no longer hits a render timeout, so arbitrarily large
documents enroll fully.

- **Deterministic point ids.** A point's id (`TilePoint.id`) is
  `uuid5(namespace, "{doc_id}:{tile_num}")`, so re-enrolling a document overwrites its own points in place rather than duplicating.
- **Whole or not at all.** The batches are written without the `completed` mark, and a
  search sees marked points only. When the tiler's `Committed` has come and the last
  batch is in, the enroll marks every point of the document in one filtered update
  (`QdrantStore.mark_completed`): from that moment a chat finds the document, all of
  it. An enroll that breaks anywhere before leaves nothing a search could see. A
  revision's build marks its documents the same way, each pass at its end; a document
  that failed stays unmarked.
- **Byte-budget batching.** `QdrantStore.upsert` splits into sub-batches so no single
  request exceeds Qdrant's request limit: `QDRANT_CHUNK_SIZE` (per-request budget in MB)
  and `QDRANT_MAX_BATCH_CHUNKS` (hard cap on points per request).
- **`Qdrant ⊆ Tiler`.** Every Qdrant point is backed by a tiler tile, by write order
  (the tiler inserts the doc's row before its first tile leaves, *then* virag writes
  points; the tiles are served once the ingest commits) and by reconcile, which deletes
  the points of what the tiler no longer serves. A hit whose tile the tiler refuses
  all the same is skipped by the chat.
- **One enroll of a document at a time.** At `begin` — the first moment the `doc_id` is
  known — the enroll takes the document: the key `enroll:<doc_id>` in Valkey, holding
  its process's token and renewed for as long as the enroll runs
  (`Coordinator.enrolling`, §10), released when it ends. A
  second enroll of the same document answers `409 ENROLL_IN_PROGRESS` and touches
  nothing; a reconcile pass leaves a held document to its enroll. So the
  points of a document are written, and rolled back, by one request only.
- **Nothing is noted about an enroll.** Having taken the document, the enroll patches the
  tiler's metadata with what the upload came with (the name, mostly — the tiler keeps a
  document's metadata for everyone, points carry none) and drops the document's earlier
  points. On any failure after that the partial points are rolled back out of Qdrant,
  and that is all: no mark is left in the tiler. A new document the tiler drops with
  its ingest; one it holds is found unindexed by the next reconcile pass and indexed
  from the stored tiles. When the patch finds no document — the tiler dropped it, its
  ingest having failed right after `Begin` — the enroll answers with what the stream
  ended with, not with the patch. An enroll that is stopped is rolled back the same
  way: its client went away, or Valkey has not answered for so long that the document
  could not be kept (`503`, §10). Before the rollback delete the enroll checks the
  document is still its own: a process that stalled past its lock may find another
  enroll writing it already.
- **One collection per write.** Taking the document also pins the enroll to the physical
  collection the alias resolves to then; every upsert and the rollback delete go there.
  A revision swapping the alias meanwhile never splits a document across two
  collections: when the enroll is done it finds the alias moved and indexes the whole
  document into the new collection as well, before it answers (§9). With Valkey
  unreachable the document cannot be taken, and the enroll answers `503 NOT_READY`
  before touching anything.

## 9. Reconcile, the collection scheme & revision

**Collection scheme.** virag serves through a stable Qdrant **alias** whose name is the
configured `QDRANT_COLLECTION_NAME`. The alias points to a versioned physical collection
(`<name>__v1`, `__v2`, …); all point operations go through the alias. A plain
collection already sitting under `QDRANT_COLLECTION_NAME` (the pre-alias layout) is
refused at startup — the alias cannot take a name a collection holds.

**Reconcile** (`Reconciler`, `reconcile.py`) makes a collection hold exactly what the
tiler holds. The tiler is the corpus — a document exists once the tiler has taken it —
and a collection is an index over it. A pass reads both — the collection first (a scroll
of every point's `doc_id` and mark), then the tiler's listing (`POST /docs/search`) — and
closes the difference in both directions:

- *What the tiler no longer serves goes.* The points of a `doc_id` the tiler does not
  list, or lists quarantined (its tiles answer `410`: they would only crowd live hits
  out of `top_k`), are deleted. This is how a document deleted in the tiler leaves the
  search.
- *What the collection does not hold whole is indexed from scratch.* A document the
  tiler serves is whole when the number of its points marked `completed` equals its
  tile count. One that is not — no points, some points, points nobody marked — has
  what is left of it dropped and all of it written again from the tiler's stored tiles,
  in bulk, and marked at the end. Nothing is continued from where it stopped.

Nothing but the two stores says what there is to do: no mark in the tiler, no journal,
no record of an enroll that failed. Whatever left a document half-indexed — an enroll
cut short by the death of its process, a document put into the tiler past virag, a lost
Qdrant volume — the pass finds by looking, and the same pass serves every case:

| Where | When |
|---|---|
| the serving collection | at startup and every `VIRAG_RECONCILE_INTERVAL_SEC` (an hour; `0` = at startup only), in the one process leading it (§10) |
| a revision's build | twice: the empty collection is filled, then looked at again |
| the collection an alias was just moved to | after a revision's swap or a rollback's repoint |

**Before it touches anything** a pass asks whether the collection is still what it was
built from (`Binding.check`): the tiler's volume, its `render_version`, the retriever's
signature — taken again each time, which is also where a retriever changed under a
running process is found. On a mismatch the pass touches nothing: on another volume
every point would look orphaned, and another retriever's vectors may not be added.

**On the serving collection a pass holds what it touches.** It takes the documents it
is about to write or delete as an enroll takes one (`Coordinator.holding`, §10), a
batch of `Reconciler.BATCH` (256) at a time, and looks at them again once they are held
— the tiler's listing for the ones to delete, the collection for the ones to index: a
listing ages, and an enroll may have finished a document between the pass's look and
its hold. Such a document is left alone; one a live process is enrolling is not taken at
all and is that enroll's to finish. A build nobody else reads or writes needs neither.

**The bulk writer** (`Enroller.reembed`) is what a pass indexes with: every
`(doc_id, tile_num)` of a batch of documents is cut into batches of
`VIRAG_ENROLL_BATCH_SIZE` *across document boundaries*, each batch fetches its tiles
concurrently (bulk, capped by `TILER_MAX_CONCURRENCY`), embeds them in one bulk retriever
call and upserts once; a window of batches derived from the tiler cap stays in flight. A
failed batch fails the docs it touched; they are retried once in per-document batches.
The docs written whole are marked `completed` at the end; a doc that still failed stays
unmarked — unseen by a search — and is the next pass's to try again.

**Revision** (`virag/revision.py`, `POST /revision`) indexes the whole corpus into a
fresh collection and swaps it in — reconcile given another collection: take the job
(`revision:on`, one across the cluster, §10); refuse while the tiler is not serving, and
note its `render_version`; resolve the serving collection; drop any leftover `__vN+1`,
create it and stamp it with what it is built from — that `render_version` and this
process's retriever signature; run reconcile passes over it until one finds nothing to
do — the first fills the empty collection, each next one adds what the tiler took
during the one before, less each time; at most `RevisionManager.BUILD_PASSES` (5), so
that under a steady stream of enrolls the build is swapped in as it is; abort without a
swap (dropping the build) if docs still fail, or if a pass refused the build — the
tiler's render or the retriever changed under it; abort likewise if the tiler's
`render_version` changed since; check the job is still this process's (a process that
stalled past its lock may have been followed by another job — such a job ends without
the swap and leaves the build where it is: the job after it builds under the same
name); swap the alias, keeping the
replaced collection as the rollback target; run a reconcile pass over the collection now
serving — whatever was enrolled into the old one since the build's last pass is in the
tiler and not here, and is indexed. New writes are never mirrored into the build, and
nothing records them: they are found by comparing with the tiler. Use it after a
retriever-model change and after a tiler render change. The request may land on any
process: that process runs the job, and every process answers `GET /revision`.

**No enroll is waited for at a swap.** An enroll writes the collection it resolved when
it took its document, to the end; before it answers it resolves the alias again, and if
a job moved it meanwhile, indexes the document into the collection now serving too —
from the tiler's stored tiles, still holding the document (`Enroller`). An enroll that
answered `200` left its document whole where the search looks. The pass after the swap
skips a document such an enroll still holds, and finds everything else.

**Rollback** (`POST /revision/rollback`) repoints the alias to the retained collection
and runs a reconcile pass over it — what was enrolled, or deleted, since it stopped
serving; then it waits for the enrolls that were in flight at the repoint
(`VIRAG_REVISION_DRAIN_TIMEOUT_SEC` at most) and drops the abandoned collection: one of
them may still be writing into it, and must not lose it mid-write. Under the same job
lock. It is refused when the retained collection was embedded from another
`render_version` than the tiler's, or by another retriever.

**A job is all or nothing up to its alias move.** One that stops before it — its process
died or was shut down, a backend failed it — is `failed` and has changed nothing: the old
collection keeps serving, the build is dropped, the next request starts from scratch.
After the move nothing is left that only the job could do: the pass over the collection
now serving is the one the reconcile leader runs on its interval and every process runs
when it starts. A job that stops there ends `degraded` — the alias has moved, the
collection may lack a few documents until that pass — and nobody picks it up.

**render_version.** The tiler binds `render_version` to its volume like geometry and
never serves a doc rendered by another one; every tile it returns names its
`X-Render-Version`. virag records the `render_version` on each point (and on the
collection: set at first bind and by every revision). Chat compares the two per tile and
answers `409 RENDER_VERSION_MISMATCH` on a difference — there is no serving state to
track. At startup a collection embedded from another `render_version` than the tiler's
is logged, and with `VIRAG_REVISION_ON_RENDER_MISMATCH=true` (default `false`) rebuilt
right away. The upgrade path: the tiler revises its docs (virag cannot start meanwhile)
→ virag starts, rebuilds its collection (chat answers `RENDER_VERSION_MISMATCH` until the
swap) → both serve.

## 10. Coordination of virag processes

Chat needs nothing shared: it reads through the Qdrant alias and the tiler. Three things
do, and they live in Valkey, behind the **`Coordinator`** (`coordination.py`); Qdrant
stays the source of truth for the collections — the alias is the one atomic pointer to
the serving collection, resolved afresh wherever it matters — and the tiler for the
corpus. Valkey holds only who holds what, never what was done:

1. the revision / rollback job — one at a time, its status readable from any process;
2. the documents being enrolled, or held by a reconcile pass — one writer of a
   document's points at a time; they are also what the job waits for after a swap;
3. the reconcile pass over the serving collection — one per interval across the cluster.

**A lock** is one key, and they are all alike: the *name* says what is locked, the
*value* is the token of the process that took it, and it has a TTL
(`VIRAG_LOCK_TTL_SEC`, 60 s). It is taken with `SET NX`. The process renews everything
it holds every quarter of the TTL, in one round trip, with `SET IFEQ <own token>` —
only while the key is still its own, so a lock that ran out never comes back. It is
released with `DELIFEQ <own token>`, which never removes another holder's key. A
process that dies releases nothing and has nothing taken from it: its locks run out by
themselves, a TTL at most after its last renewal.

**Work runs under its lock and does not outlive it.** A process knows by its own clock
until when a lock is its own for sure: the TTL after the last renewal Valkey answered.
Work whose lock went unrenewed for four fifths of the TTL — three renewals unanswered:
Valkey is away — is stopped right there, while the lock still holds (`LockLost`, a
`503`; `virag_locks_lost_total`). The last fifth is for cleaning up under the lock: an
enroll drops the points it wrote, a revision its build, a reconcile pass ends where it
is. So nothing is ever done under a lock that may be another's — with one exception
nothing can close: a process stalled whole (its event loop, its VM) for longer than
the TTL cannot stop itself in time. It finds out the moment it runs again — the lock's
time has passed by its own clock, or the next renewal finds the key gone or another's —
and its work is stopped at once and cleans nothing up, since what it would touch may
be another's by now; the alias is not moved and no collection dropped without looking
at that clock first. What such a process may still have written is the same points of
the same documents, and the reconcile pass looks at the result.

An outage of Valkey shorter than four fifths of the TTL stops nothing: the renewals
that follow pick up where they left. A lock Valkey cannot be told to release, being
away, runs out by itself.

| Key (under `VALKEY_PREFIX`) | Holds |
|---|---|
| `enroll:<doc_id>` | the token of the process enrolling this document, with the TTL |
| `revision:on` | the token of the process running the revision / rollback, with the TTL |
| `reconcile:on` | the token of the reconcile leader, with the TTL |
| `revision:status` | the job status, with its `owner`; no TTL |

**Rules.**

- *Job.* `SET revision:on <mine> NX`; held → `409` with the status of the job holding
  it. The job runs under the lock (`Coordinator.revising`) and is stopped when it
  cannot be kept. The status is published only while the job is still this process's;
  a `running` status whose owner no longer holds `revision:on` — its process died, or
  could not tell Valkey how it ended — reads as `failed: owner lost`, or `degraded`
  when the collection it names is the one serving: the alias had moved. Before the
  swap (or the rollback's repoint) the job looks at its lock's clock. A job that ends
  without the swap drops its build only while it is still this process's: lost, the
  build under that name may be the next job's already, and the next revision drops
  what is left as it starts. On the way out it publishes the outcome and `DELIFEQ`s
  the lock.
- *Enrolls.* An enroll takes its document (`enroll:<doc_id>`; held → `409
  ENROLL_IN_PROGRESS`), then resolves the alias, and writes that collection to the
  end. Before it answers it resolves the alias again, and indexes its document into the
  collection now serving if a job moved it meanwhile — so which collection an enroll
  writes is not kept in Valkey, and a revision waits for no enroll.
- *A reconcile pass* over the serving collection takes the documents it is about to
  write or delete the same way, a batch at a time (`Coordinator.holding`), and looks at
  them again once they are held: one held already is left to its enroll, and an
  enroll that arrives meanwhile is refused until the batch is done. A pass over a build
  takes nothing — nobody else reads or writes it.
- *Drain.* A rollback drops the collection it abandoned, and an enroll that resolved
  that collection before the repoint may still be writing into it. So after the repoint
  the job notes the documents being enrolled and polls until those enrolls are over
  (`VIRAG_REVISION_DRAIN_TIMEOUT_SEC` at most), then drops it. The documents of a
  process that died are waited for no longer than their locks last.
- *Reconcile lead.* Each tick, every process: lead already → run; `reconcile:on` free →
  `SET NX`; else skip. The lead is renewed while the leader lives and is free within
  one TTL after it dies; the next process to tick takes it.

**Failure modes.** A process killed outright loses its in-flight requests (the client
retries, on another process). The documents it was enrolling answer `409` until their
locks run out — a TTL at most — and what it left of them, points nobody marked, is the
next reconcile pass's to redo; a job it ran reads as `owner lost`: with the alias
untouched it failed, and `POST /revision` starts anew once its lock ran out; with the
alias moved it is `degraded`, and the reconcile pass indexes what the collection may
lack (§9). Valkey unreachable: chat keeps serving, `/ready` stays `200` and names
Valkey; a new enroll or job answers `503 NOT_READY` at once, having nothing to take;
reconcile skips its pass. Work already running goes on for as long as its lock is its
own for sure — four fifths of the TTL, 48 s by default — and ends as it would have if
Valkey comes back by then; otherwise it is stopped and rolled back as above, and its
client told to come back (`503`). Nobody restarts, however long the outage: when
Valkey answers again, requests are served as before. Nothing in Valkey is the record
of any work: what is indexed is read from Qdrant and what there is to index from the
tiler, so a Valkey that comes back empty costs only the locks.

An upstream that vanishes without closing its connections (its host or the network went
down) is noticed in about 25 s (TCP keepalive, §6): the enroll reading its stream fails,
rolls back and releases its document. The reverse is slower, and a known limitation: a
virag process that vanishes the same way mid-enroll of a **new** document leaves the
tiler writing into a dead connection until its kernel gives up (15–30 min by default),
and until then that document cannot be enrolled again — the tiler answers
`409 INGEST_IN_PROGRESS`. It clears by itself; restarting the tiler clears it at once.

## 11. Module layout

```
virag/
  main.py            # app, lifespan (clients, dependency checks, binding, locks, reconcile, render_version check), router order
  settings.py        # pydantic-settings sections: every env var, its default and bounds
  binding.py         # Binding: the collection ↔ the tiler's volume, its render_version, the retriever's signature
  coordination.py    # Coordinator: locks with a TTL, documents being enrolled or held by a reconcile pass, drain, the revision job, the reconcile lead
  enroll.py          # Enroller: the writer of points — the tile stream of an ingest → a document's points; the bulk writer of a reconcile pass
  readiness.py       # Readiness: what the backends answer right now, for /ready
  reconcile.py       # Reconciler: one pass makes a collection hold exactly what the tiler holds — the periodic pass, a revision's build, the pass after an alias move
  revision.py        # RevisionManager: background revision / rollback job — a build filled by reconcile passes, the alias move, the pass after it
  rag.py             # Rag: the tiles a question is answered from — RagConfig (the `rag` field), retrieval, integrity check, rerank, injection, sources
  errors.py          # ApiError, its factories by status (conflict, unprocessable, not_ready, …) + the uniform {"error": {...}} envelope
  metrics.py         # the Prometheus metrics virag exposes at /metrics
  middleware.py      # RequestMetrics: every request counted and timed by its declared route; Admission: the ceiling on chats and enrolls served at once (503 OVERLOADED above it)
  request_id.py      # RequestId: the request's id — from the caller or made, in every log line, sent to the upstreams, returned with the answer
  responses.py       # OrjsonResponse, the app-wide default response class
  utils.py           # non-domain helpers (gather, cancel, every, chunked, unavailable_as_503, MultipartFields)
  api/
    chat_completions.py  # /v1/chat/completions: the request through the Rag, then the VLM's answer relayed (sources spliced in)
    enroll.py            # /enroll: the upload relayed to the tiler, name policy, the tiler's ingest stream → Enroller
    revision.py          # /revision (start, status) and /revision/rollback
    models.py            # /v1/models: the VLM's entry for VLM_MODEL_NAME
    auth.py              # VIRAG_API_KEY / VIRAG_ADMIN_API_KEY router dependencies
    ops.py               # /health, /ready, /metrics
  clients/
    retriever_client.py  reranker_client.py  qdrant_store.py  valkey_store.py  tiler_client.py  vlm_client.py
    breaker.py           # Breaker: the rest an upstream that keeps failing is given (the reranker)
```
