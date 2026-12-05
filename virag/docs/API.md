# API guide

virag speaks the OpenAI `/v1` protocol. The one addition is a `rag` field on chat
completions that turns on pixel-RAG; everything else is either an ordinary OpenAI call
(passed through) or an operational endpoint.

A **live, always-accurate** OpenAPI document is served by the app itself:

- Interactive docs (Swagger UI): `GET /docs`
- Raw spec: `GET /openapi.json`

This page explains the semantics that a schema can't — especially the `rag` trigger and
how sources are returned. Base URL in examples: `http://localhost:48000`.

**Authentication.** `/v1/*` needs `Authorization: Bearer <VIRAG_API_KEY>` (or the admin
key); `/enroll` and `/revision*` need `Authorization: Bearer <VIRAG_ADMIN_API_KEY>`.
`/health`, `/ready` and `/metrics` are open; an empty key leaves its routes open. The examples below
omit the header — add `-H "Authorization: Bearer $VIRAG_API_KEY"` (or the admin key). An
OpenAI SDK takes `VIRAG_API_KEY` as its `api_key`. See [SECURITY.md](SECURITY.md).

**Request id.** Every answer — an error and a stream too — carries `X-Request-ID`. Send
your own in the same header (up to 64 of `A-Z a-z 0-9 . _ -`) and it is kept; anything
else is replaced by a fresh one. The id is in every log line virag writes for the
request and is sent on to the tiler, the retriever, the reranker and the VLM, so one
request can be followed through all of their logs.

---

## `POST /v1/chat/completions`

An OpenAI-compatible chat completion. Without a `rag` field it is a **plain
passthrough** to the upstream VLM — same request, same response. With a `rag` field it
runs retrieval first and augments the last user message with document-image tiles (see
[ARCHITECTURE.md](ARCHITECTURE.md), "The retrieval pipeline").

### The `rag` field

Put it at the top level of the request body. With an OpenAI SDK, pass it via
`extra_body` (which flattens to top-level JSON).

| Form | Effect |
|---|---|
| absent / `false` | RAG off — plain passthrough. |
| `true` | RAG on with server defaults (`RETRIEVER_TOP_K`, `RETRIEVER_THRESHOLD`, `RERANKER_TOP_N`, `RERANKER_THRESHOLD`, `VIRAG_FRAMING_TEXT`), no sources. |
| object | RAG on with overrides. |

`rag` object fields (all optional):

| Field | Type | Default | Meaning |
|---|---|---|---|
| `top_k` | positive int, at most `RETRIEVER_MAX_TOP_K` | `RETRIEVER_TOP_K` | Candidate tiles to take from Qdrant. Without a reranker they all reach the VLM. |
| `retriever_threshold` | number \| null | `RETRIEVER_THRESHOLD` | Minimum Qdrant score of a candidate, applied by Qdrant in the search (a floor for `Cosine`/`Dot`, a ceiling for `Euclid`/`Manhattan`); `null` = none. |
| `top_n` | positive int | `RERANKER_TOP_N` | With a reranker: tiles it passes to the VLM, best first; at most `top_k`. |
| `reranker_threshold` | number in `[0, 1]` \| null | `RERANKER_THRESHOLD` | With a reranker: minimum relevance of a tile; `null` = none. |
| `framing_text` | string | `VIRAG_FRAMING_TEXT` | Text prepended to the injected tiles. |
| `include_sources` | bool | `false` | Return the `sources` array (below). |

A wrong type on any of these is a `422`, and so are a `top_k` above the deployment's cap
(`RETRIEVER_MAX_TOP_K`, 50 unless set) and a `top_n` above `top_k` while the
reranker is on (without one, `top_n` and `reranker_threshold` are checked for type and
otherwise ignored). RAG on but no user text to build a query from is also a `422`.

With a reranker configured, the `top_k` candidates are scored against the query text and
the VLM gets those at or above `reranker_threshold`, best first, at most `top_n`. A
reranker that fails never fails the chat: that request takes the retriever's order, cut
to `top_n`, and virag logs it; one that keeps failing is not called for a while, so the
chats do not wait for it (see [CONFIG.md](CONFIG.md#reranker-optional)).

A retrieved tile the tiler refuses (gone, quarantined, or hashing differently than
enrolled) is skipped. Three failures fail the whole request instead of answering without
context: a tiler that is unreachable or not serving (`503 NOT_READY`), a tiler that
refuses virag itself (`502 UPSTREAM_FAILURE` — `TILER_API_KEY` no longer matches the
tiler's), and a tile the tiler now renders by another `render_version` than the one it
was embedded from (`409 RENDER_VERSION_MISMATCH` — the collection is stale and must be
rebuilt with [`POST /revision`](#post-revision)).

```bash
# RAG on with defaults
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "my-vlm",
  "messages": [{"role": "user", "content": "What was Q3 revenue?"}],
  "rag": true
}' | jq

# RAG with overrides + sources
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "my-vlm",
  "messages": [{"role": "user", "content": "What was Q3 revenue?"}],
  "rag": {"top_k": 16, "retriever_threshold": 0.2, "top_n": 4, "reranker_threshold": 0.1, "include_sources": true}
}' | jq
```

Python (OpenAI SDK):

```python
client.chat.completions.create(
    model="my-vlm",
    messages=[{"role": "user", "content": "What was Q3 revenue?"}],
    extra_body={"rag": {"top_k": 8, "include_sources": True}},
)
```

### Sources

When `include_sources` is true, each injected tile is reported, in prompt order, as
`{name, doc_id, tile_num, score}` (`name` is the document's `metadata.name` as the tiler
holds it at that moment — its `doc_id` when it has none; `score` the Qdrant one), plus `rerank_score` for a tile the reranker scored (absent without a
reranker, or when the request fell back to the retriever's order).

- **Non-streaming:** added as a top-level `"sources"` key on the (200, JSON) response.
- **Streaming (`"stream": true`):** delivered as a synthetic
  `chat.completion.chunk` spliced in **immediately before** `data: [DONE]`:

  ```
  data: {"object":"chat.completion.chunk","choices":[],"sources":[ ... ]}

  data: [DONE]
  ```

Upstream errors and non-JSON bodies pass through unchanged; sources are only added on a
successful response.

---

## `POST /enroll`

Tile a document, embed its tiles, and upsert them into Qdrant so they become
retrievable. `multipart/form-data`.

| Field | In | Meaning |
|---|---|---|
| `doc_type` | form | `PDF \| URL \| MHTML \| IMG` (required). |
| `document` | file | The bytes (required unless `doc_type=URL`). |
| `url` | form | The URL (for `doc_type=URL`). |
| `metadata` | form | A JSON **object** as a string. Should include `name`. Send it before `document`. |
| `allow_missing_name` | query | Opt out of the name requirement (see below). |

**The upload is relayed, not held.** The form is the tiler's own, so virag sends the
request body on to the tiler as it arrives and keeps nothing of the document, in memory
or on disk; the size limit is the tiler's (`TILER_MAX_DOC_BYTES`, `413`). What is wrong
with the form or the document — a missing or unknown `doc_type` (`400`), a media
mismatch (`415`), … — is the tiler's to refuse, and comes back with the tiler's status
(see [Error envelope](#error-envelope)). The one field virag reads on the way is `metadata`: a request
that is not `multipart/form-data`, a malformed form or metadata that is not a JSON object
is a `422`. The name is checked as soon as `metadata` has gone by — with `metadata`
before `document` (as `curl -F` and `misc/enroll_dir.py` send them), an unnamed document
is refused before it is uploaded.

**Naming policy.** Every enrolled document is named: `metadata.name` must be a
non-empty string, else `422`. `allow_missing_name=true` is an explicit opt-out — the
document is then named by its content hash (`doc_id`). Point ids are deterministic
(`uuid5(doc_id:tile_num)`), so re-enrolling a document overwrites its own tiles rather
than duplicating them. A document that produces zero tiles enrolls nothing (reported as
`enrolled: 0`).

**Streaming ingest.** Internally, `/enroll` consumes the tiler's tile stream and embeds
and upserts tiles in batches as they arrive — it never buffers the whole document in
memory, so arbitrarily large documents (e.g. a 920-page PDF) enroll fully without hitting
a render timeout. The request/response contract above is unchanged. A chat never finds
a part of a document: the points are written unseen and become visible to the search all
at once, when the last of them is in — a `200` means the whole document is searchable. On
any failure mid-enroll the document's partial points are rolled back out of Qdrant. What
the answer was not `200` for is not confirmed: a new document whose ingest never
committed the tiler drops itself, and it is nowhere; a document the tiler did take — it
held it already, or virag failed after the tiler was done — is in the corpus, and the
next [reconcile](ARCHITECTURE.md) pass indexes it from the tiler's stored tiles (at the
latest `VIRAG_RECONCILE_INTERVAL_SEC` later). Sending the same upload again is safe and
answers for certain. Enrolling
bytes the tiler already holds does not render them again; the `metadata` sent with the
enroll is merged into the document's metadata in the tiler.

**One enroll of a document at a time.** While a document is being enrolled — by
`/enroll` on any virag process, or indexed by a reconcile pass — another enroll of the
same document (the same bytes, whatever the name) answers `409 ENROLL_IN_PROGRESS` and
changes nothing; retry once the first is done. A process that died mid-enroll holds its
documents for up to `VIRAG_LOCK_TTL_SEC` more.

**Where metadata lives.** In the tiler only. A Qdrant point carries what fetching and
checking its tile takes (`doc_id`, `tile_num`, `image_hash`, `render_version`) and no
copy of the metadata, so a metadata change in the tiler needs no re-enroll.

Response:

```json
{"doc_id": "…", "doc_type": "PDF", "render_version": "…", "tile_count": 12, "enrolled": 12}
```

```bash
curl -s -X POST localhost:8080/enroll \
     -F doc_type=PDF -F document=@report.pdf \
     -F 'metadata={"name":"2024 Annual Report","project":"atlas"}' | jq
```

---

## `POST /revision`

Re-embed the **whole corpus** into a fresh vector collection and swap it in. Use it
after a retriever-model change — until then `/enroll` and a chat with RAG answer
`409 RETRIEVER_MISMATCH`, a chat without RAG goes on — and after a tiler render change: until
then chat answers `409 RENDER_VERSION_MISMATCH`. With `VIRAG_REVISION_ON_RENDER_MISMATCH=true`
virag starts it by itself when it starts against a collection embedded from another
`render_version` than the tiler's (default `false`: the mismatch is only logged). It is
not periodic maintenance — with nothing changed it would recompute the same vectors.

virag serves through a stable Qdrant **alias**; `/revision` builds a new physical
collection alongside the live one, indexes every *complete* tiler doc into it, then
**atomically** repoints the alias. The live collection keeps serving the entire time.
What is enrolled meanwhile lands in the live collection and in the tiler; the new
collection is compared with the tiler again until it lacks nothing (a few times at
most), and once more after the swap. An enroll still running at the swap puts its
document into the new collection itself before it answers. If any document still fails after a retry, the alias is **not** swapped
and the old collection keeps serving. The replaced collection is kept for
[`/revision/rollback`](#post-revisionrollback) until the next revision.

It runs in the **background**, in whichever virag process the request lands on: the
call returns `202` with the job status at once. One job runs at a time across every
process — a second call while one runs is `409 CONFLICT` (with that job's status), and
so is a call while the tiler is not serving (its own revision is pending or running). A
job that stopped before its swap — its process died, was shut down, could not reach
Valkey for too long, or a backend failed it — is begun anew by the next call, from
scratch (after a process that died, once its lock ran out: `VIRAG_LOCK_TTL_SEC` at
most); one that stopped after the swap is
finished by virag itself (see `GET /revision`). Incomplete and quarantined tiler docs
are skipped (they have no servable tiles; re-enroll them). The new collection is stamped
with the tiler's `render_version`; if the tiler's changes before the swap, the job fails
without swapping.

```bash
curl -s -X POST localhost:8080/revision | jq
```

## `GET /revision`

Status of the current or last revision / rollback job, the same from every virag
process (it is kept in Valkey):

```json
{
  "kind": "revision",
  "state": "succeeded",
  "phase": "syncing",
  "owner": {"token": "…", "host": "virag-1", "pid": 1, "started_at": 1761129000},
  "started_at": 1761130000,
  "finished_at": 1761130950,
  "collection": "store-collection__v2",
  "render_version": "f04061fd38ea887a",
  "total": 130, "skipped": 2, "reembedded": 128, "synced": 3
}
```

`state` is `idle` (no job yet), `running` (`phase`: `building`, then `syncing` after the
swap; a rollback: `repointing`, then `syncing`), `succeeded`, `degraded` (swapped, but
the pass that followed could not index some docs — listed in `sync_failed_doc_ids` — or
was refused, `error`; they stay out of the search until a reconcile pass indexes them),
or `failed` (`error`, and `failed_doc_ids` when the alias was not swapped). `synced` is
how many documents the pass after the alias move indexed.

**A job is failed only before it moved the alias**, and then it has changed nothing:
the old collection keeps serving, `POST /revision` again. From the swap (a rollback's
repoint) on, what is left is the reconcile pass over the collection now serving — the
same one every virag process runs when it starts and the reconcile leader runs on
`VIRAG_RECONCILE_INTERVAL_SEC`. If the process running the job dies, is shut down, or a
backend fails that pass, the job ends `degraded` (`error`): the alias has moved, and
the collection may lack a few documents until the next pass. A job whose process died
reads as `failed` — or `degraded`, when the alias had moved — with
`error: "owner lost (<host>/<pid>)"`.

## `POST /revision/rollback`

Repoint the alias back to the collection the last revision replaced, drop the abandoned
one once the enrolls still writing into it are done, and bring the restored one to what
the tiler holds now — index what was enrolled since the swap, delete what was deleted. Background, like `/revision`
(`202`; `409` while a job runs or when there is no previous collection). Revert the
retriever configuration first — the old collection holds the old model's vectors (a
vector-size mismatch is refused), and a rollback to a collection built by another
retriever than the one configured now is refused by its signature. A collection embedded
from another `render_version` than the tiler renders now is refused too: chat would
answer `RENDER_VERSION_MISMATCH`.

---

## `GET /v1/models`

The OpenAI model list, with exactly one model: the upstream VLM's own entry for
`VLM_MODEL_NAME`, the model virag is set up (and vision-probed) for. A chat request's
`model` is forwarded to the upstream as is, so clients should send this one. When the
upstream lists no such entry or does not answer, a minimal
`{"id": VLM_MODEL_NAME, "object": "model", …}` stands in. No other `/v1/*` route exists.

---

## Operational

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness — always `{"status":"ok"}`, touches nothing; the container `HEALTHCHECK`. |
| `GET /ready` | Readiness, asked of the backends right now: `200` while Qdrant, the tiler, the retriever and the VLM answer, `503` otherwise. Either way the body is `{"status": "ready" \| "not ready", "backends": {"qdrant": …, "tiler": …, "retriever": …, "vlm": …, "valkey": …, "reranker": …}, "collection": "ok" \| "RETRIEVER_MISMATCH"}` — a backend's state is `ok`, `unreachable`, `no answer`, `answers <status>` or `failing`; the reranker may be `off` or `resting`. Valkey, the reranker and `collection` are told and do not decide. The backends are asked at most once in 5 s, whoever probes. |
| `GET /metrics` | Prometheus metrics of this process (text exposition); the list is in [DEPLOYMENT.md](DEPLOYMENT.md). |

---

## Error envelope

Every error uses one shape:

```json
{"error": {"code": "UNPROCESSABLE", "message": "…", "details": {"…": "…"}}}
```

| Status | `code` | Typical cause |
|---|---|---|
| `401` | `UNAUTHORIZED` | Missing or wrong `VIRAG_API_KEY` / `VIRAG_ADMIN_API_KEY` (with `WWW-Authenticate: Bearer`). |
| `403` | `FORBIDDEN` | The user key on an admin route (`/enroll`, `/revision*`). |
| `409` | `RENDER_VERSION_MISMATCH` | A retrieved tile is rendered by another `render_version` than it was embedded from — rebuild with `POST /revision`. |
| `409` | `RETRIEVER_MISMATCH` | `/enroll`, or a chat with RAG, while the collection was built by another retriever than the one configured now (`details`: how far apart their signatures are) — rebuild with `POST /revision`. |
| `409` | `ENROLL_IN_PROGRESS` | `/enroll` of a document another request is enrolling right now (`details.doc_id`); retry once it is done. |
| `422` | `UNPROCESSABLE` | Bad request body/JSON, invalid `rag` field, RAG on with no query text, bad `metadata`; a question or a tile the retriever will not take (too long for the model, say) — its own words are in the message. The same request would fail the same way. |
| `502` | `UPSTREAM_FAILURE` | A backend refuses what virag sent it (a wrong key, model or route — `details.upstream_status` is its 4xx), the VLM could not be reached, or the tiler failed a stream it had begun. Waiting does not help: it is the deployment's to fix. |
| `503` | `OVERLOADED` | This process answers as many chats (or serves as many enrolls) at once as it may (`VIRAG_MAX_CONCURRENT_CHATS`, `VIRAG_MAX_CONCURRENT_ENROLLS`): nothing is wrong, try again in a moment (`Retry-After: 1`). |
| `503` | `NOT_READY` | A backend is unreachable, timed out or answered 5xx / 408 / 429 (`details.upstream_status`); the tiler is not serving during a RAG chat; Valkey is unreachable when an enroll or a revision call begins, or stayed away for so long under a running enroll that it was stopped and rolled back; queried before startup finished. Worth trying again. |
| `500` | `INTERNAL_ERROR` | Unexpected server error. |

Every `503` carries `Retry-After` (seconds): 1 for `OVERLOADED`, the backend's own value
when it named one (the tiler during its revision), 5 otherwise. A client that honours it
and gives up after a few tries behaves well under any failure of the deployment. That
holds for an error of the VLM too, which is passed on in the VLM's own words rather than
in the shape above: its `503` carries `Retry-After` all the same, and any other of its
answers carries the one the VLM named.

A document the tiler refuses before it starts on it comes back from `/enroll` with the
tiler's own status — `400`, `403` (a blocked URL), `409` (the same bytes are being
ingested by another request), `413`, `415`, `422` — and the tiler's code in
`details.tiler_code`: it is the caller's to fix, not an outage. Anything else the tiler
fails with before the stream is `503` (it is failing) or `502` (it refuses virag itself);
an error inside the stream is `502`.
