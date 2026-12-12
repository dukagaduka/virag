# API guide

Human-oriented tour of the HTTP surface. The **authoritative wire contract is
[`openapi.yaml`](openapi.yaml)** — request/response schemas, field types and every
parameter live there and are served interactively at `GET /docs` (Swagger UI) on a
running instance. This page explains what each endpoint is *for* and the semantics that
a schema can't convey.

Base URL in examples: `http://localhost:8080`.

**Authentication.** Every route requires `Authorization: Bearer <TILER_API_KEY>`
except `GET /healthz`, `GET /readyz` and `GET /metrics`; a missing or wrong key answers
`401 UNAUTHORIZED`. An empty `TILER_API_KEY` leaves everything open. The examples below
omit the header — add `-H "Authorization: Bearer $TILER_API_KEY"` to each.

---

## Documents

### `POST /doc` — ingest

`multipart/form-data`. Renders a document at the fixed geometry and stores it: the
original blob, one row per tile (offset, height, `image_hash`) and the metadata. The
tiles themselves are not stored and, by default, not returned —
`GET /doc/{doc_id}/tiles/{tile_num}` renders any of them again; with `?tiles=true`
(below) the same ingest streams the tiles as they render.

Body fields:

- `doc_type` — `PDF | URL | MHTML | IMG` (required).
- `document` — the file bytes (required unless `doc_type=URL`).
- `url` — the URL (required iff `doc_type=URL`).
- `metadata` — a JSON **object** serialized as a string (optional).

A web page is printed to PDF once, here, and stored as that: its tiles are rendered from
the PDF — a sheet of the print, one tile in size, is a tile — and Chromium takes no part
in serving them.

- `doc_type=URL`: the tiler opens the page itself; the stored document is the PDF
  (`doc_type: PDF`, with `source_url`).
- `doc_type=MHTML`: the document keeps its type and the `doc_id` of the upload; the
  store keeps the PDF, and the upload itself only with `TILER_KEEP_MHTML=true`.

The upload is saved to disk first and hashed on the way; `doc_id` is the sha256 of its
bytes (for a URL, of the PDF its page was printed to).
**Idempotent** on it: bytes the store already holds and serves are not rendered again
(`result: idempotent`), and their metadata stays as it is — metadata changes through
its own routes. A quarantined doc is rendered again, which lifts its quarantine. While
one request ingests a document, another bringing the same bytes is refused with
`409 INGEST_IN_PROGRESS`. The response is an `IngestResult`:

```json
{"doc_id": "…", "doc_type": "PDF", "source_url": null, "render_version": "…",
 "height": 3714, "tile_count": 3, "result": "rendered"}
```

`height` is the height of the document image at tile width (for a PDF, its pages
stacked top to bottom); `result` is `rendered` or `idempotent`.

```bash
curl -s -X POST localhost:8080/doc -H "Authorization: Bearer $TILER_API_KEY" \
     -F doc_type=PDF -F document=@paper.pdf \
     -F 'metadata={"project":"atlas","year":2024,"source":{"host":"arxiv.org"}}' | jq
```

### `POST /doc?tiles=true` — ingest that streams the tiles (NDJSON)

The same ingest — same form fields — that also streams every tile it renders. It
returns `application/x-ndjson` (newline-delimited JSON), one event object per line:

- `{"event":"begin","doc_id","doc_type","source_url","render_version"}` — emitted first,
  so a client can build point ids before any tile arrives.
- `{"event":"tile","tile_num","width","height","image_hash","data"}` — one per tile;
  `data` is base64 JPEG. Tiles arrive **in `tile_num` order**, as they render (batches
  render in parallel and are sent in order).
- `{"event":"committed","doc_id","doc_type","source_url","render_version","height","tile_count","result"}`
  — terminal **success** event: the `IngestResult` of the plain ingest (`result` is
  `rendered` or `idempotent`).
- `{"event":"error","code","message"}` — terminal **failure** event.

The doc is known to the store from `begin` on — its row is there, **incomplete**, so a
client can refer to it (list it, patch its metadata) while the tiles stream — but
nothing of it is served before `committed`: its tiles and its blob reach the store
together, when the last tile has rendered. **Whatever fails before `begin` is a normal
HTTP error**: an unknown `doc_type` (`400`), an oversize upload (`413`), a media
mismatch (`415`), invalid metadata (`422`), a URL that is blocked or cannot be captured
(`403`, `502`, `504`), the same bytes being ingested by another request (`409`). **From
`begin` on** the HTTP status is already `200`, so a failure is reported as an in-stream
`error` event — the **absence of a `committed` event** is the client's signal that the
ingest did not complete.
An ingest that does not commit — an error, a client that went away, a killed process —
leaves nothing behind: its row and its upload are removed (at the next start, for a
killed process). A client that vanished without closing the connection (its host or
network went down) is noticed only when the kernel gives the connection up — 15–30 min
by default; the same bytes answer `409 INGEST_IN_PROGRESS` until then. Idempotent like
the plain ingest: bytes already stored and served are not ingested again, and the stored
doc's tiles are replayed (rendered from its blob, verified against their hashes) as the
same event stream.

```bash
curl -sN -X POST 'localhost:8080/doc?tiles=true' -F doc_type=PDF -F document=@paper.pdf | jq -c 'del(.data)'
```

### `GET /doc/{doc_id}/tiles` — a stored document's tile stream (NDJSON)

The stream `POST /doc?tiles=true` answers to bytes the store already holds, asked for by
`doc_id`: `begin`, every tile rendered again and verified against its hash, `committed`
with `result: idempotent`. For a consumer that has the id but not the bytes and needs
the whole document again (re-embedding it). Nothing of the doc changes. The tiles
render as one background render of the document, held to the bulk slots like an
ingest — unlike a request per tile (below), which renders each on its own and at
chat's priority.

A doc that is unknown or still being ingested (`404`) or quarantined (`410`) is an HTTP
error; from `begin` on a failure — a tile that no longer reproduces its hash
(`RENDER_MISMATCH`) included — is an in-stream `error` event.

```bash
curl -sN localhost:8080/doc/<sha256>/tiles | jq -c 'del(.data)'
```

### `GET /doc/{doc_id}/tiles/{tile_num}` — one tile (JPEG)

Renders a single tile from the stored original, deterministically, and returns
`image/jpeg` with `X-Doc-Id` / `X-Tile-Num` / `X-Image-Hash` / `X-Render-Version` /
`X-Tile-Height` / `X-Tile-Width` headers; `X-Render-Version` names the `render_version`
that rendered the tile, so a consumer can tell it apart from the one it embedded.
`tile_num` is 0-based. With `verify=true` (the query default) the hash is recomputed and
compared against the value recorded at ingest. Every served doc was rendered by the
current `render_version`, so a mismatch is non-determinism — a bug — and answers
`409 RENDER_MISMATCH`. A `tile_num` beyond the doc's `tile_count` answers
`400 TILE_OUT_OF_RANGE`; a quarantined doc answers `410 QUARANTINED`.

```bash
curl -s localhost:8080/doc/<sha256>/tiles/3 -o tile3.jpg
```

### Revision — `GET /revision`, `POST /revision`

`render_version` is bound to the volume like geometry: the tiler **never serves a doc
rendered by another `render_version`**. When the service starts with stored docs from
another one (a pixel-tier change — Chromium, Pillow, PyMuPDF, DPI, JPEG quality, PDF
slicing), it comes up **not serving**: every data route (`/doc*`, `/docs/search`) answers `503 NOT_READY` with `Retry-After`, while ops routes and
`/revision` stay up. The revision then re-renders those docs from their blobs —
right away with `TILER_REVISION_ON_RENDER_MISMATCH=true` (default), otherwise on
`POST /revision` — and the service turns ready when it is done.

- `GET /revision` → status: `state` (`idle` | `required` | `running` | `succeeded` |
  `failed`), `serving`, `render_version`, `force`, `started_at` / `finished_at`,
  `total`, `revised`, `quarantined`, `quarantined_doc_ids` (first 100),
  `quarantined_total`, `eta_sec`, `backup`, `error`.
- `POST /revision?force=false` → `202` + status; starts the job in the background (the
  service turns not-ready until it finishes). `force=true` re-renders **every** complete
  doc, quarantined ones included. `409 REVISION_RUNNING` while a job runs.

Per doc, tiles and layout (`tile_count`, `height`) are swapped in one transaction
at the new `render_version`; `doc_id` and **metadata are never touched**. A doc that
fails twice is **quarantined** (its tiles answer `410 QUARANTINED`) instead of holding
the service back; re-ingesting its bytes, or the next revision at another
`render_version`, retries it. A render-worker crash or an unavailable Chromium aborts
the job (`state=failed`, still not serving). Before the first write the DB is copied to
`<TILER_DB_PATH>.bak-<previous render_version>` — the rollback point. The job is resumable: a restart
picks up the docs still at another `render_version` (a forced job is not resumed).

### `GET /doc/{doc_id}` — download the original

Returns the stored blob with its `Content-Type` and `Content-Disposition: attachment`:
the document as it was uploaded or, of a URL or an MHTML upload, the PDF its page was
printed to. HTTP `Range` is supported (`416` if not satisfiable).

`?mhtml=true` returns an MHTML upload itself when the store kept it
(`TILER_KEEP_MHTML=true` at its ingest), and `404 MHTML_NOT_KEPT` when it did not. For a
document of another type the parameter means nothing.

### `DELETE /doc/{doc_id}` — delete (flag-guarded)

Cascade-deletes rows and unlinks the document's files. Disabled by default:
`405` unless `TILER_ALLOW_DELETE=true`.

---

## Metadata

Metadata is a mutable JSON object over immutable content — it never affects `doc_id`.
Only keys **declared in the schema** are searchable; see [CONFIG.md](CONFIG.md).

- `GET /doc/{doc_id}/metadata` → the JSON object (or `{}`).
- `PUT /doc/{doc_id}/metadata` → replace the whole object (validated).
- `PATCH /doc/{doc_id}/metadata` → shallow merge; incoming keys overwrite, a `null`
  value deletes a key (validated).

Writes update `docs.metadata`; the expression indexes update automatically — no manual
reindex.

### `POST /docs/search` — search and listing (one endpoint)

Body: `{filters?, limit, cursor}`.

- Filters are `{key, op, value}`, AND-combined. `op ∈ {eq, ne, gt, gte, lt, lte}`;
  `gt/gte/lt/lte` require a `number` field.
- **Every filter key must be declared** (i.e. indexed). An undeclared key → `400`
  naming it. There is no fallback scan.
- **No filters / omitted** → list all documents, newest first.
- Cursor pagination on `(created_at, doc_id)`; response `{items: DocSummary[],
  next_cursor}`. Each `DocSummary` carries `complete` (bool — `false` while the doc's
  first ingest is still in flight), `quarantined` (bool — a revision could not
  re-render it) and `render_version` alongside the usual fields.

```bash
curl -s -X POST localhost:8080/docs/search -H 'content-type: application/json' \
     -d '{"filters":[{"key":"year","op":"gte","value":2020}],"limit":20}' | jq
```

---

## Operational

| Endpoint | Purpose |
|---|---|
| `GET /schema/metadata` | The operator-declared metadata schema (which keys are searchable). |
| `GET /info` | Effective geometry, `render_version`, `volume_id`, pixel tier, revision status (`revision.serving`), policies, pool + cache stats, doc count. |
| `GET /healthz` | Liveness — touches nothing, stays fast under load; the container `HEALTHCHECK`. |
| `GET /readyz` | Readiness — checks DB, blob dir, the render pool and the revision gate; `503` when not ready (`checks.revision`, `checks.quarantined`). `checks.browser` tells whether Chromium is up; without it the tiler stays ready — it serves every stored document — and only the ingest of a URL or an MHTML upload fails (`502 BROWSER_UNAVAILABLE`). |
| `GET /revision` | Revision status (see above). |
| `GET /metrics` | Prometheus metrics (see [METRICS.md](METRICS.md)). |

---

## Error codes

Uniform JSON error envelope (the `Error` schema in `openapi.yaml`).

| Code | When |
|---|---|
| `400` | Unknown `doc_type`, `tile_num` out of range; in a search: an undeclared filter key (`UNDECLARED_FILTER_KEY`), a numeric op on a text field (`INVALID_FILTER_OP`), a value that does not fit the field's type (`INVALID_FILTER_VALUE`), a bad cursor (`INVALID_CURSOR`). |
| `401` | Missing or wrong `TILER_API_KEY` (`UNAUTHORIZED`). |
| `403` | SSRF policy block. |
| `404` | Unknown `doc_id`; a tile, the tile stream or `GET /doc/{id}` of a doc whose ingest has not committed (`DOC_INCOMPLETE`); `GET /doc/{id}?mhtml=true` of an MHTML upload the store did not keep (`MHTML_NOT_KEPT`). |
| `405` | `DELETE` with `TILER_ALLOW_DELETE=false`. |
| `409` | `image_hash` mismatch on regeneration (`RENDER_MISMATCH`); `POST /revision` while one runs (`REVISION_RUNNING`); an ingest of, or `DELETE` on, a doc another request is ingesting (`INGEST_IN_PROGRESS`). |
| `410` | A tile or the tile stream of a quarantined doc (`QUARANTINED`). |
| `413` | Upload exceeds `TILER_MAX_DOC_BYTES`. |
| `415` | Content-type mismatch. |
| `416` | `Range` not satisfiable (`GET /doc`). |
| `422` | Corrupt document (`DECODE_FAILED`), a document that needs more than `TILER_RENDER_WORKER_MEMORY` to render (`RENDER_TOO_LARGE`) or crashes the render worker (`RENDER_CRASHED`), invalid metadata JSON (including integers beyond 64 bits), schema violation, request validation. |
| `502` | Upstream fetch/render failure; `WORKER_CRASH` when the render workers cannot start. |
| `503` | Data routes while a revision is pending or running (`NOT_READY`, with `Retry-After`). |
| `504` | Render timeout (`RENDER_TIMEOUT`: Chromium's `TILER_NAV_TIMEOUT_MS`, or a render task past `TILER_RENDER_TIMEOUT_SEC`). |

**Startup** is separate: a geometry mismatch makes the process exit
non-zero before serving anything (see [ARCHITECTURE.md](ARCHITECTURE.md) and
[SECURITY.md](SECURITY.md)); a `render_version` change keeps it up but not serving until
the revision is done. All 5xx from rendering are caught so one bad document never
crashes a worker or the event loop.
