# Configuration

Every runtime knob is an environment variable prefixed **`TILER_`** (so it never
collides with unrelated env in a shared container). Non-config system vars the image
sets — `TZ`, `LANG`, `HOME`, `PLAYWRIGHT_BROWSERS_PATH`, the `APP_UID`/`APP_GID`
identity constants — are not part of this namespace.

A ready-to-edit template lives at [`deploy/.env.example`](../deploy/.env.example): it
begins with what a deployment sets — the key, the tile geometry, the pools sized for the
host — and keeps the rest, at its defaults, under `ADVANCED`.

---

## Geometry tier — fixed for the life of the volume

These four define the tiling geometry. A DB/volume is permanently bound to the geometry
it was created with; booting an existing volume with different values is a **fatal
startup error** (see [ARCHITECTURE.md](ARCHITECTURE.md), "Geometry guard"). To change
them, deploy against a fresh volume and re-ingest.

| Variable | Default | Meaning |
|---|---|---|
| `TILER_TILE_WIDTH` | `875` | Target width (px). Matches the Qwen3-VL embedder. |
| `TILER_TILE_HEIGHT` | `1024` | Max strip height (px). |
| `TILER_TILE_OVERLAP` | `0` | Overlap between strips. `STEP = HEIGHT − OVERLAP`; `0 ≤ OVERLAP < HEIGHT`. |
| `TILER_MIN_TILE_HEIGHT` | `28` | Drop final strips shorter than this. |
| `TILER_PDF_SLICE_ENABLE` | `false` | Slice each PDF page into strips (within page bounds) instead of one tile per page. Off = one tile per page. On (or changing the sizes below) alters `render_version` → corpus re-renders. |
| `TILER_PDF_TILE_HEIGHT` | `1024` | Strip height (px) for PDF slicing; used only when slicing is on. `0 < HEIGHT`. |
| `TILER_PDF_TILE_OVERLAP` | `0` | Overlap between PDF strips; `0 ≤ OVERLAP < TILER_PDF_TILE_HEIGHT`. |

## Pixel tier — folded into `render_version`

`render_version` is bound to the volume like geometry, but a change is not fatal: the
stored docs are re-rendered by a revision before the service serves again (see
[Revision](#revision) below and [API.md](API.md)).

| Variable | Default | Meaning |
|---|---|---|
| `TILER_JPEG_QUALITY` | `85` | Output JPEG quality. |
| `TILER_PDF_DPI` | `200` | PDF rasterization DPI. |
| `TILER_CHROMIUM_REVISION` | Playwright's pin | Exact Chromium build; read from Playwright's `browsers.json` without launching. |

(JPEG subsampling 4:2:0, progressive off, `LANCZOS` resize and the PDF supersampling cap
(4 tile widths) are pinned in code; Pillow and PyMuPDF versions are also folded into
`render_version`.)

## Rendering & capture

| Variable | Default | Meaning |
|---|---|---|
| `TILER_SAFE_FULLPAGE_PX` | `30000` | Above this page height, capture strip-by-strip via clip. |
| `TILER_NAV_TIMEOUT_MS` | `30000` | Chromium nav/render timeout. |
| `TILER_WAIT_NETWORK_IDLE` | `true` | Wait for network-idle before capture. |
| `TILER_SCROLL_LIMIT_PX` | `60000` | Before a web page is printed it is walked top to bottom, a screen at a time, so that what loads on scroll is there. This is how far down the walk goes: a feed that grows as it is scrolled has no bottom. The page is printed whole whatever its height; what would load on scroll below the limit stays unloaded. |
| `TILER_SCROLL_PAUSE_MS` | `300` | What each screen of that walk is given to ask for what it shows; the pictures asked for are then waited for until they have loaded (`TILER_NAV_TIMEOUT_MS` at most). A page whose loader waits longer than this after a scroll before it asks is printed without those pictures — the tiler logs a WARNING with how many did not load; raise it for such pages, at the price of this much per screen. |
| `TILER_BROWSER_ENABLED` | `true` | Launch the Chromium pool. `false` disables the ingest of URLs and MHTML uploads (PDF/IMG-only or test runs); the tiles of stored web pages are served all the same. |

## Concurrency & caching

| Variable | Default | Meaning |
|---|---|---|
| `TILER_N_BROWSERS` | `min(cpu, 4)` | Max concurrent Chromium renders (semaphore). |
| `TILER_N_RENDER_WORKERS` | `min(cpu, 8)` | Process-pool size (PDF raster / PIL / hashing). Each worker is a process — ~130 MB idle, up to `TILER_RENDER_WORKER_MEMORY` at work — so the default stops at 8: one per CPU of a large host is tens of gigabytes held idle. Raise it for a host that renders a lot at once. |
| `TILER_N_BULK_RENDER_WORKERS` | `render_workers // 2` | Process-pool tasks ingest may hold at once, so an interactive tile request always finds a free worker (min 1). |
| `TILER_N_BULK_BROWSERS` | `browsers // 2` | Chromium renders ingest (URL capture, MHTML) may hold at once (min 1). |
| `TILER_RECYCLE_AFTER` | `500` | Recycle a Chromium process after N renders. |
| `TILER_RENDER_CACHE_SIZE` | `64` | LRU capacity of the tile cache (`GET /doc/{id}/tiles/{n}`). |

## Limits & policy

| Variable | Default | Meaning |
|---|---|---|
| `TILER_MAX_DOC_BYTES` | `67108864` | Reject larger uploads (`413`). |
| `TILER_RENDER_WORKER_MEMORY` | `2147483648` | Address space one render worker may take (bytes). A document that needs more fails alone with `422 RENDER_TOO_LARGE`; `0` = no cap (logged as a warning). Size the container's memory limit from it — see [DEPLOYMENT.md](DEPLOYMENT.md#memory). |
| `TILER_RENDER_TIMEOUT_SEC` | `120` | Execution time one render task may take (a batch of up to 16 tiles, or laying a document out); queueing does not count. Past it the task's worker is killed and replaced, and the document fails with `504 RENDER_TIMEOUT`. |
| `TILER_ALLOW_DELETE` | `false` | If `false`, `DELETE /doc/{id}` → `405`. |
| `TILER_URL_FETCH_ENABLED` | `true` | Allow `URL` input type. |
| `TILER_URL_ALLOW_PRIVATE` | `false` | If `false`, SSRF-block private targets (see [SECURITY.md](SECURITY.md)). |

An `image_hash` mismatch on a tile request (`verify=true`) always answers `409`: every served doc
was rendered by the current `render_version`, so a mismatch is non-determinism, not
drift. (`TILER_RENDER_MISMATCH_POLICY` is gone; a leftover value is ignored.)

## Revision

At startup, complete docs rendered by another `render_version` are re-rendered before
the service serves; meanwhile data routes answer `503 NOT_READY`. See
[ARCHITECTURE.md](ARCHITECTURE.md) ("Revision") and [API.md](API.md).

| Variable | Default | Meaning |
|---|---|---|
| `TILER_REVISION_ON_RENDER_MISMATCH` | `true` | Start the revision on its own at startup. `false` → stay not-ready (`state=required`) until `POST /revision`, e.g. to pick the moment. |
| `TILER_REVISION_CONCURRENCY` | `4` | Docs re-rendered at once. Each holds its blob and rendered tiles in memory; a doc's pages already fan out over the whole render pool. |

## State (inside the container / named volume)

| Variable | Default | Meaning |
|---|---|---|
| `TILER_DB_PATH` | `/data/meta.sqlite` | SQLite file. |
| `TILER_BLOB_DIR` | `/data/blobs` | Content-addressed blob root. |
| `TILER_TMP_DIR` | `<TILER_BLOB_DIR>/../tmp` | Scratch dir for MHTML archive temp files. |
| `TILER_KEEP_MHTML` | `false` | An MHTML upload is printed to PDF and rendered from that. `true` keeps the upload itself in the store next to the PDF (`GET /doc/{doc_id}?mhtml=true`); it applies to what is ingested from then on. |
| `TILER_METADATA_SCHEMA_PATH` | `/config/metadata_schema.yaml` | Declared indexed-metadata schema (below). |
| `TILER_LOG_LEVEL` | `INFO` | Logging level. Lines are `<time> <level> <logger> [<request id>]: <message>`; one `tiler.access` line per request (`GET /doc/…/tiles/0 200 0.012s`), probes and scrapes at `DEBUG`. |

## API key

| Variable | Default | Meaning |
|---|---|---|
| `TILER_API_KEY` | `""` | Bearer key every route requires but `/healthz`, `/readyz` and `/metrics`. Empty = open (startup `WARNING`). See [SECURITY.md](SECURITY.md). |

---

## Metadata schema file

`TILER_METADATA_SCHEMA_PATH` points at a mounted YAML file declaring which metadata
keys are **searchable**. Only declared keys get an expression index; any other key you
send is still stored verbatim in `docs.metadata`, just not searchable. The schema is
loaded and validated at startup and exposed read-only via `GET /schema/metadata`.

```yaml
# metadata_schema.yaml
version: 1
fields:
  - key: project        # dotted JSON path into the metadata object
    type: text          # text | number
    required: false
  - key: source.host    # dotted keys index nested JSON: $.source.host
    type: text
  - key: year
    type: number
```

- `key` must be a dotted plain identifier (it is interpolated into the SQL/JSON path).
- `type`: `text` (strings; numbers coerced with `str()`) or `number` (int/float and
  numeric strings). Booleans, objects and arrays are rejected on write (`422`).
- `required: true` → the key must be present and non-`null` on every write, else `422`.
- **Adding a field later** = add it here and restart; SQLite backfills the index over
  existing rows automatically. Removing a field drops its stale index at startup. No
  admin/reindex endpoint exists or is needed.

See [ARCHITECTURE.md](ARCHITECTURE.md) ("Metadata: declared schema + expression
indexes") for how the indexes and the query planner interact, including the `pysqlite3`
/ STAT4 requirement for selective numeric ranges.
