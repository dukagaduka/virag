# Deployment

The Tiler ships as a **single container** with one named volume for state and one
mounted config file for the metadata schema. Everything below is driven from
[`deploy/`](../deploy/): a Compose file and an `.env.example` template.

---

## Quickstart (Compose)

```bash
cd deploy
cp .env.example .env          # set TILER_API_KEY and any geometry/pixel overrides
docker compose up --build     # builds the runtime image, starts the service
curl -s localhost:8080/readyz | jq
```

The service listens on **`:8080`** inside the container (`uvicorn --port 8080`), mapped
to the host by the Compose port binding. Interactive API docs: `http://localhost:8080/docs`.

The build needs BuildKit (the `Dockerfile` uses cache mounts), which Docker runs through
the `buildx` plugin — install `docker-buildx-plugin` if `docker build` reports it
missing.

## Image

A two-stage build (`Dockerfile`):

- **`runtime`** (default) — the production image: FastAPI + Playwright's
  `chromium-headless-shell`, deterministic fonts, no test dependencies. The build
  **fails** if Chromium can't actually launch, rather than deferring the failure to the
  first request.
- **`test`** — the same runtime plus the suite and its `dev` dependencies, for
  `docker compose --profile test run --rm tests`. Running the suite on the same image
  (same Chromium, same fonts) is what makes the rendering tests meaningful.

```bash
docker build --target runtime -t tiler:4.0.0 .
docker build --target test    -t tiler-test:4.0.0 .
```

Startup is wrapped in `tini` (PID 1, reaps Chromium's zombie renderers) →
`docker/entrypoint.sh`, which runs writability checks and the `python -m tiler.preflight`
geometry guard **before** `exec`'ing uvicorn, so a misconfigured volume produces
one clear log line instead of a generic ASGI startup failure.

### Layers and what is pinned

The layers run from the most stable to the most volatile, so a rebuild only redoes what
changed:

| Layer | Pinned by | Rebuilt when |
|---|---|---|
| Base image | `BASE_IMAGE` digest in the `Dockerfile` | the digest is bumped |
| System packages (fonts, freetype, Chromium's libraries) | the dated `snapshot.debian.org` archive the base image was built from | the base digest is bumped |
| Playwright + `chromium-headless-shell` | the `playwright==X.Y.Z` pin in `pyproject.toml` | the pin changes |
| Remaining Python dependencies — every package the image holds, the dependencies' own dependencies included | their exact pins in `pyproject.toml`; the build fails if anything is installed that is not pinned there | `pyproject.toml` changes |
| Application | — | the source changes |

- **Chromium is downloaded once per machine and pin** (from the Playwright CDN, with
  retries) and reused from the layer cache afterwards: editing another dependency or the
  code does not touch it. A small build stage cuts the `playwright` line out of
  `pyproject.toml`, and only that line feeds the browser layer, so `pyproject.toml` stays
  the single source of the version.
- The image ships only the lightweight headless shell (what `launch(headless=True)` uses on
  Playwright 1.49+); the ~550 MB full browser is dead weight for a headless-only service.
- **System packages come from a dated Debian snapshot**, not the live mirrors: the same
  base digest gives byte-identical fonts and libraries on any machine at any later date.
  `--build-arg APT_SNAPSHOT=false` installs from the live mirrors instead (not
  reproducible — use only if snapshot.debian.org is unreachable).
- **To ship the image to a machine without CDN access**, push it to a registry, or
  `docker save tiler:4.0.0 | ssh host docker load`.

### Upgrading Chromium, fonts or the base

The pinned layers affect rendered pixels — Pillow and PyMuPDF through `render_version`,
the fonts and system libraries silently. Chromium draws no tile: it prints a web page
once, when the page is ingested, so another Chromium changes how the pages ingested
from then on are printed and calls for no revision. Upgrading what does affect the
tiles is a deliberate act:

1. Bump the `pillow` / `pymupdf` pins in `pyproject.toml` and/or the `BASE_IMAGE` digest.
2. Rebuild and redeploy (restart the container on the same volume).
3. The tiler finds docs rendered by the previous `render_version` and comes up **not
   serving**: data routes answer `503 NOT_READY`, `/healthz` stays `200`. It copies the DB
   to `<TILER_DB_PATH>.bak-<previous render_version>` and re-renders those docs from
   their blobs (with `TILER_REVISION_ON_RENDER_MISMATCH=false`, only once you
   `POST /revision`). Follow it with `GET /revision` (`total`, `revised`, `eta_sec`) or the
   log's `done/total, rate, ETA` line; a restart mid-way resumes. When it is done the
   tiler serves again.
4. The consumer follows: virag sees the new `render_version`, stops serving and rebuilds
   its collection on its own (its `POST /revision`; see virag's DEPLOYMENT.md).

A base-only bump changes pixels without changing `render_version` (fonts and libraries
are not part of it): run `POST /revision?force=true` yourself, then virag's
`POST /revision`.

Docs that cannot be re-rendered are **quarantined** (`GET /revision` lists them;
their tiles answer `410`); re-ingest their bytes to restore them.

**Rollback:** stop the tiler, put the previous image back, restore the DB from the
backup (`cp meta.sqlite.bak-<rv> meta.sqlite`, removing `meta.sqlite-wal` / `-shm`), start
it. Blobs are never touched by a revision. Docs ingested after the upgrade are not in the
backup; re-ingest them.

## State & the named volume

All mutable state lives under `/data` (`TILER_DB_PATH`, `TILER_BLOB_DIR`,
`TILER_TMP_DIR`), backed by one volume. The metadata schema is mounted read-only at
`/config/metadata_schema.yaml`.

**Geometry is immutable per volume.** Booting an existing volume with a different
geometry is a fatal startup error (see [ARCHITECTURE.md](ARCHITECTURE.md)). To change
it, deploy against a fresh volume and re-ingest; the fresh volume gets a new
`volume_id`, so a bound consumer refuses it until it is re-bound.

**Unfinished ingests clean up after themselves.** An upload waits in
`<TILER_BLOB_DIR>/.incoming` while its document renders; an ingest that fails or loses its
client removes its upload and its row at once, and whatever a killed process left is
removed at the next start. Keep `.incoming` on the same file system as the blobs: the
commit is a rename. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Running as a non-root user

Nothing in the container runs as root — blobs are written by uid **10001**.

- The uid/gid `10001` is baked in as a **hard constant** (an `ENV`, not a build `ARG`),
  and the entrypoint refuses to start under any other uid — defeating a `user:` /
  `--user` override, the one lever the image itself can't take away.
- `/data` is pre-created in the image *owned by that user*, so Docker seeds an empty
  named volume with correct ownership and it comes up writable with no privileged
  `chown` at runtime.
- The entrypoint checks writability **as the runtime user** before anything starts and,
  if the volume is root-owned (e.g. a bind mount created earlier by a root container),
  fails with the exact command to fix it.
- Compose sets `no-new-privileges`. Chromium runs with Playwright's sandbox disabled
  (standard for containers) — which is exactly why a non-root uid plus `no-new-privileges`
  matter.

Bind-mounting a host directory instead of a named volume? Pre-create it:

```bash
mkdir -p ./data && sudo chown -R 10001:10001 ./data
```

## Health & scaling

- **Liveness:** `GET /healthz` (touches nothing, stays fast under load). The image
  `HEALTHCHECK` and the Compose healthcheck use it, so an hours-long revision never marks
  the container unhealthy (and an orchestrator never kills it mid-way).
- **Readiness:** `GET /readyz` — checks DB, blob dir, the render pool and the revision
  gate; `503` when not ready. Route traffic on it (load balancer / Kubernetes readiness).
  Chromium is reported there (`checks.browser`) and does not decide it: without Chromium
  every stored document is served, and only the ingest of a URL or an MHTML upload fails.
- Run **one** uvicorn worker per container (`--workers 1`). Concurrency comes from the
  event loop plus the browser/render pools, not from workers — multiple workers would each
  spawn their own Chromium pool and SQLite writer and fight over the volume. **Scale
  horizontally with more containers**, sharing the blob store and DB behind their
  interfaces.

### Memory

Rendering memory is bounded per render worker by `TILER_RENDER_WORKER_MEMORY` (default
2 GiB of address space; an idle worker takes ~130 MB). Give the container at least

```
TILER_N_RENDER_WORKERS × TILER_RENDER_WORKER_MEMORY  +  Chromium  +  ~0.5 GiB
```

where Chromium needs roughly 0.3–0.5 GiB per `TILER_N_BROWSERS`. With that, a heavy
document fails on its own (`422 RENDER_TOO_LARGE`) instead of drawing the kernel's OOM
killer onto the container. The default pool is a worker per CPU, 8 at most; on a
shared host lower `TILER_N_RENDER_WORKERS` rather than the per-worker memory, and raise
it on purpose for a host that renders much at once.
A worker that still dies (a decoder crash) or hangs is replaced on its own, never
taking the service or the other renders down: see `tiler_render_worker_restarts_total`.

See [CONFIG.md](CONFIG.md) for every `TILER_*` variable and [METRICS.md](METRICS.md) for
the Prometheus endpoint.
