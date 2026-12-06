# Deployment

virag is a small stateless gateway; the interesting part of deploying it is the
**backends it needs**: doc-tiler, Qdrant, Valkey, a retriever server, an upstream VLM,
and optionally a reranker server. Deployment is split into independent Compose stacks
under [`deploy/`](../deploy/): [`service/`](../deploy/service/) (virag, doc-tiler,
Qdrant, Valkey), [`retriever/`](../deploy/retriever/) (the vLLM retriever server) and
[`reranker/`](../deploy/reranker/) (the optional vLLM reranker server). The VLM is
external (you point `VLM_BASE_URL` at it).

---

## Quickstart (Compose)

```bash
# 1. retriever server (GPU)
cd deploy/retriever
cp .env.example .env                                   # image, port, model/adapter paths
cp serve_retriever.example.sh serve_retriever.sh     # tune for your hardware
docker compose up -d

# 2. virag + tiler + Qdrant + Valkey
cd ../service
# each of the three begins with what to set; what is under ADVANCED works as it stands
cp .env.example .env                                  # volume paths, virag's port
cp virag.env.example virag.env                        # keys, VLM_*, RETRIEVER_*, QDRANT_VECTOR_SIZE, …
cp tiler.env.example tiler.env                        # TILER_API_KEY, geometry, pools
cp configs/valkey.example.conf configs/valkey.conf    # requirepass
cp configs/qdrant.example.yaml configs/qdrant.yaml    # service.api_key
# replace every `dummy` with its own `openssl rand -hex 32` (see "Secrets" below)
docker compose up --build
curl -s localhost:48000/ready | jq
curl -s localhost:48000/v1/models -H "Authorization: Bearer $VIRAG_API_KEY" | jq
```

The `service/` stack (`deploy/service/docker-compose.yaml`) is four services on one bridge
network. The retriever server (`retriever-vllm-virag`, GPU, runs `serve_retriever.sh`) is a
separate stack in `deploy/retriever/` that virag reaches over `RETRIEVER_BASE_URL`:

| Service | Role | Notes |
|---|---|---|
| `virag` | the gateway | built from this repo; waits for its backends to be healthy. |
| `tiler-virag` | doc-tiler | built from `../../doc-tiler`; mounts `tiler_metadata_schema.yaml` (see below). |
| `qdrant-virag` | Qdrant | vector store. |
| `valkey-virag` | Valkey 9 | coordination of virag processes (documents being enrolled, the revision job, the reconcile lead); AOF on, no port published. |

### Connecting virag to the retriever stack

The two stacks do not share a Docker network. virag reaches the retriever server through
the host: set `RETRIEVER_BASE_URL=http://host.docker.internal:<RETRIEVER_DEPLOY_PORT>/v1`
(`48004` in the example). On Linux `host.docker.internal` is not defined by default, so the
`virag` service declares `extra_hosts: ["host.docker.internal:host-gateway"]` in
`deploy/service/docker-compose.yaml`. If the retriever server runs on another machine, point
`RETRIEVER_BASE_URL` at its address instead.

In `deploy/service/virag.env` also set `RETRIEVER_MODEL_NAME` to `SERVED_MODEL_NAME` in
`serve_retriever.sh` and `RETRIEVER_API_KEY` to `RETRIEVER_DEPLOY_API_KEY` in
`deploy/retriever/.env`; virag checks at startup that the server advertises that model and
refuses to boot otherwise.

### Connecting virag to the reranker stack (optional)

The same way, through the host: `RERANKER_BASE_URL=http://host.docker.internal:<RERANKER_DEPLOY_PORT>`
— the server **root**, without `/v1` (virag calls `/score` and `/v1/models` under it).
Set `RERANKER_MODEL_NAME` to `SERVED_MODEL_NAME` in `serve_reranker.sh` and
`RERANKER_API_KEY` to `RERANKER_DEPLOY_API_KEY` in `deploy/reranker/.env`. Leave
`RERANKER_BASE_URL` empty to run without one. The reranker is never a startup
dependency: one that is down or misconfigured is logged at startup, and every chat
falls back to the retriever's order until it answers.

vLLM's `--api-key` guards `/v1/*` only — `/score` and `/rerank` answer without the key.
Keep the reranker's port reachable from virag alone (`RERANKER_DEPLOY_HOST=127.0.0.1`,
or a firewall), not on a public interface.

`virag` `depends_on` the tiler, Qdrant and Valkey only; the retriever server is outside the stack,
so virag has `restart: unless-stopped` and retries until its dependency checks (including
the retriever endpoint) pass — this also covers the long vLLM model load.

## Configuration

Each container reads only its own file; all of them live in `deploy/service/` and are
copied from a tracked `.example` (the copies are git-ignored):

| File | Read by | Holds |
|---|---|---|
| `.env` | Compose only | `*_DEPLOY_*`: images, container names, published hosts/ports, volume paths. No container sees it. |
| `virag.env` | virag | `VIRAG_*`, `QDRANT_*`, `VALKEY_*`, `RETRIEVER_*`, `RERANKER_*`, `TILER_*` (how virag reaches the tiler), `VLM_*` — see [CONFIG.md](CONFIG.md). Required: `QDRANT_VECTOR_SIZE`, `VLM_BASE_URL`, `VLM_MODEL_NAME`, `VALKEY_URL`. |
| `tiler.env` | doc-tiler | the tiler's own `TILER_*` (key, geometry, pixel tier, pools) — see doc-tiler's CONFIG.md. |
| `configs/valkey.conf` | Valkey | `requirepass`, AOF. |
| `configs/qdrant.yaml` | Qdrant | `service.api_key`, merged over the image's defaults. |

`TILER_*` means two things, and the split keeps them apart: in `virag.env` it is the
client side (`TILER_BASE_URL`, timeouts, `TILER_API_KEY` to present), in `tiler.env` the
server side.

The retriever and reranker stacks keep their own `.env` (`deploy/retriever/.env`,
`deploy/reranker/.env`), with the server's bearer key `RETRIEVER_DEPLOY_API_KEY` /
`RERANKER_DEPLOY_API_KEY` (passed in as `VLLM_API_KEY`; the healthcheck sends it too).
vLLM serving parameters are *not* in `.env`: they are written out, with a comment per
parameter, in `serve_retriever.sh` / `serve_reranker.sh` (copied from the tracked
`.example.sh`, git-ignored). Keep `SERVED_MODEL_NAME` there in sync with virag's
`RETRIEVER_MODEL_NAME` / `RERANKER_MODEL_NAME`. The scripts print the full `vllm serve`
command at start with the key masked.

### Secrets

Every `dummy` in the examples is a secret to replace (`openssl rand -hex 32`). A secret
shared by two services is written in both places:

| Secret | In the service | In `virag.env` |
|---|---|---|
| virag's user key | — | `VIRAG_API_KEY` (clients use it; OWUI's `VIRAG_API_KEY` valve) |
| virag's admin key | — | `VIRAG_ADMIN_API_KEY` (`misc/enroll_dir.py --api-key`) |
| tiler key | `TILER_API_KEY` in `tiler.env` | `TILER_API_KEY` |
| Qdrant key | `service.api_key` in `configs/qdrant.yaml` | `QDRANT_API_KEY` |
| Valkey password | `requirepass` in `configs/valkey.conf` | `VALKEY_URL=redis://:<password>@valkey-virag:6379/0` |
| retriever key | `RETRIEVER_DEPLOY_API_KEY` in `deploy/retriever/.env` | `RETRIEVER_API_KEY` |
| reranker key | `RERANKER_DEPLOY_API_KEY` in `deploy/reranker/.env` | `RERANKER_API_KEY` |

A copy that does not match stops virag at startup with a message naming the key. See
[SECURITY.md](SECURITY.md).

### Ports

Published by default (`.env`): virag `48000` on `0.0.0.0` — it guards itself with its keys,
and other containers on the host (e.g. Open WebUI) reach it via `host.docker.internal`,
which is not loopback; the tiler `48001` and Qdrant `48002` (REST, dashboard) / `48003`
(gRPC) on `127.0.0.1`, for tools on the host, each behind its own key. Valkey publishes no
port. The retriever and reranker stacks default to `48004` and `48005`. Put TLS (a reverse
proxy) in front of virag wherever its port is reachable beyond a trusted network.

## Tiler metadata schema

virag keeps nothing of its own in the tiler's metadata: a document's metadata there is
what its upload came with, the `name` above all. The Compose file mounts
`deploy/service/tiler_metadata_schema.yaml` into the tiler at
`/config/metadata_schema.yaml`; it declares `name` (text), so that documents can be
searched by name in the tiler's own API.

## Image

Single-stage `Dockerfile` on `python:3.14-slim`:

- Dependencies extracted from `pyproject.toml` with stdlib `tomllib`, so the pip layer
  caches on `pyproject.toml` alone. `pyproject.toml` pins every package the image holds
  at an exact version — virag's own dependencies and the ones those bring along — and
  the build fails if anything is installed that it does not name: two builds of one
  commit are the same image, whatever was released in between. (It is not caution for
  its own sake: a release of `opentelemetry-api`, which only FastAPI uses, made FastAPI
  fail every request the day it came out.) To move a version, change it there, build,
  and run the tests and the load stand; a package the new version brings along is named
  by the failed build.
- Runs as an unprivileged user (uid/gid **10001**); nothing runs as root.
- Listens on `:8080` (`uvicorn --host 0.0.0.0 --port 8080 --workers 1
  --timeout-graceful-shutdown 20`); the Compose port mapping exposes it on
  `VIRAG_DEPLOY_PORT`. The graceful timeout stays under the service's
  `stop_grace_period: 30s`, so `docker stop` always reaches the shutdown that hands back
  the revision job and the reconcile lead — instead of a SIGKILL leaving them to run
  out.
- `HEALTHCHECK` curls `/health` — not `/ready`, which answers `503` for as long as a
  backend is away: a container is not to be restarted for that.

```bash
docker build -t virag:2.0.0 .
```

## Overload

A process answers at most `VIRAG_MAX_CONCURRENT_CHATS` chats and serves at most
`VIRAG_MAX_CONCURRENT_ENROLLS` enrolls at once; one more gets `503 OVERLOADED` with
`Retry-After: 1` within milliseconds, before its body is read. So under more traffic than
the backends can serve, latency and memory stay where the ceilings put them and the excess
is told to come back — instead of everything waiting in memory until the descriptors run
out. `virag_shed_total{kind}` counts what was turned away, `virag_inflight_requests` what
is being served: a `shed` that keeps growing means more replicas (or a faster VLM), not a
higher ceiling. Put the ceilings where the VLM is still answering in a time you accept.

## Scaling

virag is stateless — everything it shares lives in the backends: the collections in
Qdrant, the coordination in Valkey (ARCHITECTURE.md §10). Processes are interchangeable,
so scale either way, or both:

- **uvicorn workers** (`--workers N`) — N processes on one port, the kernel spreading
  connections among them; the uvicorn parent replaces a worker that dies.
- **replicas** — more containers behind one endpoint. Compose cannot publish one host
  port for several replicas, so put a balancer (nginx, traefik) in front; in Kubernetes a
  `Service` does it.

Any process takes any request: a `POST /revision` runs where it lands, `GET /revision`
answers the same everywhere, one process at a time leads reconcile. The per-process
caps (`*_MAX_CONCURRENCY`) multiply with the process count — size them accordingly.

## Health & observability

- **`GET /health`** — liveness; always `200`, touches nothing. The container
  `HEALTHCHECK` and the right liveness probe.
- **`GET /ready`** — readiness, asked of the backends: each gets the cheapest call that
  proves it is there and takes this process's requests (the alias in Qdrant, the
  tiler's `/readyz`, `/models` of the retriever, the VLM and the reranker, a PING to
  Valkey), with 2 s to answer. `200` while Qdrant, the tiler, the retriever and the VLM
  answer — what a chat with RAG needs — `503` otherwise; the body names every backend's
  state either way, and what exactly a backend said is logged once per change
  (`ready: tiler is away (…)` / `ready: tiler answers again`). Valkey and the reranker
  are told and do not decide: without Valkey chats are still answered, the reranker is
  optional. Neither does a collection built by another retriever (`collection`):
  `POST /revision` has to reach this very process. However many probes come, the
  backends are asked at most once in 5 s. The right signal for a readiness probe /
  load-balancer gate — bearing in mind that the backends are shared: when one is away,
  every virag process says so at once.
- **`GET /metrics`** — Prometheus metrics, open like the probes (no key; it tells
  rates and timings, never a document or a key). One exposition per process: scrape
  every replica. What is there:

  | Metric | What it tells |
  |---|---|
  | `virag_requests_total{route,status}`, `virag_request_seconds{route}`, `virag_inflight_requests{route}` | Requests by declared route (a path that is no route is `unmatched`), timed to the end of the response — a stream to its last chunk. |
  | `virag_shed_total{kind}` | Chats and enrolls turned away at once (`503 OVERLOADED`) because the process served as many as it may. |
  | `virag_rag_stage_seconds{stage}` | A RAG query by stage: `embed`, `search`, `tiles`, `rerank`, `names`. |
  | `virag_rag_tiles_total{outcome}` | Tiles found for queries: `injected`, `refused` (by the tiler), `unverified` (no hash), `mismatch` (hash differs), `dropped` (by the reranker). |
  | `virag_rag_rerank_fallbacks_total{reason}` | Queries answered in the retriever's order: `outage` or `refusal` of the reranker, or `resting` — it was not called, being given a rest after its failures. |
  | `virag_vlm_first_chunk_seconds` | Streamed chat: from the call to the VLM to its first chunk. |
  | `virag_upstream_requests_total{upstream,outcome}`, `virag_upstream_seconds{upstream}`, `virag_upstream_retries_total{upstream}`, `virag_upstream_inflight{upstream}` | Calls to `tiler`, `retriever`, `reranker`, `vlm`: `ok`, `client_error`, `server_error`, `timeout`, `unreachable`, `aborted` (given up from virag's side: the caller left, or the body being relayed ended in an error). |
  | `virag_upstream_waiting{upstream}`, `virag_upstream_wait_seconds{upstream}` | Calls queued for a concurrency slot (`*_MAX_CONCURRENCY`) and how long they waited. |
  | `virag_upstream_resting{upstream}` | `1` while an upstream that kept failing is given a rest and not called — the reranker only; chats go on without it. Worth an alert when it stays `1`. |
  | `virag_backend_seconds{backend,op}`, `virag_backend_unavailable_total{backend,op}` | Qdrant and Valkey operations. |
  | `virag_lock_renew_failures_total` | Rounds in which the process could not renew what it holds: Valkey does not answer. Three in a row stop the work under them. |
  | `virag_locks_lost_total` | Times work of the process — an enroll, a reconcile batch, a revision job — was stopped because its lock could not be kept: Valkey was away, or the process stalled, for too long (`VIRAG_LOCK_TTL_SEC`). Worth an alert. |
  | `virag_enrolls_total{result}`, `virag_enroll_points_total`, `virag_enroll_seconds` | Enrolls: `enrolled`, `refused`, `in_progress`, `failed`. |
  | `virag_reconcile_leader`, `virag_reconcile_seconds`, `virag_reconcile_docs_total{action}` | Reconcile: who leads, how long a pass takes, docs `deleted` (the tiler no longer serves them), `indexed` (from scratch, from the stored tiles), `busy` (left to the enroll holding them), `failed`. |
  | `virag_revision_running{kind}`, `virag_revision_jobs_total{kind,state}`, `virag_revision_docs_total{result}` | Revision and rollback jobs of this process. |
  | `process_*`, `python_gc_*` | Memory, CPU and file descriptors of the process. |
- **Logs** — structured lines to stdout at `LOG_LEVEL` (default `INFO`):
  `<time> <level> <logger> [<request id>]: <message>`. The id is the request's
  `X-Request-ID` (`-` outside any request; `upkeep-…` for a periodic upkeep pass and
  whatever it starts; a revision job keeps the id of the request that started it), and
  the tiler writes the same id for the calls virag makes to it. One `virag.access` line
  per request says how it ended — `POST /enroll 200 0.412s`; probes and scrapes are
  `DEBUG`. uvicorn's own access log is off: it cannot name the request. Notable lines: the
  `ready: …` summary at startup (all backends + `render_version`), `locks: this process is <token>
  (<host>/<pid>)` naming the process in Valkey, `locks: cannot renew` (warning) while Valkey does not
  answer, `<key>: no longer this process's` (error) when a lock was found gone — the process stalled past
  `VIRAG_LOCK_TTL_SEC`, or the key was removed — and the work under it stopped, `reranker: off` (warning) when none is configured, per-request `rag
  query` / `rag retrieved` / `rag reranked` / `rag injected` counts, `rag rerank failed`
  (a warning for an outage, an error for a refusal) when a chat fell back to the
  retriever's order, `reranker failed 5 calls in a row: it is not called for the next
  30 s` / `reranker answers again` (warnings) around the rest a failing reranker is
  given, `integrity:` warnings when a tile's
  hash doesn't match its Qdrant payload, and `reconcile:` lines when a pass deletes
  the points of docs the tiler no longer serves, indexes docs the search did not hold
  whole, or touches nothing because the collection's binding does not hold.

## Startup ordering & the retriever model

The vLLM retriever server can take minutes to load a model; the tiler build (Chromium)
can be slow too. Because `virag` retries until its fatal dependency checks pass, bring
the stack up together and let it settle — virag answers at all only once its startup
checks have passed (every backend answers, the tiler↔Qdrant binding holds); from then on
`/ready` says whether the backends still answer. For the tiler's
own build (pinned Chromium layer, geometry guard) see
[`../../doc-tiler/docs/DEPLOYMENT.md`](../../doc-tiler/docs/DEPLOYMENT.md).

## Upgrading the tiler's renderer

A new Chromium / Pillow / PyMuPDF pin, DPI, JPEG quality or PDF slicing changes the
tiler's `render_version`. Stop virag, redeploy the tiler, then start virag:

1. The tiler restarts not serving and re-renders its docs. virag cannot start against
   it meanwhile — the tiler is as essential as the VLM; with `restart: unless-stopped`
   it keeps retrying until the tiler is ready.
2. virag starts, sees the collection was embedded from the old `render_version` and logs
   it. Chat answers `409 RENDER_VERSION_MISMATCH` until the collection is rebuilt:
   `POST /revision` (or set `VIRAG_REVISION_ON_RENDER_MISMATCH=true` to start it at
   startup). Follow it with `GET /revision`.
3. The swap stamps the new `render_version` on the collection; chat serves again.

A virag left running across the tiler's redeploy behaves the same: chat answers
`RENDER_VERSION_MISMATCH` once the tiler serves the new render, until `POST /revision`.
The downtime is the tiler's re-render plus virag's re-embed. A rollback to the
pre-upgrade collection is only accepted once the tiler is rolled back too
(`render_version` must match).

## Changing the retriever model

The collection remembers the retriever that embedded it by its signature — the vectors
it gives for a fixed page and a fixed question — not by its name (see
[CONFIG.md](CONFIG.md), `RETRIEVER_SIGNATURE_THRESHOLD`):

1. Point `RETRIEVER_*` at the new model and restart **every** virag process. Each starts
   and logs that the collection was built by another retriever; `/enroll` and a chat
   with RAG answer `409 RETRIEVER_MISMATCH`, a chat without RAG goes on.
2. `POST /revision` on any of them: the whole corpus is embedded by the new model into a
   fresh collection, which carries the new signature. Follow it with `GET /revision`.
3. After the swap every process goes on by itself, on its next request.

The downtime, for RAG and enrolls only, is the re-embed. A process left running with
the old configuration would go on searching the new collection with the old model's
vectors — it checks the signature when it starts — so none may be left. A rollback is
accepted only with the retriever the previous collection was built by.
