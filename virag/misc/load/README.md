# Load stand

A run of virag under load, with everything it needs and nothing it could hurt: two virag
replicas, the tiler, Qdrant, Valkey and **stub** upstreams (`stub.py`: the retriever, the
reranker and the VLM as one process with set capacities and latencies) on a docker
network of their own — no published port, no way out. The runner (`load.py`) joins the
network, loads the stand and writes a report.

```bash
cd misc/load
docker compose build                      # virag-load:local = the virag image + tqdm
docker compose up -d --wait
docker compose run --rm -T runner --docs 200 --duration 120 > report.json
docker compose down -v
```

The stub is a little nastier than a real upstream where that costs nothing: it sends the
closing `data: [DONE]` cut in two chunks.

`VIRAG_IMAGE` / `TILER_IMAGE` choose the images under test (default `virag:2.0.0`,
`tiler:5.0.0`); `EMBED_*`, `SCORE_*`, `VLM_*` set the stub's capacities and latencies
(see `stub.py`). `LOAD_LOG_LEVEL=INFO` makes virag and the tiler log every request.

The run: seed a corpus → load (chats with RAG, half of them streamed; enrolls and
re-enrolls; a revision or a rollback every so often) → wait for the stand to settle →
compare Qdrant with the tiler. `--chat N` is a closed loop of N callers; `--chat-rate R`
is R questions a second whether or not the earlier ones were answered — above what the
stub's VLM can serve that is an overload. `--reenroll-recent N` keeps the re-enrolls to
the N newest documents, the ones a revision in flight is still to index into its build:
its passes and the re-enrolls then meet on the same documents.

The report (`python load.py --help` for every knob) ends with a `verdict`:

| Criterion | Met when |
|---|---|
| `answers` | no 5xx but a 503 that carries `Retry-After` (above the replicas' ceilings that is `503 OVERLOADED`, at once); no dropped connection |
| `streams` | every streamed answer ends with `[DONE]`, its sources before it |
| `refusals` | a question too long for the retriever (one in `--long-share`) is answered 4xx, never "come back later" |
| `latency` | the p95 of the last third of the run is at most `--latency-growth` × the first third's |
| `memory` | a replica's RSS ends at most `--memory-growth` × what it was after the seed |
| `invariant` | every Qdrant point belongs to a tiler doc; every doc the tiler serves has exactly its tiles as points a search sees (marked completed); no doc is left pending (enroll begun, never finished) or unmarked (taken by the tiler, never by virag) |

Every request carries `X-Request-ID: load-<kind>-<n>`; a failure listed in the report is
found by it in `docker compose logs virag-a virag-b tiler`.

A run can make a stub upstream fail for a part of the load, and the report then shows
what that did to each third of it (`answered_by_third`, `p95_middle_third`):

```bash
# the reranker alive and silent from the 80th second to the 160th
docker compose run --rm -T runner --duration 240 --fault reranker:hangs=1@80-160 > report.json
```

`--fault ROLE:NAME=VALUE@FROM-TO` takes what the stub does: `down` (503), `hangs` (no
answer while it is set), `refuses` (a status, e.g. 401), `error_rate`, `extra_ms`.

## The gate

`./gate.sh [report.json]` is the run a build has to pass: ten minutes of the usual load
(12 chat callers, 2 enroll callers, a revision or a rollback a minute) with everything
that can go away going away in the middle third of it:

| At | What |
|---|---|
| 210 s | replica `a` is killed, and started again 15 s later |
| 260 s | Valkey is frozen for 40 s — longer than a lock lasts, 15 s on this stand: what runs under one is stopped and rolled back |
| 330 s | the tiler is restarted |
| 350–375 s | the reranker is alive and silent |
| 380–390 s | the VLM answers 503 |

The runner goes with `--reroute`: a request whose replica is gone is sent to the other
one, as a balancer in front of them would do it, and `rerouted` in the report says how
many were. The gate is passed when every criterion of the verdict is met (exit code 0);
the faults' own timeline is kept next to the report (`*.faults`), and `KEEP=1` leaves the
stand up for a look at the logs.

By hand, while a run goes on:

```bash
docker compose exec stub curl -s -X POST localhost:8000/_stub/faults -d '{"vlm": {"down": true}}'
docker compose exec stub curl -s -X POST localhost:8000/_stub/faults -d '{"retriever": {"refuses": 401}}'
docker compose exec stub curl -s localhost:8000/_stub/stats
```
