#!/usr/bin/env python3
"""A load run against the load stand (docker-compose.yaml next to this file).

Four phases, each with its progress bar:

  seed     enroll `--docs` synthetic documents (PDF and PNG), so the chats have a corpus;
  load     for `--duration` seconds: `--chat` workers ask questions with RAG (half of them
           streamed), `--enroll` workers enroll new documents and re-enroll old ones (with
           `--reenroll-recent N` only the N newest — those a revision is still syncing), and
           every `--revision-every` seconds a revision or a rollback is started — all of it
           spread over the replicas, at once. With `--chat-rate R` the questions arrive R
           a second whether or not the earlier ones were answered, as real callers do:
           above what the stand can serve, that is an overload, and the run then waits
           for what was asked to be answered (`drain_seconds`). With `--fault` a stub
           upstream fails for a part of the load: `--fault reranker:hangs=1@80-160` makes
           the reranker hang from the 80th second to the 160th (`down`, `hangs`,
           `refuses`, `error_rate`, `extra_ms` — what the stub's `/_stub/faults` takes).
           `--reroute` is for a run in which replicas are stopped: a request whose
           replica is gone goes to the next one, as behind a balancer (`gate.sh`);
  settle   wait for the job in flight and for reconcile to finish what the load left;
  verify   read what Qdrant and the tiler hold and compare them.

The report goes to stdout as JSON (the bars and a summary go to stderr), so

    docker compose run --rm -T runner --docs 200 --duration 120 > report.json

What the report judges (`verdict`; `--gate` turns a failed one into exit code 1):

  answers    no 5xx but a 503 that carries Retry-After, no dropped connection;
  streams    every streamed answer ends with [DONE], its sources before it;
  refusals   a question the retriever will not take (one in `--long-share` is too long
             for it) is answered 4xx — the caller's to change — never "come back later";
  latency    the p95 of the last third of the run is not far above the first third's;
  memory     a replica's RSS at the end is not far above what it was after the seed;
  invariant  the collection is what the tiler holds: every point in Qdrant belongs to a
             tiler doc, and every doc the tiler serves has exactly its tiles as points a
             search sees (marked completed) — whatever left one out, a reconcile pass
             during the settle has indexed it.

Every request carries `X-Request-ID: load-<kind>-<n>`: a failure in the report can be
found by it in the logs of virag and of the tiler.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import struct
import sys
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import httpx2
from tqdm import tqdm


USER = {"Authorization": "Bearer load-user-key"}
ADMIN = {"Authorization": "Bearer load-admin-key"}
TILER = {"Authorization": "Bearer load-tiler-key"}
QDRANT = {"api-key": "load-qdrant-key"}

WORDS = (
    "revenue margin forecast audit ledger invoice tariff quota freight customs turbine valve "
    "reactor alloy sensor firmware latency throughput cluster shard tenant policy clause "
    "liability warranty patent license protein enzyme genome isotope glacier monsoon delta"
).split()


class Documents:
    """Synthetic documents: small, valid, and each different from every other."""

    @staticmethod
    def text(index: int, words: int = 8) -> str:
        chosen = random.Random(index).choices(WORDS, k=words)

        return f"Document {index}: " + " ".join(chosen)


    @classmethod
    def pdf(cls, index: int) -> bytes:
        """A PDF of one to three pages of text."""
        pages = [f"{cls.text(index)} (page {n + 1})" for n in range(1 + index % 3)]

        objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
        kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
        objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
        font = 3 + 2 * len(pages)

        for i, line in enumerate(pages):
            stream = f"BT /F1 20 Tf 60 700 Td ({line}) Tj ET"
            objects.append(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
                f"/Resources << /Font << /F1 {font} 0 R >> >> >>"
            )
            objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

        objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

        body, offsets = b"%PDF-1.4\n", []
        for number, obj in enumerate(objects, 1):
            offsets.append(len(body))
            body += f"{number} 0 obj\n{obj}\nendobj\n".encode()

        xref = len(body)
        body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
        body += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
        body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()

        return body


    @staticmethod
    def png(index: int) -> bytes:
        """A PNG of one colour, and a size, that the index alone decides."""
        width, height = 200 + index % 97, 120 + index % 61
        colour = bytes(((index * 37) % 256, (index * 91) % 256, (index * 53) % 256))
        raw = b"".join(b"\x00" + colour * width for _ in range(height))

        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )


    @classmethod
    def form(cls, index: int) -> tuple[dict, dict]:
        """The /enroll form of document `index`: every fifth one is an image."""
        name = json.dumps({"name": f"load doc {index}"})

        if index % 5 == 4:
            return {"doc_type": "IMG", "metadata": name}, {"document": (f"{index}.png", cls.png(index), "image/png")}

        return {"doc_type": "PDF", "metadata": name}, {"document": (f"{index}.pdf", cls.pdf(index), "application/pdf")}


@dataclass(frozen=True)
class Fault:
    """What a stub upstream does wrong for a part of the load: `reranker:hangs=1@80-160`."""

    role: str
    wrong: dict                         # as the stub's /_stub/faults takes it
    begins: float                       # seconds since the load began
    ends: float


    @classmethod
    def parse(cls, text: str) -> Fault:
        try:
            what, when = text.split("@")
            role, setting = what.split(":")
            name, value = setting.split("=")
            begins, ends = (float(second) for second in when.split("-"))

            return cls(role, {name: float(value)}, begins, ends)

        except ValueError:
            raise SystemExit(f"--fault {text!r}: expected ROLE:NAME=VALUE@FROM-TO, e.g. reranker:hangs=1@80-160") from None


@dataclass
class Sample:
    kind: str
    at: float                           # seconds since the load began
    seconds: float
    outcome: str                        # an HTTP status, or the name of what broke the connection
    request_id: str
    detail: str = ""


@dataclass
class Recorder:
    """What every request of the run ended with."""

    samples: list[Sample] = field(default_factory=list)
    anomalies: Counter = field(default_factory=Counter)
    began: float = field(default_factory=time.monotonic)
    numbers: Counter = field(default_factory=Counter)


    @property
    def asked(self) -> int:
        """How many requests the run has made so far."""
        return sum(self.numbers.values())


    def name(self, kind: str) -> str:
        """The next request id of this kind."""
        self.numbers[kind] += 1

        return f"load-{kind}-{self.numbers[kind]}"


    def add(self, kind: str, started: float, outcome: str, request_id: str, detail: str = "") -> None:
        self.samples.append(Sample(kind, started - self.began, time.monotonic() - started, outcome, request_id, detail))


    @staticmethod
    def percentile(values: list[float], share: float) -> float | None:
        if not values:
            return None

        ordered = sorted(values)

        return round(ordered[min(len(ordered) - 1, int(share * len(ordered)))], 3)


    def summary(self, duration: float) -> dict:
        """Per kind: how many, how they ended, how long the answered ones took, and how
        each third of the run went — whether the last was slower than the first, and what
        a fault in the middle did."""
        out = {}

        for kind in sorted({sample.kind for sample in self.samples}):
            mine = [sample for sample in self.samples if sample.kind == kind]
            answered = [sample for sample in mine if sample.outcome.startswith("2")]
            times = [sample.seconds for sample in answered]
            early = [sample.seconds for sample in answered if sample.at < duration / 3]
            middle = [sample.seconds for sample in answered if duration / 3 <= sample.at < 2 * duration / 3]
            late = [sample.seconds for sample in answered if sample.at >= 2 * duration / 3]

            out[kind] = {
                "count": len(mine),
                "outcomes": dict(Counter(sample.outcome for sample in mine).most_common()),
                "per_sec": round(len(mine) / duration, 2) if duration else None,
                "p50": self.percentile(times, 0.50),
                "p95": self.percentile(times, 0.95),
                "p99": self.percentile(times, 0.99),
                "max": round(max(times), 3) if times else None,
                "p95_first_third": self.percentile(early, 0.95),
                "p95_middle_third": self.percentile(middle, 0.95),
                "p95_last_third": self.percentile(late, 0.95),
                "answered_by_third": [len(early), len(middle), len(late)],
            }

        return out


    def failures(self, limit: int = 12) -> list[dict]:
        """The first requests that did not end well, with the id to find them by."""
        bad = [sample for sample in self.samples if not sample.outcome.startswith(("2", "4"))]

        return [
            {"kind": s.kind, "outcome": s.outcome, "request_id": s.request_id, "at": round(s.at, 1), "detail": s.detail[:200]}
            for s in bad[:limit]
        ]


class Stand:
    """The load stand as the runner sees it."""

    def __init__(self, args: argparse.Namespace):

        self.replicas = args.replicas.split(",")
        self.tiler = args.tiler
        self.qdrant = args.qdrant
        self.stub = args.stub
        self.collection = args.collection

        self.http = httpx2.AsyncClient(
            timeout=httpx2.Timeout(args.timeout, connect=10),
            limits=httpx2.Limits(max_connections=None, max_keepalive_connections=256),
        )
        self.turn = 0

        self.reroute = args.reroute
        self.rerouted = 0


    # How a replica that is gone looks from here: no connection, or one cut off.
    GONE = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.RemoteProtocolError, httpx2.ReadError, httpx2.WriteError)


    def replica(self) -> str:
        """The replicas in turn."""
        self.turn += 1

        return self.replicas[self.turn % len(self.replicas)]


    async def post(self, path: str, **request) -> httpx2.Response:
        """POST to the replicas in turn. With `--reroute` a request whose replica is gone
        is sent again to the next one, as a balancer in front of them would do it: the
        run then tells what a client sees while a replica is down, not that it is down."""
        self.turn += 1

        # Each replica once, beginning with the one whose turn it is: the turn moves on
        # with every request, so the next one is not asked of it.
        order = [self.replicas[(self.turn + nth) % len(self.replicas)] for nth in range(len(self.replicas))]
        asked = order if self.reroute else order[:1]

        for replica in asked:
            try:
                return await self.http.post(f"{replica}{path}", **request)

            except self.GONE:
                if replica is asked[-1]:
                    raise

                self.rerouted += 1

        raise AssertionError("unreachable")


    async def ready(self, timeout: float = 180) -> None:
        deadline = time.monotonic() + timeout

        while True:
            try:
                answers = [await self.http.get(f"{replica}/ready") for replica in self.replicas]

                if all(answer.status_code == 200 for answer in answers):
                    return

            except httpx2.RequestError:
                pass

            if time.monotonic() > deadline:
                raise SystemExit("the stand is not ready")

            await asyncio.sleep(2)


    async def metrics(self, replica: str) -> dict[str, float] | None:
        """A replica's samples by their line head (`name{labels}`); None while it is away."""
        try:
            answer = await self.http.get(f"{replica}/metrics", timeout=5)

        except httpx2.RequestError:
            return None

        out = {}
        for line in answer.text.splitlines():
            if line and not line.startswith("#"):
                head, _, value = line.rpartition(" ")
                out[head] = float(value)

        return out


    async def tiler_docs(self) -> dict[str, dict]:
        docs, cursor = {}, None

        while True:
            body = {"limit": 256, **({"cursor": cursor} if cursor else {})}
            page = (await self.http.post(f"{self.tiler}/docs/search", json=body, headers=TILER)).json()

            for doc in page["items"]:
                docs[doc["doc_id"]] = doc

            cursor = page.get("next_cursor")
            if not cursor:
                return docs


    async def points_per_doc(self) -> tuple[Counter, Counter]:
        """How many points Qdrant holds of each document in the serving collection, and
        how many of them a search sees (marked completed)."""
        held, seen, offset = Counter(), Counter(), None

        while True:
            body = {"limit": 2000, "with_payload": ["doc_id", "completed"], "with_vector": False, **({"offset": offset} if offset else {})}
            url = f"{self.qdrant}/collections/{self.collection}/points/scroll"
            result = (await self.http.post(url, json=body, headers=QDRANT)).json()["result"]

            held.update(point["payload"]["doc_id"] for point in result["points"])
            seen.update(point["payload"]["doc_id"] for point in result["points"] if point["payload"].get("completed") is True)

            offset = result.get("next_page_offset")
            if offset is None:
                return held, seen


    async def job(self) -> dict:
        return (await self.http.get(f"{self.replica()}/revision", headers=ADMIN)).json()


class Run:
    """One load run: its phases, and what it found."""

    def __init__(self, args: argparse.Namespace):

        self.args = args
        self.stand = Stand(args)
        self.recorder = Recorder()
        self.faults = [Fault.parse(text) for text in args.fault]

        self.enrolled = args.docs                              # documents 0 … enrolled-1 exist
        self.series: dict[str, list] = defaultdict(list)       # replica → [(at, rss, waiting, inflight)]
        self.stopping = False
        self.finished = False
        self.drain_seconds = 0.0


    async def run(self) -> dict:
        args = self.args

        await self.stand.ready()
        await self.seed()

        after_seed = {replica: await self.stand.metrics(replica) for replica in self.stand.replicas}

        await self.load()
        await self.settle()

        invariant = await self.verify()
        stub = (await self.stand.http.get(f"{self.stand.stub}/_stub/stats")).json()

        report = {
            "settings": {key: value for key, value in vars(args).items()},
            "requests": self.recorder.summary(args.duration),
            "drain_seconds": round(self.drain_seconds, 1),
            "anomalies": dict(self.recorder.anomalies),
            "rerouted": self.stand.rerouted,
            "failures": self.recorder.failures(),
            "replicas": self.replicas_report(after_seed),
            "stub": stub,
            "invariant": invariant,
        }
        report["verdict"] = self.verdict(report)

        return report


    # ------------------------------------------------------------------ #
    # the phases
    # ------------------------------------------------------------------ #
    async def seed(self) -> None:
        """Enroll the corpus, a few documents at a time."""
        pending = iter(range(self.args.docs))

        with tqdm(total=self.args.docs, desc="seed", unit="doc", file=sys.stderr, dynamic_ncols=True, mininterval=2) as bar:
            async def worker():
                for index in pending:
                    await self.enroll(index, kind="seed")
                    bar.update()

            await asyncio.gather(*(worker() for _ in range(self.args.seed_workers)))

        failed = [sample for sample in self.recorder.samples if sample.kind == "seed" and sample.outcome != "200"]
        if failed:
            raise SystemExit(f"seed: {len(failed)} of {self.args.docs} enrolls failed, e.g. {failed[0]}")

        self.recorder.samples.clear()                           # the seed is not the load
        self.recorder.numbers.clear()


    async def load(self) -> None:
        """Everything at once for `duration` seconds."""
        args = self.args
        self.recorder.began = time.monotonic()
        deadline = self.recorder.began + args.duration

        if args.chat_rate > 0:
            workers = [asyncio.create_task(self.chat_arrivals(deadline))]
        else:
            workers = [asyncio.create_task(self.chat_worker(deadline)) for _ in range(args.chat)]

        workers += [asyncio.create_task(self.enroll_worker(deadline)) for _ in range(args.enroll)]
        sampler = asyncio.create_task(self.sampler())

        if args.revision_every > 0:
            workers.append(asyncio.create_task(self.revisions(deadline)))

        workers += [asyncio.create_task(self.fault(fault)) for fault in self.faults]

        with tqdm(total=args.duration, desc="load", unit="s", file=sys.stderr, dynamic_ncols=True, mininterval=5,
                  bar_format="{l_bar}{bar}| {n:.0f}/{total:.0f}s [{elapsed}<{remaining}]{postfix}") as bar:
            while (now := time.monotonic()) < deadline:
                await asyncio.sleep(min(1.0, deadline - now))

                done = len(self.recorder.samples)
                bad = sum(1 for sample in self.recorder.samples if not sample.outcome.startswith(("2", "4")))
                bar.n = min(args.duration, time.monotonic() - self.recorder.began)
                bar.set_postfix_str(f"{done} requests, {done / max(bar.n, 1):.1f}/s, {bad} failed", refresh=False)
                bar.refresh()

        # Nothing new is asked from here on; what was asked is waited for.
        self.stopping = True
        ended = time.monotonic()

        with tqdm(desc="drain", unit="s", file=sys.stderr, dynamic_ncols=True, mininterval=5,
                  bar_format="{l_bar}{n:.0f}s{postfix}") as bar:
            waiting = asyncio.gather(*workers)

            while not waiting.done():
                await asyncio.wait([waiting], timeout=1.0)
                bar.n = time.monotonic() - ended
                bar.set_postfix_str(f"{self.recorder.asked - len(self.recorder.samples)} unanswered", refresh=False)
                bar.refresh()

            await waiting

        self.drain_seconds = time.monotonic() - ended
        self.finished = True
        await sampler


    async def settle(self) -> None:
        """Wait for the job in flight, then for reconcile to finish what the load left."""
        with tqdm(total=self.args.settle, desc="settle", unit="s", file=sys.stderr, dynamic_ncols=True, mininterval=5,
                  bar_format="{l_bar}{bar}| {n:.0f}/{total:.0f}s{postfix}") as bar:
            began = time.monotonic()
            quiet_since = None

            while (waited := time.monotonic() - began) < self.args.settle:
                running = (await self.stand.job()).get("state") == "running"
                # What a reconcile pass still has to index: stored in the tiler, not whole in the search.
                pending = len(self.unindexed(await self.stand.tiler_docs(), (await self.stand.points_per_doc())[1]))

                if running or pending:
                    quiet_since = None
                elif quiet_since is None:
                    quiet_since = time.monotonic()
                elif time.monotonic() - quiet_since >= self.args.quiet:
                    break                                       # a reconcile pass or two went by with nothing to do

                bar.n = min(self.args.settle, waited)
                bar.set_postfix_str(f"job {'running' if running else 'idle'}, {pending} to index", refresh=False)
                bar.refresh()
                await asyncio.sleep(3)


    async def verify(self) -> dict:
        """Qdrant against the tiler."""
        docs = await self.stand.tiler_docs()
        points, seen = await self.stand.points_per_doc()

        # What a search sees of a document the tiler serves must be all of it.
        wrong = self.unindexed(docs, seen)

        return {
            "tiler_docs": len(docs),
            "qdrant_docs": len(points),
            "qdrant_points": sum(points.values()),
            "qdrant_points_a_search_sees": sum(seen.values()),
            "points_without_a_tiler_doc": sorted(set(points) - set(docs))[:20],
            "docs_not_whole_in_the_search": dict(list(wrong.items())[:20]),
        }


    @staticmethod
    def unindexed(docs: dict[str, dict], seen: Counter) -> dict[str, list[int]]:
        """The documents the tiler serves that a search does not see whole:
        doc_id → [points seen, tiles]."""
        return {
            doc_id: [seen.get(doc_id, 0), doc["tile_count"]]
            for doc_id, doc in docs.items()
            if doc["complete"] and not doc.get("quarantined") and seen.get(doc_id, 0) != doc["tile_count"]
        }


    # ------------------------------------------------------------------ #
    # what the load is made of
    # ------------------------------------------------------------------ #
    async def enroll(self, index: int, kind: str) -> None:
        data, files = Documents.form(index)
        request_id = self.recorder.name(kind)
        started = time.monotonic()

        try:
            answer = await self.stand.post("/enroll", data=data, files=files, headers={**ADMIN, "X-Request-ID": request_id})
            self.recorder.add(kind, started, str(answer.status_code), request_id, self.detail(answer))

        except httpx2.RequestError as e:
            self.recorder.add(kind, started, type(e).__name__, request_id, repr(e))


    async def enroll_worker(self, deadline: float) -> None:
        """New documents, and now and then one that is there already — sometimes two
        workers at the same one, which is a 409 for one of them."""
        while time.monotonic() < deadline and not self.stopping:
            if random.random() < 0.25 and self.enrolled:
                # Any document, or — as someone correcting what they have just sent — a recent one.
                oldest = max(0, self.enrolled - self.args.reenroll_recent) if self.args.reenroll_recent else 0

                await self.enroll(random.randrange(oldest, self.enrolled), kind="reenroll")

            else:
                index, self.enrolled = self.enrolled, self.enrolled + 1
                await self.enroll(index, kind="enroll")


    async def chat_worker(self, deadline: float) -> None:
        """Closed loop: the next question once the last one is answered."""
        while time.monotonic() < deadline and not self.stopping:
            await self.chat()


    async def chat_arrivals(self, deadline: float) -> None:
        """Open loop: questions arrive `chat_rate` a second (Poisson), answered or not."""
        asked = []

        while time.monotonic() < deadline and not self.stopping:
            asked.append(asyncio.create_task(self.chat()))
            await asyncio.sleep(random.expovariate(self.args.chat_rate))

        await asyncio.gather(*asked)


    async def chat(self) -> None:
        stream = random.random() < self.args.stream_share
        kind = "chat_stream" if stream else "chat"
        request_id = self.recorder.name(kind)
        question = "What about " + " ".join(random.choices(WORDS, k=4)) + "?"

        # Now and then a question the retriever will not take: longer than its context.
        if too_long := random.random() < self.args.long_share:
            kind, request_id = "chat_too_long", self.recorder.name("chat_too_long")
            question = " ".join(random.choices(WORDS, k=1200))

        body = {
            "model": "stub-vlm", "stream": stream, "max_tokens": 48,
            "rag": {"include_sources": True},
            "messages": [{"role": "user", "content": question}],
        }
        started = time.monotonic()

        try:
            answer = await self.stand.post("/v1/chat/completions", json=body, headers={**USER, "X-Request-ID": request_id})
            self.recorder.add(kind, started, str(answer.status_code), request_id, self.detail(answer))

            # One turned away at the door (503 OVERLOADED) was never looked at: it proves nothing either way.
            if too_long and not 400 <= answer.status_code < 500 and "OVERLOADED" not in self.detail(answer):
                self.recorder.anomalies["long_question_not_refused_as_the_callers"] += 1

            if answer.status_code == 200:
                self.check_answer(answer, stream)

        except httpx2.RequestError as e:
            self.recorder.add(kind, started, type(e).__name__, request_id, repr(e))


    def check_answer(self, answer: httpx2.Response, stream: bool) -> None:
        """A 200 must be whole: sources in it, and a stream closed by [DONE] after them."""
        text = answer.text

        if not stream:
            if "sources" not in answer.json():
                self.recorder.anomalies["answer_without_sources"] += 1

            return

        done = text.find("data: [DONE]")
        sources = text.find('"sources"')

        if done < 0:
            self.recorder.anomalies["stream_without_done"] += 1
        elif sources < 0:
            self.recorder.anomalies["stream_without_sources"] += 1
        elif sources > done:
            self.recorder.anomalies["stream_sources_after_done"] += 1


    async def revisions(self, deadline: float) -> None:
        """A revision every `revision_every` seconds; every third time a rollback instead."""
        turn = 0

        while not self.stopping:
            await asyncio.sleep(min(self.args.revision_every, max(0.0, deadline - time.monotonic())))

            if time.monotonic() >= deadline or self.stopping:
                return

            turn += 1
            kind, path = ("rollback", "/revision/rollback") if turn % 3 == 0 else ("revision", "/revision")
            request_id = self.recorder.name(kind)
            started = time.monotonic()

            try:
                answer = await self.stand.post(path, headers={**ADMIN, "X-Request-ID": request_id})
                self.recorder.add(kind, started, str(answer.status_code), request_id, self.detail(answer))

            except httpx2.RequestError as e:
                self.recorder.add(kind, started, type(e).__name__, request_id, repr(e))


    async def fault(self, fault: Fault) -> None:
        """Make a stub upstream fail for its part of the load; it is cleared whatever happens."""
        url = f"{self.stand.stub}/_stub/faults"

        await asyncio.sleep(fault.begins)
        await self.stand.http.post(url, json={fault.role: fault.wrong})

        try:
            await asyncio.sleep(fault.ends - fault.begins)

        finally:
            await self.stand.http.post(url, json={fault.role: {}})


    async def sampler(self) -> None:
        """Every few seconds, to the end of the drain: each replica's memory, its queue
        for a slot, its requests in flight."""
        while not self.finished:
            for replica in self.stand.replicas:
                metrics = await self.stand.metrics(replica)

                if metrics is not None:
                    self.series[replica].append((
                        round(time.monotonic() - self.recorder.began, 1),
                        metrics.get("process_resident_memory_bytes", 0.0),
                        sum(value for head, value in metrics.items() if head.startswith("virag_upstream_waiting")),
                        sum(value for head, value in metrics.items() if head.startswith("virag_inflight_requests")),
                    ))

            await asyncio.sleep(self.args.sample_every)


    @staticmethod
    def detail(answer: httpx2.Response) -> str:
        """What an answer that is not a 2xx said, with whether it told when to come back."""
        if answer.is_success:
            return ""

        retry_after = answer.headers.get("retry-after")

        try:
            error = answer.json()["error"]
            said = f"{error.get('code')}: {error.get('message')}"

        except (ValueError, KeyError, TypeError):
            said = answer.text[:200]

        return f"[retry-after={retry_after}] {said}"


    # ------------------------------------------------------------------ #
    # the report
    # ------------------------------------------------------------------ #
    def replicas_report(self, after_seed: dict) -> dict:
        out = {}

        for replica in self.stand.replicas:
            series = self.series[replica]
            rss = [sample[1] / 2**20 for sample in series]

            out[replica] = {
                "samples": len(series),
                "rss_mib_after_seed": round((after_seed[replica] or {}).get("process_resident_memory_bytes", 0) / 2**20, 1),
                "rss_mib_first": round(rss[0], 1) if rss else None,
                "rss_mib_last": round(rss[-1], 1) if rss else None,
                "rss_mib_max": round(max(rss), 1) if rss else None,
                "waiting_for_a_slot_max": max((sample[2] for sample in series), default=None),
                "requests_in_flight_max": max((sample[3] for sample in series), default=None),
            }

        return out


    def verdict(self, report: dict) -> dict:
        """The run against the criteria: True = met."""
        args = self.args
        samples = self.recorder.samples

        # A 5xx is fine only when it is a 503 that says when to come back.
        unexpected = [
            sample for sample in samples
            if not sample.outcome.startswith(("2", "4"))
            and not (sample.outcome == "503" and not sample.detail.startswith("[retry-after=None]"))
        ]

        slower = {
            kind: [numbers["p95_first_third"], numbers["p95_last_third"]]
            for kind, numbers in report["requests"].items()
            if numbers["p95_first_third"] and numbers["p95_last_third"]
            and numbers["p95_last_third"] > args.latency_growth * numbers["p95_first_third"] + 0.05
        }
        heavier = {
            replica: [numbers["rss_mib_after_seed"], numbers["rss_mib_last"]]
            for replica, numbers in report["replicas"].items()
            if numbers["rss_mib_last"] and numbers["rss_mib_last"] > args.memory_growth * max(numbers["rss_mib_after_seed"], 1)
        }
        invariant = report["invariant"]
        streams = {name: count for name, count in report["anomalies"].items() if name.startswith(("stream", "answer"))}
        refusals = {name: count for name, count in report["anomalies"].items() if name.startswith("long_question")}

        return {
            "answers": {"met": not unexpected, "unexpected": len(unexpected), "of": len(samples)},
            "streams": {"met": not streams, "anomalies": streams},
            "refusals": {"met": not refusals, "anomalies": refusals},
            "latency": {"met": not slower, "p95_first_vs_last_third": slower},
            "memory": {"met": not heavier, "rss_after_seed_vs_last": heavier},
            "invariant": {
                "met": not (invariant["points_without_a_tiler_doc"] or invariant["docs_not_whole_in_the_search"]),
            },
        }


def summarize(report: dict) -> None:
    """The report in a few lines, for whoever watches the run."""
    def say(line: str = "") -> None:
        print(line, file=sys.stderr)

    say()
    say(f"{'kind':<12} {'count':>6} {'/s':>6} {'p50':>7} {'p95':>7} {'p99':>7} {'max':>7}  outcomes")

    for kind, numbers in report["requests"].items():
        cells = [f"{numbers[key]:>7}" if numbers[key] is not None else f"{'-':>7}" for key in ("p50", "p95", "p99", "max")]
        say(f"{kind:<12} {numbers['count']:>6} {numbers['per_sec']:>6} {' '.join(cells)}  {numbers['outcomes']}")

    say(f"\nthe load ended and what was asked was answered in {report['drain_seconds']} s"
        + (f"; {report['rerouted']} request(s) found their replica gone and went to the next" if report["rerouted"] else ""))
    for replica, numbers in report["replicas"].items():
        say(f"{replica}: rss {numbers['rss_mib_after_seed']} → {numbers['rss_mib_last']} MiB (max {numbers['rss_mib_max']}), "
            f"waiting for a slot max {numbers['waiting_for_a_slot_max']}, in flight max {numbers['requests_in_flight_max']}")

    say("stub: " + ", ".join(f"{name} served {role['served']} failed {role['failed']} peak {role['peak']}/{role['capacity']}"
                             for name, role in report["stub"].items()))
    say(f"invariant: {report['invariant']}")

    for failure in report["failures"]:
        say(f"  failed: {failure}")

    say()
    for name, result in report["verdict"].items():
        say(f"{'ok  ' if result['met'] else 'FAIL'} {name}: {({key: value for key, value in result.items() if key != 'met'})}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--replicas", default="http://virag-a:8080,http://virag-b:8080", help="virag replicas, comma-separated")
    parser.add_argument("--tiler", default="http://tiler:8080")
    parser.add_argument("--qdrant", default="http://qdrant:6333")
    parser.add_argument("--stub", default="http://stub:8000")
    parser.add_argument("--collection", default="load", help="the serving alias (QDRANT_COLLECTION_NAME)")
    parser.add_argument("--docs", type=int, default=200, help="documents the seed enrolls")
    parser.add_argument("--seed-workers", type=int, default=8)
    parser.add_argument("--duration", type=float, default=120, help="seconds of load")
    parser.add_argument("--chat", type=int, default=32, help="chat workers, each asking again once answered")
    parser.add_argument("--chat-rate", type=float, default=0, help="questions a second, answered or not, instead of --chat workers; 0 = off")
    parser.add_argument("--enroll", type=int, default=4, help="enroll workers")
    parser.add_argument("--reenroll-recent", type=int, default=0,
                        help="re-enroll only among this many newest documents (0 = any): the ones a revision in flight is still to sync")
    parser.add_argument("--stream-share", type=float, default=0.5, help="share of chats that are streamed")
    parser.add_argument("--long-share", type=float, default=0.02, help="share of chats whose question is too long for the retriever")
    parser.add_argument("--revision-every", type=float, default=45, help="seconds between revision / rollback starts; 0 = none")
    parser.add_argument("--reroute", action="store_true",
                        help="send a request whose replica is gone to the next one, as a balancer would (a run that restarts replicas)")
    parser.add_argument("--fault", action="append", default=[], metavar="ROLE:NAME=VALUE@FROM-TO",
                        help="a stub upstream's fault for a part of the load, e.g. reranker:hangs=1@80-160; may be given more than once")
    parser.add_argument("--sample-every", type=float, default=5, help="seconds between looks at the replicas' metrics")
    parser.add_argument("--settle", type=float, default=240, help="at most this long for the job and reconcile to finish")
    parser.add_argument("--quiet", type=float, default=35, help="this long with nothing running and nothing left to index = settled")
    parser.add_argument("--timeout", type=float, default=600, help="a request's read timeout")
    parser.add_argument("--latency-growth", type=float, default=1.5, help="last third's p95 may be this many times the first third's")
    parser.add_argument("--memory-growth", type=float, default=1.5, help="a replica's RSS may end this many times what it was after the seed")
    parser.add_argument("--gate", action="store_true", help="exit 1 unless every criterion is met")
    args = parser.parse_args()

    if any(Fault.parse(text).ends > args.duration for text in args.fault):
        parser.error("a --fault must end within --duration")

    report = asyncio.run(Run(args).run())

    summarize(report)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")

    if args.gate and not all(result["met"] for result in report["verdict"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
