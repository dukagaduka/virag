#!/bin/bash
# The gate: ten minutes of load on the load stand with everything that can go away going
# away in the middle of it — a replica killed and started again, Valkey frozen for longer
# than a lock lasts, the tiler restarted, the reranker silent, the VLM down.
#
#   ./gate.sh [report.json] [more runner arguments]      VIRAG_IMAGE / TILER_IMAGE choose the images
#
# The faults all fall into the middle third of the run, so the first and the last third
# are what the latency criterion compares. The runner goes with --reroute: a request whose
# replica is gone is sent to the other one, as a balancer would. Passed when every
# criterion of the report's verdict is met (exit code 0): no 5xx but a 503 that says when
# to come back, streams whole, latency and memory flat, and the collection what the tiler
# holds once the stand has settled. KEEP=1 leaves the stand up for a look at the logs.
set -u
cd "$(dirname "$0")"

REPORT=${1:-gate.json}; shift || true
ERR=${REPORT%.json}.err; FAULTS=${REPORT%.json}.faults
DURATION=600; THIRD=$((DURATION / 3))

say() { echo "$(date +%T) $*" | tee -a "$FAULTS" >&2; }

at() {  # wait until the load has run for $1 seconds
  until [ "$(tr '\r' '\n' < "$ERR" 2>/dev/null | sed -nE 's/^load: .*\| *([0-9]+)\/[0-9]+s.*/\1/p' | tail -1)" -ge "$1" ] 2>/dev/null; do sleep 1; done
}

faults() {
  at $((THIRD + 10));  say "[$((THIRD + 10)) s] replica a is killed";              docker compose kill virag-a >/dev/null 2>&1
  sleep 15;            say "[$((THIRD + 25)) s] replica a is started again";       docker compose up -d virag-a >/dev/null 2>&1
  at $((THIRD + 60));  say "[$((THIRD + 60)) s] Valkey is frozen for 40 s (a lock lasts 15 s)"; docker compose pause valkey >/dev/null 2>&1
  sleep 40;            say "[$((THIRD + 100)) s] Valkey is back";                  docker compose unpause valkey >/dev/null 2>&1
  at $((THIRD + 130)); say "[$((THIRD + 130)) s] the tiler is restarted";          docker compose restart tiler >/dev/null 2>&1
  say "the reranker goes silent at $((THIRD + 150))–$((THIRD + 175)) s and the VLM is down at $((THIRD + 180))–$((THIRD + 190)) s (the runner tells the stub)"
}

: > "$FAULTS"; rm -f "$ERR"
docker compose down -v >/dev/null 2>&1
docker compose build -q >/dev/null 2>&1
docker compose up -d --wait >/dev/null 2>&1 || { echo "the stand did not start" >&2; docker compose ps -a >&2; exit 2; }

faults &
timeline=$!

docker compose run --rm -T runner --gate --reroute --duration $DURATION \
  --docs 300 --chat 12 --enroll 2 --revision-every 60 \
  --fault reranker:hangs=1@$((THIRD + 150))-$((THIRD + 175)) --fault vlm:down=1@$((THIRD + 180))-$((THIRD + 190)) \
  "$@" > "$REPORT" 2> >(tee "$ERR" >&2)
passed=$?

kill $timeline 2>/dev/null; wait $timeline 2>/dev/null

echo >&2
for service in virag-a virag-b tiler; do
  echo "log $service: $(docker compose logs --no-log-prefix $service 2>&1 | grep -cE ' ERROR | CRITICAL |Traceback') error line(s), $(docker compose logs --no-log-prefix $service 2>&1 | grep -c ' WARNING ') warning(s)" >&2
done
docker compose ps -a --format '{{.Service}}: {{.Status}}' | sort | tr '\n' ';' >&2; echo >&2

[ -n "${KEEP:-}" ] || docker compose down -v >/dev/null 2>&1

[ $passed = 0 ] && echo "the gate is passed" >&2 || echo "the gate is NOT passed (the runner's exit code is $passed)" >&2
exit $passed
