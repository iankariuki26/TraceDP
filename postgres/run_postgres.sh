#!/usr/bin/env bash
# The PostgreSQL check, end to end (about 15 minutes).
# Needs Docker Desktop to be open. Usage, from the TraceDP folder:
#
#     bash postgres/run_postgres.sh
#
# It downloads the official PostgreSQL 18 image the first time (about 150 MB),
# runs both checks, prints the summary, and removes the container at the end.
set -euo pipefail

NAME=tracedp-pg
IMAGE=postgres:18

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker was not found. Install Docker Desktop, open it, and run this again."; exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "Docker is installed but not running. Open Docker Desktop, wait until it says it is running, and run this again."; exit 1
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT

# The container supplies the unmodified PostgreSQL 18 programs and nothing else.
# postgres/pg.py creates the database inside it and restarts the server between
# measurements, which is why the container itself just idles ("sleep infinity").
echo "== starting container $NAME from $IMAGE =="
docker run -d --init --name "$NAME" "$IMAGE" sleep infinity >/dev/null

echo "== single query: does one user change the page-read count? =="
python3 -m postgres.run_single --seed 1 --targets 20

echo
echo "== cross-query: cold cache, shared cache, cleared cache =="
python3 -m postgres.run_cross_query --seed 1 --targets 10 --warmups 25 --buffers 16 32 64 128

echo
python3 -m privacy.summary
