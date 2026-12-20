#!/bin/bash
set -eo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
exec 9>"$HOME/RD_ECMH_Gazebo_E13/.e14_batch.lock"
flock -n 9 || { echo "E14 batch already running"; exit 1; }
sudo -v
(while sleep 30; do sudo -n -v || exit; done) &
KEEP=$!
trap 'kill "$KEEP" 2>/dev/null || true' EXIT
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -u "$CODE/batch.py"
