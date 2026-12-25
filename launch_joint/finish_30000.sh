#!/usr/bin/env bash
# Approved full-schedule recipe. The 48 h estimate is reported, without cutting training short.
set -euo pipefail
export MRTRACE_FINISH_STEPS=1
exec bash "$(dirname "$0")/node.sh" "$@"
