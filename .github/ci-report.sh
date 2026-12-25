#!/usr/bin/env bash
# ci-report.sh <title> <command...>: run one check unchanged. When it fails, repeat the failing test
# names and a short error summary as check annotations (readable without access to the logs).
# The command's own exit status is always the result.
set -uo pipefail
title="$1"
shift
log="$(mktemp)"
trap 'rm -f "$log"' EXIT
"$@" 2>&1 | tee "$log"
status="${PIPESTATUS[0]}"
if [ "$status" -ne 0 ]; then
  python3 "$(dirname "$0")/ci_report.py" "$title" "$log" || true
fi
exit "$status"
