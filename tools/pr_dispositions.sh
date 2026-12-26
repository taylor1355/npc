#!/usr/bin/env bash
# Record and check a PR's review dispositions, one new comment per round.
#
# Usage: tools/pr_dispositions.sh post   <PR> [--repo OWNER/REPO] [--round N] < rows.tsv
#        tools/pr_dispositions.sh render <PR> [--repo OWNER/REPO] [--round N] < rows.tsv
#        tools/pr_dispositions.sh check  <PR> --for push|ready|report [--repo OWNER/REPO]
# Exit:  0 ok; 1 refused (the reason is printed); 2 CANNOT CHECK or usage error.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON="python"
else
    echo "ERROR: python3/python not found on PATH" >&2
    exit 2
fi
exec "$PYTHON" "$SCRIPT_DIR/pr_dispositions.py" "$@"
