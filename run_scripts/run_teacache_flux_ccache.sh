#!/usr/bin/env bash
set -euo pipefail
release_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
exec "${PYTHON:-python3}" "${release_root}/tools/run.py" teacache-flux "$@"
