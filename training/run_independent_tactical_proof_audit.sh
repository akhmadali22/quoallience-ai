#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m training.audit_independent_tactical_proof "$@"
