#!/usr/bin/env bash
set -euo pipefail

# Phase 3 (legacy monolithic 'serving' service) was superseded in Phase 5 by the
# Multi-Model HTTP Gateway + isolated Golden Runtimes (sklearn, gbdt, onnx) with LRU cache.
# This wrapper preserves Makefile compatibility and delegates to verify-phase5.sh.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "[verify-phase3] NOTICE: Phase 3 (monolithic 'serving') was superseded by the Phase 5 Multi-Model Gateway + Golden Runtimes architecture."
echo "[verify-phase3] Delegating end-to-end verification to infra/scripts/verify-phase5.sh..."
exec bash "${SCRIPT_DIR}/verify-phase5.sh" "$@"
