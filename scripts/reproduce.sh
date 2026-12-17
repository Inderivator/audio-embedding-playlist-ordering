#!/usr/bin/env bash
# Reproduce the headline results shown in README.md.
#
# Prerequisites:
#   - Package installed in editable mode:  pip install -e ".[muq,musicfm]"
#   - Playlist folder present at repo root (e.g. Playlist_Test/)
#   - CLI arguments wired in notebooks/benchmark_models.py cell 2
#       (--playlist, --models, --seed)
#
# Usage:
#   bash scripts/reproduce.sh
#
# Override defaults via environment variables:
#   PLAYLIST="Party house" MODELS="clap larger_clap_music" SEED=0 \
#       bash scripts/reproduce.sh

set -euo pipefail

PLAYLIST="${PLAYLIST:-Playlist_Test}"
MODELS="${MODELS:-clap}"
SEED="${SEED:-0}"

# Resolve repo root relative to this script so it works from any cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[reproduce] playlist=${PLAYLIST}  models=${MODELS}  seed=${SEED}"

# shellcheck disable=SC2086  # MODELS is intentionally word-split
python notebooks/benchmark_models.py \
    --playlist "${PLAYLIST}" \
    --models ${MODELS} \
    --seed "${SEED}"
