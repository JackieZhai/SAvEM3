#!/usr/bin/env bash
# Run a training script with the process-local MPS adapter.
set -euo pipefail

MPS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$MPS_DIR/../.." && pwd)"
VENV="$REPO_ROOT/.venvs/savem3/bin"

export PYTHONPATH="$MPS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ENABLE_MPS_FALLBACK=1   # Fall back to CPU for unsupported MPS operators.

# WaterZ JIT, used during validation, needs Boost headers and a writable cache.
# Create the postprocessing environment with repro/env/setup_postprocess.sh first.
POST="${SAVEM3_POST_ENV:-$REPO_ROOT/.conda-envs/savem3-post}"
if [ -x "$POST/bin/python" ]; then
    SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
    export SDKROOT
    export CXXFLAGS="-isysroot $SDKROOT -isystem $SDKROOT/usr/include/c++/v1 -I$POST/include"
    export LDFLAGS="-L$POST/lib -lc++"
    export WITTY_CACHE_DIR="${WITTY_CACHE_DIR:-$REPO_ROOT/.cache/witty}"
    mkdir -p "$WITTY_CACHE_DIR"
fi

if [ -x "$VENV/python" ]; then
    exec "$VENV/python" "$@"
else
    exec python3 "$@"
fi
