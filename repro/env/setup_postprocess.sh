#!/usr/bin/env bash
# Install native instance segmentation and evaluation tools in an isolated prefix.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
POST="${SAVEM3_POST_ENV:-$ROOT/.conda-envs/savem3-post}"
CONDA="${CONDA:-conda}"
if [[ ! -x "$POST/bin/python" ]]; then
    "$CONDA" env create --prefix "$POST" --file "$ROOT/repro/env/environment-post.yml"
fi

if [[ "$OSTYPE" == darwin* ]]; then
    SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
    export SDKROOT
    export CXXFLAGS="${CXXFLAGS:-} -isysroot $SDKROOT -isystem $SDKROOT/usr/include/c++/v1 -I$POST/include"
    export LDFLAGS="${LDFLAGS:-} -L$POST/lib -lc++"
fi

"$POST/bin/python" -m pip install -r "$ROOT/requirements-post.txt"
"$POST/bin/python" -m pip check
echo "Run postprocessing commands with $ROOT/repro/env/run_postprocess.sh"
