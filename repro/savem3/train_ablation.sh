#!/usr/bin/env bash
# Launch AC4 triplet training from a config name and optional trainer flags.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CFG="mem3c2c_3ds_t3t"
if [[ $# -gt 0 && $1 != -* ]]; then
    CFG="$1"
    shift
fi
cd "$ROOT/savem3"
if [[ ! -f "config/$CFG.yaml" ]]; then
    echo "Missing savem3/config/$CFG.yaml" >&2
    if [[ "$CFG" == ablation/* ]]; then
        echo "Generate the ablation configs with python repro/savem3/gen_ablation_cfg.py from the repository root." >&2
    fi
    exit 1
fi

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec python main_devoem_sparse_membrane_triplet_2.py --help
fi
if [[ ! -f ../data/AC3-AC4/AC4_features.h5 || ! -f ../data/AC3-AC4/AC4_embeddings.h5 ]]; then
    "$ROOT/repro/savem3/link_teacher_data.sh"
fi
if [[ "${FRESH:-1}" == 1 ]]; then
    set -- --fresh "$@"
fi
set -- main_devoem_sparse_membrane_triplet_2.py -c "$CFG" -m train "$@"
if [[ "$(uname -sm)" == "Darwin arm64" ]]; then
    exec "$ROOT/repro/mps_adapt/run_mps.sh" "$@"
fi
CUDA_VISIBLE_DEVICES="${GPU:-0}" exec python "$@"
