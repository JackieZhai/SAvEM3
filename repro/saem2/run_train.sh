#!/usr/bin/env bash
# Launch SAEM² training after preparing section TIFFs, records and embeddings.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT/saem2"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec python trainMemProISBI_2d_v4.py --help
fi

MODEL_TYPE="${MODEL_TYPE:-vit_h}"
case "$MODEL_TYPE" in
    vit_h) base="sam_vit_h_4b8939.pth" ;;
    vit_l) base="sam_vit_l_0b3195.pth" ;;
    vit_b) base="sam_vit_b_01ec64.pth" ;;
    *) echo "Unknown MODEL_TYPE $MODEL_TYPE" >&2; exit 1 ;;
esac
CKPT="${CKPT:-pretrained_checkpoint/$base}"
if [[ ! -f "$CKPT" || ! -f "pretrained_checkpoint/sam_${MODEL_TYPE}_maskdecoder.pth" ]]; then
    "$ROOT/repro/saem2/link_pretrained.sh"
fi

CUDA_VISIBLE_DEVICES="${GPU:-0}" exec python trainMemProISBI_2d_v4.py \
    --model-type "$MODEL_TYPE" --checkpoint "$CKPT" \
    --output "${OUT:-work_dirs/hq_sam_h_memproisbi_2d_v4}" \
    --gpu 0 --device "${DEVICE:-cuda}" \
    --max-epoch-num 12 --batch-size-train 8 --learning-rate 1e-3 "$@"
