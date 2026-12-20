# SAEM² image backend

For [P2, ZF2, C1 and J4](../../models/README.md), use the
[Fish-X model selector](../README_windows.md#local-saem2-section-models).
For a custom decoder, use the single-window instructions below.

## Custom weights in a single window

The interactive viewer can use SAEM² for point-guided image prediction. Install
`probe-em/requirements-saem2.txt`, then provide a full HQ-SAM checkpoint and a
trained SAEM² decoder with the same ViT architecture:

```bash
python probe-em/scripts/demo_windows.py --dataset examples --prepare-only --output-dir .cache/fish-x-review
python probe-em/scripts/demo.py \
  --local-dir .cache/fish-x-review/dataset/process_windows/neuron_30001/cache \
  --seed 30001 --interactive --prompt-backend saem2 \
  --prompt-model-type vit_b --prompt-checkpoint /models/sam_hq_vit_b.pth \
  --prompt-decoder /models/saem2_decoder.pth --prompt-device auto \
  --align-field .cache/fish-x-review/dataset/process_windows/neuron_30001/alignment/field.npz \
  --output-dir /data/saem2-review
```

Add **P/N** points and press **I** to predict. This backend produces independent
image masks. **V** propagation requires SAM2 or MicroSAM2. See [interactive controls](../README_interactive.md).

`saem2.predictor.SAEM2Predictor` exposes the SAM + HQ mask and membrane probability
separately. Its membrane output uses a full-image box. `saem2.membrane.seeded_component`
extracts a bounded component from a membrane map and an interior point.
The [training guide](../../saem2/README.md) describes decoder training and checkpoints.
