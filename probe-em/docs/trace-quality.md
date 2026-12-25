# Tracing verification

The tracer expands a seed through candidate segments near skeleton endpoints.
`verification_policy` selects the connection checks in the tracing configuration.

| Policy | Behavior |
| --- | --- |
| `guarded` | Bidirectional image checks, temporal agreement, return-path checks, and topology checks |
| `paper` | Original PEC/ASP thresholds and topology rules |

The guarded policy requires image predictions to retain at least half of their
source and place at least half of their pixels within the candidate pair.
Propagation checks exclude the prompted section. On two consecutive sections,
candidate coverage must exceed 0.6 and prediction precision must reach 0.25.
The reverse prediction must cover at least half the source and reach an IoU of 0.3.
Unsupported gaps and uncertain connections remain review proposals.

## Results and resume

Each seed produces `status.json`, `trace_state.json`, selected IDs, and a merge
tree. Status is `running`, `complete`, `limited`, or `failed`. A `limited` run
has pending work after reaching its node budget. `complete` means the search
queue is exhausted. Check the result for missing branches before accepting it.

`--resume` restores a run with the same configuration and retries failed nodes.
Use a new output directory when changing data, checkpoints, alignment, or policy.
Keep the same saved field for tracing and display when alignment is enabled.

Once the worker stops, [create a review snapshot](../scripts/README.md#review-a-fragment-trace)
to inspect accepted connections, pending candidates and crop boundaries.
Use [bounded evaluation](local-ground-truth.md) to compare predictions against
independent Fish-X LC-NE Test labels. To correct individual masks with **I**
and **V**, see [interactive tracing](../README_interactive.md).
