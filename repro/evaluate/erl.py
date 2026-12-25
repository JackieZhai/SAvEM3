"""Evaluate expected run length from trusted AxonEM skeleton statistics."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

AXONEM_ROOT = os.environ.get('SAVEM3_AXONEM_ROOT') or str(
    Path(__file__).resolve().parent / 'AxonEM-challenge' / 'erl_wrapper'
)


def node_positions_voxel(gt_graph, gt_res):
    """Map each node ID to its ZYX position in the prediction array."""
    nodes = gt_graph.nodes
    if isinstance(getattr(nodes, "_nodes", None), np.ndarray):
        # The AxonEM compact format stores skeleton_id, x, y and z.
        if nodes._nodes.ndim != 2 or nodes._nodes.shape[1] != 4:
            raise ValueError("Expected four networkx_lite node-attribute columns")
        positions = nodes._nodes[:, 3:0:-1]
    else:
        positions = np.empty((len(nodes), 3), dtype=np.float64)
        for node, data in nodes(data=True):
            if not isinstance(node, (int, np.integer)) or not 0 <= node < len(nodes):
                raise ValueError("Expected consecutive zero-based node IDs")
            if not all(key in data for key in ("z", "y", "x", "skeleton_id")):
                raise ValueError("Expected z, y, x and skeleton_id on every node")
            positions[node] = data["z"], data["y"], data["x"]
    if not len(positions) or not np.isfinite(positions).all():
        raise ValueError("Expected a nonempty graph with finite node positions")
    return np.floor(positions / gt_res).astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description="AxonEM skeleton ERL evaluation")
    ap.add_argument("--seg", required=True, help="Predicted ZYX instance segmentation (HDF5 or TIFF)")
    ap.add_argument("--gt-stats", required=True,
                    help="Trusted AxonEM GT pickle with sequential [gt_graph, gt_res] objects")
    ap.add_argument("--gt-mask", default=None, help="Optional GT non-neuron mask h5")
    ap.add_argument("--num-chunk", type=int, default=1,
                    help="Number of prediction h5 read chunks (increase to reduce memory use)")
    ap.add_argument("--merge-threshold", type=int, default=50,
                    help="Minimum segment/skeleton voxel overlap counted as a false merge")
    ap.add_argument("--erl-intervals", type=str, default=None,
                    help="E.g. 0-20000-40000-150000; omit for overall ERL")
    args = ap.parse_args()
    if not os.path.isfile(os.path.join(AXONEM_ROOT, 'eval_erl.py')):
        raise FileNotFoundError('Install AxonEM-challenge or set SAVEM3_AXONEM_ROOT to its erl_wrapper directory')
    if args.num_chunk < 1 or args.merge_threshold < 0:
        ap.error('Use a positive chunk count and a nonnegative merge threshold')
    sys.path.insert(0, AXONEM_ROOT)
    from data_io import read_pkl
    from eval_erl import compute_segment_lut, compute_erl

    print("Loading GT graph/resolution ...")
    objs = read_pkl(args.gt_stats)
    if len(objs) < 2:
        raise ValueError(
            f"{args.gt_stats} must contain at least two pickle objects [gt_graph, gt_res]")
    gt_graph, gt_res = objs[0], np.asarray(objs[1], dtype=np.float64)
    if gt_res.shape != (3,) or not np.isfinite(gt_res).all() or np.any(gt_res <= 0):
        raise ValueError("gt_res must contain three positive, finite ZYX resolutions")

    node_position = node_positions_voxel(gt_graph, gt_res)
    print(f"Nodes: {len(node_position)}, ZYX resolution: {gt_res.tolist()}")

    print("Computing skeleton-node -> segment LUT ...")
    node_segment_lut, mask_segment_id = compute_segment_lut(
        args.seg, node_position, args.gt_mask, args.num_chunk)

    intervals = None
    if args.erl_intervals:
        intervals = [int(x) for x in args.erl_intervals.split("-") if x != ""]
        if len(intervals) < 2 or any(a >= b for a, b in zip(intervals, intervals[1:])):
            ap.error('Supply at least two strictly increasing interval boundaries')

    print("Computing ERL ...")
    scores = compute_erl(gt_graph, node_segment_lut, mask_segment_id,
                         args.merge_threshold, intervals)
    if isinstance(scores, np.ndarray):
        print("ERL by interval:")
        for i, row in enumerate(scores):
            label = 'overall' if i == 0 else f'[{intervals[i-1]}, {intervals[i]})'
            print(f"  {label}: ERL={row[0]:.1f}, length^2/length={row[1]:.1f}")
    else:
        print(f"ERL = {scores[0]:.1f}  (sum l^2/sum l = {scores[1]:.1f})")


if __name__ == "__main__":
    main()
