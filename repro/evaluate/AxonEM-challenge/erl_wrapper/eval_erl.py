import os
import numpy as np
from data_io import read_vol, write_vol, mkdir

def compute_segment_lut_tile(
    seg_path_format, zran, yran, xran, pts, output_path_format, factor=[1, 2048, 2048]
):
    for z in zran:
        mkdir(output_path_format % (z, 0, 0), 'parent')
        for y in yran:
            for x in xran:
                sn = output_path_format % (z, y, x)
                if not os.path.exists(sn):
                    seg = read_vol(seg_path_format % (z, y, x))
                    sz = seg.shape
                    ind = (pts[:, 0] >= z * factor[0]) * (
                        pts[:, 0] < z * factor[0] + sz[0]
                    )
                    ind = ind * (pts[:, 1] >= y * factor[1]) * (
                        pts[:, 1] < y * factor[1] + sz[1]
                    )
                    ind = ind * (pts[:, 2] >= x * factor[2]) * (
                        pts[:, 2] < x * factor[2] + sz[2]
                    )
                    val = seg[
                        pts[ind, 0] - z * factor[0], pts[ind, 1] - y * factor[1],
                        pts[ind, 2]  - x * factor[2]]
                    write_vol(sn, [ind, val], ["ind", "val"])


def compute_segment_lut_tile_combine(zran, yran, xran, output_path_format):
    out = None
    for z in zran:
        for y in yran:
            for x in xran:
                ind, val = read_vol(output_path_format % (z, y, x))
                if out is None:
                    out = np.zeros(ind.shape).astype(val.dtype)
                out[ind] = val
    return out

def compute_segment_lut(
    segment, node_position, mask=None, chunk_num=1, data_type=np.uint64
):
    """Sample labels at skeleton nodes in ZYX order, optionally in HDF5 slabs."""
    if chunk_num < 1 or (chunk_num > 1 and not isinstance(segment, (str, os.PathLike))):
        raise ValueError("Chunked evaluation requires an HDF5 file and a positive chunk count")
    if np.any(node_position < 0):
        raise ValueError("Skeleton node outside the volume")
    node_lut = np.zeros(len(node_position), dtype=data_type)
    mask_ids = []
    start_z = 0
    for chunk_id in range(chunk_num):
        seg = (read_vol(segment, None, chunk_id, chunk_num)
               if isinstance(segment, (str, os.PathLike)) else segment)
        if not isinstance(seg, np.ndarray) or seg.ndim != 3 or seg.dtype.kind not in "ui" or np.any(seg < 0):
            raise ValueError("Expected a ZYX volume of nonnegative integer labels")
        last_z = start_z + seg.shape[0]
        ind = (node_position[:, 0] >= start_z) & (node_position[:, 0] < last_z)
        pts = node_position[ind]
        if np.any(pts[:, 1:] >= seg.shape[1:]):
            raise ValueError("Skeleton node outside the volume")
        node_lut[ind] = seg[pts[:, 0] - start_z, pts[:, 1], pts[:, 2]]
        if mask is not None:
            mask_z = (read_vol(mask, None, chunk_id, chunk_num)
                      if isinstance(mask, (str, os.PathLike)) else mask[start_z:last_z])
            if mask_z.shape != seg.shape:
                raise ValueError("Expected a mask matching the segmentation shape")
            mask_ids.append(seg[mask_z > 0])
        start_z = last_z
    if np.any(node_position[:, 0] >= start_z):
        raise ValueError("Skeleton node outside the volume")
    if not mask_ids:
        return node_lut, np.empty(0, dtype=data_type)
    node_ids = np.unique(node_lut)
    return node_lut, np.concatenate([ids[np.isin(ids, node_ids)] for ids in mask_ids])


def compute_erl(
    gt_graph,
    node_segment_lut,
    mask_segment_id=None,
    merge_threshold=0,
    erl_intervals=None,
):
    """
    The function `compute_erl` calculates the expected run length (ERL) scores for a given ground truth
    graph and node segment lookup table.

    :param gt_graph: The ground truth graph, which represents the true structure of the data. It is
    typically represented as a networkx graph
    :param node_segment_lut: A list of dictionaries where each dictionary represents a mapping between
    node IDs and segment IDs. Each dictionary corresponds to a different segment of the graph
    :param mask_segment: segment ids that have false merges with non-background segments
    :return: a list of scores.
    """

    return expected_run_length(
        skeletons=gt_graph,
        skeleton_id_attribute="skeleton_id",
        edge_length_attribute="length",
        node_segment_lut=node_segment_lut,
        mask_segment_id=mask_segment_id,
        merge_threshold=merge_threshold,
        erl_intervals=erl_intervals,
        skeleton_position_attributes=["z", "y", "x"],
    )


# copy from https://github.com/funkelab/funlib.evaluate/blob/master/funlib/evaluate/run_length.py
def expected_run_length(
    skeletons,
    skeleton_id_attribute,
    edge_length_attribute,
    node_segment_lut,
    mask_segment_id=None,
    merge_threshold=0,
    erl_intervals=None,
    skeleton_lengths=None,
    skeleton_position_attributes=None,
    return_merge_split_stats=False,
):
    """Compute the expected run-length on skeletons, given a segmentation in
    the form of a node -> segment lookup table.

    Args:

        skeletons:

            A networkx-like graph.

        skeleton_id_attribute:

            The name of the node attribute containing the skeleton ID.

        edge_length_attribute:

            The name of the edge attribute for the length of an edge. If
            `skeleton_position_attributes` is given, the lengthes will be
            computed from the node positions and stored in this attribute. If
            `skeleton_position_attributes` is not given, it is assumed that the
            lengths are already stored in `edge_length_attribute`.

            The latter use case allows to precompute the the edge lengths using
            function `get_skeleton_lengths` below, and reuse them for
            subsequent calls with different `node_segment_lut`s.

        node_segment_lut:

            A dictionary mapping node IDs to segment IDs.

        skeleton_lengths (optional):

            A dictionary from skeleton IDs to their length. Has to be given if
            precomputed edge lengths are to be used (see argument
            `edge_length_attribute`).

        skeleton_position_attributes (optional):

            A list of strings with the names of the node attributes for the
            spatial coordinates.

        return_merge_split_stats (optional):

            If ``True``, return a dictionary with additional split/merge stats
            together with the run length, i.e., ``(run_length, stats)``.

            The merge stats are a dictionary mapping segment IDs to a list of
            skeleton IDs that got merged.

            The split stats are a dictionary mapping skeleton IDs to pairs of
            segment IDs, one pair for each split along the skeleton edges.
    """
    if skeleton_position_attributes is not None:
        if skeleton_lengths is not None:
            raise ValueError(
                "If skeleton_position_attributes is given, skeleton_lengths"
                "should not be given"
            )

        skeleton_lengths = get_skeleton_lengths(
            skeletons,
            skeleton_position_attributes,
            skeleton_id_attribute,
            store_edge_length=edge_length_attribute,
        )

    res = evaluate_skeletons(
        skeletons,
        skeleton_id_attribute,
        node_segment_lut,
        mask_segment_id,
        merge_threshold,
        return_merge_split_stats=return_merge_split_stats,
    )

    if return_merge_split_stats:
        skeleton_scores, merge_split_stats = res
    else:
        skeleton_scores = res

    skeleton_erls = {}
    for skeleton_id, scores in skeleton_scores.items():
        skeleton_length = skeleton_lengths[skeleton_id]
        skeleton_erl = 0
        correct_edges_length = 0
        for segment_id, correct_edges in scores.correct_edges.items():
            correct_edges_length = np.sum(
                [skeletons.edges[e][edge_length_attribute] for e in correct_edges]
            )

            skeleton_erl += correct_edges_length * (
                correct_edges_length / skeleton_length
            )
        skeleton_erls[skeleton_id] = skeleton_erl

    skeleton_lengths = np.array(list(skeleton_lengths.values()))
    skeleton_erls = np.array(list(skeleton_erls.values()))
    erl_weighted = skeleton_lengths * skeleton_erls
    skel_weighted = skeleton_lengths * skeleton_lengths
    skeleton_length_all = skeleton_lengths.sum()
    erl_all = (erl_weighted / skeleton_length_all).sum()
    skel_all = (skel_weighted / skeleton_length_all).sum()

    if erl_intervals is not None:
        erl = np.zeros([len(erl_intervals), 2])
        erl[0] = [erl_all, skel_all]
        for i in range(1, len(erl_intervals)):
            skeleton_index = (skeleton_lengths >= erl_intervals[i - 1]) * (
                skeleton_lengths < erl_intervals[i]
            )
            selected_length = skeleton_lengths[skeleton_index].sum()
            erl[i, 0] = sum(erl_weighted[skeleton_index] / selected_length)
            erl[i, 1] = sum(skel_weighted[skeleton_index] / selected_length)
    else:
        erl = [erl_all, skel_all]

    if return_merge_split_stats:
        return erl, merge_split_stats
    else:
        return erl


def get_skeleton_lengths(
    skeletons,
    skeleton_position_attributes,
    skeleton_id_attribute,
    store_edge_length=None,
):
    """Get the length of each skeleton in the given graph.

    Args:

        skeletons:

            A networkx-like graph.

        skeleton_position_attributes:

            A list of strings with the names of the node attributes for the
            spatial coordinates.

        skeleton_id_attribute:

            The name of the node attribute containing the skeleton ID.

        store_edge_length (optional):

            If given, stores the length of an edge in this edge attribute.
    """

    node_positions = {
        node: np.array(
            [skeletons.nodes[node][d] for d in skeleton_position_attributes],
            dtype=np.float32,
        )
        for node in skeletons.nodes()
    }

    skeleton_lengths = {}
    for u, v, data in skeletons.edges(data=True):
        skeleton_id = skeletons.nodes[u][skeleton_id_attribute]

        if skeleton_id not in skeleton_lengths:
            skeleton_lengths[skeleton_id] = 0

        pos_u = node_positions[u]
        pos_v = node_positions[v]

        length = np.linalg.norm(pos_u - pos_v)

        if store_edge_length:
            data[store_edge_length] = length
        skeleton_lengths[skeleton_id] += length

    return skeleton_lengths


class SkeletonScores:
    def __init__(self):
        self.ommitted = 0
        self.split = 0
        self.merged = 0
        self.correct = 0
        self.correct_edges = {}


def evaluate_skeletons(
    skeletons,
    skeleton_id_attribute,
    node_segment_lut,
    mask_segment_id,
    merge_threshold,
    return_merge_split_stats=False,
):
    # find all merging segments (skeleton edges on merging segments will be
    # counted as wrong)

    # pairs of (skeleton, segment), one for each node
    skeleton_segment_all = np.array(
        [
            [data[skeleton_id_attribute], node_segment_lut[n]]
            for n, data in skeletons.nodes(data=True)
        ], dtype=np.uint64
    )

    # unique pairs of (skeleton, segment)
    skeleton_segment, count = np.unique(
        skeleton_segment_all, axis=0, return_counts=True
    )

    ### find segments that cover more than one gt skeleton
    # AxonEM paper: only count the pairs that have intersections
    # more than merge_threshold amount of voxels
    skeleton_segment_big = skeleton_segment[count >= merge_threshold]
    # number of times that a segment was mapped to a skeleton
    segments, num_segment_skeletons = np.unique(
        skeleton_segment_big[:, 1], return_counts=True
    )
    # all segments that merge at least two skeletons
    merging_segments = segments[num_segment_skeletons > 1]

    if mask_segment_id is not None:
        mask_id, mask_count = np.unique(mask_segment_id, return_counts=True)
        merging_segments = np.unique(
            np.concatenate([merging_segments, mask_id[mask_count > merge_threshold]])
        )

    merging_segments_mask = np.isin(skeleton_segment[:, 1], merging_segments)
    merged_skeletons = skeleton_segment[:, 0][merging_segments_mask]
    merging_segments = set(merging_segments)
    merges = {}
    splits = {}

    if return_merge_split_stats:
        merged_segments = skeleton_segment[:, 1][merging_segments_mask]

        for segment, skeleton in zip(merged_segments, merged_skeletons):
            if segment not in merges:
                merges[segment] = []
            merges[segment].append(skeleton)

    merged_skeletons = set(np.unique(merged_skeletons))

    skeleton_scores = {}

    for u, v in skeletons.edges():
        skeleton_id = skeletons.nodes[u][skeleton_id_attribute]
        segment_u = node_segment_lut[u]
        segment_v = node_segment_lut[v]

        if skeleton_id not in skeleton_scores:
            scores = SkeletonScores()
            skeleton_scores[skeleton_id] = scores
        else:
            scores = skeleton_scores[skeleton_id]

        if segment_u == 0 or segment_v == 0:
            scores.ommitted += 1
            continue

        if segment_u != segment_v:
            scores.split += 1
            if return_merge_split_stats:
                if skeleton_id not in splits:
                    splits[skeleton_id] = []
                splits[skeleton_id].append((segment_u, segment_v))
            continue

        # segment_u == segment_v != 0
        segment = segment_u

        # potentially merged edge?
        if skeleton_id in merged_skeletons:
            if segment in merging_segments:
                scores.merged += 1
                continue

        scores.correct += 1

        if segment not in scores.correct_edges:
            scores.correct_edges[segment] = []
        scores.correct_edges[segment].append((u, v))

    if return_merge_split_stats:
        merge_split_stats = {"merge_stats": merges, "split_stats": splits}

        return skeleton_scores, merge_split_stats

    else:
        return skeleton_scores
