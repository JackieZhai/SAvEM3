"""Create AxonEM skeleton graphs from integer reference labels in ZYX order."""
import argparse
from collections.abc import Mapping

import networkx as nx
import numpy as np

from data_io import read_vol, write_pkl


def skeletonize(labels, scale=4, const=500, obj_ids=None, dust_size=100, res=(32, 32, 30), num_thread=1):
    """Run Kimimaro on the selected objects using the volume's ZYX spacing."""
    import kimimaro

    if labels.ndim != 3 or labels.dtype.kind not in "ui" or np.any(labels < 0):
        raise ValueError("Expected a ZYX array of nonnegative integer labels")
    if obj_ids is None:
        ids = np.unique(labels)
        obj_ids = ids[ids > 0].tolist()
    if not obj_ids:
        raise ValueError("Select at least one foreground label")
    return kimimaro.skeletonize(
        labels,
        teasar_params={
            "scale": scale,
            "const": const,
            "pdrf_exponent": 4,
            "pdrf_scale": 100000,
            "soma_detection_threshold": 1100,
            "soma_acceptance_threshold": 3500,
            "soma_invalidation_scale": 1.0,
            "soma_invalidation_const": 300,
            "max_paths": 50,
        },
        object_ids=obj_ids,
        dust_threshold=dust_size,
        anisotropy=res,
        fix_branching=True,
        fix_borders=True,
        progress=True,
        parallel=num_thread,
        parallel_chunk_size=100,
    )


def node_edge_to_networkx(nodes, edges, skeleton_resolution=None, return_all_nodes=False, data_type=np.float64):
    """Combine ZYX point arrays and local edge indices into one zero-based graph."""
    graph = nx.Graph()
    all_nodes = []
    for skeleton_id, (points, links) in enumerate(zip(nodes, edges)):
        if not len(links):
            continue
        coords = np.asarray(points, dtype=data_type)
        if skeleton_resolution is not None:
            coords = coords * skeleton_resolution
        offset = len(graph)
        for i, (z, y, x) in enumerate(coords):
            graph.add_node(offset + i, skeleton_id=skeleton_id, z=z, y=y, x=x)
        graph.add_edges_from((offset + int(u), offset + int(v)) for u, v in links)
        if return_all_nodes:
            all_nodes.append(coords)
    if not graph.number_of_edges():
        raise ValueError("No skeleton edges found. Check the selected labels and dust size")
    return (graph, np.vstack(all_nodes)) if return_all_nodes else graph


def skeleton_to_networkx(skeletons, skeleton_resolution=None, return_all_nodes=False, data_type=np.float64):
    """Accept the Kimimaro label mapping or an iterable of skeleton objects."""
    items = list(skeletons.values() if isinstance(skeletons, Mapping) else skeletons)
    return node_edge_to_networkx(
        (item.vertices for item in items), (item.edges for item in items),
        skeleton_resolution, return_all_nodes, data_type,
    )


def get_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--seg-path", required=True, help="Reference instance volume")
    parser.add_argument("-r", "--seg-resolution", default="30,6,6", help="ZYX spacing in nm, e.g. 30,8,8")
    parser.add_argument("-d", "--dust-size", type=int, default=100, help="Minimum component size in voxels")
    parser.add_argument("-o", "--output-path", default="out.pkl")
    parser.add_argument("-i", "--seg-index", default="-1", help="Comma-separated IDs or -1 for all labels")
    parser.add_argument("--output-type", choices=["skeleton", "networkx", "erl"], default="skeleton",
                        help="Kimimaro objects, a NetworkX graph, or graph and resolution for erl.py")
    args = parser.parse_args()
    try:
        args.seg_resolution = [float(x) for x in args.seg_resolution.replace("x", ",").split(",")]
        args.seg_index = None if args.seg_index == "-1" else [int(x) for x in args.seg_index.split(",")]
    except ValueError:
        parser.error("Provide numeric ZYX spacing and integer segment IDs")
    if len(args.seg_resolution) != 3 or not all(np.isfinite(v) and v > 0 for v in args.seg_resolution):
        parser.error("Provide three positive, finite ZYX voxel sizes")
    if args.dust_size < 0 or (args.seg_index is not None and min(args.seg_index) < 1):
        parser.error("Provide nonnegative dust size and positive segment IDs")
    return args


def main():
    args = get_arguments()
    skeletons = skeletonize(read_vol(args.seg_path), obj_ids=args.seg_index,
                            dust_size=args.dust_size, res=args.seg_resolution)
    if args.output_type == "skeleton":
        write_pkl(args.output_path, skeletons)
    else:
        # Kimimaro already scaled each vertex to physical coordinates.
        graph = skeleton_to_networkx(skeletons)
        content = [graph, args.seg_resolution] if args.output_type == "erl" else graph
        write_pkl(args.output_path, content)


if __name__ == "__main__":
    main()
