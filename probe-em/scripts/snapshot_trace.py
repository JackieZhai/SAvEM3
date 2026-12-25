"""Export completed nodes from a stopped Probe-EM run for independent review."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def review_evidence(source, visited):
    """Only nodes recorded in the atomic checkpoint have complete evidence."""
    proposals = set()
    reasons, preparations = Counter(), Counter()
    resumed = source / "resumed_topology.json"
    if resumed.is_file():
        proposals.update(str(row["segment"]) for row in read_json(resumed) if row["rejected"])
    for node in visited:
        node = int(node)
        topology = source / f"topology_{node}.json"
        if topology.is_file():
            proposals.update(str(row["segment"]) for row in read_json(topology) if row["rejected"])
        for path in (source / f"temp_vis3d_{node}").glob("*_evidence.json"):
            for item in read_json(path):
                if item["paper_accepted"] and not item["is_connected"]:
                    proposals.add(str(item["neighbor_id"]))
                reasons.update(item["reasons"])
        preparation = source / f"temp_vis_{node}" / "preparation.json"
        if preparation.is_file():
            preparations.update(item.get("reason", item.get("status", "unknown"))
                                for item in read_json(preparation))
    return proposals, reasons, preparations


def snapshot_checkpoint(source, output, topology=False):
    """Save a review copy without changing the source checkpoint or its status."""
    from run_probe_em import NeuronTracer, atomic_json

    state = read_json(source / "trace_state.json")
    status = read_json(source / "status.json")
    if state["errors"] or not state["visited"]:
        raise ValueError("A snapshot needs an error-free completed node")
    seed = str(int(state["seed"]))
    if output.exists():
        raise FileExistsError(output)
    proposals, reasons, preparations = review_evidence(source, state["visited"])
    graph = nx.DiGraph()
    graph.add_nodes_from(state["accepted"])
    graph.add_edges_from(state["edges"])
    audit = []
    if topology:
        from probe_em.topology import candidate_topology

        config = read_json(source / "run_manifest.json")
        audit = [candidate_topology(int(uid), 0, config["seg_path"])
                 for uid in state["accepted"] if uid != seed]
        rejected = [str(row["segment"]) for row in audit if row["rejected"]]
        proposals.update(rejected)
        graph.remove_nodes_from(rejected)
        reachable = nx.descendants(graph, seed) | {seed}
        graph = graph.subgraph(reachable).copy()
        state.update(accepted=sorted(reachable, key=int), edges=list(graph.edges),
                     pending=[uid for uid in state["pending"] if uid in reachable],
                     topology_rejected=rejected)
    output.mkdir(parents=True, exist_ok=False)
    tracer = NeuronTracer("unused", "unused", device="cpu")
    tracer.all_merged_ids = set(map(int, state["accepted"]))
    tracer.graph = nx.relabel_nodes(graph, int)
    tracer.save_results(int(seed), output)
    if topology:
        atomic_json(output / "candidate_topology.json", audit)
    atomic_json(output / "trace_state.json", state)
    report = {
        "seed": seed,
        "source_results": str(source.resolve()),
        "source_status": status["status"],
        "completed_nodes": len(state["visited"]),
        "pending_ids": state["pending"],
        "accepted_ids": sorted(state["accepted"], key=int),
        "review_ids": sorted(proposals.difference(state["accepted"]), key=int),
        "asp_review_reasons": reasons,
        "preparation_counts": preparations,
    }
    atomic_json(output / "review.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Single seed result directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the review copy")
    parser.add_argument("--check-topology", action="store_true",
                        help="Recheck candidates against the segmentation in run_manifest.json")
    args = parser.parse_args()
    print(json.dumps(snapshot_checkpoint(args.source, args.output_dir, args.check_topology), indent=2))


if __name__ == "__main__":
    main()
