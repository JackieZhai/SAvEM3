"""Check instance metrics and the bundled AxonEM entry point on small ZYX arrays."""
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest

from repro.evaluate.dense_eval import main, metrics
from repro.volume import save_volume


def test_dense_scores_only_supplied_predictions(tmp_path, capsys, monkeypatch):
    pytest.importorskip("skimage.metrics")
    labels = np.zeros((2, 4, 6), np.uint64)
    labels[:, :2, 2:] = 2**63 + 1
    labels[:, 2:, 2:] = 2**63 + 2
    prediction = tmp_path / "instances.hdf"
    save_volume(prediction, labels)
    monkeypatch.setattr(sys, "argv", ["dense_eval", "--gt", str(prediction),
                                     "--preds", str(prediction), "--names", "identical"])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    name, *values = lines[-1].split()
    assert name == "identical"
    np.testing.assert_allclose([float(v) for v in values], np.zeros(4))
    merged = (labels > 0).astype(np.uint32)
    assert metrics(labels, merged)[1] > 0


@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_dense_rejects_invalid_labels_before_casting(dtype):
    gt = np.ones((2, 2, 3), np.uint8)
    with pytest.raises(ValueError, match="nonnegative integers"):
        metrics(gt, np.full(gt.shape, -1, dtype=dtype))


@pytest.mark.parametrize("suffix,chunks", [(".h5", 1), (".hdf", 2), (".hdf5", 3), (".tif", 1)])
def test_erl_reads_segmentation_and_counts_split_edges(tmp_path, suffix, chunks, monkeypatch):
    nx = pytest.importorskip("networkx")
    monkeypatch.delenv("SAVEM3_AXONEM_ROOT", raising=False)
    graph = nx.path_graph(3)
    for node in graph:
        graph.nodes[node].update(skeleton_id=1, z=30 * node, y=8, x=8)
    stats = tmp_path / "skel_stats.p"
    with stats.open("wb") as stream:
        pickle.dump(graph, stream)
        pickle.dump([30, 8, 8], stream)
    labels = np.full((3, 5, 6), 2**32 + 1, np.uint64)
    labels[2] = 1
    prediction = tmp_path / ("instances" + suffix)
    if suffix == ".tif":
        pytest.importorskip("tifffile").imwrite(prediction, labels, photometric="minisblack")
    else:
        save_volume(prediction, labels)
    script = Path(__file__).resolve().parents[1] / "repro" / "evaluate" / "erl.py"
    result = subprocess.run([sys.executable, str(script), "--seg", str(prediction),
                             "--gt-stats", str(stats), "--num-chunk", str(chunks)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    # One intact 30 nm edge on a 60 nm skeleton contributes 30**2 / 60 nm.
    assert "ERL = 15.0" in result.stdout


def test_erl_positions_follow_node_ids_instead_of_graph_insertion_order():
    nx = pytest.importorskip("networkx")
    from repro.evaluate.erl import node_positions_voxel

    graph = nx.Graph()
    for node in [2, 0, 1]:
        graph.add_node(node, skeleton_id=5, z=30 * node, y=8, x=80000)
    np.testing.assert_array_equal(node_positions_voxel(graph, (30, 8, 8)),
                                  [[0, 1, 10000], [1, 1, 10000], [2, 1, 10000]])
    graph.remove_node(0)
    with pytest.raises(ValueError, match="zero-based"):
        node_positions_voxel(graph, (30, 8, 8))


def test_erl_skeleton_export_preserves_coordinates_and_resolution(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import importlib.util
    from repro.evaluate.erl import node_positions_voxel

    pytest.importorskip("networkx")
    root = Path(__file__).resolve().parents[1] / "repro/evaluate/AxonEM-challenge/erl_wrapper"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("axonem_skeleton", root / "skeleton.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "stats.p"
    monkeypatch.setattr(sys, "argv", ["skeleton", "--seg-path", "seg.h5", "--output-type", "erl",
                                     "--output-path", str(path), "--seg-resolution", "30x8x8"])
    monkeypatch.setattr(module, "read_vol", lambda _: np.zeros((1, 1, 1), np.uint32))
    skeletons = {
        42: SimpleNamespace(vertices=np.array([[30, 0, 72000], [60, 0, 72000]]), edges=[[0, 1]]),
        50: SimpleNamespace(vertices=np.array([[60, 8, 72000], [90, 8, 72000]]), edges=[[0, 1]]),
    }
    monkeypatch.setattr(module, "skeletonize", lambda *args, **kwargs: skeletons)
    module.main()
    with path.open("rb") as stream:
        graph, spacing = pickle.load(stream), pickle.load(stream)
    assert spacing == [30, 8, 8]
    assert set(graph.edges) == {(0, 1), (2, 3)}
    np.testing.assert_array_equal(node_positions_voxel(graph, spacing),
                                  [[1, 0, 9000], [2, 0, 9000], [2, 1, 9000], [3, 1, 9000]])
