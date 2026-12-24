"""Open Fish-X LC-NE Test examples, its full overview, or a custom window manifest."""
import argparse
import json
from pathlib import Path
import sys
import threading
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Shared SAEM² and SAvEM³ packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe_em.fish_x_lc_ne import DATASET_NAME, prepare_dataset, review_folder
from probe_em.emneuron_models import IMAGE_PRESETS
from probe_em.model_catalog import PRESETS, WindowModels
from probe_em.sam2_acceleration import RUNTIMES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--dataset', choices=['examples', 'full', 'nuclei'],
                        help='Fish-X LC-NE Test: bundled examples (default), linked overview and nuclei, or raw-only nucleus review')
    source.add_argument('--windows', type=Path, help='Custom local window manifest JSON')
    parser.add_argument('--data-root', type=Path, help='Extracted full dataset directory containing zfishlc_*')
    parser.add_argument('--prepare-only', action='store_true', help='Prepare and validate data without starting the viewer')
    parser.add_argument('--no-starter-session', action='store_true',
                        help='Do not seed saved example prompts and traces into a fresh output directory')
    parser.add_argument('--model', choices=[*PRESETS, *IMAGE_PRESETS, 'microsam2', 'sam2'],
                        help='Initial neuron model (P2 when available, otherwise MicroSAM2 Tiny). A checkpoint alone selects local SAM2.')
    parser.add_argument('--emneuron-dir', type=Path,
                        help='Enable SAEM² section prediction and box tracking with the extracted SAvEM3-models directory')
    parser.add_argument('--saem2-feature-cache', type=Path,
                        help='Optional disk cache for ViT-H features (about 24 MiB per distinct section crop)')
    parser.add_argument('--saem2-tracker', choices=['auto', 'sam2-tiny', 'microsam2-tiny', 'adjacent'], default='auto',
                        help='Track masks across Z to place boxes for SAEM². The default uses SAM2 Tiny when available. '
                             'Choose adjacent to estimate motion without SAM2 weights.')
    parser.add_argument('--model-dir', type=Path, help='Model cache (default: ~/.cache/probe-em/models)')
    parser.add_argument('--checkpoint', help='Use a local checkpoint instead of downloading weights')
    parser.add_argument('--model-config', help='Hydra config for a custom SAM2 checkpoint')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--sam2-runtime', choices=RUNTIMES, default='auto',
                        help='Device-aware inference (default), original PyTorch, or an exported ONNX encoder')
    parser.add_argument('--sam2-onnx-dir', type=Path, help='One validated export or a folder of per-model exports')
    parser.add_argument('--onnx-provider', choices=['cpu', 'coreml', 'cuda', 'directml'], default='cpu')
    parser.add_argument('--onnx-threads', type=int, default=0)
    parser.add_argument('--feature-cache-mb', type=float,
                        help='Override the feature cache in MiB for process windows and nucleus workers')
    parser.add_argument('--propagate-max-slices', type=int, default=64)
    parser.add_argument('--propagate-radius', type=int, default=4)
    parser.add_argument('--nuclei-box-size', type=int, default=384, help='Nucleus XY crop width in 32 nm voxels')
    parser.add_argument('--nuclei-max-radius', type=int, default=256, help='Maximum sections in each direction from a nucleus center')
    parser.add_argument('--nuclei-block-slices', type=int, default=16, help='New Z sections per block when tracing a nucleus')
    parser.add_argument('--nuclei-empty-sections', type=int, default=2, help='Consecutive empty sections that stop nucleus propagation')
    parser.add_argument('--nuclei-auto-run', action=argparse.BooleanOptionalAction, default=True,
                        help='Queue each click or P immediately. Disable to mark centers first and start with V.')
    parser.add_argument('--nuclei-workers', type=int, choices=range(1, 9), default=2,
                        help='Maximum concurrent SAM2 nucleus processes. Each loads its own predictors.')
    parser.add_argument('--no-align-z', action='store_true')
    parser.add_argument('--max-voxels', type=int, default=128_000_000)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--overview-cache', type=Path, help='Disk cache for requested whole-volume chunks')
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args(argv)
    if args.windows and args.data_root:
        parser.error('--data-root belongs to --dataset full or nuclei, not --windows')
    output = args.output_dir.expanduser().resolve()
    supplied_dataset = args.windows is None
    try:
        manifest = (prepare_dataset(args.dataset or 'examples', output/'dataset', args.data_root)
                    if supplied_dataset else args.windows.expanduser().resolve())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    from probe_em.window_browser import WindowCollection, read_windows, serve_windows
    windows, initial = read_windows(manifest)
    if supplied_dataset:
        print(f'{DATASET_NAME}: {args.dataset or "examples"}; {len(windows)} views', flush=True)
    if args.prepare_only:
        print(f'Window manifest: {manifest}', flush=True)
        return

    import neuroglancer
    import numpy as np
    from demo import build_viewer
    from probe_em.demo_alignment import map_points
    from probe_em.precomputed_files import PrecomputedFiles
    from probe_em.overview import attach_overview_tracing, build_overview
    from probe_em.viewer_status import attach_toolbar_status
    neuroglancer.set_server_bind_address(bind_address=args.bind, bind_port=0)
    output.mkdir(parents=True, exist_ok=True)
    volumes = PrecomputedFiles(args.overview_cache or output/'overview_cache')
    overview_info = {}
    for index, item in enumerate(windows):
        if item['kind'] == 'overview':
            overview_info[index] = {
                kind: volumes.register(f'overview_{index}_{kind}', item[kind+'_path'],
                                       resolution=item.get('raw_resolution') if kind == 'raw' else None)
                for kind in ('raw', 'seg') if item.get(kind+'_path')}
            overview_info[index]['images'] = {
                name: (volumes.register(f'overview_{index}_image_{number}', path),
                       f'overview_{index}_image_{number}')
                for number, (name, path) in enumerate(item['image_layers'].items())}
            overview_info[index]['labels'] = {
                name: (volumes.register(f'overview_{index}_label_{number}', path),
                       f'overview_{index}_label_{number}')
                for number, (name, path) in enumerate(item['label_layers'].items())}
    try:
        models = WindowModels(args.model, args.checkpoint, args.model_config, args.model_dir,
                              emneuron_dir=args.emneuron_dir, saem2_feature_cache=args.saem2_feature_cache,
                              device=args.device, saem2_tracker=args.saem2_tracker,
                              sam2_runtime=args.sam2_runtime, onnx_dir=args.sam2_onnx_dir,
                              onnx_provider=args.onnx_provider, onnx_threads=args.onnx_threads,
                              feature_cache_mb=args.feature_cache_mb)
        if not (args.model or args.checkpoint or args.model_config) and 'saem2-profile' in models.labels:
            models.initial = 'saem2-profile'
        model = models.get(models.initial)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f'Prediction model: {models.labels[models.initial]} ({model.runtime_label})', flush=True)

    def build(index, item):
        folder = review_folder(output, item, index, supplied_dataset=supplied_dataset)
        if item['kind'] == 'overview':
            sources = {kind: f'precomputed://{url}data/overview_{index}_{kind}'
                       for kind in ('raw', 'seg') if item.get(kind+'_path')}
            viewer, report = build_overview(item, windows, overview_info[index].get('raw'), overview_info[index]['seg'],
                                           sources.get('raw'), sources['seg'], image_sources={
                                               name: (info, f'precomputed://{url}data/{mount}')
                                               for name, (info, mount) in overview_info[index]['images'].items()},
                                           label_sources={
                                               name: (info, f'precomputed://{url}data/{mount}')
                                               for name, (info, mount) in overview_info[index]['labels'].items()})
            if item.get('review_mode') == 'nuclei':
                from probe_em.nuclei import NucleusOptions, NucleusRaw
                from probe_em.nucleus_session import NucleusSession
                raw = NucleusRaw(sources['raw'], overview_info[index]['raw'])
                nucleus_model = models.get(models.video_initial)
                if item.get('nuclei_starter') and not args.no_starter_session:
                    from probe_em.nucleus_example import seed_nuclei_review
                    seed_nuclei_review(item['nuclei_starter'], folder/'interactive', raw, item['raw_path'])
                NucleusSession(viewer, raw, nucleus_model, folder/'interactive', item['raw_path'],
                    options=NucleusOptions(box_size=args.nuclei_box_size, max_radius=args.nuclei_max_radius,
                        block_slices=args.nuclei_block_slices, empty_sections=args.nuclei_empty_sections),
                    auto_run=args.nuclei_auto_run, workers=args.nuclei_workers,
                    publish_labels=lambda path: volumes.publish(url, path))
                with viewer.txn() as state:
                    state.layers['lc'].visible = False
                    state.layers['test_windows'].visible = False
                report['interactive'] = dict(enabled=True, mode='nuclei', backend=nucleus_model.backend,
                                             preset=nucleus_model.preset,
                                             resolution_xyz_nm=[32, 32, 30],
                                             workers=args.nuclei_workers, auto_run=args.nuclei_auto_run)
            elif supplied_dataset or item.get('review_mode') == 'neurons':
                patches = []
                if not item.get('raw_path'):
                    for number, entry in enumerate(windows):
                        if entry['kind'] == 'roi':
                            mount = f'patch_{index}_{number}'
                            path = Path(entry['local_dir'])/'raw'
                            volumes.register(mount, path)
                            patches.append((path, f'precomputed://{url}data/{mount}'))
                # Patch-only and full overviews share coordinates, but use different raw sources.
                review_dir = folder/('patches/interactive' if patches else 'interactive')
                session = attach_overview_tracing(viewer, report, model, review_dir,
                    raw_path=item.get('raw_path'), raw_url=sources.get('raw'), patches=patches,
                    propagation_radius=args.propagate_radius, propagation_max_slices=args.propagate_max_slices)
                if item.get('overview_tracing') and not args.no_starter_session:
                    from probe_em.overview_example import OverviewExample
                    viewer.probe_em_overview_example = OverviewExample(
                        viewer, report, item['overview_tracing'], lambda path: volumes.publish(url, path))
                if item.get('nuclei_starter') and not args.no_starter_session:
                    from probe_em.nucleus_example import NucleiExample
                    session.nuclei_example = NucleiExample(session, item['nuclei_starter'],
                        folder/'nuclei_example', lambda path: volumes.publish(url, path))
            publish(viewer, report, folder, item, index)
            return viewer
        viewer, report = build_viewer(item['local_dir'], item.get('traced_ids', []), item['seed'],
            folder/'reviews', args.max_voxels, align_z=not args.no_align_z,
            align_field=item.get('align_field') if not args.no_align_z else None,
            align_cache=folder/'alignment', mesh_cache=folder/'meshes',
            image_layers=item['image_layers'], label_layers=item['label_layers'],
            interactive=dict(model=model, backend=model.backend, preset=model.preset,
                             output_dir=folder/'interactive', propagation_radius=args.propagate_radius,
                             propagation_max_slices=args.propagate_max_slices,
                             starter_session=None if args.no_starter_session else item.get('starter_session')))
        session = viewer.probe_em_interactive
        try:
            with viewer.txn() as state:
                state.title = item['name']
                position = np.asarray(item.get('position_xyz', state.position), float)
                if 'position_xyz' in item:
                    if position.shape != (3,) or not np.isfinite(position).all():
                        raise ValueError('position_xyz must be three finite native voxel coordinates')
                    if np.any(position-session.offset < 0) or np.any(position-session.offset >= session.raw.shape):
                        raise ValueError('Initial position is outside this window')
                    position[2] = np.floor(position[2])
                    if session.mode['aligned']:
                        position = map_points(session.field, [position])[0]
                    position[2] += .5
                    state.position = position
                z = int(np.floor(position[2]))
                session.propagation_range = [max(int(session.offset[2]), z-args.propagate_radius),
                                              min(int(session.offset[2])+session.raw.shape[2]-1, z+args.propagate_radius)]
                state.cross_section_scale = item.get('cross_section_scale', max(session.raw.shape[:2])/470)
                state.projection_scale = item.get('projection_scale', max(session.raw.shape[:2])*1.6)
                state.projection_orientation = [.2, .3, 0, .9327379053088815]
                state.show_axis_lines = True
                state.show_default_annotations = False
                if 'visible_layers' in item:
                    names = {layer.name for layer in state.layers}
                    if set(item['visible_layers'])-names:
                        raise ValueError('visible_layers contains an unknown layer')
                    for name in (*item['image_layers'], *item['label_layers']):
                        state.layers[name].visible = name in item['visible_layers']
                for name, color in item.get('colors', {}).items():
                    if name not in item['label_layers']:
                        raise ValueError('Color entries must name auxiliary label layers')
                    state.layers[name].segment_colors = {'1': color}
                    state.layers[name].selected_alpha = .22 if name == 'ground_truth' else .35
                    state.layers[name].object_alpha = .35 if name == 'ground_truth' else .8
            from probe_em.starter_session import restore_starter_view
            if not restore_starter_view(session, viewer.probe_em_starter_state):
                session.status('Click a point or drag a box in XY. Turn Auto trace off for combined prompts with I or V.')
            report['interactive']['propagation_range_inclusive'] = session.propagation_range
            publish(viewer, report, folder, item, index)
        except BaseException:
            session.close()
            raise
        return viewer

    def publish(viewer, report, folder, item, index):
        attach_toolbar_status(viewer)
        report['window'] = item['name']
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        (folder/'viewer_url.txt').write_text(url+f'#window={index}\n', encoding='utf-8')
        (folder/'neuroglancer_url.txt').write_text(viewer.get_viewer_url()+'\n', encoding='utf-8')

    collection = WindowCollection(windows, build, initial, models=models,
                                  dataset_name=DATASET_NAME if supplied_dataset else None)
    server, url = serve_windows(collection, args.bind, args.port, volumes=volumes)
    (output/'viewer_url.txt').write_text(url+'\n')
    print(f'SAEM² and SAvEM³ window browser: {url}', flush=True)
    collection.request(initial)
    if args.open:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        collection.close()
        server.shutdown()
        server.server_close()
        neuroglancer.stop()


if __name__ == '__main__':
    main()
