"""Portable Fish-X nucleus reviews and a read-only overlay for neuron tracing."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import neuroglancer
import numpy as np

from probe_em.fish_x_lc_ne import DATASET_NAME
from probe_em.nuclei import RESOLUTION
from probe_em.nucleus_labels import SAVED, NucleusLabels, NucleusLabelVolume, write_label_volume
from probe_em.nucleus_review import NucleusReview
from probe_em.review_objects import write_json


def seed_nuclei_review(source, destination, raw, raw_source):
    """Validate all masks and merged IDs, then publish only into an empty review."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        return False
    manifest = json.loads((source/'nuclei.json').read_text(encoding='utf-8'))
    if manifest.get('context', {}).get('source') != DATASET_NAME or manifest.get('pending'):
        raise ValueError('Expected a portable, completed Fish-X nucleus review')
    manifest['context']['source'] = str(raw_source)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix='.nuclei-', dir=destination.parent) as work:
        staging = Path(work)/'review'
        staging.mkdir()
        for item in manifest['objects']:
            for record in (item, *item.get('merged', ())):
                name = record['prediction_dir']
                folder = (source/name).resolve()
                if folder.parent != source or folder.name != name:
                    raise ValueError('Invalid nucleus example path')
                (staging/name).mkdir()
                for filename in ('prediction.npz', 'metadata.json', 'accepted.json'):
                    path = folder/filename
                    if path.is_symlink():
                        raise ValueError('Invalid nucleus example file')
                    shutil.copyfile(path, staging/name/filename)
        write_json(staging/'nuclei.json', manifest)
        review = NucleusReview(staging, raw, raw_source)
        if not review.objects or len(review.objects) != len(review.items):
            raise ValueError('Expected saved nuclei')
        if destination.exists():
            if any(destination.iterdir()):
                return False
            destination.rmdir()
        staging.rename(destination)
    return True


class NucleiExample:
    """Generate the example pyramid once on demand, outside the tracing queue."""

    def __init__(self, session, source, directory, publish):
        self.session, self.source, self.directory, self.publish = session, source, Path(directory), publish
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='probe-em-example')
        self.future = None
        self.error = ''
        self.labels = None
        self.source_url = None

    def status(self):
        layers = self.session.viewer.state.layers
        progress = ''
        if self.labels is not None:
            mesh, scale = self.labels.mesh_progress, self.labels.scale_progress
            if scale:
                progress = f'{scale[0][0]} nm labels {scale[1]}/{scale[2]}'
            elif mesh:
                progress = f'Meshes {mesh[0]}/{mesh[1]}'
        return dict(loading=self.future is not None and not self.future.done(),
                    available='nucleus_centers' in layers and SAVED in layers,
                    visible=any(k in layers and layers[k].visible for k in ('nucleus_centers', SAVED)),
                    error=self.error, progress=progress)

    def toggle(self):
        with self.session.lock:
            status = self.status()
            if self.session.closed or (status['loading'] and not status['available']):
                return
            if not status['loading'] and (not self.source_url or not status['available']):
                self.error = ''
                self.future = self.executor.submit(self._load)
                self.session.status('Preparing the saved nucleus example. Neuron tracing remains available.')
                return
            with self.session.viewer.txn() as state:
                for name in ('nucleus_centers', SAVED):
                    if name in state.layers:
                        state.layers[name].visible = not status['visible']

    def _show(self, review, labels, factor, volume):
        with self.session.viewer.txn() as state:
            state.layers['nucleus_centers'] = neuroglancer.LocalAnnotationLayer(
                dimensions=state.dimensions, annotation_color='#00ff80',
                annotations=[neuroglancer.PointAnnotation(
                    id=item.center_id, point=np.multiply(item.point, factor), description=f'Nucleus {key:03d}')
                    for key, item in review.centers()])
            state.layers[SAVED] = neuroglancer.SegmentationLayer(
                source=volume, segments=list(labels.ids), selected_alpha=.4, mesh_render_scale=2,
                hover_highlight=False, pick=False,
                segment_colors={str(key): review.items[key].color for key in labels.ids})

    def _load(self):
        session = self.session
        try:
            factor = np.divide(RESOLUTION, session.resolution)
            grid = SimpleNamespace(offset=session.offset/factor, shape=session.raw.shape/factor)
            if np.any(grid.offset % 1) or np.any(grid.shape % 1):
                raise ValueError('Nucleus example and overview grids differ')
            review = NucleusReview(self.source, grid, DATASET_NAME)
            labels = NucleusLabels(review.objects, grid.shape, grid.offset)
            # On reopen, validate the cache before publishing a single persistent source.
            # A short-lived local volume can disappear while mesh requests are in flight.
            first_build = not (self.directory/'info').is_file()
            with session.lock:
                if session.closed:
                    return
                self.labels = labels
                if first_build:
                    dimensions = neuroglancer.CoordinateSpace(names=['x', 'y', 'z'], units='nm', scales=RESOLUTION)
                    self._show(review, labels, factor, NucleusLabelVolume(labels, dimensions))
            write_label_volume(labels, self.directory)
            with session.lock:
                if session.closed:
                    return
                source_url = self.publish(self.directory)
                if first_build:
                    with session.viewer.txn() as state:
                        if SAVED in state.layers:
                            state.layers[SAVED].source = source_url
                else:
                    self._show(review, labels, factor, source_url)
                self.source_url = source_url
                session.status(f'{len(labels.ids)} saved nucleus labels ready. Use the nuclei view for editing.')
        except Exception as error:
            with session.lock:
                self.error = str(error) or type(error).__name__
                if not session.closed:
                    session.status(f'Nucleus example failed to load. {self.error}')
        finally:
            with session.lock:
                self.labels = None

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
