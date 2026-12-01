"""Test whether native target-mask ranges describe the annotated object in wholly missed visible tracks."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.tracking._measured_patch_gauge import observed_boundary
from evidencescene.tracking._multiview_registration import LandmarkViews, supported_depth
from cache_dex_s0 import digest
from changed_dex_errors import DEV, scoring_data
from prepare import render, triangles
from replay_dex_observations import decode
from score_dex_pair import MODELS
from score_metric_challenges import catalog_inputs


def sensor(frame, initial):
    mask, depth = frame.mask, frame.depth_mm
    y, x = np.nonzero(mask & (depth > 0))
    z = depth[y, x] * .001
    conditioned, metres = supported_depth(mask, depth * .001)
    image = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
    view = initial.make_view(image, conditioned, metres, frame.intrinsics, np.eye(4),
                             sensor_grid=(mask, depth))
    data = dict(mask_box=cv2.boundingRect(mask.astype(np.uint8)), mask_pixels=int(mask.sum()),
                range_pixels=len(z), conditioned_pixels=int(np.count_nonzero(conditioned)),
                initial_landmarks=len(view.pixels) if view else 0)
    if len(z):
        spread = np.clip(3 * np.median(abs(z - np.median(z))), .012, .04)
        layer = abs(z - np.median(z)) <= spread
        data.update(layer_pixels=int(layer.sum()), range_mm_percentiles=np.percentile(1000*z, [10, 50, 90]).tolist(),
                    patch_min_layer_pixels=max(24, int(np.ceil(.60*mask.sum()))),
                    supported_boundary_cells=int(observed_boundary(frame, x[layer], y[layer], z[layer])))
    return data


def diagnostic(frame, truth, vertices, faces):
    surface = render(vertices @ truth[:3, :3].T + truth[:3, 3], faces, frame.intrinsics, *frame.mask.shape)
    measured = frame.mask & (frame.depth_mm > 0)
    both = measured & np.isfinite(surface)
    residual = frame.depth_mm[both] - 1000 * surface[both]
    return dict(rendered_in_mask=int((np.isfinite(surface) & frame.mask).sum()), projected_ranges=int(both.sum()),
                agreement_10mm=int((abs(residual) <= 10).sum()), too_far=int((residual > 10).sum()),
                too_near=int((residual < -10).sum()),
                residual_mm_percentiles=np.percentile(residual, [10, 50, 90]).tolist() if len(residual) else None)


def run(cache, mode, out):
    cv2.setNumThreads(1)
    inputs = DEV / "reachable-development/missing-initialization.json"
    prior = json.loads(inputs.read_bytes())
    catalog = catalog_inputs()
    tracks = []
    initial = LandmarkViews()
    for case in prior:
        if not any(f['pixels'] for f in case['frames']):
            continue
        name = case['stream']
        subject, session, camera, filename = name.split('/')
        obj = int(filename.split('.')[0])
        key = subject, session, camera, obj
        folder, meta = catalog[key]
        packet = next((cache / folder / 'inputs').glob('*' + case['archive_sha256'] + '.zip'))
        if digest(packet) != case['archive_sha256']:
            raise ValueError('wrong observation packet')
        rows = []
        record = dict(stream=name, archive_sha256=case['archive_sha256'], frames=rows)
        if mode == 'diagnose':
            source = out / 'observed.json'
            public = next(t for t in json.loads(source.read_bytes()) if t['stream'] == name)
            model = cache / 'material-motion-audit/models' / MODELS[obj-1] / 'textured_simple.obj'
            record.update(model_sha256=digest(model), observations_sha256=digest(source))
            vertices, faces = triangles(model)
            truth, _ = scoring_data(cache, folder, *key, len(case['frames']), meta, {})
        with ZipFile(packet) as z:
            k = np.asarray(json.loads(z.read('camera.json'))['intrinsics'], dtype=float)
            for i, prior_frame in enumerate(case['frames']):
                stamp = f'{i:06d}'
                mask = decode(z, f'seg/{stamp}.png', -1) == obj
                depth = decode(z, f'depth/{stamp}.png', -1)
                rgb = cv2.cvtColor(decode(z, f'rgb/{stamp}.jpg', 1), cv2.COLOR_BGR2RGB)
                frame = SimpleNamespace(mask=mask, depth_mm=depth, color_rgb=rgb, intrinsics=k)
                row = sensor(frame, initial)
                if row['mask_pixels'] != prior_frame['pixels'] or row['range_pixels'] != prior_frame['ranges']:
                    raise ValueError('wrong decoded inputs')
                if mode == 'observe':
                    rows.append(dict(frame=i, **row))
                else:
                    # Converting the bbox tuple to JSON matches its stored list representation.
                    if json.loads(json.dumps(dict(frame=i, **row))) != public['frames'][i]:
                        raise ValueError('public observations differ')
                    rows.append(dict(frame=i, **diagnostic(frame, truth[i], vertices, faces)) if truth[i] is not None else dict(frame=i))
        tracks.append(record)
    out.mkdir(exist_ok=True, parents=True)
    filename = 'observed.json' if mode == 'observe' else 'reference-check.json'
    (out / filename).write_text(json.dumps(tracks, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('mode', choices=('observe', 'diagnose'))
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))
