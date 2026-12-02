"""Disentangle rotation-induced whole-object surface distances from centroid error on shared large errors."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.spatial import cKDTree
from cache_dex_s0 import digest
from changed_dex_errors import polar_so3, scoring_data
from first_output_fallback import PC, BASE, rows, raw
from score_metric_challenges import catalog_inputs


def run(cache):
    disagreement = PC/'disagreement-202.json.gz'
    angles = {t['stream']:t['frames'] for t in json.loads(gzip.decompress(disagreement.read_bytes()))['tracks']}
    catalog, meshes = catalog_inputs(), {}
    results = []
    with ExitStack() as stack:
        expanded = stack.enter_context(tarfile.open(BASE/'dex-trajectories.tar.gz'))
        pure = {}
        for file in ('pure-sensor-170.tar.gz','additional-trajectories.tar.gz'):
            arc = stack.enter_context(tarfile.open(PC/file))
            pure.update({n:arc for n in arc.getnames()})
        for r in rows()[0]:
            name = r['stream']
            selected = [f for f in angles[name] if (f['pure_sensor'] or 0)>45 and (f['expanded'] or 0)>45]
            if not selected:
                continue
            arms = dict(pure_sensor=raw(pure[name],name,r['pure_sensor_sha256']),expanded=raw(expanded,name,r['expanded_sha256']))
            subject,scene,cam,file = name.split('/')
            obj = int(file.split('.')[0])
            folder,meta = catalog[subject,scene,cam,obj]
            truth,mesh = scoring_data(cache,folder,subject,scene,cam,obj,arms['expanded']['frames'],meta,meshes)
            center = mesh.mean(axis=0)
            points = mesh-center
            tree = cKDTree(points)
            initial_center = truth[0][:3,:3]@center + truth[0][:3,3]
            for f in selected:
                i = f['frame']
                row = dict(stream=name,frame=i,model_sha256=meta['model_sha256'])
                actual = truth[i]
                actual_center = actual[:3,:3]@center + actual[:3,3]
                for key,arm in arms.items():
                    motion = polar_so3(arm['poses'][i]) @ np.linalg.inv(polar_so3(arm['poses'][0]))
                    predicted = motion @ truth[0]
                    angle = np.degrees(np.arccos(np.clip((np.trace(predicted[:3,:3].T@actual[:3,:3])-1)/2,-1,1)))
                    if abs(angle-f[key])>1e-8:
                        raise ValueError(f'different rotation error on {name} {i}')
                    rot = polar_so3(actual)[:3,:3].T @ polar_so3(predicted)[:3,:3]
                    forward = points@rot.T
                    near = 1000*np.concatenate([tree.query(forward)[0],tree.query(points@rot)[0]])
                    row[key] = dict(angle_deg=float(angle),corresponding_mm=float(np.linalg.norm(forward-points,axis=1).mean()*1000),
                                    surface_mean_mm=float(near.mean()),surface_p95_mm=float(np.percentile(near,95)),
                                    center_mm=float(np.linalg.norm(motion[:3,:3]@initial_center + motion[:3,3]-actual_center)*1000))
                results.append(row)
    if len(results)!=141:
        raise ValueError('incomplete shared-error population')
    summary = {}
    for key in ('pure_sensor','expanded'):
        arm = [r[key] for r in results]
        summary[key] = dict(frames=len(arm),surface_mean_le5=sum(r['surface_mean_mm']<=5 for r in arm),
                            centroid_le10=sum(r['center_mm']<=10 for r in arm),
                            both_within=sum(r['surface_mean_mm']<=5 and r['center_mm']<=10 for r in arm),
                            median={k:float(np.median([r[k] for r in arm])) for k in arm[0]})
    (PC/'shared-surface-errors.json').write_text(json.dumps(dict(source_sha256=digest(disagreement),summary=summary,frames=results),indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
