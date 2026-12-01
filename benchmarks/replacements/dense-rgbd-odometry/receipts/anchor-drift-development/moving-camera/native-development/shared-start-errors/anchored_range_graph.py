"""Corroborate missing poses with independent metric routes to the first observed frame."""
import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from two_ended_range_pose import fit
from evidencescene.tracking._reciprocal_foreground_pose import disagreement
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison

BASE = HERE.parents[2]/'reciprocal-fresh/reachable-sdk'
OUT = HERE/'anchored-range-grasped'


@dataclass
class Source:
    time: int
    gray: np.ndarray
    depth: np.ndarray
    corners: np.ndarray
    pose: np.ndarray
    dependencies: set
    hops: int


def matches(src, gray, mask, depth):
    p = src.corners
    if p is None:
        return np.empty((0, 6))
    q, good, _ = cv2.calcOpticalFlowPyrLK(src.gray, gray, p, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, src.gray, q, None)
    p, q = p[:, 0], q[:, 0]
    ok = good[:, 0].astype(bool) & reverse[:, 0].astype(bool)
    ok &= np.linalg.norm(p-back[:, 0], axis=1) <= 1
    x,y = np.rint(q).astype(int).T
    h,w = mask.shape
    ok &= (x>=0) & (y>=0) & (x<w) & (y<h)
    x,y = x.clip(0,w-1), y.clip(0,h-1)
    px,py = np.rint(p).astype(int).T
    ok &= mask[y,x]
    return np.column_stack((p, q, src.depth[py,px], depth[y,x]))[ok]


def observe(packet, raw):
    sources = {}
    frames = []
    if digest(packet) != raw['archive_sha256']:
        raise ValueError('different observation packet')
    with ZipFile(packet) as z:
        k = np.asarray(json.loads(z.read('camera.json'))['intrinsics'], dtype=float)
        fingerprint = hashlib.sha256(k.tobytes())
        for i, ordinary in enumerate(raw['poses']):
            stamp = f'{i:06d}'
            rgb = cv2.cvtColor(decode(z, f'rgb/{stamp}.jpg', 1),cv2.COLOR_BGR2RGB)
            mask = decode(z, f'seg/{stamp}.png', -1) == raw['target']
            depth = decode(z, f'depth/{stamp}.png', -1)
            h = hashlib.sha256(stamp.encode())
            for grid in (rgb,depth,mask):
                h.update(grid)
            fingerprint.update(h.digest())
            if i > 17:
                sources.pop(i-17, None)
            gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            core = cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            corners = cv2.goodFeaturesToTrack(gray,256,.004,3,mask=(core & (depth>0)).astype(np.uint8))
            record = dict(frame=i, edges=[])
            frames.append(record)
            if i == 0:
                if ordinary is not None:
                    sources[i] = Source(i,gray,depth,corners,np.asarray(ordinary),set(),0)
                continue
            candidates = []
            direct = None
            for j in sorted({0,i-1,i-2,i-4,i-8,i-16} & sources.keys()):
                src = sources[j]
                if src.hops >= 3:
                    continue
                proposal, evidence = fit(matches(src,gray,mask,depth), k)
                edge = dict(source=j, two_ended=evidence['two_ended'])
                record['edges'].append(edge)
                if proposal is None:
                    continue
                motion, center = proposal
                pose = motion @ src.pose
                point = np.linalg.solve(src.pose, np.r_[center,1.])[:3]
                ancestors = src.dependencies | ({j} if j else set())
                trial = Source(i,gray,depth,corners,pose,ancestors,src.hops+1)
                support = min(v['fraction'] for v in evidence['validations'])
                edge.update(support=support, hops=trial.hops, dependencies=sorted(ancestors))
                candidates.append((support, j, trial, point))
                if j == 0:
                    direct = trial
            candidates.sort(key=lambda v: (-v[0],v[2].hops,-v[1]))
            anchor = direct
            for a,b in combinations(candidates,2):
                if abs(a[1]-b[1]) < 4 or a[2].dependencies & b[2].dependencies:
                    continue
                degrees, distance = disagreement(a[2].pose,b[2].pose,(a[3]+b[3])/2)
                if degrees > 5 or distance > .010:
                    continue
                record.update(witnesses=[a[1],b[1]],angle_deg=degrees,center_m=distance)
                if ordinary is None:
                    record['choice'] = a[2].pose.tolist()
                if direct is None:
                    anchor = Source(i,gray,depth,corners,a[2].pose,a[2].dependencies | b[2].dependencies,
                                    max(a[2].hops,b[2].hops))
                break
            if anchor is not None:
                sources[i] = anchor
                record.update(anchor_hops=anchor.hops,anchor_dependencies=sorted(anchor.dependencies))
        if fingerprint.hexdigest() != raw['decoded_inputs_sha256']:
            raise ValueError('wrong decoded inputs')
    return frames


def run(cache, work, mode):
    roster = [r for r in json.loads((BASE/'verified.json').read_bytes())['rows'] if r['group']=='opened']
    if len({r['stream'] for r in roster}) != 48:
        raise ValueError('incorrect development roster')
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    catalog = catalog_inputs()
    results, meshes = [], {}
    with tarfile.open(BASE/'trajectories.tar.gz') as archive:
        for r in roster:
            name = r['stream']
            blob = archive.extractfile('trial/opened/'+name).read()
            if hashlib.sha256(blob).hexdigest() != r['sha256']:
                raise ValueError('different evaluated SDK')
            raw = json.loads(gzip.decompress(blob))
            subject, session, camera, file = name.split('/')
            key = subject,session,camera,int(file.split('.')[0])
            folder, meta = catalog[key]
            path = work/name
            if mode=='observe':
                if not path.exists():
                    packet = next((cache/folder/'inputs').glob('*'+raw['archive_sha256']+'.zip'))
                    rows = observe(packet,raw)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    stage = path.with_suffix('.pending')
                    stage.write_bytes(gzip.compress(json.dumps(dict(source_sha256=r['sha256'],frames=rows),
                                                               allow_nan=False).encode(),mtime=0))
                    stage.replace(path)
                continue
            rows = json.loads(gzip.decompress(path.read_bytes()))
            if rows['source_sha256'] != r['sha256'] or [f['frame'] for f in rows['frames']] != list(range(raw['frames'])):
                raise ValueError('different proposal set')
            poses = list(raw['poses'])
            changed = []
            for f in rows['frames']:
                if 'choice' in f:
                    i=f['frame']
                    if poses[i] is not None:
                        raise ValueError('replaced existing pose')
                    poses[i]=f['choice']
                    changed.append(i)
            truth,mesh=scoring_data(cache,folder,*key,len(poses),meta,meshes)
            parent=full_score(raw['poses'],truth,mesh)
            if parent!=r['trial']:
                raise ValueError('different SDK baseline')
            trial=full_score(poses,truth,mesh)
            errors=dex_frames([polar_so3(p) for p in poses],truth,mesh,trial) if changed else {}
            results.append(dict(stream=name, subject=subject, session=session, parent=parent, trial=trial,
                                sha256=digest(path), changed=[dict(frame=i, error=errors.get(i)) for i in changed]))
    if mode=='score':
        OUT.mkdir(exist_ok=True)
        summary=publication_comparison(((r['subject'],r['session'],r['parent'],r['trial']) for r in results),
                                      {(r['subject'],r['session']) for r in results})
        with tarfile.open(OUT/'decisions.tar.gz','w:gz') as output:
            for r in results:
                output.add(work/r['stream'],arcname=r['stream'])
        (OUT/'scores.json').write_text(json.dumps(dict(tracks=results,summary=summary),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('mode',choices=['observe','score'])
    run(**vars(parser.parse_args()))
