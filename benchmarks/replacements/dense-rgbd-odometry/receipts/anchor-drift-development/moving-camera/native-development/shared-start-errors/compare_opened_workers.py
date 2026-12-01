"""Compare frozen tracking sources on opened, hash-matched inputs run in separate development harnesses."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from audit_development_poses import independent_score

from changed_dex_errors import DEV, scoring_data
from cache_dex_s0 import digest
from score_metric_challenges import catalog_inputs
from score_transfer import full_score, publication_comparison


def run(cache, out):
    root=cache/'ag-release-candidate/dex5_final'
    lock=cache/'runners-pure-sensor/frozen-workers-l4.json'
    registered=json.loads(lock.read_bytes())
    pure=registered['workers']['sdk-cuda']
    if registered['sdk_revision']!='fb3fe81e5e62572b41716cea89d02edd8c1681fb':
        raise ValueError('different pure-sensor worker')
    dev=DEV/'reachable-development'
    expanded=json.loads((dev/'dex.json').read_bytes())
    lookup={"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r for r in expanded['rows']}
    catalog=catalog_inputs()
    rows,meshes=[],{}
    with tarfile.open(dev/'dex-trajectories.tar.gz') as arc:
        for archive in sorted(root.glob('cohort*/candidate-tracks.tar.gz')):
            meta=json.loads(archive.with_name('summary.json').read_bytes())
            label=json.loads(archive.with_name('revisions.json').read_bytes())['candidate']
            for r in meta['rows']:
                name="{subject}/{session}/{camera}/{target}.json.gz".format_map(r)
                f=archive.parent/'tracks'/name
                blob=f.read_bytes()
                if hashlib.sha256(blob).hexdigest()!=r['candidate']['trajectory_sha256']:
                    raise ValueError('different pure-sensor trajectory')
                raw=json.loads(gzip.decompress(blob))
                src=raw['implementation']['python_sources']
                ref=pure['python_sources']
                if src.keys()!=ref.keys() or any(src[k]!=ref[k] for k in ref if k!='replay_dex_observations.py'):
                    raise ValueError(f'pure-sensor SDK sources differ for {name}')
                if (raw['implementation']['libraries'] != {**pure['libraries'], 'numpy':'2.5.5'} or
                    raw['implementation']['backend'] != pure['backend']):
                    raise ValueError('different pure-sensor runtime')
                match=lookup[name]
                baseline=arc.extractfile(name).read()
                if hashlib.sha256(baseline).hexdigest()!=match['sha256']:
                    raise ValueError('different expanded-source trajectory')
                candidate=json.loads(gzip.decompress(baseline))
                for field in ('decoded_inputs_sha256','archive_sha256','frames','target'):
                    if candidate[field]!=raw[field]:
                        raise ValueError(f'different input {field}')
                key=(r['subject'],r['session'],r['camera'],r['target'])
                folder,spec=catalog[key]
                truth,mesh=scoring_data(cache,folder,*key,raw['frames'],spec,meshes)
                scores={}
                for tag,worker,claims in (('pure_sensor',raw,r['candidate']),('expanded',candidate,match['candidate'])):
                    computed=full_score(worker['poses'],truth,mesh)
                    reported_convention = independent_score(worker['poses'],truth,mesh) if tag=='pure_sensor' else computed
                    if any(abs(reported_convention[k]-claims[k])>1e-8 for k in ('auc','over90','published','denominator')):
                        raise ValueError(f'different score for {name} {tag}: {computed} against {claims}')
                    scores[tag]=computed
                if any(abs(r['native'][k]-match['native_t4'][k])>1e-8 for k in ('auc','over90','published','denominator')):
                    raise ValueError('native comparison differs')
                rows.append(dict(stream=name,subject=r['subject'],session=r['session'],grasped=r['grasped'],**scores,
                                 native=match['native_t4'],pure_auc_before_rotation_projection=r['candidate']['auc'],
                                 max_pure_rotation_singular_value_deviation=max((float(np.max(abs(np.linalg.svd(np.asarray(p)[:3,:3],
                                     compute_uv=False)-1))) for p in raw['poses'] if p is not None), default=None),
                                 pure_sensor_sha256=digest(f),expanded_sha256=match['sha256'],
                                 observation_sha256=raw['decoded_inputs_sha256'],pure_sensor_declared_checkout=label,
                                 pure_sensor_harness_sha256=src['replay_dex_observations.py'],expanded_harness_sha256=candidate['implementation']['python_sources']['replay_dex_observations.py']))
    if len(rows)!=170 or len({r['stream'] for r in rows})!=170:
        raise ValueError('incomplete opened five-cohort comparison')
    summary={}
    for panel,subset in [('all',rows),('grasped',[r for r in rows if r['grasped']])]:
        summary[panel]={}
        for a,b in [('pure_sensor','expanded'),('native','expanded'),('native','pure_sensor')]:
            summary[panel][b+'_minus_'+a]=publication_comparison(((r['subject'],r['session'],r[a],r[b]) for r in subset),
                                             {(r['subject'],r['session']) for r in subset})
    out.mkdir(exist_ok=True,parents=True)
    (out/'scores.json').write_text(json.dumps(dict(pure_worker_lock_sha256=digest(lock),sdk_revision=expanded['candidate'],
                                        pure_revision=registered['sdk_revision'],development_pure_libraries={**pure['libraries'],'numpy':'2.5.5'},
                                        registered_pure_libraries=pure['libraries'],summary=summary,tracks=rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    run(parser.parse_args().cache,DEV/'reachable-development/pure-sensor-comparison')
