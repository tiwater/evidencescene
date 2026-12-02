"""Measure errors shared by both pose proposals, using development labels for diagnosis only."""
from collections import Counter
import gzip
import json
from pathlib import Path

from cache_dex_s0 import digest
from first_output_fallback import PC


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)


def run():
    paths = [PC.parent/'frame-errors.json.gz',PC/'reentry-risk-202/scores.json',PC/'disagreement-202.json.gz']
    output = PC/'shared-errors.json'
    expanded, pure, disagreements = [{r['stream']:r for r in read(p)['tracks']} for p in paths]
    if not (expanded.keys()==pure.keys()==disagreements.keys()) or len(expanded)!=202:
        raise ValueError('unmatched trajectories')
    counts, per_track = Counter(), []
    ceiling = Counter()
    for name,x in expanded.items():
        source = {r['frame']:r for r in pure[name]['frames']}
        separation = {r['frame']:r for r in disagreements[name]['frames']}
        local = Counter()
        for m in x['frames']:
            i = m['frame']
            a = source.get(i,{})
            b = m['sdk']
            native = m['native']
            angle_a,angle_b = a.get('error_deg'),b.get('angle_deg')
            sep = separation[i]
            if angle_a != sep['pure_sensor'] or angle_b != sep['expanded']:
                raise ValueError(f'inconsistent rotation labels on {name} {i}')
            weight = x['weight_per_frame']
            ca,cb = a.get('credit',0),b['credit']
            ceiling['weight'] += weight
            ceiling['max_gain_over_pure'] += weight*(max(ca,cb)-ca)
            ceiling['max_gain_over_expanded'] += weight*(max(ca,cb)-cb)
            if not a:
                ceiling['gain_over_pure_from_filling_absences'] += weight*cb
            for label,angle,alternate in [('pure',angle_a,angle_b),('expanded',angle_b,angle_a)]:
                if angle is not None and angle>45:
                    local[label+'_over45']+=1
                    key = ('alternate_missing' if alternate is None else 'alternate_within15' if alternate<=15
                           else 'alternate_15_to45' if alternate<=45 else 'both_over45')
                    local[label+'_'+key]+=1
            if angle_a is not None and angle_b is not None and min(angle_a,angle_b)>45:
                local['shared']+=1
                if sep['disagreement_deg']<=15:
                    local['shared_agree_within15']+=1
                n = native.get('angle_deg')
                if n is not None and n<=15:
                    local['shared_native_within15']+=1
        counts.update(local)
        if local:
            per_track.append(dict(stream=name,**local))
    if abs(ceiling['weight']-1)>1e-8 or counts['pure_over45']!=262 or counts['expanded_over45']!=232:
        raise ValueError('unmatched scoring population or weighting')
    output.write_text(json.dumps(dict(input_sha256={p.name:digest(p) for p in paths},counts=counts,
                                framewise_oracle_auc=ceiling,tracks=per_track),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
