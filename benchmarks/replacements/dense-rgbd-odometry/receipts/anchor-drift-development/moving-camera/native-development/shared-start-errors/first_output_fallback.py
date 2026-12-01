"""Evaluate a single causal worker choice at initialization on the two open panels."""
from collections import Counter
from contextlib import ExitStack
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from cache_dex_s0 import digest
from changed_dex_errors import DEV
from publication_comparison import publication_comparison
from pure_sensor_moving import DEV_SOURCES
from score_ycbm_common_start import compare_track, read_meshes, read_references

BASE = DEV/'reachable-development'
PC = BASE/'pure-sensor-comparison'
OUT = PC/'initialization-fallback'


def load(path):
    return json.loads(path.read_bytes())


def raw(archive, name, checksum):
    blob = archive.extractfile(name).read()
    if hashlib.sha256(blob).hexdigest() != checksum:
        raise ValueError(f'different trajectory {name}')
    return json.loads(gzip.decompress(blob))


def rows():
    dex = load(PC/'scores.json')['tracks'] + load(PC/'all-202.json')['additional']
    moving = load(PC/'moving-17/scores.json')['tracks']
    if len({r['stream'] for r in dex}) != 202 or len({(r['scene'],r['object']) for r in moving}) != 357:
        raise ValueError('incomplete development panel')
    return dex, moving


def choice(pure, expanded, first):
    if (pure['decoded_inputs_sha256'] != expanded['decoded_inputs_sha256'] or
        pure['frames'] != expanded['frames']):
        raise ValueError('different SDK inputs')
    pure_ok = pure['poses'][first] is not None
    other_ok = expanded['poses'][first] is not None
    return dict(first=first,pure_issued=pure_ok,expanded_issued=other_ok,
                selected='expanded' if other_ok and not pure_ok else 'pure_sensor',
                decoded_inputs_sha256=pure['decoded_inputs_sha256'])


def locations(stack):
    paths = [BASE/'seven', *(BASE/'ten').glob('*')]
    expanded = {}
    for folder in paths:
        if (folder/'trajectories.tar.gz').is_file():
            archive = stack.enter_context(tarfile.open(folder/'trajectories.tar.gz'))
            for name in archive.getnames():
                if name.startswith('candidate/'):
                    key = name.removeprefix('candidate/')
                    if key in expanded:
                        raise ValueError(f'duplicate {key}')
                    expanded[key] = archive
    return expanded


def select():
    dex, moving = rows()
    result = {'dex':{}, 'moving':{}}
    with ExitStack() as stack:
        expanded = stack.enter_context(tarfile.open(BASE/'dex-trajectories.tar.gz'))
        pure = {}
        for filename in ('pure-sensor-170.tar.gz','additional-trajectories.tar.gz'):
            archive = stack.enter_context(tarfile.open(PC/filename))
            pure.update({k:archive for k in archive.getnames()})
        for r in dex:
            name = r['stream']
            a = raw(pure[name],name,r['pure_sensor_sha256'])
            b = raw(expanded,name,r['expanded_sha256'])
            result['dex'][name] = choice(a,b,0)
        expanded = locations(stack)
        archive = stack.enter_context(tarfile.open(PC/'moving-17/trajectories.tar.gz'))
        for r in moving:
            name = f"{r['scene']}/{r['object']}.json.gz"
            first = r['first_visible']
            if first is None:
                result['moving'][name] = {'first':None,'selected':None}
                continue
            a = raw(archive,name,r['pure_sha256'])
            b = raw(expanded[name],'candidate/'+name,r['expanded_sha256'])
            if a['first_visible'] != first or b['first_visible'] != first:
                raise ValueError('wrong initialization observation')
            result['moving'][name] = choice(a,b,first)
    OUT.mkdir(exist_ok=True)
    (OUT/'choices.json').write_text(json.dumps(result,indent=2)+'\n')


def aggregate(group):
    return publication_comparison(group, {(s,r) for s,r,_,_ in group})


def score(cache, models):
    path = OUT/'choices.json'
    choices = load(path)
    dex, moving = rows()
    summaries = {}
    for subset, roster in [('dex',dex),('dex_grasped',[r for r in dex if r['grasped']])]:
        for control in ('pure_sensor','expanded','native'):
            group = [(r['subject'],r['session'],r[control],r[choices['dex'][r['stream']]['selected']]) for r in roster]
            summaries[f'{subset}_vs_{control}'] = aggregate(group)
    meshes = read_meshes(models,{r['object'] for r in moving if r['first_visible'] is not None})
    previous = {(r['scene'],r['object']):r for r in load(BASE/'ycbm-native-ten.json')['tracks']}
    results = []
    with ExitStack() as stack:
        expanded = locations(stack)
        pure = stack.enter_context(tarfile.open(PC/'moving-17/trajectories.tar.gz'))
        native = {}
        truths = {}
        for r in moving:
            first = r['first_visible']
            if first is None:
                continue
            scene,obj = r['scene'],r['object']
            name = f'{scene}/{obj}.json.gz'
            a = raw(pure,name,r['pure_sha256'])
            b = raw(expanded[name],'candidate/'+name,r['expanded_sha256'])
            chosen = choices['moving'][name]
            if choice(a,b,first) != chosen:
                raise ValueError(f'changed initial evidence {name}')
            if scene not in truths:
                data, = [cache/folder/'data/truth'/scene for folder in DEV_SOURCES if (cache/folder/'data/inputs'/scene).is_dir()]
                truths[scene] = read_references(data,a['frames'])
            truth = truths[scene][obj]
            mesh, checksum = meshes[obj]
            if checksum != r['model_sha256']:
                raise ValueError('different scoring mesh')
            arms = dict(pure_sensor=a,expanded=b)
            if (scene,obj) in previous:
                if scene not in native:
                    native[scene] = stack.enter_context(tarfile.open(DEV/'matched-t4/integrated-all-open'/scene/'control-tracks.tar.gz'))
                arms['native'] = raw(native[scene],obj+'.json.gz',previous[scene,obj]['control_sha256'])
            for control, trajectory in arms.items():
                if trajectory['decoded_inputs_sha256'] != a['decoded_inputs_sha256']:
                    raise ValueError('different baseline inputs')
                measures = compare_track(dict(control=trajectory['poses'],candidate=arms[chosen['selected']]['poses']),truth,first,mesh)
                results.append(dict(scene=scene,object=obj,control=control,**measures))
    for control in ('pure_sensor','expanded','native'):
        for gauge in ('primary','common'):
            selected = [r for r in results if r['control']==control]
            summary = publication_comparison([(r['scene'],r['scene'],r[gauge]['control'],r[gauge]['candidate']) for r in selected if gauge in r],
                                            {(r['scene'],r['scene']) for r in selected})
            summaries[f'moving_{gauge}_vs_{control}'] = summary
    (OUT/'scores.json').write_text(json.dumps(dict(choice_sha256=digest(path),
        selected={k:dict(Counter(v['selected'] or 'never_visible' for v in group.values())) for k,group in choices.items()},
        summary=summaries,moving_tracks=results),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('select','score'))
    p.add_argument('cache',type=Path)
    p.add_argument('models',type=Path)
    a = p.parse_args()
    if a.stage == 'select':
        select()
    else:
        score(a.cache,a.models)
