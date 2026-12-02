"""Run paired observations in isolation, reusing four verified native archives."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path('/content/es-material-moving')
previous = Path('/content/es-combined-moving')
hand = Path('/content/es-dex-grasp-submap')
sdk = root/'sdk'
bench = sdk/'benchmarks/replacements/dense-rgbd-odometry/ycbm_validation.py'
dest = root/'results'
libs = sorted(Path('/content/es31env/lib/python3.12/site-packages/nvidia').glob('*/lib'))
weight = previous/'weights/raft_small_C_T_V2-01064c6d.pth'
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           CUPY_GPU_MEMORY_LIMIT='536870912',
           PYTHONPATH=f'{sdk}:{sdk}/benchmarks/competitors/2026-11-21-public-suite:/content',
           LD_LIBRARY_PATH=':'.join(map(str,['/content/native','/content/prefix/lib',*libs,'/usr/local/cuda/lib64','/usr/lib64-nvidia'])),
           EVIDENCESCENE_BOOTSTRAP_MODEL='/content/es-metric-transfer/model',
           EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS=str(weight),
           EVIDENCESCENE_BUNDLESDF_SOURCE='/content/source', EVIDENCESCENE_BUNDLESDF_BUILD='/content/native',
           EVIDENCESCENE_BUNDLESDF_PREFIX='/content/prefix',
           EVIDENCESCENE_LOFTR_CHECKPOINT='/content/weights/BundleTrack/LoFTR/weights/outdoor_ds.ckpt')
env['EVIDENCESCENE_GRASP_HAND_MODEL']=str(hand/'weights/hand_landmarker.task')
env['PYTHONPATH'] += ':'+str(hand/'overlay')
env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(hand/'nvidia-egl.json')
assert any('renderer:' in line and 'NVIDIA' in line and 'T4' in line for line in (hand/'preflight.log').read_text().splitlines())
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
assert digest(weight)=='01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27'
assert digest(Path(env['EVIDENCESCENE_BOOTSTRAP_MODEL'])/'model.safetensors')=='e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3'
assert digest(Path(env['EVIDENCESCENE_GRASP_HAND_MODEL']))=='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'
sources = {'spatial':Path('/content/es-metric-transfer'), 'prior':Path('/content/es-prior-transfer')}
plan = json.loads((root/'plan.json').read_text())
assert len(plan)==10
for scene, origin in plan.items():
    source=sources.get(origin,previous)
    labels=json.loads((source/'inputs'/scene/'_object_settings.json').read_text())['exported_objects']
    assert len({item['class'] for item in labels})==len(labels)==21
    for item in labels:
        obj=item['class']
        receipts={}
        for tag,backend in [('control','bundletrack'),('candidate','sdk-cuda')]:
            file=dest/tag/scene/(obj+'.json.gz')
            if tag=='control':
                old=previous/'results/control'/scene/file.name
                wanted=json.loads((previous/'results/pairs'/scene/(obj+'.json')).read_text())['control']
                assert digest(old)==wanted
                file.parent.mkdir(exist_ok=True,parents=True)
                if not file.exists(): os.link(old,file)
                assert digest(file)==wanted
            elif not file.exists():
                subprocess.run(['/content/es31env/bin/python',str(bench),'--development-group',scene,'run',
                                str(source/'inputs'),str(dest/tag),'--backend',backend,'--scene',scene,
                                '--target',obj,'--measure-resources'],cwd=sdk,env=env,check=True)
            row=json.loads(gzip.decompress(file.read_bytes()))
            assert row['backend']==backend and row['object']==obj and row['scene']==scene and row['frames']==len(row['poses'])
            if tag=='candidate' and row['first_visible'] is not None:
                identity=row['implementation']
                assert identity['hand_landmarker_weights_sha256']==digest(Path(env['EVIDENCESCENE_GRASP_HAND_MODEL']))
                assert identity['libraries']['mediapipe']=='0.10.21' and identity['flow_weights_sha256']==digest(weight)
            receipts[tag]=(row,digest(file))
        a,b=(receipts[tag][0] for tag in ('control','candidate'))
        assert a['decoded_inputs_sha256']==b['decoded_inputs_sha256'] and a['host_boot_sha256']==b['host_boot_sha256'] and a.get('gpu')==b.get('gpu')
        marker=dest/'pairs'/scene/(obj+'.json')
        marker.parent.mkdir(exist_ok=True,parents=True)
        partial=marker.with_suffix('.partial')
        partial.write_text(json.dumps({tag:value[1] for tag,value in receipts.items()})+'\n')
        partial.replace(marker)
assert len(list((dest/'pairs').glob('*/*.json')))==210
(dest/'complete').write_text('complete\n')
