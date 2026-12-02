import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path('/content/es-cuda-sift-pairs')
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
scene='004_007_024_037_040_052'
source=Path('/content/es-metric-transfer')
assert (source/'inputs'/scene).is_dir()
for target in ('040_large_marker','004_sugar_box'):
    for rnd,arms in [('1',('control','candidate')),('2',('candidate','control'))]:
        for arm in arms:
            sdk=root/arm;bench=sdk/'benchmarks/replacements/dense-rgbd-odometry/ycbm_validation.py'
            dst=dest/rnd/arm
            run=dst/scene/(target+'.json.gz')
            if not run.exists():
                worker_env=dict(env,PYTHONPATH=f'{sdk}:{sdk}/benchmarks/competitors/2026-11-21-public-suite:/content:'+str(hand/'overlay'))
                subprocess.run(['/content/es31env/bin/python',str(bench),'--development-group',scene,'run',str(source/'inputs'),str(dst),'--backend','sdk-cuda','--scene',scene,'--target',target,'--measure-resources'],cwd=sdk,env=worker_env,check=True)
            value=json.loads(gzip.decompress(run.read_bytes()))
            assert len(value['poses'])==value['frames'] and value['gpu']['name']=='Tesla T4'
            assert value['implementation']['hand_landmarker_weights_sha256']==digest(Path(env['EVIDENCESCENE_GRASP_HAND_MODEL']))
            assert value['implementation']['flow_weights_sha256']==digest(weight)
            original=previous/'results/candidate'/scene/run.name
            prior=json.loads(gzip.decompress(original.read_bytes()))
            assert all(prior[k]==value[k] for k in ('decoded_inputs_sha256','gpu','host_boot_sha256','object'))
(dest/'complete').write_text('complete')
