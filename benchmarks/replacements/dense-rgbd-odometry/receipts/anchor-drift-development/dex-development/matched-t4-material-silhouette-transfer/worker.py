from pathlib import Path
import gzip, hashlib, json, os, subprocess, sys

root = Path('/content/es-dex-material-silhouette-transfer')
previous = Path('/content/es-dex-grasp-silhouette-transfer')
sdk = root/'sdk'
bench = sdk/'benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py'
dest = root/'results'
python = '/content/es31env/bin/python'
libs = sorted(Path('/content/es31env/lib/python3.12/site-packages/nvidia').glob('*/lib'))
env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUPY_GPU_MEMORY_LIMIT='536870912',
  PYTHONPATH=f'{sdk}:{sdk}/benchmarks/competitors/2026-11-21-public-suite:/content',
  LD_LIBRARY_PATH=':'.join(map(str,['/content/native','/content/prefix/lib',*libs,'/usr/local/cuda/lib64','/usr/lib64-nvidia'])),
  EVIDENCESCENE_BOOTSTRAP_MODEL='/content/es-metric-transfer/model', EVIDENCESCENE_BUNDLESDF_SOURCE='/content/source',
  EVIDENCESCENE_BUNDLESDF_BUILD='/content/native', EVIDENCESCENE_BUNDLESDF_PREFIX='/content/prefix',
  EVIDENCESCENE_LOFTR_CHECKPOINT='/content/weights/BundleTrack/LoFTR/weights/outdoor_ds.ckpt')
def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
weight = previous/"weights/raft_small_C_T_V2-01064c6d.pth"
assert digest(weight)=="01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"
env["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"]=str(weight)
hand_root=Path('/content/es-dex-grasp-submap')
model=hand_root/'weights/hand_landmarker.task'
assert digest(model)=='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'
delegate_log=(hand_root/'preflight.log').read_text()
assert any('renderer:' in line and 'T4' in line and 'NVIDIA' in line for line in delegate_log.splitlines())
assert digest(Path(env['EVIDENCESCENE_BOOTSTRAP_MODEL'])/'model.safetensors')=='e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3'
sdk_env=dict(env,EVIDENCESCENE_GRASP_HAND_MODEL=str(model), PYTHONPATH=env['PYTHONPATH']+':'+str(hand_root/'overlay'))
sdk_env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(hand_root/'nvidia-egl.json')
assert Path(sdk_env['__EGL_VENDOR_LIBRARY_FILENAMES']).is_file()
plan = json.loads((previous/'plan.json').read_text())
assert len(plan)==8
for clip in plan:
    archive = previous/'inputs'/clip['filename']
    assert archive.stem.endswith('-'+digest(archive))
    key = '--'.join(clip[k] for k in ('subject','session','camera'))
    for obj in clip['objects']:
        hashes = {}
        for tag, backend in [('candidate','sdk-cuda'),('control','bundletrack')]:
            path = dest/tag/key/(str(obj)+'.json.gz')
            if tag == "control":
                original = previous/'results'/tag/key/path.name
                registered = json.loads((previous/'results/pairs'/key/(str(obj)+'.json')).read_text())
                assert digest(original) == registered['control']
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    os.link(original,path)
                assert digest(path) == registered['control']
            elif not path.exists():
                subprocess.run([python,str(bench),str(archive),backend,str(obj),str(path)],cwd=sdk,env=sdk_env if tag=="candidate" else env,check=True)
            row = json.loads(gzip.decompress(path.read_bytes()))
            assert row['target']==obj and row['frames']==clip['frames']==len(row['poses']) and row['backend']==backend
            if tag=='candidate':
                assert row['implementation']['hand_landmarker_weights_sha256']==digest(model)
                assert row['implementation']['libraries']['mediapipe']=='0.10.21'
                assert row['implementation']['flow_weights_sha256']==digest(weight)
            hashes[tag]=digest(path)
        pair = dest/'pairs'/key/(str(obj)+'.json')
        pair.parent.mkdir(parents=True,exist_ok=True)
        part=pair.with_suffix('.partial')
        part.write_text(json.dumps(hashes)+'\n')
        part.replace(pair)
(dest/'complete').write_text('complete\n')
