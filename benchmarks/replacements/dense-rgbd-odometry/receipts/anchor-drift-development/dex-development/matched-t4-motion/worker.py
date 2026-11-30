from pathlib import Path
import gzip, hashlib, json, os, subprocess, sys

root = Path('/content/es-dex-motion')
previous = Path('/content/es-dex-sparse-origin')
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
weight = root/"weights/raft_small_C_T_V2-01064c6d.pth"
assert digest(weight)=="01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"
env["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"]=str(weight)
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
            if tag=='control':
                original = previous/'results'/tag/key/(str(obj)+'.json.gz')
                original_hashes = json.loads((previous/'results/pairs'/key/(str(obj)+'.json')).read_text())
                assert digest(original)==original_hashes['control']
                path.parent.mkdir(exist_ok=True, parents=True)
                if not path.exists(): os.link(original,path)
                assert digest(path)==original_hashes['control']
            elif not path.exists():
                subprocess.run([python,str(bench),str(archive),backend,str(obj),str(path)],cwd=sdk,env=env,check=True)
            row = json.loads(gzip.decompress(path.read_bytes()))
            assert row['target']==obj and row['frames']==clip['frames']==len(row['poses']) and row['backend']==backend
            hashes[tag]=digest(path)
        pair = dest/'pairs'/key/(str(obj)+'.json')
        pair.parent.mkdir(parents=True,exist_ok=True)
        pair.write_text(json.dumps(hashes)+'\n')
(dest/'complete').write_text('complete\n')
