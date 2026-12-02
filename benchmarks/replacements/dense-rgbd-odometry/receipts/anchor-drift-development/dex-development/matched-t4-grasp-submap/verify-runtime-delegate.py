from pathlib import Path
import hashlib,json,os,subprocess,tarfile
p=Path('/content/es-dex-grasp-submap')
packet=Path('/content/es31-mediapipe-wheel-runtime.tgz')
assert hashlib.sha256(packet.read_bytes()).hexdigest()=='c164cff68f553dfe21078d4ac30bd61425cf2e9cb8e5557a1bb74271124be552'
with tarfile.open(packet) as t: t.extractall(p/'overlay',filter='data')
libs=sorted(Path('/content/es31env/lib/python3.12/site-packages/nvidia').glob('*/lib'))
env=dict(os.environ,LD_LIBRARY_PATH=':'.join(map(str,['/content/native','/content/prefix/lib',*libs,'/usr/local/cuda/lib64','/usr/lib64-nvidia'])),PYTHONPATH=str(p/'overlay'),__EGL_VENDOR_LIBRARY_FILENAMES=str(p/'nvidia-egl.json'))
run=subprocess.run(['/content/es31env/bin/python',str(p/'preflight.py'),'/content/es-dex-integrated-recovery'],env=env,text=True,capture_output=True)
log=run.stderr+'\n'+run.stdout
(p/'wheel-preflight.log').write_text(log)
print(json.dumps(dict(rc=run.returncode,renderer=[v for v in log.splitlines() if 'renderer:' in v],tail=log[-1100:])))
