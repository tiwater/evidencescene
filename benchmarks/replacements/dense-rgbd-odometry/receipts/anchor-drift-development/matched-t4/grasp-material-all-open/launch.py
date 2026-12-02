from pathlib import Path
import hashlib,json,os,subprocess,tarfile
base=Path('/content')
root=base/'es-material-moving'
root.mkdir(exist_ok=True)
def checksum(f):
 with f.open('rb') as src: return hashlib.file_digest(src,'sha256').hexdigest()
if not (root/'worker.py').exists():
 manifest=json.loads((base/'es-material-moving-parts.json').read_text())
 with (root/'input.tgz').open('wb') as out:
  for n,h in manifest:
   p=base/n
   assert checksum(p)==h
   out.write(p.read_bytes())
 with tarfile.open(root/'input.tgz') as archive: archive.extractall(root,filter='data')
pidfile=root/'pid'
if not Path('/content/es-dex-material-silhouette-transfer/results/complete').exists(): raise RuntimeError('waiting for completed Dex development replay')
if not pidfile.exists():
 with (root/'worker.log').open('ab') as log:
  job=subprocess.Popen(['python',str(root/'worker.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 pidfile.write_text(str(job.pid))
print('worker',pidfile.read_text())
