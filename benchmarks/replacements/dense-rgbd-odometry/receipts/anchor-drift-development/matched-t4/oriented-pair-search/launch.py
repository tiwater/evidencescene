import hashlib,os,subprocess,tarfile
from pathlib import Path
p=Path('/content/es-oriented-pair-search');p.mkdir(exist_ok=True)
packet=Path('/content/es-oriented-pair-search.tgz')
assert hashlib.sha256(packet.read_bytes()).hexdigest()=='bd8f1fe1f2920e3b3aba8e1d125e025cd7113b734d17fa17d00ab283e4bf04cd'
assert Path('/content/es-dex-planar-grasp-transfer/results/complete').exists()
if not (p/'worker.py').exists():
    with tarfile.open(packet) as archive:archive.extractall(p,filter='data')
if not (p/'pid').exists():
    with (p/'worker.log').open('ab') as log:
        proc=subprocess.Popen(['python',str(p/'worker.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (p/'pid').write_text(str(proc.pid))
print((p/'pid').read_text())
