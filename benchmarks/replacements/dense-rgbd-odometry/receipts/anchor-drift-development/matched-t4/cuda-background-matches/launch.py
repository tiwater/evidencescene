import hashlib,os,subprocess,tarfile
from pathlib import Path
p=Path('/content/es-cuda-sift-pairs');p.mkdir(exist_ok=True)
packet=Path('/content/es-cuda-sift-pairs.tgz')
assert hashlib.sha256(packet.read_bytes()).hexdigest()=='4d01c323e5b28885741dc7541dad0200b0f802847fbacaba285505de4d463176'
assert Path('/content/es-dex-compact-patch-transfer/results/complete').exists()
if not (p/'worker.py').exists():
    with tarfile.open(packet) as archive:archive.extractall(p,filter='data')
if not (p/'pid').exists():
    with (p/'worker.log').open('ab') as log:
        proc=subprocess.Popen(['python',str(p/'worker.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (p/'pid').write_text(str(proc.pid))
print((p/'pid').read_text())
