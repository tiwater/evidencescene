from pathlib import Path
import hashlib,json
p=Path('/content/es-oriented-pair-search');dest=p/'results'
pid=int((p/'pid').read_text());stat=Path(f'/proc/{pid}/stat')
print(json.dumps(dict(complete=(dest/'complete').exists(),live=stat.exists() and stat.read_text().split()[2]!='Z',
  available={str(f.relative_to(dest)):hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.glob('*/*/*/*.json.gz')},
  tail=(p/'worker.log').read_text(errors='replace')[-700:])))
