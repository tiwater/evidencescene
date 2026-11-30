import concurrent.futures,gzip,hashlib,json,subprocess,sys,tarfile,time
from pathlib import Path
here=Path(__file__).resolve().parent
c=str(here/'bootstrap/venv/bin/colab'); session=sys.argv[1]
if session not in ('es31-metric-transfer-l4','es31-metric-transfer-a100','es31-metric-transfer-t4','es31-metric-transfer-g4'):raise ValueError(session)
def call(args,timeout=120,tries=4):
 for i in range(tries):
  try:
   p=subprocess.run([c,'--auth','adc',*args],capture_output=True,text=True,timeout=timeout)
   if not p.returncode:return p.stdout
   reason=p.stderr[-180:]
  except subprocess.TimeoutExpired:reason='timeout'
  time.sleep(2+i)
 raise RuntimeError(f'{args[0]} {reason}')
def upload(p):
 call(['upload','-s',session,str(p),'/content/'+p.name])
manifest=json.loads((here/'es-combined-moving-parts.json').read_text())
if '--resume' not in sys.argv:
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  list(pool.map(upload,[here/n for n,_ in manifest]+[here/'es-combined-moving-parts.json']))
call(['exec','-s',session,'-f',str(here/'launch.py')])
dest=here/'returned'; dest.mkdir(exist_ok=True)
while True:
 state=json.loads(call(['exec','-s',session,'-f',str(here/'progress.py')]).strip().splitlines()[-1])
 for filename in state['available']:
  local=dest/filename
  if local.exists():continue
  tmp=local.with_suffix('.partial')
  call(['download','-s',session,'/content/'+filename,str(tmp)])
  with tarfile.open(tmp) as pack:
   m=next(x for x in pack.getmembers() if x.name.startswith('pairs/'))
   hashes=json.loads(pack.extractfile(m).read())
   _,scene,obj=m.name.split('/'); target=Path(obj).stem
   for arm,h in hashes.items():
    raw=pack.extractfile(arm+'/'+scene+'/'+target+'.json.gz').read()
    assert hashlib.sha256(raw).hexdigest()==h
    track=json.loads(gzip.decompress(raw)); assert track['object']==target and len(track['poses'])==track['frames']
   pack.extractall(dest/'results',filter='data')
  tmp.rename(local)
 print('verified pairs',len(state['available']),flush=True)
 if state['complete']:
  (dest/'complete').write_text(session+'\n')
  break
 if not state['live']:raise RuntimeError(state['log_tail'])
 time.sleep(12)
