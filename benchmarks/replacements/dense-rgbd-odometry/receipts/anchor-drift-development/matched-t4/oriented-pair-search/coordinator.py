from pathlib import Path
import hashlib,json,subprocess,time
root=Path(__file__).resolve().parent
cli=root.parent/'cloud-grasp-submap/bootstrap/venv/bin/colab'
def call(*args):
    for i in range(4):
        try:
            p=subprocess.run([str(cli),'--auth','adc',*map(str,args)],capture_output=True,text=True,timeout=90,check=True)
            return p.stdout
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
            if i==3:raise
            time.sleep(2+i)
session='es31-metric-transfer-t4'
call('upload','-s',session,root/'packet.tgz','/content/es-oriented-pair-search.tgz')
call('exec','-s',session,'-f',root/'launch.py')
while True:
    state=json.loads(call('exec','-s',session,'-f',root/'progress.py').strip().splitlines()[-1])
    for name,expected in state['available'].items():
        rel=Path(name)
        if len(rel.parts)!=4 or '..' in rel.parts or rel.is_absolute():raise ValueError(name)
        dest=root/'paired'/rel
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True,parents=True)
            tmp=dest.with_suffix('.partial')
            call('download','-s',session,'/content/es-oriented-pair-search/results/'+name,tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:raise ValueError(name)
            tmp.replace(dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=expected:raise ValueError(name)
    if state['complete']:
        if len(state['available'])!=12:raise ValueError('incomplete streams')
        break
    if not state['live']:raise RuntimeError(state['tail'])
    time.sleep(15)
