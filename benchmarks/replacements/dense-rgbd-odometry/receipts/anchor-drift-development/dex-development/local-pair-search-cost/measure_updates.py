"""Profile only outer registered pose updates, retaining initialization and tail frames separately."""
import cProfile
import functools
import json
from pathlib import Path
import pstats
import sys
from time import perf_counter

from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend
from replay_dex_observations import run

packet, obj, output = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
output.mkdir(exist_ok=True,parents=True)
original=MultiviewRgbdBackend.track_registered
timings=[]
active=False
@functools.wraps(original)
def measure(self,frame):
    global active
    if active:return original(self,frame)
    active=True
    pr=cProfile.Profile()
    begin=perf_counter()
    try:
        pr.enable()
        result=original(self,frame)
    finally:
        pr.disable()
        active=False
    elapsed=perf_counter()-begin
    timings.append((elapsed,pr,result['camera_from_object'] is not None))
    return result

MultiviewRgbdBackend.track_registered=measure
run(packet,'sdk-cuda',obj,output/'track.json.gz')
def summarize(ids):
    total=pstats.Stats()
    for i in ids:total.add(timings[i][1])
    rows=[]
    for (file,line,name),(primitive,count,own,cumulative,parents) in total.stats.items():
        if '/evidencescene/' in file or name.startswith('<method '):
            short=file.split('/evidencescene/')[-1] if '/evidencescene/' in file else '~'
            rows.append(dict(function=f'{short}:{line}:{name}',count=count,self_s=own,cumulative_s=cumulative))
    return dict(frames=sorted(ids),registration_s=sum(timings[i][0] for i in ids),
                top_cumulative=sorted(rows,key=lambda r:-r['cumulative_s'])[:35],
                top_exclusive=sorted(rows,key=lambda r:-r['self_s'])[:20])
ids=list(range(1,len(timings)))
tail=sorted(ids,key=lambda i:-timings[i][0])[:max(1,(len(ids)+9)//10)]
report=dict(first=summarize([0]),steady=summarize(ids),slowest_decile=summarize(tail),
            updates=[dict(frame=i,milliseconds=t*1000,published=ok) for i,(t,pr,ok) in enumerate(timings)])
(output/'profile.json').write_text(json.dumps(report,indent=2)+'\n')
