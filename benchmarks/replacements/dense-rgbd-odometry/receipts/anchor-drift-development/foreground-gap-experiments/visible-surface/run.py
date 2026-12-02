import argparse,gzip,hashlib,json,tarfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np,cv2
from surface import verify
from replay_dex_observations import decode

def predict(data,sdk):
    result=[]
    sdk_rows={(r["subject"],r["session"],r["camera"],r["target"]):r for r in json.loads((sdk/"summary.json").read_bytes())["rows"]}
    with tarfile.open(sdk/"candidate-tracks.tar.gz") as packed:
        for clip in json.loads((data/"plan.json").read_bytes()):
            key=[clip[k] for k in ("subject","session","camera")]
            src=data/"inputs"/clip["filename"]
            stamp=hashlib.sha256(src.read_bytes()).hexdigest()
            with ZipFile(src) as z:
                k=np.array(json.loads(z.read("camera.json"))["intrinsics"])
                for obj in clip["objects"]:
                    row=sdk_rows.pop((*key,obj))
                    raw=packed.extractfile("/".join(key)+f"/{obj}.json.gz").read()
                    if hashlib.sha256(raw).hexdigest()!=row["candidate"]["trajectory_sha256"]:raise ValueError("raw")
                    record=json.loads(gzip.decompress(raw));poses=record["poses"]
                    if record["archive_sha256"]!=stamp:raise ValueError("packet")
                    @lru_cache(maxsize=8)
                    def view(i):
                        return SimpleNamespace(mask=decode(z,f"seg/{i:06d}.png",-1)==obj,depth_mm=decode(z,f"depth/{i:06d}.png",-1),
                                    color_rgb=cv2.cvtColor(decode(z,f"rgb/{i:06d}.jpg",-1),cv2.COLOR_BGR2RGB),intrinsics=k)
                    seen=[];gaps=[]
                    for i,pose in enumerate(poses):
                        if pose is not None:seen.append(i);continue
                        if not seen or seen[0]!=0:continue
                        anchors=[0,seen[-1]];older=[j for j in seen if j<=seen[-1]-4]
                        if older:anchors.append(older[-1])
                        evidence=[]
                        for j in dict.fromkeys(anchors):
                            obs=verify(view(j),view(i))
                            if obs is not None:evidence.append(dict(index=j,**obs))
                        # Diagnostic ablation measures how much distinctness from alternative
                        # motion contributes above absolute material/range checks alone.
                        valid=[e for e in evidence if min(e["fit"][0],e["validation"][0])>.5]
                        strict=[e for e in valid if min(e["fit"][1],e["validation"][1])>.06]
                        # Choose the original gauge whenever supported by the original view.
                        def choose(es):
                            if not es:return None
                            return poses[min(es,key=lambda e:e["index"])["index"]]
                        gaps.append(dict(frame=i,anchors=evidence,single=choose(valid),agreed=choose(strict)))
                    view.cache_clear()
                    result.append(dict(subject=key[0],session=key[1],camera=key[2],target=obj,gaps=gaps))
    if sdk_rows:raise ValueError("roster")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for f in ("data","sdk","output"):p.add_argument(f,type=Path)
    a=p.parse_args();cv2.setNumThreads(1);a.output.write_text(json.dumps(predict(a.data,a.sdk),separators=(",",":"))+"\n")
