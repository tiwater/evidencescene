"""Inspect measured original target material and independently score both trajectories."""
from pathlib import Path
import cv2,numpy as np,json,gzip,hashlib,io,tarfile,yaml
from zipfile import ZipFile
from analyze_dex_paired_coverage import pose_geometry
from score_dex_pair import MODELS,polar_so3
c=Path.home()/'.cache/evidencescene-colab'
root=Path(__file__).resolve().parents[1]
group=c/'dex-development-transfer';session='20200709_150654';cam='932122060857';target=16
local=root/'local-dex-compact-gauge-original';native=root/'matched-t4-combined-original'
row=next(r for r in json.loads((local/'summary.json').read_text())['rows'] if (r['session'],r['camera'],r['target'])==(session,cam,target))
subject=row['subject'];refs=[]
with tarfile.open(group/'data'/subject/(session+'.tar')) as t:
 meta=yaml.safe_load(t.extractfile('meta.yml'));slot=meta['ycb_ids'].index(target)
 for i in range(meta['num_frames']):
    with np.load(io.BytesIO(t.extractfile(f'{cam}/labels_{i:06}.npz').read()),allow_pickle=False) as a:refs.append(polar_so3(np.vstack((a['pose_y'][slot],[0,0,0,1]))))
nr=next(r for r in json.loads((native/'rows.json').read_text()) if (r['session'],r['camera'],r['target'])==(session,cam,target))
streams={}
for arm,source,path,digest in [('sdk',local/'candidate-tracks.tar.gz',f'{subject}/{session}/{cam}/{target}.json.gz',row['candidate']['trajectory_sha256']),('native',native/'paired-tracks.tar.gz',f'results/control/{subject}--{session}--{cam}/{target}.json.gz',nr['trajectory_sha256']['bundletrack'])]:
 with tarfile.open(source) as t:raw=t.extractfile(path).read()
 assert hashlib.sha256(raw).hexdigest()==digest
 streams[arm]=json.loads(gzip.decompress(raw))['poses']
pts=np.loadtxt(group/'models'/MODELS[target-1]/'points.xyz');center=np.r_[pts.mean(0),1];axis=np.linalg.eigh(np.cov(pts.T))[1][:,-1]
rows=[];packet=next((group/'inputs').glob(session+'-'+cam+'*.zip'))
with ZipFile(packet) as z:
 for i,truth in enumerate(refs):
    def read(key,ext):return cv2.imdecode(np.frombuffer(z.read(f'{key}/{i:06}.{ext}'),np.uint8),-1)
    m=read('seg','png')==target;depth=read('depth','png').astype(float);rgb=read('rgb','jpg').astype(float)
    if not i:m0=m;d0=depth;rgb0=rgb
    rays=m0 & (d0>0) & (depth>0);delta=depth-d0
    front=int(np.sum(rays&(delta< -30)))
    agreement=int(np.sum(rays&(abs(delta)<15)&(abs(rgb-rgb0).max(2)<35)))
    ref_shift=pose_geometry(refs[0],truth,center,axis)
    record=dict(frame=i,initial_mask_unchanged=bool(np.array_equal(m,m0)),measured_original_rays=int(rays.sum()),nearer_by_30mm=front,matching_material_rays=agreement,
                reference_centroid_displacement_mm=ref_shift[0],reference_turn_deg=ref_shift[1])
    for arm,stream in streams.items():
        pose=polar_so3(stream[i])
        record[arm]=None
        if pose is not None:
            e=pose_geometry(pose@np.linalg.solve(polar_so3(stream[0]),refs[0]),truth,center,axis)
            record[arm]=dict(centroid_error_mm=e[0],rotation_error_deg=e[1])
    rows.append(record)
subset=[r for r in rows[1:] if r['measured_original_rays'] and r['nearer_by_30mm']==r['measured_original_rays'] and r['matching_material_rays']==0 and r['initial_mask_unchanged']]
s=dict(frames=len(subset),indices=[r['frame'] for r in subset],
       max_reference_displacement_mm=max(r['reference_centroid_displacement_mm'] for r in subset),
       max_reference_turn_deg=max(r['reference_turn_deg'] for r in subset))
for arm in streams:
 errors=[r[arm] for r in subset if r[arm] is not None]
 s[arm]=dict(published=len(errors),over90=int(sum(r['rotation_error_deg']>90 for r in errors)),over100mm=int(sum(r['centroid_error_mm']>100 for r in errors)))
out=dict(sdk_trajectory_sha256=row["candidate"]["trajectory_sha256"],native_trajectory_sha256=nr["trajectory_sha256"]["bundletrack"],recording=session,camera=cam,target=target,observation_sha256=hashlib.sha256(packet.read_bytes()).hexdigest(),subset=s,frames=rows)
print(s)
(Path(__file__).parent/'wood-block-visibility.json').write_text(json.dumps(out,indent=2)+'\n')
