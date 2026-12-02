"""Exercise both packaged subprocesses and idempotent return using generated, never-visible observations."""
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from PIL import Image

from prepare import BENCH,sha


def verify(folder):
    folder=folder.resolve()
    lock=json.loads((folder/'freeze.json').read_bytes())
    if sha(folder/'worker.tar.gz')!=lock['worker_sha256'] or sha(folder/'workers.json')!=lock['hardware_lock_sha256']:
        raise ValueError('different worker or registration')
    target='999_smoke'
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        sdk=tmp/'sdk'
        with tarfile.open(folder/'worker.tar.gz') as arc:
            arc.extractall(sdk,filter='data')
        split=json.loads((sdk/BENCH/'receipts/ycbm-scene-split.json').read_bytes())
        scene=min(split['partitions']['reserved_test'],key=split['frame_counts'].get)
        frames=split['frame_counts'][scene]
        packet=tmp/'synthetic.tar'
        png=BytesIO()
        Image.new('L',(32,24)).save(png,format='PNG')
        rgb=BytesIO()
        Image.new('RGB',(32,24)).save(rgb,format='JPEG')
        with tarfile.open(packet,'w') as arc:
            def add(name,blob):
                info=tarfile.TarInfo(scene+'/'+name)
                info.size=len(blob)
                arc.addfile(info,BytesIO(blob))
            add('_camera_settings.json',json.dumps(dict(camera_settings=[dict(intrinsic_settings=dict(fx=40,fy=40,cx=16,cy=12,s=0))])).encode())
            add('_object_settings.json',json.dumps(dict(exported_objects=[{'class':target,'segmentation_class_id':1}])).encode())
            for i in range(frames):
                add(f'{i:06d}.seg.png',png.getvalue())
                add(f'{i:06d}.depth.png',png.getvalue())
                add(f'{i:06d}.jpg',rgb.getvalue())
        key=sha(packet)
        clip=dict(file=packet.name,sha256=key,frames=frames,dataset='ycb-m',session=scene,
                  targets=[target],first_visible={target:None})
        plan=tmp/'plan.gz'
        plan.write_bytes(gzip.compress(json.dumps(dict(clips=[clip])).encode(),mtime=0))
        output=tmp/'pairs'
        env={k:v for k,v in os.environ.items() if not k.startswith(('EVIDENCESCENE_','ES_PUBLICATION_'))}
        env['PYTHONPATH']=os.pathsep.join((str(sdk),str(sdk/BENCH),str(sdk/'benchmarks/competitors/2026-11-21-public-suite')))
        cmd=[sys.executable,str(sdk/BENCH/'publication_pair.py'),str(plan),str(folder/'workers.json'),str(tmp),str(sdk),str(output),key,target]
        subprocess.run(cmd,cwd=sdk,env=env,check=True)
        returned=output/f'{key}-{target}.tar'
        identity=sha(returned),returned.stat().st_mtime_ns
        subprocess.run(cmd,cwd=sdk,env=env,check=True)
        if identity!=(sha(returned),returned.stat().st_mtime_ns):
            raise ValueError('completed pair was overwritten')
        with tarfile.open(returned) as arc:
            for arm in ('bundletrack','sdk-cuda'):
                raw=json.loads(gzip.decompress(arc.extractfile(arm+'.json.gz').read()))
                if raw['first_visible'] is not None or raw['poses']!=[None]*frames or 'gpu' in raw:
                    raise ValueError('unexpected evidence in synthetic never-visible stream')
        print(f'Verified both subprocesses and idempotent return on {frames} generated observations.')


if __name__=='__main__':
    verify(Path(sys.argv[1]))
