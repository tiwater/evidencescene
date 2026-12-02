from pathlib import Path
import json,os,tarfile
root=Path('/content/es-combined-moving')
completed=[]
for marker in sorted((root/'results/pairs').glob('*/*.json')):
 scene,obj=marker.parent.name,marker.stem
 filename='es-combined-moving-return-'+scene+'-'+obj+'.tar'
 target=Path('/content')/filename
 if not target.exists():
  with tarfile.open(target,'w') as tf:
   tf.add(marker,'pairs/'+scene+'/'+obj+'.json')
   for arm in ['control','candidate']:
    tf.add(root/'results'/arm/scene/(obj+'.json.gz'),arm+'/'+scene+'/'+obj+'.json.gz')
 completed.append(filename)
pid=int((root/'pid').read_text())
live=Path('/proc',str(pid),'stat').exists() and Path('/proc',str(pid),'stat').read_text().split()[2]!='Z'
print(json.dumps({'complete':(root/'results/complete').exists(),'live':live,'available':completed,
                  'log_tail':(root/'worker.log').read_text(errors='replace')[-500:] if not live else ''}))
