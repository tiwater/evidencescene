"""Observe the unchanged verifier's reasons for rejecting each candidate on an opened development group."""
import collections
import inspect
import json
import linecache
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from evidencescene.tracking._measured_gauge_link import FirstViewBearings

def diagnose(folder, name):
    label = next(obj for obj in json.loads((folder / '_object_settings.json').read_text())['exported_objects'] if obj['class'] == name)
    intr = json.loads((folder / '_camera_settings.json').read_text())['camera_settings'][0]['intrinsic_settings']
    k = np.array([[intr['fx'], intr.get('s', 0), intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]], np.float32)
    source = None
    counts = collections.Counter()
    rows = []
    for index, file in enumerate(sorted(folder.glob('*.jpg'))):
        stem = file.stem
        mask = np.asarray(Image.open(folder / (stem+'.seg.png'))) == label['segmentation_class_id']
        if not np.any(mask):
            continue
        depth = np.rint(np.asarray(Image.open(folder / (stem+'.depth.png')), dtype=np.float64)/10).astype(np.uint16)
        frame = SimpleNamespace(mask=mask, color_rgb=np.asarray(Image.open(file).convert('RGB')), depth_mm=depth, intrinsics=k, evidence_hash=stem)
        if source is None:
            source = FirstViewBearings(frame)
            counts['source_corners'] = 0 if source.pixels is None else len(source.pixels)
            counts['source_pixels'] = int(mask.sum())
            continue
        record = {'frame': index, 'target_depth': int(np.count_nonzero(mask & (depth > 0)))}
        def trace(inner, event, arg):
            if inner.f_code != FirstViewBearings.link.__code__:
                return None
            if event == 'line' and linecache.getline(inner.f_code.co_filename,inner.f_lineno).strip().startswith('src,dst,depth='):
                values = inner.f_locals
                x,y = values['x'],values['y']
                fw,rv = values['fw'].ravel()>0,values['rv'].ravel()>0
                consistent = np.linalg.norm(values['reverse']-values['src'],axis=1)<.8
                inside = values['mask'][y,x]>0
                low,high = values['low'][y,x],values['high'][y,x]
                for key,mask in [('cycle',fw&rv&consistent),('on_mask',fw&rv&consistent&inside),('positive',fw&rv&consistent&inside&(values['z'][y,x]>0)),('local_min',fw&rv&consistent&inside&(low>0)),('stable',values['ok'])]:
                    record[key] = int(mask.sum())
            if event == 'return':
                record['reason'] = ('validated' if arg is not None else linecache.getline(inner.f_code.co_filename, inner.f_lineno-1).strip())
                for key in ('ok','held','validated'):
                    value = inner.f_locals.get(key)
                    if isinstance(value,np.ndarray):
                        record[key] = int(value.sum())
            return trace
        sys.settrace(trace)
        try:
            source.link(frame)
        finally:
            sys.settrace(None)
        counts[record['reason']] += 1
        rows.append(record)
    return dict(summary=counts,frames=rows)

if __name__ == '__main__':
    cv2.setNumThreads(1)
    folder = Path(sys.argv[1])
    result = diagnose(folder,sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+'\n')
    print(result['summary'])
