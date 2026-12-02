"""Require successful GPU hand inference from the identical installed overlay."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

root=Path(__file__).resolve().parent
previous=Path(sys.argv[1])
clip=next(iter(json.loads((previous/'plan.json').read_text())))
options=vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(root/'weights/hand_landmarker.task'),
                                    delegate=BaseOptions.Delegate.GPU),running_mode=vision.RunningMode.VIDEO,num_hands=2)
hands=0
with ZipFile(previous/'inputs'/clip['filename']) as z,vision.HandLandmarker.create_from_options(options) as model:
    for i in range(0,clip['frames'],4):
        buf=np.frombuffer(z.read(f'rgb/{i:06}.jpg'),np.uint8)
        rgb=cv2.cvtColor(cv2.imdecode(buf,1),cv2.COLOR_BGR2RGB)
        result=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),33*i)
        hands+=len(result.hand_landmarks)
        if hands:
            break
assert hands>0
print(json.dumps(dict(version=mp.__version__,hands=hands,frame=i)))
