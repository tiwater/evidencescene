"""Verify the installed observation-session default on a complete corrected YCB-M development track."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]/"receipts/publication-e88bf9c"))
from verify_installed_session import ObjectCentricObservationSession, RegisteredBundleTrackInput, SuppliedMasks, verify_sources


def verify(repo, revision, wheel, site, inputs, trajectory):
    count=verify_sources(repo,revision,wheel,site)
    ref=json.loads(gzip.decompress(trajectory.read_bytes()))
    folder=inputs/ref["scene"]
    objects=json.loads((folder/"_object_settings.json").read_bytes())["exported_objects"]
    label,=[o["segmentation_class_id"] for o in objects if o["class"]==ref["object"]]
    k=json.loads((folder/"_camera_settings.json").read_bytes())["camera_settings"][0]["intrinsic_settings"]
    intr=np.array([[k["fx"],k.get("s",0),k["cx"]],[0,k["fy"],k["cy"]],[0,0,1]],np.float32)
    stream=hashlib.sha256(intr.tobytes())
    checks={r["frame"]:r.get("temporal") for r in ref["pose_checks"]}
    challenged=[]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    with ObjectCentricObservationSession(masks=SuppliedMasks()) as session:
        for i,expected in enumerate(ref["poses"]):
            if i<ref["first_visible"]:
                if expected is not None:raise ValueError("pose before visibility")
                continue
            stem=f"{i:06d}"
            with Image.open(folder/(stem+".jpg")) as image:
                rgb=np.asarray(image.convert("RGB"))
            with Image.open(folder/(stem+".depth.png")) as image:
                depth=np.rint(np.asarray(image,dtype=np.float64)/10).astype(np.uint16)
            with Image.open(folder/(stem+".seg.png")) as image:
                mask=np.asarray(image)==label
            h=hashlib.sha256()
            for a in (rgb,depth,mask):
                h.update(a)
            stream.update(i.to_bytes(8,"big"))
            stream.update(h.digest())
            stamp=1_000_000_000+i*33_333_333
            frame=RegisteredBundleTrackInput(("ycbm",0,"r200",ref["scene"],"color","rgbd",ref["object"]),
                                            stamp,stamp,rgb,depth,mask,intr,h.hexdigest())
            result=session.advance(frame,initialize=i==ref["first_visible"])
            if (result["camera_from_object"]!=expected or result["pose_source"]!="multiview_rgbd"
                or result["registration_device"]!="cuda" or result.get("temporal_motion_evidence")!=checks.get(i)):
                raise ValueError(f"installed session disagrees with the registered replay at {i}")
            if (checks.get(i) or {}).get("method")=="primary_challenged_by_two_measured_surfaces":
                challenged.append(i)
    if stream.hexdigest()!=ref["decoded_inputs_sha256"] or not challenged:
        raise ValueError("mismatched input or missing corrected outputs")
    return dict(revision=revision,wheel=wheel.name,wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                verified_modules=count,decoded_inputs_sha256=stream.hexdigest(),scene=ref["scene"],object=ref["object"],
                registered_trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                entry_point="ObjectCentricObservationSession.advance",mask_provider="supplied registered segmentation",
                observations=len(ref["poses"]),published=sum(p is not None for p in ref["poses"]),
                primary_corrections=len(challenged),corrected_frames=challenged)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("repo","wheel","site","inputs","trajectory"):
        p.add_argument(field,type=Path)
    p.add_argument("revision")
    print(json.dumps(verify(**vars(p.parse_args())),indent=2,allow_nan=False))
