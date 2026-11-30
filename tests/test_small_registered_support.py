import numpy as np
import pytest

from evidencescene.tracking import _multiview_registration as registration


def test_small_view_requires_distributed_texture_and_actual_sensor_depth(monkeypatch):
    rng = np.random.default_rng(43)
    image = rng.integers(0,255,(24,40),dtype=np.uint8)
    mask = np.zeros(image.shape,np.uint8)
    mask[7:18,10:30] = 1
    completed = mask.astype(float)*.6
    measured = mask.astype(np.uint16)*600
    k = np.array([[100.,0,20.],[0,100.,12.],[0,0,1.]])
    tracker = registration.LandmarkViews()
    # Exercise the fallback reached after the ordinary corner detector fails.
    monkeypatch.setattr(registration,"masked_corners",lambda image, mask: None)
    view = tracker.make_view(image,mask,completed,k,np.eye(4),sensor_grid=(mask,measured))
    assert view is not None and len(view.landmarks)>=6
    for uv in view.pixels:
        u,v=uv.astype(int)
        assert measured[v,u]>0 and mask[v,u]>0
    for partial in (np.zeros_like(measured), np.where(np.arange(24)[:,None] == 12,measured,0)):
        assert tracker.make_view(image,mask,completed,k,np.eye(4),sensor_grid=(mask,partial)) is None
    assert tracker.make_view(np.zeros_like(image),mask,completed,k,np.eye(4),sensor_grid=(mask,measured)) is None
