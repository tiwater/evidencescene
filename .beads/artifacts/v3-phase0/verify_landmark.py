import numpy as np
from scipy.spatial.transform import Rotation
from evidencescene.observability.factor_graph_observability import build_se3_landmark_jacobians
T=np.eye(4)
T[:3,:3]=Rotation.from_rotvec([.3,-.2,.4]).as_matrix()
T[:3,3]=[.3,.5,-.1]
point=np.array([.8,-.2,1.3])
def measure(t,p):
    return t[:3,:3].T@(p-t[:3,3])
for scale in (1.,1000.):
    t=T.copy()
    t[:3,3]*=scale
    sigma=.02*scale
    ax,*_=build_se3_landmark_jacobians(world_from_camera_poses={0:t},landmarks_world_m={0:point*scale},pose_landmark_observations=[(0,0,sigma)],prior_pose_ids=())
    cols=[]
    for v in np.eye(6):
        def obs(step):
            d=np.eye(4)
            d[:3,:3]=Rotation.from_rotvec(step*v[:3]).as_matrix()
            d[:3,3]=step*v[3:]
            return measure(t@d,point*scale)/sigma
        cols.append((obs(1e-5)-obs(-1e-5))/2e-5)
    numeric=np.array(cols).T
    np.testing.assert_allclose(ax,numeric,atol=1e-8,rtol=1e-7)
    units=np.diag([1.,1.,1.,scale,scale,scale])
    if scale==1: reference=ax
    np.testing.assert_allclose(ax@units,reference,atol=1e-9)
    print('length scale',scale,'maximum absolute Jacobian error',np.abs(ax-numeric).max())
