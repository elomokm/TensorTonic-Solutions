import numpy as np

def angle_between_3d(v: list, w: list) -> float:
    """
    Returns the angle as a float.
    """
    v = np.array(v, dtype=float)
    w = np.array(w, dtype=float)

    nrm_v = np.linalg.norm(v)
    nrm_w = np.linalg.norm(w)

    c = (np.dot(v,w))/(nrm_v*nrm_w)
    c = np.clip(c , -1.0 , 1.0)
    theta = np.arccos(c)
    return theta