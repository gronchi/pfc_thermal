"""Cartesian faces with a uniformly fine button region and graded outer cells."""
import numpy as np


def graded_faces(half_width, center, radius, spacing, sample_spacing=None):
    if sample_spacing is None:
        return np.linspace(-half_width, half_width, int(np.ceil(2*half_width/spacing))+1)
    fine = min(sample_spacing, spacing)
    lo, hi = max(-half_width, center-radius), min(half_width, center+radius)
    core = np.linspace(lo, hi, int(np.ceil((hi-lo)/fine))+1)
    left, right = [lo], [hi]
    step = fine
    while left[-1] > -half_width+1e-14:
        step = min(step*1.35, spacing)
        left.append(max(-half_width, left[-1]-step))
    step = fine
    while right[-1] < half_width-1e-14:
        step = min(step*1.35, spacing)
        right.append(min(half_width, right[-1]+step))
    return np.r_[left[:0:-1], core, right[1:]]
