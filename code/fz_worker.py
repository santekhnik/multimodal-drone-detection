"""Fuzzy controller evaluation of independent sequences, spread over worker processes."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from fusion_controller import AvailabilityAwareFusion
_NC = None
def fz(VA):
    """controller output for one sequence; the state is reset at its start"""
    global _NC
    if _NC is None: _NC = AvailabilityAwareFusion()
    _NC.reset(); return np.array([_NC.threat(float(v), float(u)) for v, u in zip(*VA)])
def fz_many(jobs, workers=8):
    with ProcessPoolExecutor(workers) as ex: return list(ex.map(fz, jobs, chunksize=max(1, len(jobs) // (workers * 4))))
