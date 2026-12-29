"""Compiled movement column for the built-in nine-cell observation."""

import numpy as np
from numba import njit

from .grid import INNER
from .movement import walk_swim_cost


_OFFSETS = ((0, 0),) + INNER
_cost = njit(inline="always")(walk_swim_cost)


@njit(cache=True)
def movement_frame(height, depth, moisture, source, wet_threshold):
    frame = np.zeros(42)
    for i, (dy, dx) in enumerate(_OFFSETS):
        target = ((source[0] + dy) % height.shape[0], (source[1] + dx) % height.shape[1])
        frame[7 + 4 * i] = _cost(height, depth, moisture, source, target, wet_threshold)
    return frame
