"""Two-pass flow on a wrapped grid, with the same arithmetic as _numpy_flow."""

import numpy as np
from numba import njit

from .hydrology import SHIFTS


@njit(cache=True)
def erosion_targets(change, outgoing, indices=None):
    """Partition flat row-major indices into sand and rock in one pass."""
    if indices is None:
        indices = np.empty(change.size, dtype=np.intp)
    elif indices.size != change.size:
        raise ValueError("Erosion needs one index per cell")
    left, right = 0, change.size
    for i in range(change.size):
        delta = change[i] * 3e-4
        if abs(delta) > 1e-7:
            if outgoing[i] < 1e-8:
                indices[left] = i
                left += 1
                change[i] = -delta * 0.01
            else:
                right -= 1
                indices[right] = i
                change[i] = -abs(delta)
    # Reverse only the rock view to visit both groups in ascending order.
    return indices[:left], indices[right:][::-1]


@njit(inline="always")
def _wrap_edges(plane):
    """Refresh the one-cell border. Cardinal flow never reads the corners."""
    for x in range(1, plane.shape[1] - 1):
        plane[0, x] = plane[-2, x]
        plane[-1, x] = plane[1, x]
    for y in range(1, plane.shape[0] - 1):
        plane[y, 0] = plane[y, -2]
        plane[y, -1] = plane[y, 1]


@njit(cache=True)
def water_flow(terrain, depth, moisture, absorption, plants, sources, flow_rate, threshold, scale,
               buffers=None):
    rows, cols = terrain.shape
    if buffers is None:
        buffers = (np.empty((2, rows + 2, cols + 2), dtype=terrain.dtype),
                   np.empty((2, rows, cols), dtype=terrain.dtype))
    if buffers[0].shape != (2, rows + 2, cols + 2) or buffers[1].shape != (2, rows, cols):
        raise ValueError("Water buffers must match the terrain and its wrapped border")
    height, rate = buffers[0]
    outgoing, difference = buffers[1]
    for y in range(rows):
        for x in range(cols):
            height[y + 1, x + 1] = terrain[y, x] + depth[y, x]
    _wrap_edges(height)
    for y in range(rows):
        for x in range(cols):
            level = height[y + 1, x + 1]
            available = moisture[y, x] * flow_rate
            destinations = 1  # source retains one share
            total = 0.0
            for dy, dx in SHIFTS:
                lower = height[y + 1 + dy, x + 1 + dx] < level
                total += available if lower else 0.0
                destinations += lower
            rate[y + 1, x + 1] = available / destinations
            outgoing[y, x] = total / destinations

    # All neighbor reads now come from the old heights and rates, so it is
    # safe to update the two public water arrays in place.
    _wrap_edges(rate)
    for y in range(rows):
        for x in range(cols):
            level = height[y + 1, x + 1]
            incoming = 0.0
            for dy, dx in SHIFTS:
                pos = (y + 1 + dy, x + 1 + dx)
                if height[pos] > level:
                    incoming += rate[pos]
            delta = incoming - outgoing[y, x]
            difference[y, x] = delta
            loss = absorption[y, x] * (1 - 0.95 * terrain[y, x])
            loss *= 1 - 0.5 * plants[y, x]
            value = moisture[y, x] + (sources[y, x] + delta - loss)
            value = 0.0 if value < 1e-4 else min(value, 1.0)
            moisture[y, x] = value
            depth[y, x] = max((value - threshold) * scale, 0.0)
    return difference, outgoing
