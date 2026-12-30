"""Two-pass flow on a wrapped grid, with the same arithmetic as _numpy_flow."""

import numpy as np
from numba import njit


@njit(cache=True)
def erosion_targets(change, outgoing):
    """Partition flat row-major indices into sand and rock in one pass."""
    indices = np.empty(change.size, dtype=np.intp)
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
def _neighbors(y, x, rows, cols):
    # Negative indices wrap. Keep duplicate directions on one- and two-cell
    # axes, and preserve hydrology.SHIFTS order (west, east, north, south).
    return ((y, x - 1), (y, 0 if x + 1 == cols else x + 1),
            (y - 1, x), (0 if y + 1 == rows else y + 1, x))


@njit(cache=True)
def water_flow(terrain, depth, moisture, absorption, plants, sources, flow_rate, threshold, scale):
    height = terrain + depth
    rows, cols = height.shape
    rate = np.empty_like(height)
    outgoing = np.empty_like(height)
    difference = np.empty_like(height)
    for y in range(rows):
        for x in range(cols):
            level = height[y, x]
            available = moisture[y, x] * flow_rate
            destinations = 1  # source retains one share
            total = 0.0
            for pos in _neighbors(y, x, rows, cols):
                if height[pos] < level:
                    total += available
                    destinations += 1
            rate[y, x] = available / destinations
            outgoing[y, x] = total / destinations

    # All neighbor reads now come from the old heights and rates, so it is
    # safe to update the two public water arrays in place.
    for y in range(rows):
        for x in range(cols):
            level = height[y, x]
            incoming = 0.0
            for pos in _neighbors(y, x, rows, cols):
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
