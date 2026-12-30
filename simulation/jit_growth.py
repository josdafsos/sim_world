"""Numerical growth of the two built-in species in simulation order."""

from itertools import repeat, starmap

import numpy as np
from numba import njit

from .grid import INNER
from vegetation import CACTUS, Grass, Cactus


@njit(cache=True)
def _plan(indices, totals, depth, kind, size, nutrition, rules):
    """Count guaranteed draws, splitting where a random cull might intervene."""
    grass_min, cactus_min, dry, wet, _, _ = rules
    blocks = np.empty((len(indices) + 1, 2), dtype=np.intp)
    n = draws = 0
    for j, i in enumerate(indices):
        cactus = kind[i] == CACTUS
        draws += 1
        if depth[i] > 1e-4:
            smallest_factor = 0.95 - 0.2
        elif cactus:
            draws += not (totals[j] > wet)
            smallest_factor = 0.99 - 0.05
        else:
            draws += not (totals[j] < dry)
            smallest_factor = 0.99 - 0.05 - 0.01 * (1 - nutrition[i])
        minimum = cactus_min if cactus else grass_min
        if (size[i] * smallest_factor <= minimum or not 0 <= nutrition[i] <= 1):
            blocks[n, 0], blocks[n, 1] = j + 1, draws
            n += 1
            draws = 0
    if draws:
        blocks[n, 0], blocks[n, 1] = len(indices), draws
        n += 1
    return blocks[:n]


@njit(inline="always")
def _crowded(kind, i, rows, cols):
    y, x = divmod(i, cols)
    for dy, dx in INNER:
        if kind[((y + dy) % rows) * cols + (x + dx) % cols] == CACTUS:
            return True
    return False


@njit(cache=True)
def _apply(indices, start, stop, totals, depth, kind, size, moisture, nutrition, shape, rules, draws):
    grass_min, cactus_min, dry, wet, grass_decay, cactus_decay = rules
    k = 0
    for j in range(start, stop):
        i = indices[j]
        total = totals[j]
        moisture[i] = total
        cactus = kind[i] == CACTUS
        if depth[i] > 1e-4:
            factor = 0.95 - draws[k] * 0.2
        elif cactus:
            decay = total > wet
            if not decay:
                decay = draws[k] < cactus_decay
                k += 1
            if decay:
                factor = 0.99 - draws[k] * 0.05
            elif _crowded(kind, i, shape[0], shape[1]):
                factor = 0.9995 - draws[k] * 0.0005
            else:
                factor = 1.001 + draws[k] * 0.005
        else:
            decay = total < dry
            if not decay:
                decay = draws[k] < grass_decay
                k += 1
            if decay:
                factor = 0.99 - draws[k] * 0.05 - 0.01 * (1 - nutrition[i])
            else:
                factor = 1.01 + draws[k] * 0.1 * nutrition[i]
        k += 1
        size[i] = min(size[i] * factor, 1.0)
    return size[i] < (cactus_min if cactus else grass_min)


def grow(grid, indices, totals, depth, shape, draw):
    """Use the world's own Python RNG, including randint between growth runs."""
    rules = (Grass.MIN_PLANT_SIZE, Cactus.MIN_PLANT_SIZE,
             Grass.MIN_MOISTURE_REQUIRED, Cactus.MAX_MOISTURE_REQUIRED,
             Grass.RANDOM_DECAY_PROBABILITY, Cactus.RANDOM_DECAY_PROBABILITY)
    blocks = _plan(indices, totals, depth, grid.kind, grid.size, grid.nutrition, rules)
    start = 0
    for stop, count in blocks.tolist():
        draws = np.fromiter(starmap(draw, repeat((), count)), dtype=np.float64, count=count)
        if _apply(indices, start, stop, totals, depth, grid.kind, grid.size, grid.moisture,
                  grid.nutrition, shape, rules, draws):
            # Deletion must be visible to adjacent cacti in the next run.
            grid.handles[indices[stop - 1]].clear_dead_plants()
        start = stop
