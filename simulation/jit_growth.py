"""Numerical growth of the two built-in species in simulation order."""

from functools import lru_cache
from itertools import repeat, starmap

import numpy as np
from numba import njit, typeof
from numba.experimental import jitclass

from .grid import INNER
from .random_stream import growth_stream
from vegetation import CACTUS, EMPTY, GROWTH_BATCH, Grass, Cactus

# Give Numba a typed, zero-length buffer for the direct-stream specialization.
_NO_DRAWS = np.empty(0)


@jitclass([("generator", typeof(np.random.default_rng(0)))])
class GrowthStream:
    """Unbox the NumPy generator once per world, keeping its MT19937 state live."""

    def __init__(self, generator):
        self.generator = generator


try:
    from ._seed_trials import fill_draws
except ImportError:
    def fill_draws(draw, output, start, count):
        output[start:start + count] = np.fromiter(starmap(draw, repeat((), count)), float, count=count)


@lru_cache(maxsize=8)
def _wrapped_axis(length):
    indices = (np.arange(length)[:, None] + np.arange(-2, 3)) % length
    indices.flags.writeable = False
    return indices


@njit(inline="always")
def _sum25(water, rows, cols):
    # NumPy reduces 25 contiguous float64 samples in eight lanes, then
    # combines pairs and adds the tail. Keep that order for exact replay.
    a, b, c, d, e = rows
    x, y, z, u, v = cols
    s0 = water[a, x] + water[b, u] + water[d, y]
    s1 = water[a, y] + water[b, v] + water[d, z]
    s2 = water[a, z] + water[c, x] + water[d, u]
    s3 = water[a, u] + water[c, y] + water[d, v]
    s4 = water[a, v] + water[c, z] + water[e, x]
    s5 = water[b, x] + water[c, u] + water[e, y]
    s6 = water[b, y] + water[c, v] + water[e, z]
    s7 = water[b, z] + water[d, x] + water[e, u]
    return (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) + water[e, v]


@njit(cache=True)
def survivors(active, kind):
    """Compact the day's occupied slots before any landing can refill a gap."""
    n = 0
    for i in active:
        if kind[i] != EMPTY:
            active[n] = i
            n += 1
    return active[:n]


@njit(cache=True)
def _sample_water(water, axes, i, j):
    if water.ndim == 1:
        return water[j]  # Custom radius, already reduced.
    row, col = divmod(i, water.shape[1])
    return _sum25(water, axes[0][row], axes[1][col])


@njit(cache=True)
def active_indices(presence, indices):
    """Write occupied slots in the same order as flatnonzero, including wrapped maps."""
    if indices.size < presence.size:
        raise ValueError("Active plant buffer must cover the whole map")
    n = 0
    for i in range(presence.size):
        if presence.flat[i] != 0:
            indices[n] = i
            n += 1
    return indices[:n]


@njit(cache=True)
def _plan(indices, water, axes, moisture, depth, kind, size, nutrition, rules, blocks):
    """Each row gives an end index, random() count and whether randint is certain."""
    grass_min, cactus_min, dry, wet, _, _ = rules
    n = draws = 0
    for j, i in enumerate(indices):
        total = _sample_water(water, axes, i, j)
        moisture[i] = total
        cactus = kind[i] == CACTUS
        draws += 1
        if depth[i] > 1e-4:
            smallest_factor = 0.95 - 0.2
            largest_factor = 0.95
        elif cactus:
            draws += not (total > wet)
            smallest_factor = 0.99 - 0.05
            largest_factor = 0.99 if total > wet else 1.001 + 0.005
        else:
            draws += not (total < dry)
            smallest_factor = 0.99 - 0.05 - 0.01 * (1 - nutrition[i])
            largest_factor = 0.99 if total < dry else 1.01 + 0.1 * nutrition[i]
        minimum = cactus_min if cactus else grass_min
        if (size[i] * smallest_factor <= minimum or not 0 <= nutrition[i] <= 1):
            blocks[n, 0], blocks[n, 1] = j + 1, draws
            blocks[n, 2] = 0 <= nutrition[i] <= 1 and size[i] * largest_factor < minimum
            n += 1
            draws = 0
    if draws:
        blocks[n, 0], blocks[n, 1] = len(indices), draws
        blocks[n, 2] = 0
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
def _draw(stream, draws, k):
    if stream is None:
        return draws[k]
    return stream.generator.random()


@njit(inline="always")
def _population_loss(stream):
    # Match Random.randint(1, 3) on the shared MT19937, including rejection
    # of 3 before advancing to the next plant. Use one full word per attempt.
    while True:
        value = stream.generator.integers(0, 4294967296, dtype=np.uint32) >> 30
        if value < 3:
            return 1 + int(value)


@njit(cache=True)
def _apply(indices, start, stop, depth, kind, size, moisture, nutrition,
           shape, rules, draws, used, population, deaths, stream=None, water=None, axes=None):
    """Numba specializes this loop for direct seeded draws or buffered callbacks."""
    grass_min, cactus_min, dry, wet, grass_decay, cactus_decay = rules
    k = dead = 0
    for j in range(start, stop):
        i = indices[j]
        if stream is not None:
            moisture[i] = _sample_water(water, axes, i, j)
        total = moisture[i]
        cactus = kind[i] == CACTUS
        if depth[i] > 1e-4:
            factor = 0.95 - _draw(stream, draws, k) * 0.2
        elif cactus:
            decay = total > wet
            if not decay:
                decay = _draw(stream, draws, k) < cactus_decay
                k += 1
            if decay:
                factor = 0.99 - _draw(stream, draws, k) * 0.05
            elif _crowded(kind, i, shape[0], shape[1]):
                factor = 0.9995 - _draw(stream, draws, k) * 0.0005
            else:
                factor = 1.001 + _draw(stream, draws, k) * 0.005
        else:
            decay = total < dry
            if not decay:
                decay = _draw(stream, draws, k) < grass_decay
                k += 1
            if decay:
                factor = 0.99 - _draw(stream, draws, k) * 0.05 - 0.01 * (1 - nutrition[i])
            else:
                factor = 1.01 + _draw(stream, draws, k) * 0.1 * nutrition[i]
        k += 1
        size[i] = min(size[i] * factor, 1.0)
        minimum = cactus_min if cactus else grass_min
        if size[i] < minimum:
            if stream is None:
                if k == used:
                    # The last loss was uncertain. Draw it only now that we know.
                    return dead, True
                population[i] -= int(draws[k])
                k += 1
            else:
                population[i] -= _population_loss(stream)
            if population[i] > 0:
                size[i] = minimum
            else:
                # Later cacti see the removal now. Detach Python handles after the run.
                kind[i] = EMPTY
                deaths[dead] = i
                dead += 1
    return dead, False


def grow(grid, indices, water, depth, shape, draw):
    """Use a single pass whenever the world owns a compatible native stream."""
    rules = (Grass.MIN_PLANT_SIZE, Cactus.MIN_PLANT_SIZE,
             Grass.MIN_MOISTURE_REQUIRED, Cactus.MAX_MOISTURE_REQUIRED,
             Grass.RANDOM_DECAY_PROBABILITY, Cactus.RANDOM_DECAY_PROBABILITY)
    axes = (_wrapped_axis(shape[0]), _wrapped_axis(shape[1])) if water.ndim == 2 else None
    if grid.growth_deaths is None:
        grid.growth_deaths = np.empty(min(len(grid.handles), GROWTH_BATCH), dtype=np.intp)
    deaths = grid.growth_deaths
    rng = grid.handles[indices[0]].rng
    stream = growth_stream(rng, draw, GrowthStream)
    if stream is not None:
        dead, _ = _apply(indices, 0, len(indices), depth, grid.kind, grid.size, grid.moisture,
                         grid.nutrition, shape, rules, _NO_DRAWS, 0, grid.count, deaths, stream, water, axes)
        if dead:
            for i in deaths[:dead].tolist():
                grid.handles[i]._delete_plant()
        return

    if grid.growth_draws is None:
        # At most two random() values and one population loss per occupied slot.
        grid.growth_draws = np.empty(3 * deaths.size)
        grid.growth_blocks = np.empty((deaths.size + 1, 3), dtype=np.intp)
    blocks = _plan(indices, water, axes, grid.moisture, depth, grid.kind, grid.size, grid.nutrition,
                   rules, grid.growth_blocks)
    draws = grid.growth_draws
    randint = rng.randint
    start = used = 0
    for stop, count, certain in blocks.tolist():
        fill_draws(draw, draws, used, count)
        used += count
        if certain:
            draws[used] = randint(1, 3)
            used += 1
            if stop < len(indices):
                continue
        dead, cull = _apply(indices, start, stop, depth, grid.kind, grid.size, grid.moisture,
                            grid.nutrition, shape, rules, draws, used, grid.count, deaths)
        if dead:
            for i in deaths[:dead].tolist():
                grid.handles[i]._delete_plant()
        if cull:
            grid.handles[indices[stop - 1]].clear_dead_plants()
        start = stop
        used = 0
