"""Compiled movement and live features for the built-in nine-cell observation."""

import numpy as np
from numba import njit
from numba.extending import register_jitable

from .grid import INNER
from .movement import slope_cost, terrain_penalty, walk_swim_cost


_OFFSETS = ((0, 0),) + INNER
register_jitable(inline="always")(terrain_penalty)
register_jitable(inline="always")(slope_cost)
single_cost = njit(cache=True, inline="always")(walk_swim_cost)


@njit(cache=True)
def fill_penalties(depth, moisture, threshold, penalties):
    if depth.shape != moisture.shape or depth.shape != penalties.shape:
        raise ValueError("Movement grid dimensions must match")
    for y in range(depth.shape[0]):
        for x in range(depth.shape[1]):
            penalties[y, x] = terrain_penalty(depth, moisture, (y, x), threshold)


class ObservationGrid:
    """Keep live fields separate from terrain costs and retained policy frames."""

    def __init__(self, size):
        # A single kernel argument and adjacent reads for each visible tile.
        # Keep writable views for the existing item, plant and stack updates.
        self.cells = np.zeros((*size, 4))
        self.grass = self.cells[:, :, 0]
        self.meat = self.cells[:, :, 1]
        self.species = self.cells[:, :, 2]
        self.population = self.cells[:, :, 3]

    def fill(self, frame, movement, animal, meat):
        _fill_live(frame, movement, animal.tile.in_map_position, self.cells, int(meat),
                   animal.CREATURE_NORMALIZED_ID, animal.current_hp / animal.MAX_HP,
                   animal.current_food / animal.MAX_FOOD_SUPPLY,
                   animal.movement_points / animal.MAX_MOVEMENT_POINTS,
                   animal.species_cnt / animal.MAX_SPECIES_CNT, animal.species_cnt_change)


@njit(inline="always")
def _neighbor(source, dy, dx, rows, cols):
    # Radius one crosses each boundary by at most one cell. Negative
    # indices wrap to the last row or column, even on 1x1 maps.
    y, x = source[0] + dy, source[1] + dx
    return (0 if y == rows else y), (0 if x == cols else x)


@njit(cache=True)
def _fill_live(frame, movement, source, cells, food_column, kind, hp, supply, points, count, change):
    frame[0], frame[1], frame[2] = kind, hp, supply
    frame[3], frame[4], frame[5] = points, count, change
    for i, (dy, dx) in enumerate(_OFFSETS):
        y, x = _neighbor(source, dy, dx, cells.shape[0], cells.shape[1])
        frame[6 + 4 * i] = cells[y, x, food_column]
        frame[7 + 4 * i] = movement[7 + 4 * i]
        frame[8 + 4 * i] = cells[y, x, 2]
        frame[9 + 4 * i] = cells[y, x, 3]


@njit(cache=True)
def terrain_unchanged(height, moisture, depth, old_height, old_moisture, old_depth):
    """Compare the three public arrays in one pass without allocating masks."""
    if not (height.shape == moisture.shape == depth.shape ==
            old_height.shape == old_moisture.shape == old_depth.shape):
        return False
    for row in range(height.shape[0]):
        for col in range(height.shape[1]):
            if (height[row, col] != old_height[row, col]
                    or moisture[row, col] != old_moisture[row, col]
                    or depth[row, col] != old_depth[row, col]):
                return False
    return True


@njit(cache=True)
def movement_frame(height, depth, moisture, source, wet_threshold, frame=None):
    if frame is None:
        frame = np.zeros(42)
    elif frame.shape != (42,):
        raise ValueError("A movement row needs 42 entries")
    origin = height[source]
    penalty = terrain_penalty(depth, moisture, source, wet_threshold)
    for i, (dy, dx) in enumerate(_OFFSETS):
        target = _neighbor(source, dy, dx, height.shape[0], height.shape[1])
        frame[7 + 4 * i] = (slope_cost(origin, height[target]) + penalty
                            + terrain_penalty(depth, moisture, target, wet_threshold))
    return frame
