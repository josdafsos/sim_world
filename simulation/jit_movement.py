"""Compiled movement and live features for the built-in nine-cell observation."""

import numpy as np
from numba import njit

from .grid import INNER
from .movement import walk_swim_cost


_OFFSETS = ((0, 0),) + INNER
_cost = njit(inline="always")(walk_swim_cost)


class ObservationGrid:
    """Keep live fields separate from terrain costs and retained policy frames."""

    def __init__(self, size):
        self.grass = np.zeros(size, dtype=np.bool_)
        self.meat = np.zeros(size, dtype=np.bool_)
        self.species = np.zeros(size)
        self.population = np.zeros(size)

    def fill(self, frame, movement, animal, *, meat):
        _fill_live(frame, movement, animal.tile.in_map_position,
                   self.meat if meat else self.grass, self.species, self.population,
                   animal.CREATURE_NORMALIZED_ID, animal.current_hp / animal.MAX_HP,
                   animal.current_food / animal.MAX_FOOD_SUPPLY,
                   animal.movement_points / animal.MAX_MOVEMENT_POINTS,
                   animal.species_cnt / animal.MAX_SPECIES_CNT, animal.species_cnt_change)


@njit(cache=True)
def _fill_live(frame, movement, source, food, species, population, kind, hp, supply, points, count, change):
    frame[0], frame[1], frame[2] = kind, hp, supply
    frame[3], frame[4], frame[5] = points, count, change
    for i, (dy, dx) in enumerate(_OFFSETS):
        pos = ((source[0] + dy) % food.shape[0], (source[1] + dx) % food.shape[1])
        frame[6 + 4 * i] = food[pos]
        frame[7 + 4 * i] = movement[7 + 4 * i]
        frame[8 + 4 * i] = species[pos]
        frame[9 + 4 * i] = population[pos]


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
def movement_frame(height, depth, moisture, source, wet_threshold):
    frame = np.zeros(42)
    for i, (dy, dx) in enumerate(_OFFSETS):
        target = ((source[0] + dy) % height.shape[0], (source[1] + dx) % height.shape[1])
        frame[7 + 4 * i] = _cost(height, depth, moisture, source, target, wet_threshold)
    return frame
