"""Headless simulation coordinator. No rendering, input or learning backend."""

from __future__ import annotations

import random
import time
import warnings
from typing import TYPE_CHECKING

import numpy as np

import vegetation
from simulation.grid import Tile, build_grid
from simulation.hydrology import step_water
from simulation.movement import MIN_WALK_SWIM_COST, walk_swim_cost
from simulation.random_stream import WorldRandom
from tile_items import TileItem

if TYPE_CHECKING:
    from agents.core import Agent
    from base_creatures import Creature


DEFAULT_JIT = True


class World:
    """One wrapped world. Pass a seed to isolate its random streams from other jobs."""

    HOURS_PER_STEP = 6
    MONITORING_PERIOD = 10

    def __init__(self, size: tuple[int, int], *, generation_method="random", verbose=0,
                 reset_on_dead_world=True, steps_to_reset_world=-1,
                 creatures_to_respawn: tuple[tuple[type[Creature], Agent, int], ...] | None = None,
                 seed: int | None = None, jit: bool = DEFAULT_JIT, cache_initial_grid=False):
        if len(size) != 2 or min(size) < 1:
            raise ValueError("Both map dimensions must be positive")
        self.map_size = size
        self.map_generation_method = generation_method
        self.rng = random if seed is None else WorldRandom(seed)
        self.numpy_rng = np.random if seed is None else np.random.RandomState(seed % 2**32)
        self.verbose = verbose
        self.reset_on_dead_world = reset_on_dead_world
        self.steps_to_reset_world = steps_to_reset_world
        self.creatures_to_respawn = creatures_to_respawn
        self.stack_groups = ()
        self.movement_frame = None
        self._single_cost = walk_swim_cost
        self._fill_penalties = None
        self.water_flow = None
        self.erosion_targets = None
        self._observation_grid_type = None
        self._terrain_unchanged = None
        self.growth_kernel = None
        self.active_indices = None
        self.seed_indices = None
        if jit:
            try:
                from simulation.jit_movement import (
                    ObservationGrid, fill_penalties, movement_frame, single_cost, terrain_unchanged,
                )
                from simulation.jit_water import erosion_targets, water_flow
                from simulation.jit_growth import active_indices, grow, survivors
            except ModuleNotFoundError as exc:
                raise ImportError("Install requirements-jit.txt for simulation JIT or pass jit=False") from exc
            self.movement_frame = movement_frame
            self._single_cost = single_cost
            self._fill_penalties = fill_penalties
            self.water_flow = water_flow
            self.erosion_targets = erosion_targets
            self._observation_grid_type = ObservationGrid
            self._terrain_unchanged = terrain_unchanged
            self.growth_kernel = grow
            self.active_indices = active_indices
            self.seed_indices = survivors

        self._initial_grid_seed = seed if cache_initial_grid else None
        self.reset()

    def reset(self):
        for creature in getattr(self, "creatures", ()):
            creature.tile.occupant = None
        self.total_steps = self.current_time_hours = 0
        self.movement_cache = None
        self._day_costs = {}
        self._movement_rows = None
        self._movement_snapshot = None
        self._penalties = None
        self._penalty_view = None
        self._height_view = None
        self._penalty_threshold = None
        self._seed_sources = None
        self._flow_buffers = None
        self._erosion_indices = None
        self.creatures = []
        self.items_prepare_step_list = []
        self.items_step_list = []
        self.height_mat = np.zeros(self.map_size)
        self.water_source_mat = np.zeros(self.map_size)
        self.moisture_level_mat = np.zeros(self.map_size)
        self.water_relative_height = np.zeros(self.map_size)
        self.absorbtion_coeff_mat = np.zeros(self.map_size)
        self.vegetation_presence_map = np.zeros(self.map_size)
        self.plants = vegetation.PlantGrid(self.map_size)
        self.observation_grid = self._observation_grid_type(self.map_size) if self._observation_grid_type else None
        # Later resets continue both live streams, even for the same world seed.
        self.terrain_map = build_grid(self)
        self._initial_grid_seed = None
        self.flat_tiles = tuple(tile for row in self.terrain_map for tile in row)
        self.restore_stacks()

    def restore_stacks(self):
        """Fill each configured policy's minimum stack count, including after reset."""
        for species, policy, minimum in self.stack_groups:
            count = sum(type(c) is species and c._agent is policy for c in self.creatures)
            for _ in range(minimum - count):
                if len(self.creatures) == len(self.flat_tiles):
                    return
                self.add_creature(species(policy))

    def step(self):
        """Finish a six-hour turn, including the daily update after night.

        Empty worlds skip straight to the next daily update.
        """
        if self.verbose:
            start = time.perf_counter()
        take_turn = bool(self.creatures) and self.current_time_hours < 24
        if take_turn:
            self._step_turn()
        if not take_turn or self.current_time_hours >= 24:
            self._step_day()
        if self.verbose:
            print(f"Step {self.total_steps} took {time.perf_counter() - start:.4f} seconds")

    def _step_turn(self):
        # Terrain arrays are writable by clients between turns. Check once per
        # turn, outside the per-creature loop, including direct NumPy edits.
        if self._day_costs and not self._movement_cache_valid():
            self._day_costs.clear()
        self.movement_cache = self._day_costs
        try:
            # New stacks wait for the next turn. Killed stacks skip their action.
            for creature in self.creatures.copy():
                creature.make_actions()
        finally:
            self.movement_cache = None
        self.current_time_hours += self.HOURS_PER_STEP

    def cache_movement(self, key, frame):
        # Random-only worlds never request a row and need no terrain copies.
        if not self._day_costs:
            self._penalty_threshold = None
            self._movement_snapshot = (self.height_mat.copy(), self.moisture_level_mat.copy(),
                                       self.water_relative_height.copy())
        self._day_costs[key] = frame

    def walk_swim_cost(self, source, target, threshold):
        # A mixed roster already validates the terrain snapshot between turns.
        # Build the byte grid only on the first uncached move. For sparse
        # large maps and random-only worlds, keep the single-cell path.
        if not self.movement_cache or self._fill_penalties is None or len(self.flat_tiles) > 4096:
            return self._single_cost(self.height_mat, self.water_relative_height, self.moisture_level_mat,
                                     source, target, threshold)
        if self._penalty_threshold != threshold:
            if self._penalties is None:
                self._penalties = np.empty(self.map_size, dtype=np.uint8)
                self._penalty_view = memoryview(self._penalties)
            self._fill_penalties(self.water_relative_height, self.moisture_level_mat, threshold, self._penalties)
            self._height_view = memoryview(self.height_mat)
            self._penalty_threshold = threshold
        penalties = self._penalty_view
        height = self._height_view
        return (MIN_WALK_SWIM_COST if height[source] > height[target] else 3.0) + penalties[source] + penalties[target]

    def _movement_cache_valid(self):
        snapshot = self._movement_snapshot
        if snapshot is None or not self._day_costs:
            return False
        height, moisture, depth = self.height_mat, self.moisture_level_mat, self.water_relative_height
        if self._terrain_unchanged is not None:
            return self._terrain_unchanged(height, moisture, depth, *snapshot)
        return (np.array_equal(height, snapshot[0]) and np.array_equal(moisture, snapshot[1])
                and np.array_equal(depth, snapshot[2]))

    def _step_day(self):
        self.current_time_hours = 0
        self._seed_sources = self.prepare_step_vegetation_mat(numeric=True, reuse=True)
        for item in self.items_prepare_step_list.copy():
            item.prepare_step()
        for item in self.items_step_list.copy():
            item.step()
        self.step_water_mat()
        self.step_vegetation_mat()
        for creature in self.creatures:
            creature.new_day()
        if self.total_steps % self.MONITORING_PERIOD == 0:
            self.monitor()
        self.total_steps += 1

    def multiple_steps(self, steps_cnt):
        for _ in range(steps_cnt):
            self.step()

    def prepare_step_vegetation_mat(self, *, numeric=False, reuse=False):
        return vegetation.prepare_growth(self, numeric=numeric, reuse=reuse)

    def step_water_mat(self):
        self._day_costs.clear()
        self._movement_snapshot = None
        step_water(self)

    def step_vegetation_mat(self):
        sources, self._seed_sources = self._seed_sources, None
        vegetation.spread_seeds(self, sources)

    def get_tile_by_index(self, tile_index, offset=(0, 0)):
        row = (tile_index[0] + offset[0]) % self.map_size[0]
        col = (tile_index[1] + offset[1]) % self.map_size[1]
        return self.terrain_map[row][col]

    def get_creature_on_tile(self, tile: Tile):
        return tile._occupant if tile.world is self else None

    def add_creature(self, creature: Creature, position=None):
        """Register a living stack. Explicit placements must refer to a free tile."""
        if creature.tile is not None and creature.tile.occupant is creature:
            raise ValueError("Stack already registered")
        if position is None:
            position = (self.rng.randrange(self.map_size[0]), self.rng.randrange(self.map_size[1]))
            tile = self.get_tile_by_index(position)
            if self.get_creature_on_tile(tile) is not None:
                available = [t for t in self.flat_tiles if t.occupant is None]
                if not available:
                    return
                tile = self.rng.choice(available)
        else:
            tile = self.get_tile_by_index(position)
            if tile.occupant is not None:
                raise ValueError(f"Tile {tile.in_map_position} already occupied")

        # Initial observations historically precede registration.
        creature.set_tile(tile)
        tile.occupant = creature
        self.creatures.append(creature)

    def move_creature(self, creature: Creature, destination: Tile):
        """Change both sides of the occupancy index without rebuilding observations."""
        occupant = self.try_move_creature(creature, destination)
        if occupant is not None and occupant is not creature:
            raise ValueError("Destination already occupied")

    def try_move_creature(self, creature: Creature, destination: Tile):
        """Move to a vacant tile, or return the blocking stack for interaction."""
        origin = creature.tile
        if (creature.world is not self or origin.occupant is not creature or
                destination.world is not self or
                self.flat_tiles[destination.flat_index] is not destination):
            raise ValueError("Stack and destination must belong to this world")
        occupant = self.get_creature_on_tile(destination)
        if occupant is not None:
            return occupant
        origin.occupant = None
        destination.occupant = creature
        creature.tile = destination
        return None

    def remove_creature(self, creature: Creature) -> bool:
        if creature.world is not self or creature.tile.occupant is not creature:
            return False
        self.creatures.remove(creature)
        creature.tile.occupant = None
        return True

    def monitor(self):
        """Check reset conditions and restore populations below their thresholds."""
        # Grass and cactus share a food group, so check the plant type.
        # Stop on the first non-cactus plant, normally within a few tiles.
        if self.reset_on_dead_world and not any(
                kind != vegetation.Cactus.TYPE
                for tile in self.flat_tiles for kind in tile.vegetation_dict):
            if self.verbose:
                print("The world is barren or contains only cacti, resetting...")
            self.reset()
            return
        if 0 < self.steps_to_reset_world < self.total_steps:
            if self.verbose:
                print(f"Maximum world steps of {self.steps_to_reset_world} reached, resetting...")
            self.reset()
            return

        self.restore_stacks()
        if self.creatures_to_respawn:
            counts = {}
            for creature in self.creatures:
                counts[creature.TYPE] = counts.get(creature.TYPE, 0) + creature.species_cnt
            for species, policy, minimum in self.creatures_to_respawn:
                if counts.get(species.TYPE, 0) < minimum:
                    self.add_creature(species(policy))

    def add_active_item(self, item: TileItem):
        if item.HAS_PREPARE_STEP:
            self.items_prepare_step_list.append(item)
        if item.HAS_STEP:
            self.items_step_list.append(item)

    def delete_active_item(self, item: TileItem) -> None:
        is_deleted = False  # flag to check if the item was deleted from any of the lists
        if item in self.items_prepare_step_list:
            self.items_prepare_step_list.remove(item)
            is_deleted = True
        if item in self.items_step_list:
            self.items_step_list.remove(item)
            is_deleted = True
        if not is_deleted:
            warnings.warn("Request to remove an un-existing TileItem")

    def update_tile_height(self, tile_coords: tuple, new_height: float):
        self.height_mat[tile_coords] = new_height
        if self._day_costs:
            self._day_costs.clear()

    def update_water_source(self, tile_coords: tuple, new_water_source: float):
        self.water_source_mat[tile_coords] = new_water_source

    def update_absorbtion_coeff(self, tile_coords: tuple, new_absorbtion_coeff: float):
        self.absorbtion_coeff_mat[tile_coords] = new_absorbtion_coeff

    def update_vegetation_presence(self, tile_coords: tuple, presented: float):
        """
        :param tile_coords:
        :param presented: float, 1.0 if any vegetation is presented on the tile and 0.0 otherwise
        :return:
        """
        self.vegetation_presence_map[tile_coords] = presented
        self._seed_sources = None
