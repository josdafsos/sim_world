"""Seed dispersal must preserve both causal order and the shared random stream."""

from unittest.mock import patch

import numpy as np

from benchmarks.maps import encode, read_map, tiles
from benchmarks.simulation import scenario
from tests.support import SimulationTest, empty_world
import vegetation
from vegetation import Grass, Vegetation


def reference_spread(world, sources=None):
    """Original scalar rules, independent of the cached list and trial loop."""
    for index in np.flatnonzero(world.vegetation_presence_map):
        tile = world.flat_tiles[index]
        for plant in tuple(tile.vegetation_dict.values()):
            neighbors = tile.surround_tiles_dict["012"]
            power = plant.size * plant.count
            chance = float(plant.PLANTING_PROBABILITY_COEFF * power / (plant.MAX_CNT * len(neighbors)))
            for target in neighbors:
                if world.rng.random() < chance and world.water_relative_height[target.in_map_position] < 1e-5:
                    plant.plant(target)
            plant._evolve()


class SeedSpreadTests(SimulationTest):
    def test_seeded_days_match_reference_including_next_random_draws(self):
        snapshot, _ = read_map(30)
        with scenario(snapshot, False) as (reference, _), scenario(snapshot, False) as (actual, _):
            for day in range(10):
                with patch.object(vegetation, "spread_seeds", reference_spread):
                    reference.step()
                actual.step()
                self.assertEqual(encode(tiles(actual)), encode(tiles(reference)), day)
                self.assertEqual(actual.rng.getstate(), reference.rng.getstate(), day)

    def test_trial_order_threshold_and_interleaved_draws(self):
        for scatter in {vegetation._scatter_python, vegetation._scatter}:
            with self.subTest(scatter=scatter):
                values = iter([0.1, 0.9, 0.5, 0.2, 0.8, 0.99])
                landed = []
                scatter(values.__next__, 0.5, (0, 1, 2, 3),
                        lambda tile: landed.append((tile, next(values))))
                self.assertEqual(landed, [(0, 0.9), (2, 0.8)])
                self.assertEqual(list(values), [])

    def test_callback_failure_stops_before_another_draw(self):
        def fail(tile):
            raise RuntimeError("plant failed")

        for scatter in {vegetation._scatter_python, vegetation._scatter}:
            with self.subTest(scatter=scatter):
                values = iter([0.1, 0.3])
                with self.assertRaisesRegex(RuntimeError, "plant failed"):
                    scatter(values.__next__, 1.0, (0, 1), fail)
                self.assertEqual(next(values), 0.3)

    def test_reseeded_dead_tile_waits_until_tomorrow(self):
        world = empty_world()
        first, second = world.flat_tiles[:2]
        for tile in (first, second):
            Grass(tile)
        first.vegetation_dict["grass"].size = 1.0
        dying = second.vegetation_dict["grass"]
        dying.size, dying.count = 0.0, 1
        visited = []

        def spread(plant):
            visited.append(plant.tile)
            plant.plant(second)

        with patch.object(Vegetation, "step_vegetation", spread):
            world.step()
            self.assertEqual(visited, [first])
            self.assertIsNot(second.vegetation_dict["grass"], dying)
            world.step_vegetation_mat()
            self.assertEqual(visited, [first, first, second])

    def test_item_can_change_which_plants_spread(self):
        world = empty_world()
        old, new = world.flat_tiles[:2]
        Grass(old)
        old.vegetation_dict["grass"].size = 1.0

        class ReplacePlant:
            def step(self):
                old.consume_vegetation(("grass",))
                Grass(new)

        world.items_step_list.append(ReplacePlant())
        visited = []
        with patch.object(Vegetation, "step_vegetation", lambda p: visited.append(p.tile)):
            world.step()
        self.assertEqual(visited, [new])
