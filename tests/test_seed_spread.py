"""Seed dispersal must preserve both causal order and the shared random stream."""

import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.maps import encode, read_map, tiles
from benchmarks.simulation import scenario
from simulation.world import World
from tests.support import SimulationTest, empty_world
from world_properties import world_generation_properties
import vegetation
from vegetation import Cactus, Grass, Vegetation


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
    @unittest.skipIf(vegetation._scatter_cached is None, "optional cached spread unavailable")
    def test_native_installation_matches_new_grass_and_repeated_landings(self):
        def make_world():
            with patch.dict(world_generation_properties, {"generation probabilities": []}):
                world = World((2, 3), seed=39)
            tile = world.flat_tiles[0]
            Grass(tile, texture="custom-grass")
            tile.vegetation_dict[Grass.TYPE].size = 1.0
            tile.highest_content_type = "rock"
            world.water_relative_height[1, 2] = 1e-5
            return world

        reference, actual = make_world(), make_world()
        with (patch.object(Grass, "PLANTING_PROBABILITY_COEFF", 250.0),
              patch.object(vegetation, "_install_at", wraps=vegetation._install_at) as install):
            reference_spread(reference)
            vegetation.spread_seeds(actual, np.array([0], dtype=np.intp))
        self.assertEqual(install.call_count, 4)
        self.assertEqual(encode(tiles(actual)), encode(tiles(reference)))
        self.assertEqual(actual.rng.getstate(), reference.rng.getstate())
        np.testing.assert_array_equal(actual.observation_grid.cells, reference.observation_grid.cells)
        np.testing.assert_array_equal(actual.vegetation_presence_map, reference.vegetation_presence_map)
        for tile in actual.flat_tiles[:-1]:
            plant = tile.vegetation_dict[Grass.TYPE]
            self.assertIs(actual.plants.handles[tile.flat_index], plant)
            self.assertEqual(plant.texture, "custom-grass")

    def test_seed_destinations_follow_tile_order_even_on_tiny_maps(self):
        for shape in ((1, 1), (2, 1), (4, 7)):
            world = empty_world(shape)
            table = vegetation._seed_destinations(shape)
            self.assertFalse(table.flags.writeable)
            self.assertIs(table, vegetation._seed_destinations(shape))
            for tile, row in zip(world.flat_tiles, table):
                self.assertEqual(row.tolist(), [t.flat_index for t in tile.surround_tiles_dict["012"]])

    @unittest.skipIf(vegetation._scatter_cached is None, "optional cached spread unavailable")
    def test_cached_landings_match_full_tiles_floods_and_evolution(self):
        def make_world():
            with patch.dict(world_generation_properties, {"generation probabilities": []}):
                world = World((3, 5), seed=12)
            for i, tile in enumerate(world.flat_tiles):
                tile.highest_content_type = "sand" if i % 3 == 0 else "rock"
                Grass(tile)
                plant = tile.vegetation_dict[Grass.TYPE]
                plant.size, plant.count = 1.0, 1 if i % 2 else Grass.MAX_CNT
            world.water_relative_height[:, 1] = 1e-5
            return world

        reference, actual = make_world(), make_world()
        slots = np.arange(len(actual.flat_tiles), dtype=np.intp)
        with (patch.object(Grass, "PLANTING_PROBABILITY_COEFF", 250.0),
              patch.object(Grass, "EVOLUTION_CHANCE", 1.0),
              patch.object(vegetation, "_scatter_cached", wraps=vegetation._scatter_cached) as native):
            reference_spread(reference)
            vegetation.spread_seeds(actual, slots)
            native.assert_called_once()
        self.assertEqual(encode(tiles(actual)), encode(tiles(reference)))
        self.assertEqual(actual.rng.getstate(), reference.rng.getstate())

    @unittest.skipIf(vegetation._scatter_cached is None, "optional cached spread unavailable")
    def test_cached_landings_defer_to_overridden_randint(self):
        with patch.dict(world_generation_properties, {"generation probabilities": []}):
            world = World((1, 1), seed=3)
        tile = world.flat_tiles[0]
        Grass(tile)
        tile.vegetation_dict[Grass.TYPE].size = 1
        tile.highest_content_type = "rock"
        with (patch.object(Grass, "PLANTING_PROBABILITY_COEFF", 250.0),
              patch.object(world.rng, "randint", return_value=1) as draw,
              patch.object(vegetation, "_scatter_cached", side_effect=AssertionError)):
            vegetation.spread_seeds(world, np.array([0], dtype=np.intp))
        self.assertEqual(draw.call_count, 25)

    @unittest.skipIf(vegetation._scatter_indices is None, "optional indexed spread unavailable")
    def test_numeric_survivors_are_frozen_but_counts_are_live(self):
        world = empty_world()
        for i, tile in enumerate(world.flat_tiles[:3]):
            tile.highest_content_type = "rock"
            Grass(tile)
            plant = tile.vegetation_dict[Grass.TYPE]
            plant.size, plant.count = (0.0 if i == 1 else 0.8), 1
        slots = world.prepare_step_vegetation_mat(numeric=True)
        np.testing.assert_array_equal(slots, [0, 2])
        self.assertEqual(slots.dtype, np.intp)
        visits = []

        def land(plant, target):
            visits.append(plant.tile.flat_index)
            if len(visits) == 1:
                # Refill the dead slot without drawing from the trial stream.
                new = world.flat_tiles[1]
                new.vegetation_dict[Grass.TYPE] = Grass(new, must_be_planted=False)
                new.refresh_vegetation()
                world.plants.count[2] += 1
            else:
                raise RuntimeError("stop after second landing")

        draws = iter([0.0] + [1.0] * 24 + [0.001, 0.8])
        with (patch.object(Grass, "_land_seed", land),
              patch.object(world.rng, "random", draws.__next__)):
            with self.assertRaisesRegex(RuntimeError, "second landing"):
                vegetation.spread_seeds(world, slots)
        self.assertEqual(visits, [0, 2])
        self.assertEqual(list(draws), [0.8])

    @unittest.skipIf(vegetation._scatter_indices is None, "optional indexed spread unavailable")
    def test_evolution_reads_soil_after_growth(self):
        world = empty_world()
        tile = world.flat_tiles[0]
        Grass(tile)
        tile.vegetation_dict[Grass.TYPE].size = 0.7
        tile.highest_content_type = "rock"
        slots = world.prepare_step_vegetation_mat(numeric=True)
        tile.highest_content_type = "sand"
        with patch.object(world.rng, "random", side_effect=[1.] * 25 + [0., 0.5]):
            vegetation.spread_seeds(world, slots)
        self.assertIn(Cactus.TYPE, tile.vegetation_dict)
        self.assertTrue(world.plants.sand[0])

    def test_batch_reads_live_counts_and_respects_custom_steps(self):
        events = []

        class Custom(Grass):
            def step_vegetation(self):
                events.append("custom")

        for batch in (None, vegetation._scatter_many):
            world = empty_world()
            first, second, third = world.flat_tiles[:3]
            sources = []
            for tile, species in zip((first, second, third), (Grass, Custom, Grass)):
                species(tile)
                plant = tile.vegetation_dict[Grass.TYPE]
                plant.size, plant.count = 1.0, 1
                sources.append(plant)
            # The first seed changes the last plant's probability from .0008
            # to .0016 before its first draw of .001.
            events.clear()
            values = iter([0.0] + [1.0] * 24 + [0.001] + [1.0] * 24)

            def land(plant, target):
                events.append(("land", plant))
                sources[-1].count += 1

            with (patch.object(vegetation, "_scatter_many", batch),
                  patch.object(world.rng, "random", values.__next__),
                  patch.object(Grass, "_land_seed", land),
                  patch.object(Grass, "_evolve", lambda p: events.append(("evolve", p)))):
                vegetation.spread_seeds(world, sources)
            self.assertEqual(list(values), [])
            self.assertEqual(events, [("land", sources[0]), ("evolve", sources[0]), "custom",
                                      ("land", sources[2]), ("evolve", sources[2])])

    @unittest.skipIf(vegetation._scatter_many is None, "optional seed extension unavailable")
    def test_native_batch_stops_on_callback_error(self):
        plants = iter([1, 2])
        values = iter([0.0, 0.5])

        def fail(tile):
            raise RuntimeError("plant failed")

        def prepare(source):
            return (1., 1., 1., 1., (source,), fail, lambda: None)

        with self.assertRaisesRegex(RuntimeError, "plant failed"):
            vegetation._scatter_many(plants, values.__next__, prepare)
        self.assertEqual(list(plants), [2])
        self.assertEqual(list(values), [0.5])

    def test_cactus_skips_neighbor_scan_when_decay_already_decided(self):
        world = empty_world()
        tile = world.flat_tiles[0]
        tile.highest_content_type = "sand"
        Cactus(tile)
        plant = tile.vegetation_dict[Cactus.TYPE]
        for moisture, flooded, draws, factor, scans in (
                (0., True, [0.25], 0.95 - 0.25 * 0.2, 0),
                (1., False, [0.25], 0.99 - 0.25 * 0.05, 0),
                (0., False, [0., 0.25], 0.99 - 0.25 * 0.05, 0),
                (0., False, [0.5, 0.25], 0.9995 - 0.25 * 0.0005, 1)):
            with self.subTest(draws=draws, flooded=flooded):
                sample = iter(draws)
                plant.size = 0.5
                with patch.object(plant, "_has_neighbouring_cactus", return_value=True) as neighbors:
                    plant._grow(moisture, flooded, sample.__next__)
                self.assertEqual(neighbors.call_count, scans)
                self.assertEqual(plant.size, 0.5 * factor)
                self.assertEqual(list(sample), [])

    def test_moisture_lookup_reads_live_values_and_large_map_fallback(self):
        for size in ((1, 2), (4, 7), (101, 105)):
            world = empty_world(size)
            tile = world.flat_tiles[-1]
            Grass(tile)
            plant = tile.vegetation_dict["grass"]
            plant.size = 0.8
            for value in (0.25, 0.5):
                world.moisture_level_mat.fill(value)
                world.prepare_step_vegetation_mat()
                self.assertEqual(plant.moisture_buffer_value, 25 * value)

    def test_batched_growth_matches_scalar_rules_and_draw_order(self):
        snapshot, _ = read_map(30)
        with scenario(snapshot, False) as (reference, _), scenario(snapshot, False) as (actual, _):
            for world in (reference, actual):
                # Include submerged plants and guaranteed removals between healthy plants.
                world.water_relative_height[::3, :] = 0.1
                grasses = [t.vegetation_dict["grass"] for t in world.flat_tiles if "grass" in t.vegetation_dict]
                for plant in grasses[::7]:
                    plant.size, plant.count = 0.0, 1
            expected = []
            for tile in reference.flat_tiles:
                for plant in tuple(tile.vegetation_dict.values()):
                    plant.prepare_step_vegetation()
                    if tile.vegetation_dict.get(plant.TYPE) is plant:
                        expected.append(plant.tile.in_map_position)
            survivors = actual.prepare_step_vegetation_mat()
            self.assertEqual([p.tile.in_map_position for p in survivors], expected)
            self.assertEqual(encode(tiles(actual)), encode(tiles(reference)))
            self.assertEqual(actual.rng.getstate(), reference.rng.getstate())

    def test_custom_grass_and_mixed_tiles_keep_their_own_growth_rules(self):
        class ShortRoots(Grass):
            MOISTURE_SEARCH_RADIUS = 1

            def _compute_plant_growth(self):
                self.size = 0.75

        world = empty_world()
        world.moisture_level_mat.fill(1.0)
        first, second = world.flat_tiles[:2]
        ShortRoots(first)
        Grass(second)
        Vegetation(second)
        for plant in second.vegetation_dict.values():
            plant.size = 0.6
        plants = world.prepare_step_vegetation_mat()
        self.assertEqual(plants, [first.vegetation_dict["grass"], *second.vegetation_dict.values()])
        self.assertEqual(plants[0].size, 0.75)
        self.assertEqual([p.moisture_buffer_value for p in plants], [9, 25, 25])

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
