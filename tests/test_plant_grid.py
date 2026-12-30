"""Array ownership, scalar compatibility and deterministic growth boundaries."""

import gc
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from benchmarks.maps import encode, tiles
from simulation.world import World
from tests.support import SimulationTest, empty_world
import vegetation
from vegetation import Grass, Cactus, Vegetation
from world_properties import world_generation_properties


class PlantGridTests(SimulationTest):
    def test_contiguous_live_fields_and_slot_reuse(self):
        world = empty_world((4, 7))
        grid = world.plants
        tile = world.flat_tiles[13]
        for field in (grid.size, grid.count, grid.moisture, grid.kind, grid.nutrition):
            self.assertEqual(field.shape, (28,))
            self.assertTrue(field.flags.c_contiguous)
            self.assertFalse(field.dtype.hasobject)
        Grass(tile)
        old = tile.vegetation_dict["grass"]
        old.size, old.count, old.moisture_buffer_value = 0.6, 3, 0.7
        self.assertEqual((grid.size[13], grid.count[13], grid.moisture[13]), (0.6, 3, 0.7))
        self.assertEqual(grid.kind[13], vegetation.GRASS)
        grid.size[13], grid.count[13], grid.moisture[13] = 0.2, 4, 0.8
        self.assertEqual((old.size, old.count, old.moisture_buffer_value), (0.2, 4, 0.8))
        tile.consume_vegetation(("grass",))
        self.assertEqual(grid.kind[13], vegetation.EMPTY)
        self.assertEqual((grid.size[13], grid.count[13], grid.moisture[13]), (0, 0, 0))
        Grass(tile)
        new = tile.vegetation_dict["grass"]
        saved = new.size, new.count
        old.size, old.count = 0.99, 9
        old._delete_plant()
        self.assertIs(grid.handles[13], new)
        self.assertEqual((new.size, new.count), saved)

    def test_mixed_tile_detaches_and_rejoins_without_losing_state(self):
        world = empty_world()
        tile = world.flat_tiles[0]
        Grass(tile)
        grass = tile.vegetation_dict["grass"]
        grass.size = 0.8
        Vegetation(tile)
        self.assertEqual(world.plants.custom_tiles, 1)
        self.assertEqual(grass.size, 0.8)
        grass.size = 0.7
        tile.consume_vegetation((Vegetation.GROUP,))
        self.assertEqual(world.plants.custom_tiles, 0)
        self.assertEqual(world.plants.size[0], 0.7)
        self.assertIs(world.plants.handles[0], grass)

    def test_reset_isolates_retained_plants_and_old_grid_is_collectable(self):
        world = empty_world()
        tile = world.flat_tiles[0]
        Grass(tile)
        old = tile.vegetation_dict["grass"]
        old_grid = weakref.ref(world.plants)
        world.reset()
        before = encode(tiles(world))
        old.size = 0.99
        old._delete_plant()
        self.assertEqual(encode(tiles(world)), before)
        del old, tile
        gc.collect()
        self.assertIsNone(old_grid())
        current = weakref.ref(world)
        del world
        gc.collect()
        self.assertIsNone(current())

    def test_jit_matches_scalar_growth_culling_and_neighbor_order(self):
        with patch.dict(world_generation_properties, {"generation probabilities": []}):
            expected, actual = [World((5, 9), seed=43, jit=jit, reset_on_dead_world=False)
                                for jit in (False, True)]
        for world in (expected, actual):
            for i, tile in enumerate(world.flat_tiles):
                cls = Cactus if i < 4 else Grass
                plant = cls(tile, must_be_planted=False)
                tile.vegetation_dict[cls.TYPE] = plant
                tile.refresh_vegetation()
                plant.size = (0., 0.3, 0.1, 0.106, 0.133, 0.7, 0.99)[i % 7]
                plant.count = 1 if i % 2 == 0 else 3
            world.water_relative_height[:, 5] = 0.1
            world.moisture_level_mat[:, 6] = 0.5
        self.assertIsNone(expected.growth_kernel)
        self.assertIsNotNone(actual.growth_kernel)
        for _ in range(10):
            expected.step()
            actual.step()
            self.assertEqual(encode(tiles(actual)), encode(tiles(expected)))
            self.assertEqual(actual.rng.getstate(), expected.rng.getstate())

    @unittest.skipIf(vegetation._scatter_grid is None, "optional seed extension unavailable")
    def test_native_spread_reads_later_counts_and_propagates_callback_errors(self):
        world = empty_world()
        for tile in world.flat_tiles[:2]:
            Grass(tile)
            plant = tile.vegetation_dict["grass"]
            plant.size, plant.count = 0.8, 1
        sources = world.prepare_step_vegetation_mat()
        events = []

        def land(plant, target):
            events.append(plant)
            sources[-1].count += 1
            if plant is sources[-1]:
                raise RuntimeError("landing failed")

        # A draw of .001 succeeds only after the previous plant adds a seed.
        draws = iter([0.] + [1.] * 24 + [0.001, 0.75])
        with (patch.object(Grass, "_land_seed", land),
              patch.object(world.rng, "random", draws.__next__),
              patch.object(vegetation, "_scatter_grid", wraps=vegetation._scatter_grid) as native):
            with self.assertRaisesRegex(RuntimeError, "landing failed"):
                vegetation.spread_seeds(world, sources)
            native.assert_called_once()
        self.assertEqual(events, sources)
        self.assertEqual(list(draws), [0.75])
