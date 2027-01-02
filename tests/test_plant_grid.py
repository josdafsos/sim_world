"""Array ownership, scalar compatibility and deterministic growth boundaries."""

import gc
import pickle
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from benchmarks.maps import encode, tiles
from simulation.world import World
from simulation.random_stream import bind_random
from tests.support import SimulationTest, empty_world
import vegetation
from vegetation import Grass, Cactus, Vegetation
from world_properties import world_generation_properties


class PlantGridTests(SimulationTest):
    def test_daily_growth_reuses_only_the_live_prefix_of_its_indices(self):
        world = empty_world((3, 5))
        for i in (0, 7, 14):
            tile = world.flat_tiles[i]
            Grass(tile)
            tile.vegetation_dict[Grass.TYPE].size = 0.8
        retained = world.prepare_step_vegetation_mat(numeric=True)
        world.prepare_step_vegetation_mat(numeric=True, reuse=True)
        buffer = world.plants.growth_active
        np.testing.assert_array_equal(buffer[:3], [0, 7, 14])
        buffer.fill(-1)
        world.flat_tiles[7].consume_vegetation((Grass.GROUP,))
        world.prepare_step_vegetation_mat(numeric=True, reuse=True)
        self.assertIs(world.plants.growth_active, buffer)
        np.testing.assert_array_equal(buffer[:3], [0, 14, -1])
        if isinstance(retained, np.ndarray):
            np.testing.assert_array_equal(retained, [0, 7, 14])
        world.reset()
        self.assertIsNone(world.plants.growth_active)

    @unittest.skipIf(bind_random is None, "optional shared native stream unavailable")
    def test_seeded_growth_uses_one_pass_and_respects_integer_draw_overrides(self):
        from simulation import jit_growth

        with patch.dict(world_generation_properties, {"generation probabilities": []}):
            worlds = [World((4, 6), seed=12, jit=jit) for jit in (False, True)]
        for world in worlds:
            for tile in world.flat_tiles:
                Grass(tile)
                plant = tile.vegetation_dict[Grass.TYPE]
                plant.size, plant.count = 0.0, 7
        reference, actual = worlds
        reference.prepare_step_vegetation_mat()
        with (patch.object(jit_growth, "_plan", side_effect=AssertionError),
              patch.object(jit_growth, "_apply", wraps=jit_growth._apply) as kernel):
            actual.prepare_step_vegetation_mat()
            kernel.assert_called_once()
        self.assertIsNone(actual.plants.growth_draws)
        self.assertEqual(actual.rng.getstate(), reference.rng.getstate())
        self.assertEqual(encode(tiles(actual)), encode(tiles(reference)))

        actual.plants.size.fill(0)
        with patch.object(actual.rng, "randint", return_value=1) as draw:
            actual.prepare_step_vegetation_mat()
        self.assertEqual(draw.call_count, len(actual.flat_tiles))

    @unittest.skipIf(bind_random is None, "optional shared native stream unavailable")
    def test_direct_growth_crosses_batch_boundary_and_replays_after_reseeding(self):
        from simulation import jit_growth

        with patch.dict(world_generation_properties, {"generation probabilities": []}):
            world = World((65, 64), seed=13)
        for tile in world.flat_tiles:
            Grass(tile)
        grid = world.plants
        grid.size.fill(0.1)
        grid.count.fill(10)
        world.rng.seed(88)
        with patch.object(jit_growth, "_apply", wraps=jit_growth._apply) as kernel:
            world.prepare_step_vegetation_mat()
            self.assertEqual(kernel.call_count, 2)
        counts = grid.count.copy()
        state = world.rng.getstate()
        # A serialized world RNG recreates the native wrapper locally.
        restored = pickle.loads(pickle.dumps(world.rng))
        self.assertEqual(restored.random(), world.rng.random())
        grid.count.fill(10)
        world.rng.seed(88)
        world.prepare_step_vegetation_mat()
        np.testing.assert_array_equal(grid.count, counts)
        self.assertEqual(world.rng.getstate(), state)

    def test_fused_moisture_avoids_gathering_windows_and_supports_custom_radius(self):
        world = empty_world((5, 7))
        water = world.moisture_level_mat
        water[:] = np.random.default_rng(42).random(water.shape)
        tile = world.flat_tiles[0]
        Grass(tile)
        plant = tile.vegetation_dict[Grass.TYPE]
        plant.size = 0.9
        with (patch.object(vegetation, "_moisture_indices", side_effect=AssertionError),
              patch.object(vegetation.np, "sum", side_effect=AssertionError)):
            world.prepare_step_vegetation_mat()
        offsets = np.arange(-2, 3)
        self.assertEqual(plant.moisture_buffer_value, np.sum(water[np.ix_(offsets, offsets)]))
        with patch.object(Vegetation, "MOISTURE_SEARCH_RADIUS", 1):
            world.prepare_step_vegetation_mat()
        offsets = np.arange(-1, 2)
        self.assertEqual(plant.moisture_buffer_value, np.sum(water[np.ix_(offsets, offsets)]))

    def test_grass_installation_and_full_tile_preserve_draw_order_and_live_indices(self):
        world = empty_world()
        source, tile = world.flat_tiles[:2]
        Grass(source, texture=(1, 2, 3))
        parent = source.vegetation_dict[Grass.TYPE]
        with (patch.object(world.rng, "random", return_value=0.25) as size,
              patch.object(world.rng, "randint", return_value=Grass.MAX_CNT) as population):
            parent.plant(tile)
            plant = tile.vegetation_dict[Grass.TYPE]
            self.assertEqual(plant.texture, parent.texture)
            self.assertIs(world.plants.handles[1], plant)
            self.assertEqual(plant.size, Grass.MIN_NEW_PLANT_SIZE + 0.125)
            self.assertEqual(plant.count, Grass.MAX_CNT)
            self.assertEqual(tile.vegetation_groups, (Grass.GROUP,))
            self.assertTrue(world.observation_grid.grass[tile.in_map_position])
            self.assertTrue(world.vegetation_presence_map[tile.in_map_position])
            parent.plant(tile)
            self.assertIs(plant, tile.vegetation_dict[Grass.TYPE])
            self.assertEqual(size.call_count, 1)
            self.assertEqual(population.call_count, 2)
        plant._delete_plant()
        self.assertIsNone(plant._grid)
        self.assertFalse(world.observation_grid.grass[tile.in_map_position])

    def test_certain_losses_share_one_run_and_stop_at_uncertain_loss(self):
        from simulation import jit_growth

        world = empty_world((4, 6))
        plants = []
        for i, size in enumerate((0.05, 0.1, 0.103, 0.7)):
            tile = world.flat_tiles[i]
            Grass(tile)
            tile.nutrition = 1.0
            plant = tile.vegetation_dict["grass"]
            plant.size, plant.count = size, i + 1
            plants.append(plant)
        # Two certain losses, then a loss decided by the actual draw.
        events = []

        def draw():
            events.append("draw")
            return 0.9

        def loss(low, high):
            self.assertEqual((low, high), (1, 3))
            events.append("loss")
            return 1

        with (patch.object(world.rng, "random", draw), patch.object(world.rng, "randint", loss),
              patch.object(jit_growth, "_apply", wraps=jit_growth._apply) as apply):
            self.assertEqual(world.prepare_step_vegetation_mat(), plants[1:])
            self.assertEqual(apply.call_count, 2)
        self.assertEqual(events, ["draw", "loss"] * 3 + ["draw"])
        self.assertIsNone(plants[0]._grid)
        self.assertEqual([p.count for p in plants], [0, 1, 2, 4])
        self.assertEqual([p.size for p in plants[1:3]], [0.1, 0.1])
        buffer = world.plants.growth_draws
        world.prepare_step_vegetation_mat()
        self.assertIs(world.plants.growth_draws, buffer)
        self.assertLessEqual(buffer.size, 3 * vegetation.GROWTH_BATCH)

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
