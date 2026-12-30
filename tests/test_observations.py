"""Verify day-long movement caching without caching dynamic features."""

from unittest.mock import Mock, patch

import numpy as np

from benchmarks.maps import read_map
from benchmarks.simulation import scenario
from benchmarks.work import count_work
from creatures import Cow, Wolf
from simulation.jit_movement import movement_frame
from simulation.rollout import Rollout
from simulation.world import World
from terrain import Terrain
from tests.support import SimulationTest, empty_world
from vegetation import Cactus, Grass, Vegetation


class ObservationTests(SimulationTest):
    def setUp(self):
        super().setUp()
        self.world = empty_world()
        self.agent = Mock()
        self.agent.predict.return_value = 1  # sleep, one decision per turn
        self.cow = Cow(self.agent)
        self.world.add_creature(self.cow, (3, 3))

    def observe(self):
        self.world.step()
        return self.agent.predict.call_args.args[0]

    def test_one_movement_row_per_day_with_fresh_dynamic_features(self):
        with count_work(self.world) as work:
            first = self.observe()
            original = first.copy()
            self.assertEqual(work["movement_costs"], 9)
            Grass(self.cow.tile)
            self.cow.species_cnt = 7
            second = self.observe()
            self.assertEqual(second[6], 1)
            self.assertEqual(second[9], 0.7)
            self.cow.tile.consume_vegetation(("grass",))
            second[:] = -1  # a policy must never be able to poison the cache
            third = self.observe()
            self.assertEqual(third[6], 0)
            np.testing.assert_array_equal(third[7::4], original[7::4])
            np.testing.assert_array_equal(first, original)
            self.observe()
            self.assertEqual(work["movement_costs"], 9)
            self.world.step()  # daily update
            self.assertIsNone(self.world.movement_cache)
            self.observe()
            self.assertEqual(work["movement_costs"], 18)

    def test_manual_terrain_edits_invalidate_movement_costs(self):
        target = self.cow.tile.get_surrounding_tile(1)[1]
        self.cow.tile.height_level = 0.6
        target.height_level = 0.8
        dry = self.observe()[11]
        target.height_level = 0.2
        downhill = self.observe()[11]
        self.assertEqual(dry - downhill, 1.5)
        self.world.moisture_level_mat[target.in_map_position] = 0.5
        self.assertEqual(self.observe()[11], downhill + 1)
        self.world.water_relative_height[target.in_map_position] = 0.1
        self.assertEqual(self.observe()[11], downhill + 2)

    def test_food_index_handles_mixed_groups_evolution_and_death(self):
        tile = self.cow.tile
        Vegetation(tile)
        self.assertEqual(self.cow.get_current_obs()[6], 0)
        Grass(tile)
        tile.highest_content_type = "sand"
        with patch.object(self.world.rng, "random", return_value=0):
            tile.vegetation_dict[Grass.TYPE]._evolve()
        self.assertIn(Cactus.TYPE, tile.vegetation_dict)
        self.assertEqual(self.cow.get_current_obs()[6], 1)
        tile.vegetation_dict[Cactus.TYPE]._delete_plant()
        self.assertEqual(self.cow.get_current_obs()[6], 0)
        self.assertEqual(tile.vegetation_groups, (Vegetation.GROUP,))
        self.assertTrue(self.world.vegetation_presence_map[tile.in_map_position])
        self.cow.CONSUMABLE_FOOD_TYPES = (Grass.GROUP, Vegetation.GROUP)
        self.assertEqual(self.cow.get_current_obs()[6], 1)

    def test_restored_maps_index_live_food_and_count_direct_occupancy_reads(self):
        snapshot, _ = read_map(30)
        with scenario(snapshot, True) as (world, _):
            for tile in world.flat_tiles:
                self.assertEqual(tile.vegetation_groups, tuple(p.GROUP for p in tile.vegetation_dict.values()))
            with count_work(world) as work:
                world.creatures[0].get_current_obs()
                self.assertEqual(work["tile_lookups"], 9)

    def test_neighbors_remain_live_and_frames_are_independent(self):
        target = self.cow.tile.get_surrounding_tile(1)[1]
        wolf = Wolf(None)
        self.world.add_creature(wolf, target.in_map_position)
        with patch.object(wolf, "make_actions"):
            occupied = self.observe()
        self.world.remove_creature(wolf)
        empty = self.observe()
        self.assertEqual(occupied[12], wolf.CREATURE_NORMALIZED_ID)
        self.assertEqual(occupied[13], wolf.species_cnt / wolf.MAX_SPECIES_CNT)
        np.testing.assert_array_equal(empty[12:14], [0, 0])
        self.assertFalse(np.shares_memory(occupied, empty))

    def test_reset_discards_all_movement_state(self):
        self.observe()
        self.world.reset()
        self.assertFalse(self.world._day_costs)
        self.assertIsNone(self.world._movement_snapshot)

    def test_custom_cost_can_depend_on_live_state(self):
        def custom(source, target):
            return source.occupant.species_cnt

        with patch.object(Cow, "get_movement_difficulty", staticmethod(custom)):
            self.cow.species_cnt = 4
            self.assertEqual(self.observe()[7], 4)
            self.cow.species_cnt = 6
            self.assertEqual(self.observe()[7], 6)

    def test_jit_default_and_explicit_opt_out(self):
        for cls in (World, Terrain):
            with self.subTest(entry=cls.__name__):
                self.assertIs(cls((3, 3)).movement_frame, movement_frame)
                self.assertIsNone(cls((3, 3), jit=False).movement_frame)
        self.assertIs(Rollout(7, steps=0).run().movement_frame, movement_frame)
        self.assertIsNone(Rollout(7, steps=0, jit=False).run().movement_frame)

    def test_compiled_frames_match_python_on_wrapped_grids(self):
        for size in ((1, 2), (7, 11)):
            world = World(size, seed=7)
            kernel = world.movement_frame
            rng = np.random.default_rng(42)
            world.moisture_level_mat[:] = rng.choice([0.0, 0.24, 0.25], size)
            world.water_relative_height[:] = rng.choice([0.0, 1e-5, 0.01], size)
            for species in (Cow, Wolf):
                animal = species(None)
                for tile in world.flat_tiles:
                    animal.set_tile(tile)
                    compiled = animal.get_current_obs()
                    with patch.object(world, "movement_frame", None):
                        expected = animal.get_current_obs()
                    np.testing.assert_array_equal(compiled, expected)
            self.assertTrue(kernel.nopython_signatures)

    def test_counting_does_not_bypass_the_kernel(self):
        snapshot, _ = read_map(30)
        with scenario(snapshot, True) as (world, _):
            kernel = Mock(return_value=np.zeros(42))
            with patch.object(world, "movement_frame", kernel), count_work(world) as work:
                world.creatures[0].get_current_obs()
                kernel.assert_called_once()
                self.assertEqual(work["movement_costs"], 9)
