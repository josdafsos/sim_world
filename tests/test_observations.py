"""Verify day-long movement caching without caching dynamic features."""

from unittest.mock import Mock, patch

import numpy as np

from benchmarks.maps import read_map
from benchmarks.simulation import scenario
from benchmarks.work import count_work
from base_creatures import get_movement_difficulty_walk_swim
from creature_actions import EatAround, Move, Split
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
            self.assertEqual(self.world.total_steps, 1)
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

    def test_move_reuses_selected_cost_even_when_policy_mutates_its_frame(self):
        self.agent.requires_next_observation = False
        for jit in (False, True):
            for direction, offset in enumerate(Move.TILE_POS_ACTION_MAPPING):
                with self.subTest(jit=jit, offset=offset):
                    world = World((3, 5), seed=12, jit=jit, reset_on_dead_world=False)
                    animal = Cow(self.agent)
                    world.add_creature(animal, (0, 0))
                    target = world.get_tile_by_index((0, 0), offset)
                    world.water_relative_height[target.in_map_position] = 0.1 * (direction % 2)
                    expected = get_movement_difficulty_walk_swim(animal.tile, target)
                    animal.movement_points = expected
                    animal.current_food = 10

                    def choose(frame):
                        frame[:] = -1
                        return 2 + direction  # cow eat and sleep precede movement

                    self.agent.predict.side_effect = choose
                    with count_work(world) as work:
                        world.step()
                    self.assertIs(animal.tile, target)
                    self.assertEqual(animal.current_food, 10 - expected / 20)
                    self.assertEqual(work["movement_costs"], 9)

    def test_custom_rule_bypasses_a_populated_standard_row(self):
        def custom(source, target):
            return 7.0

        def choose(frame):
            self.cow.get_movement_difficulty = custom
            return 2

        self.cow.movement_points = 7
        self.agent.predict.side_effect = choose
        self.world.step()
        self.assertEqual(self.cow.movement_points, 0)
        self.assertEqual(self.cow.tile.in_map_position, (2, 2))

    def test_mixed_turn_penalties_reuse_storage_and_follow_direct_terrain_edits(self):
        world = self.world
        tile = self.cow.tile
        other = tile.surround_tiles_dict["1"][0]
        pos = other.in_map_position
        world.height_mat.fill(0.5)
        costs = []

        def choose(frame):
            costs.append(get_movement_difficulty_walk_swim(tile, other))
            return 1

        self.agent.predict.side_effect = choose
        with patch.object(world, "_fill_penalties", wraps=world._fill_penalties) as fill:
            world.step()
            buffer = world._penalties
            world.step()
            self.assertEqual(fill.call_count, 1)
            world.moisture_level_mat[pos] = 0.25
            world.step()
            world.water_relative_height[pos] = 0.1
            world.height_mat[pos] = 0.2
            world.step()
            self.assertEqual(fill.call_count, 3)
            self.assertEqual(costs, [3, 3, 4, 3.5])
            self.assertIs(buffer, world._penalties)
            self.assertEqual(buffer.nbytes, len(world.flat_tiles))
        world.reset()
        self.assertIsNone(world._penalties)

    def test_custom_action_offsets_use_the_requested_destination(self):
        class Leap(Move):
            TILE_POS_ACTION_MAPPING = ((0, 2),)

        class Divide(Split):
            TILE_POS_ACTION_MAPPING = ((0, 2),)

        class Reach(EatAround):
            TILE_POS_ACTION_MAPPING = ((0, 2),)

        Leap(self.cow).make_action(0, False)
        self.assertEqual(self.cow.tile.in_map_position, (3, 5))
        target = self.world.terrain_map[3][0]
        Grass(target)
        Reach(self.cow).make_action(0, False)
        self.assertTrue(self.cow.ate_food)
        Divide(self.cow).make_action(0, False)
        self.assertIs(target.occupant, self.world.creatures[-1])

    def test_wrapped_eating_and_splitting_use_row_major_directions(self):
        for action in (EatAround, Split):
            for direction, offset in enumerate(action.TILE_POS_ACTION_MAPPING):
                with self.subTest(action=action.TYPE, offset=offset):
                    world = empty_world((3, 4))
                    wolf = Wolf(None)
                    world.add_creature(wolf, (0, 0))
                    target = world.get_tile_by_index((0, 0), offset)
                    if action is EatAround:
                        target.add_dead_creature(1, Cow(None))
                        action(wolf).make_action(direction, False)
                        self.assertTrue(wolf.ate_food)
                        self.assertFalse(target.has_meat())
                    else:
                        action(wolf).make_action(direction, False)
                        self.assertIs(target.occupant, world.creatures[-1])

    def test_one_compiled_terrain_check_per_reused_turn_and_live_numpy_edits(self):
        world = self.world
        target = self.cow.tile.get_surrounding_tile(1)[1].in_map_position
        world.height_mat.fill(0.5)
        with (patch.object(world, "_terrain_unchanged", wraps=world._terrain_unchanged) as validate,
              patch("simulation.world.np.array_equal", side_effect=AssertionError)):
            dry = self.observe()[11]
            self.assertEqual(validate.call_count, 0)
            self.assertEqual(self.observe()[11], dry)
            world.height_mat[target] = 0.1  # bypass the tile setter
            self.assertEqual(self.observe()[11], dry - 1.5)
            world.water_relative_height[target] = 0.2
            self.assertEqual(self.observe()[11], dry + 0.5)
            self.assertEqual(validate.call_count, 3)

    def test_python_fallback_updates_live_features_and_terrain(self):
        world = World((5, 6), seed=42, jit=False)
        self.assertIsNone(world.observation_grid)
        self.assertIsNone(world._terrain_unchanged)
        cow = Cow(self.agent)
        world.add_creature(cow, (0, 0))
        world.step()
        dry = self.agent.predict.call_args.args[0]
        world.moisture_level_mat.fill(0.5)
        cow.species_cnt = 3
        world.step()
        wet = self.agent.predict.call_args.args[0]
        self.assertEqual(wet[7], dry[7] + 2)
        self.assertEqual(wet[9], 0.3)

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

    def test_live_grid_matches_python_across_split_merge_food_and_death(self):
        wolf = Wolf(None)
        self.world.add_creature(wolf, (2, 3))

        def verify():
            for stack in self.world.creatures:
                compiled = stack.get_current_obs()
                with patch.object(self.world, "observation_grid", None):
                    np.testing.assert_array_equal(compiled, stack.get_current_obs())

        Grass(self.cow.tile)
        verify()
        Split(self.cow).make_action(Split.TILE_POS_ACTION_MAPPING.index((0, 1)), False)
        child = self.world.creatures[-1]
        verify()
        child.species_cnt = 4
        verify()
        Move(child).make_action(Move.TILE_POS_ACTION_MAPPING.index((0, -1)), False)
        self.assertNotIn(child, self.world.creatures)
        verify()
        self.cow.species_cnt = 1
        self.cow.apply_damage(100)
        self.assertTrue(self.cow.tile.has_meat())
        verify()
        self.cow.tile.eat_from_tile(wolf.CONSUMABLE_FOOD_TYPES)
        verify()

    def test_outcome_only_turn_keeps_intermediate_frames_and_refreshes_next_decision(self):
        self.agent.requires_next_observation = False
        self.cow.set_agent(self.agent)
        self.agent.predict.side_effect = [0, 1, 1]  # eat, finish turn, sleep
        with count_work(self.world) as work:
            self.world.step()
            self.assertEqual(work["observations"], 2)
            self.assertIs(self.agent.learn.call_args_list[0].args[1], self.agent.predict.call_args.args[0])
            self.assertIsNone(self.agent.learn.call_args.args[1])
            Grass(self.cow.tile)
            self.world.step()
            self.assertEqual(work["observations"], 3)
            self.assertEqual(self.agent.predict.call_args.args[0][6], 1)
            self.assertEqual(self.agent.learn.call_args.args[3]["species_cnt"], self.cow.species_cnt)

    def test_scalar_actions_and_outcomes_only_after_each_decision(self):
        self.agent.requires_next_observation = False
        self.agent.reuse_observation_frames = True
        self.agent.accepts_scalar_action = True
        self.cow.set_agent(self.agent)
        self.agent.predict.side_effect = [0, 1, 1]
        self.cow.species_cnt_change = 1
        with patch.object(self.cow, "_outcome", wraps=self.cow._outcome) as outcome:
            self.cow.make_actions()
            self.assertEqual(outcome.call_count, 2)
        first, last = self.agent.learn.call_args_list
        self.assertIsInstance(first.args[2], int)
        self.assertEqual((first.args[2], last.args[2]), (0, 1))
        self.assertEqual(first.args[3]["species_cnt_change"], 1)
        self.assertEqual(last.args[3]["species_cnt_change"], 0)
        self.assertIsNone(last.args[1])

        self.agent.accepts_scalar_action = False
        self.cow.set_agent(self.agent)
        self.cow.make_actions()
        action = self.agent.learn.call_args.args[2]
        self.assertIsInstance(action, np.ndarray)
        np.testing.assert_array_equal(action, [1])

    def test_opt_in_buffers_are_private_and_retain_both_sides_of_a_transition(self):
        self.agent.reuse_observation_frames = True
        self.cow.set_agent(self.agent)
        other = Cow(self.agent)
        for frame in self.cow._decision_frames:
            for second in other._decision_frames:
                self.assertFalse(np.shares_memory(frame, second))
        public = self.cow.get_current_obs()
        original = public.copy()
        with count_work(self.world) as work:
            self.world.step()
            self.assertEqual(work["observations"], 2)
        old, new = self.agent.learn.call_args.args[:2]
        self.assertIs(old, self.cow._decision_frames[0])
        self.assertIs(new, self.cow._decision_frames[1])
        self.assertIsNot(old, new)
        np.testing.assert_array_equal(old, original)
        old[:] = -1
        Grass(self.cow.tile)
        self.cow._update_obs()
        self.assertIs(self.cow.observation, old)
        np.testing.assert_array_equal(old, self.cow.get_current_obs())
        np.testing.assert_array_equal(public, original)
        self.agent.reuse_observation_frames = False
        self.cow.set_agent(self.agent)
        self.assertIsNone(self.cow._decision_frames)

    def test_reused_observation_clears_live_values_in_python_fallback(self):
        self.agent.reuse_observation_frames = True
        self.cow.set_agent(self.agent)
        with patch.object(self.world, "observation_grid", None):
            for frame in self.cow._decision_frames:
                frame.fill(-1)
            self.cow._update_obs()
            np.testing.assert_array_equal(self.cow.observation, self.cow.get_current_obs())
        with self.assertRaises(ValueError):
            self.cow.get_current_obs(np.empty(10))

    def test_movement_rows_do_not_alias_across_tiles_or_retained_observations(self):
        world = empty_world((9, 9))
        animals = [Cow(self.agent) for _ in range(65)]
        for animal, tile in zip(animals, world.flat_tiles):
            world.add_creature(animal, tile.in_map_position)
        world.movement_cache = world._day_costs
        first = animals[0].get_current_obs()
        original = first.copy()
        for animal in animals[1:]:
            animal.get_current_obs()
        rows = list(world._day_costs.values())
        self.assertEqual(len({row.ctypes.data for row in rows}), len(animals))
        world._day_costs.clear()
        world.water_relative_height.fill(1)
        changed = animals[0].get_current_obs()
        self.assertIs(rows[0], world._day_costs[animals[0].tile])
        np.testing.assert_array_equal(changed[7::4], original[7::4] + 4)
        np.testing.assert_array_equal(first, original)

    def test_reset_discards_all_movement_state(self):
        self.observe()
        self.world.reset()
        self.assertFalse(self.world._day_costs)
        self.assertIsNone(self.world._movement_snapshot)
        self.assertIsNone(self.world._movement_rows)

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
        for size in ((1, 1), (1, 2), (3, 1), (7, 11)):
            world = World(size, seed=7)
            kernel = world.movement_frame
            rng = np.random.default_rng(42)
            world.moisture_level_mat[:] = rng.choice([0.0, 0.24, 0.25], size)
            world.water_relative_height[:] = rng.choice([0.0, 1e-5, 0.01], size)
            world.add_creature(Cow(None), (0, 0))
            world.flat_tiles[-1].add_dead_creature(1, Cow(None))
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
