from unittest.mock import Mock, patch

from tests.support import SimulationTest, empty_world

from agents.core import Agent
from creature_actions import Eat, EatAround, Move, Split
from creatures import Cow, Wolf
from tile_items import DeadBody
from vegetation import Cactus, Grass


class PopulationTests(SimulationTest):
    def setUp(self):
        super().setUp()
        self.world = empty_world()
        self.agent = Mock(spec=Agent)
        self.cow = Cow(self.agent, texture=(255, 255, 255))
        self.world.add_creature(self.cow, (3, 3))

    def population(self):
        return sum(stack.species_cnt for stack in self.world.creatures)

    def test_dead_world_switch_covers_empty_and_cactus_only_maps(self):
        for cactus in (False, True):
            world = empty_world()
            tile = world.flat_tiles[0]
            if cactus:
                tile.highest_content_type = "sand"
                Cactus(tile)
                self.assertIn(Cactus.TYPE, tile.vegetation_dict)
            world.monitor()
            self.assertIs(tile, world.flat_tiles[0])
            world.reset_on_dead_world = True
            world.monitor()
            self.assertIsNot(tile, world.flat_tiles[0])

    def test_monitor_keeps_mixed_world_until_last_grass_is_removed(self):
        self.world.reset_on_dead_world = True
        sand, pasture = self.world.flat_tiles[:2]
        sand.highest_content_type = "sand"
        Cactus(sand)
        Grass(pasture)
        self.world.monitor()
        self.assertIs(sand, self.world.flat_tiles[0])
        pasture.consume_vegetation(Cow.CONSUMABLE_FOOD_TYPES)
        self.world.monitor()
        self.assertIsNot(sand, self.world.flat_tiles[0])
        self.assertIsNone(self.cow.tile.occupant)

    def split(self):
        direction = Split.TILE_POS_ACTION_MAPPING.index((0, 1))
        Split(self.cow).make_action(direction, has_done_actions=False)

    def move(self):
        direction = Move.TILE_POS_ACTION_MAPPING.index((0, 1))
        Move(self.cow).make_action(direction, has_done_actions=False)

    def test_night_turn_finishes_the_day_in_the_same_step(self):
        self.agent.predict.return_value = 1  # sleep once each turn
        self.world.update_water_source((0, 0), 0.05)
        for hour in (6, 12, 18):
            self.world.step()
            self.assertEqual(self.world.current_time_hours, hour)
        self.assertEqual(self.world.total_steps, 0)
        self.assertEqual(self.world.moisture_level_mat[0, 0], 0)
        self.world.step()
        self.assertEqual(self.world.total_steps, 1)
        self.assertEqual(self.world.current_time_hours, 0)
        self.assertEqual(self.agent.predict.call_count, 4)
        self.assertGreater(self.world.moisture_level_mat[0, 0], 0)
        self.world.multiple_steps(4)
        self.assertEqual((self.world.total_steps, self.world.current_time_hours), (2, 0))
        self.assertEqual(self.agent.predict.call_count, 8)

    def test_eating_grass_updates_both_tile_and_vegetation_map(self):
        tile = self.cow.tile
        Grass(tile)
        self.cow.current_food = 2
        self.assertEqual(self.world.vegetation_presence_map[tile.in_map_position], 1)
        Eat(self.cow).make_action(0, has_done_actions=False)
        self.assertGreater(self.cow.current_food, 2)
        self.assertNotIn(Grass.TYPE, tile.vegetation_dict)
        self.assertEqual(self.world.vegetation_presence_map[tile.in_map_position], 0)

    def test_move_shortcut_respects_downhill_boundary_and_custom_rules(self):
        direction = Move.TILE_POS_ACTION_MAPPING.index((0, 1))
        move = Move(self.cow)
        self.world.height_mat[3, 3] = 1.0
        self.world.height_mat[3, 4] = 0.0
        self.cow.movement_points = 0.749
        food = self.cow.current_food
        with patch.object(self.world, "walk_swim_cost", wraps=self.world.walk_swim_cost) as cost:
            self.assertTrue(move.make_action(direction, False))
            cost.assert_not_called()
            self.assertEqual(self.cow.current_food, food - 0.01)
            self.cow.movement_points = 0.75
            self.assertFalse(move.make_action(direction, False))
            cost.assert_called_once()
        self.assertEqual(self.cow.tile.in_map_position, (3, 4))
        self.cow.get_movement_difficulty = Mock(return_value=0.5)
        self.cow.movement_points = 0.25
        self.assertFalse(move.make_action(direction, False))
        self.assertEqual(self.cow.tile.in_map_position, (3, 5))

    def test_hungry_split_rechecks_population_after_starvation(self):
        self.cow.species_cnt = 2
        self.cow.current_food = self.cow.current_hp = 0.0
        points = self.cow.movement_points
        with patch.object(self.world.rng, "random", return_value=0.0):
            self.split()
        self.assertEqual((len(self.world.creatures), self.cow.species_cnt), (1, 1))
        self.assertEqual(self.cow.movement_points, points - 0.1)

    def test_split_conserves_an_odd_population(self):
        self.cow.species_cnt = 5
        self.split()
        self.assertEqual(self.population(), 5)
        self.assertCountEqual([c.species_cnt for c in self.world.creatures], [2, 3])
        self.assertEqual({c.tile.in_map_position for c in self.world.creatures}, {(3, 3), (3, 4)})

    def test_respawn_uses_a_free_tile_even_on_a_nearly_full_map(self):
        world = empty_world((2, 2))
        for position in [(0, 0), (0, 1), (1, 0)]:
            world.add_creature(Cow(self.agent), position)
        with patch.object(world.rng, "randrange", return_value=0):
            world.add_creature(Cow(self.agent))
            world.add_creature(Cow(self.agent))
        self.assertEqual(len(world.creatures), 4)
        self.assertEqual(len({stack.tile for stack in world.creatures}), 4)

    def test_merging_the_split_stacks_restores_the_original_population(self):
        self.cow.species_cnt = 5
        original_tile = self.cow.tile
        self.split()
        self.move()
        self.assertEqual(self.population(), 5)
        self.assertIsNone(self.world.get_creature_on_tile(original_tile))
        self.assertEqual(len(self.world.creatures), 1)

    def test_partial_merge_leaves_overflow_on_the_original_tile(self):
        other = Cow(self.agent, texture=(255, 255, 255))
        self.world.add_creature(other, (3, 4))
        other.species_cnt = other.MAX_SPECIES_CNT - 2
        self.cow.species_cnt = 5
        before = self.population()
        self.move()
        self.assertEqual(self.population(), before)
        self.assertEqual(other.species_cnt, other.MAX_SPECIES_CNT)
        self.assertEqual(self.cow.species_cnt, 3)

    def test_lethal_damage_cannot_kill_more_than_the_stack_size(self):
        self.cow.species_cnt = 2
        # Exercise the largest possible casualty roll for this attack.
        with patch.object(self.world.rng, "randint", side_effect=lambda low, high: high):
            self.cow.apply_damage(20)
        self.assertEqual(self.population(), 0)
        self.assertEqual(self.cow.tile.all_items_dict[DeadBody.TYPE].dead_cnt, 2)
        self.assertEqual(self.cow.species_cnt_change, -2)

    def test_starvation_in_a_turn_leaves_exactly_one_body_per_death(self):
        self.cow.species_cnt = 1
        self.cow.current_food = 0
        self.cow.current_hp = 0.01
        self.agent.predict.return_value = 0  # eat on a bare tile
        # Force the first fractional starvation hit to be lethal.
        with patch.object(self.world.rng, "random", return_value=0.0):
            self.world.step()
        self.assertEqual(self.population(), 0)
        self.assertEqual(self.cow.tile.all_items_dict[DeadBody.TYPE].dead_cnt, 1)

    def test_consuming_the_last_body_removes_it_from_the_world(self):
        tile = self.cow.tile
        self.cow.species_cnt = 1
        self.cow.current_hp = 1
        self.cow.apply_damage(1)
        body = tile.all_items_dict[DeadBody.TYPE]
        self.assertIn(body, self.world.items_step_list)
        self.assertTrue(tile.eat_from_tile(Wolf.CONSUMABLE_FOOD_TYPES))
        self.assertFalse(tile.has_meat())
        self.assertNotIn(body, self.world.items_step_list)
        self.assertFalse(tile.eat_from_tile(Wolf.CONSUMABLE_FOOD_TYPES))

    def test_killed_stack_cannot_act_or_die_again_in_same_turn(self):
        self.cow.species_cnt = 1
        self.cow.current_hp = 1
        self.cow.apply_damage(1)
        self.cow.make_actions()
        self.cow.apply_damage(20)
        self.agent.predict.assert_not_called()
        self.assertEqual(self.cow.tile.all_items_dict[DeadBody.TYPE].dead_cnt, 1)

    def test_disallowed_sleep_ends_turn_without_replenishing_movement(self):
        self.agent.predict.side_effect = [0, 1]  # eat, then try to sleep
        self.world.step()
        self.assertEqual(self.agent.predict.call_count, 2)
        self.assertLess(self.cow.movement_points, self.cow.MAX_MOVEMENT_POINTS)

    def test_decaying_one_body_does_not_skip_the_next_tile(self):
        with patch.object(Cow, "DAYS_TO_BODY_BE_ROTTEN", 1):
            for pos in [(0, 0), (0, 1)]:
                self.world.get_tile_by_index(pos).add_dead_creature(1, self.cow)
        self.agent.predict.return_value = 1
        self.world.multiple_steps(4)
        self.assertEqual(len(self.world.items_step_list), 0)

    def test_wolf_can_eat_old_meat_until_the_25th_daily_update(self):
        tile = self.cow.tile
        tile.add_dead_creature(2, self.cow)
        self.agent.predict.return_value = 1
        self.world.multiple_steps(24 * 4 + 3)
        self.assertEqual((self.world.total_steps, self.world.current_time_hours), (24, 18))
        self.assertTrue(tile.has_meat())
        wolf_agent = Mock(spec=Agent)
        wolf_agent.predict.return_value = EatAround.TILE_POS_ACTION_MAPPING.index((0, -1))
        wolf = Wolf(wolf_agent)
        self.world.add_creature(wolf, (3, 4))
        wolf.current_food = 1
        wolf.movement_points = 2  # Just enough for one meal before the daily update.
        self.world.step()
        self.assertEqual(wolf.current_food, 6)
        self.assertEqual((self.world.total_steps, self.world.current_time_hours), (25, 0))
        self.assertFalse(tile.has_meat())

    def test_mixed_casualties_expire_independently_on_the_same_tile(self):
        tile = self.cow.tile
        tile.add_dead_creature(2, self.cow)
        body = tile.all_items_dict[DeadBody.TYPE]
        body.step()
        with patch.object(Wolf, "DAYS_TO_BODY_BE_ROTTEN", 2):
            tile.add_dead_creature(3, Wolf(self.agent))
        tile.add_dead_creature(1, self.cow)
        body.erase_dead_creature(1)
        body.step()
        self.assertEqual(body.dead_cnt, 5)
        body.step()
        self.assertEqual(body.dead_cnt, 2)
        for _ in range(22):
            body.step()
        self.assertEqual(body.dead_cnt, 1)
        body.step()
        self.assertFalse(tile.has_meat())

    def test_agent_sees_food_that_appeared_between_turns(self):
        self.agent.predict.return_value = 1  # sleep
        self.world.step()
        Grass(self.cow.tile)
        expected = self.cow.get_current_obs()
        self.world.step()
        observed = self.agent.predict.call_args.args[0]
        self.assertEqual(observed[6], expected[6], "Edible vegetation on the current tile")
