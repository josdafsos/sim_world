import multiprocessing
from pathlib import Path
from unittest.mock import Mock, patch

from tests.support import SimulationTest, empty_world

import neat
import numpy as np

from agents.agents import NeatCow, NeatWolf, RandomCow
from creature_actions import EatAround
from creatures import Cow, Wolf
from graphics import graphics
from train_agents import eval_genome, evaluate_worlds, generation_seeds


def neat_config():
    path = Path(__file__).resolve().parents[1] / "agents" / "config_neat_cow"
    return neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
        neat.DefaultStagnation, str(path),
    )


class AgentTests(SimulationTest):
    def test_creature_observations_and_actions_match_declared_spaces(self):
        world = empty_world()
        for i, species in enumerate((Cow, Wolf)):
            with self.subTest(species=species.TYPE):
                creature = species(None, texture=(255, 255, 255))
                world.add_creature(creature, (i, i))
                shape, actions = species.get_observation_action_spaces()
                self.assertEqual(creature.observation.shape, shape)
                self.assertTrue(np.isfinite(creature.observation).all())
                self.assertEqual(len(creature._action_mapping_tuple), actions)

    def test_random_cow_can_complete_a_turn_including_learning_callback(self):
        world = empty_world()
        agent = RandomCow()
        cow = Cow(agent, texture=(255, 255, 255))
        world.add_creature(cow, (3, 3))
        with patch("agents.agents.random.randint", return_value=1):  # sleep
            world.step()
        self.assertEqual(world.current_time_hours, world.HOURS_PER_STEP)


class NeatTests(SimulationTest):
    def test_wolf_rewards_only_consumed_food_and_combines_it_with_births(self):
        world = empty_world()
        rewards = []
        agent = NeatWolf(None, reward_sink=rewards.append)
        wolf = Wolf(agent)
        world.add_creature(wolf, (3, 3))
        wolf.current_food = wolf.MAX_FOOD_SUPPLY
        wolf.tile.add_dead_creature(1, Cow(None))
        world.get_tile_by_index((3, 4)).add_dead_creature(1, Cow(None))
        center = EatAround.TILE_POS_ACTION_MAPPING.index((0, 0))
        neighbor = EatAround.TILE_POS_ACTION_MAPPING.index((0, 1))
        with patch.object(Wolf, "CHANCE_OF_BIRTH", 1.0):
            wolf.new_day()
        with patch.object(agent, "predict", side_effect=[center, center, neighbor, 9]):
            wolf.make_actions()
        self.assertEqual(rewards, [0.6, 0.0, 0.1, 0.0])
        self.assertAlmostEqual(agent.sum_reward, 0.7)

    def test_wolf_birth_and_death_keep_separate_weights_in_one_transition(self):
        world = empty_world()
        agent = NeatWolf(None)
        wolf = Wolf(agent)
        world.add_creature(wolf, (3, 3))
        with patch.object(Wolf, "CHANCE_OF_BIRTH", 1.0):
            wolf.new_day()
        wolf.current_hp = 1
        wolf.apply_damage(1)
        self.assertEqual(wolf.species_cnt_change, 0)
        with patch.object(agent, "predict", return_value=9):
            wolf.make_actions()
        self.assertEqual(agent.sum_reward, -0.5)

    def test_real_neat_network_accepts_a_cow_observation(self):
        config = neat_config()
        genome = next(iter(neat.Population(config).population.values()))
        network = neat.nn.FeedForwardNetwork.create(genome, config)
        agent = NeatCow(network)
        cow = Cow(agent, texture=(255, 255, 255))
        empty_world().add_creature(cow, (0, 0))
        self.assertIn(agent.predict(cow.observation), range(agent.action_space))

    def test_seeded_fitness_repeats_in_a_fresh_worker(self):
        config = neat_config()
        genome = next(iter(neat.Population(config).population.values()))
        seeds = (124, 456)
        with patch.object(graphics, "get_texture") as texture:
            first, second = [eval_genome(genome, config, seed, collect_rewards=True) for seed in seeds]
        texture.assert_not_called()
        # Spawn forces serialization even on platforms where fork is available.
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            worker, rewards = pool.apply_async(evaluate_worlds, (genome, config, seeds),
                                               {"collect_rewards": True}).get(timeout=90)
        self.assertEqual(worker, (first[0] + second[0]) / 2)
        self.assertTrue(rewards)
        self.assertEqual(rewards, first[1] + second[1])

    def test_world_schedule_is_replayable_and_changes_with_generation(self):
        seeds = generation_seeds(0, 7, 3)
        self.assertEqual(len(set(seeds)), 3)
        self.assertEqual(seeds, generation_seeds(0, 7, 3))
        self.assertNotEqual(seeds, generation_seeds(0, 8, 3))
        self.assertNotEqual(seeds, generation_seeds(1, 7, 3))

    def test_single_output_legacy_network_stays_in_range(self):
        model = Mock()
        agent = NeatCow(model)
        for value, expected in [(-1.0, 0), (1.0, agent.action_space - 1), (12.0, agent.action_space - 1)]:
            with self.subTest(value=value):
                model.activate.return_value = [value]
                self.assertEqual(agent.predict(np.zeros(agent.observation_space)), expected)

    def test_neat_can_select_every_cow_action(self):
        # Isolate action decoding from evolution. Sweep each configured output
        # through actual NEAT activations while the other outputs stay low.
        config = neat_config().genome_config
        model = Mock()
        agent = NeatCow(model)
        observation = np.zeros(agent.observation_space)
        reachable = set()
        for name in config.activation_options:
            activate = config.activation_defs.get(name)
            values = [activate(i / 20) for i in range(-240, 241)]
            for index in range(config.num_outputs):
                outputs = [min(values)] * config.num_outputs
                model.activate.return_value = outputs
                for value in values:
                    outputs[index] = value
                    reachable.add(agent.predict(observation))
        self.assertSetEqual(set(range(agent.action_space)), reachable)
