import multiprocessing
from pathlib import Path
from unittest.mock import Mock, patch

from tests.support import SimulationTest, empty_world

import neat
import numpy as np

from agents.agents import NeatCow, RandomCow
from creatures import Cow, Wolf
from graphics import graphics
from train_agents import eval_genome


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
        job = (genome, config, 124)
        with patch.object(graphics, "get_texture") as texture:
            local = eval_genome(*job)
        texture.assert_not_called()
        self.assertTrue(np.isfinite(local))
        # Spawn forces serialization even on platforms where fork is available.
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            worker, rewards = pool.apply_async(eval_genome, job, {"collect_rewards": True}).get(timeout=90)
        self.assertEqual(worker, local)
        self.assertTrue(rewards)
        self.assertEqual(sum(rewards), local)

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
