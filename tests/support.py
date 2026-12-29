import random
import unittest
from unittest.mock import patch

import numpy as np

from terrain import Terrain
from world_properties import world_generation_properties


def seed_world(seed):
    random.seed(seed)
    np.random.seed(seed)


class SimulationTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        seed_world(123)


def empty_world(size=(7, 7), *, screen=None):
    """Keep normal terrain generation but let tests place all plants and water."""
    with patch.dict(world_generation_properties, {"generation probabilities": []}):
        return Terrain(
            size,
            screen=screen,
            enable_visualization=screen is not None,
            generation_method="consistent_random",
            reset_on_dead_world=False,
        )
