"""

This module contains base classes and static methods for creature implementation.

"""

import numpy as np
import warnings
from collections import deque

from agents.core import MemoryFrameStack


def get_movement_difficulty_walk_swim(tile_initial, tile_to_move) -> float:
    """ Computes movement required for an amphibious animal to move"""

    world = tile_initial.world
    return world.walk_swim_cost(tile_initial.in_map_position, tile_to_move.in_map_position,
                                tile_initial.water.MOISTURE_LEVEL_TO_RISE_HEIGHT * 0.3)


class Creature:
    """ Base class for any creature """

    TYPE: str = "default creature"
    MAX_HP: float = 10.0
    MAX_MOVEMENT_POINTS: float = 10.0
    MAX_FOOD_SUPPLY: float = 10.0
    CONSUMABLE_FOOD_TYPES: tuple[str, ...] = ("grass",)  # VEGETATION GROUP, NOT VEGETATION TYPE "fruit", "meat", "rotten meat"
    MAX_SPECIES_CNT: int = 10  # species amount the tile cannot overreach this value
    CREATURE_ID: int = None  # Zero 0 reserved for no creature. Used by agents to distinguish between different species.
    CREATURE_NORMALIZED_ID: float = None  # must be defined as follow: np.tanh(CREATURE_ID) Normalization for NN training
    VISION_DISTANCE: int = 1  # defines how far the creature can see
    DAYS_TO_BODY_BE_ROTTEN: int = 25  # daily updates before an uneaten body expires
    CHANCE_OF_BIRTH: float = 0.01  # 0.005  # on new day if the creature is in good condition there is chance to increase
    # population per each existing creature in stack
    MASS: float = 1.0  # mass of a single creature (kinda in kg), used for interactions
    IS_AFFECTING_ROADS: bool = True  # defines if the creature can make a road by frequent walking on a tile
    SINGLE_CREATURE_STRENGTH: float = 1.0  # defines how much damage a creature per unit does during attack

    OBSERVATION_SPACE: tuple[int,] = (42,)  # 106 for radius 2
    ACTION_SPACE: int | str = 'auto'  # int number of actions that a creature can make or can be 'auto' for automatic computation
    AVAILABLE_ACTIONS: tuple = tuple()  # tuple of all actions classes that a creature can perform
    # activity that can be done towards selected tile,
    # options: move (also unify, reproduce, attack (if hostile), move onto the current tile = sleep); eat;
    # attack/split (if tile is empty, half of species go to the tile. If own tile is selected,
    # splits part of the species into random nearby location if free.
    # If the selected tile is occupied, the occupying creature is attacked even against friendly)

    @classmethod
    def get_observation_action_spaces(cls) -> [int, int]:
        """
        :return: tuple with zeroth element a size of observation space and first element with size of action space
        """
        # TODO implement auto calculations for observation space as well
        if isinstance(cls.ACTION_SPACE, str):
            if cls.ACTION_SPACE == 'auto':
                total_actions = 0
                for action_cls in cls.AVAILABLE_ACTIONS:
                    total_actions += action_cls.ACTION_SPACE_SIZE
                cls.ACTION_SPACE = total_actions
            else:
                raise ValueError("Incorrect ACTION_SPACE_SIZE value of a creature class")
        elif not isinstance(cls.ACTION_SPACE, int):
            raise TypeError("Incorrect ACTION_SPACE_SIZE type of a creature class")

        return cls.OBSERVATION_SPACE, cls.ACTION_SPACE

    def __init__(self, agent,
                 self_tile=None,
                 texture: str | tuple[int, int, int] = (255, 50, 50),
                 verbose: int = 0,
                 creature_to_copy=None):
        """
        Base class for any creautre

        :param agent: any _agent of class Agent to control the creature
        :param self_tile: tile on which creature is spawned. Can be None
        :param texture: picture or a color tuple
        :param verbose: 0 - no console prints, 1 - to print states of the creature
        :param creature_to_copy: a creature can be copied, does not override new _agent, texture or a tile
        """
        if creature_to_copy is None:
            self.current_hp: float = self.MAX_HP
            self.movement_points: float = self.MAX_MOVEMENT_POINTS
            self.current_food: float = 0.85 * self.MAX_FOOD_SUPPLY  # opposite of hunger value
            self._species_cnt: int = 5
            self.observation = None
            self.days_since_death: int = 0  # if positive sets the creature to the dead state. First day is the day of death
            self.species_cnt_change: int = 0  # indicates change in size of the stack for birth/death. Reset on new action.
        else:
            self.current_hp: float = creature_to_copy.current_hp
            self.movement_points: float = creature_to_copy.movement_points
            self.current_food: float = creature_to_copy.current_food
            self._species_cnt = creature_to_copy.species_cnt
            self.observation = creature_to_copy.observation
            self.days_since_death: int = creature_to_copy.days_since_death
            self.species_cnt_change: int = 0
        self.births_since_action = 0
        self.ate_food = False
        self._obs_metadata_dict = {}
        self.set_agent(agent)
        self.tile = None
        self.verbose = verbose
        self.world = None
        # a tuple to map action index given by an agent to action with a correct action argument
        self._action_mapping_tuple: tuple = tuple()
        self._init_actions()

        self.texture = texture

        if self_tile is not None:
            self.set_tile(self_tile)

    @property
    def species_cnt(self):
        return self._species_cnt

    @species_cnt.setter
    def species_cnt(self, count):
        self._species_cnt = count
        if self.tile is not None and self.tile.occupant is self:
            grid = self.world.observation_grid
            if grid is not None:
                grid.population[self.tile.in_map_position] = count / self.MAX_SPECIES_CNT

    def set_tile(self, tile):
        """Place an unregistered stack or relocate a live one and refresh its frame."""
        if self.tile is not None and self.tile.occupant is self:
            self.world.move_creature(self, tile)
        else:
            self.tile = tile
            self.world = tile.world
        if self._needs_obs:
            self._update_obs()

    def set_agent(self, agent):
        self._agent = agent
        # A recurrent controller has local memory. Learning and fitness still
        # belong to the shared policy, including for stacks created by splits.
        self._controller = agent.for_stack() if hasattr(type(agent), "for_stack") else agent
        self._memory_frame_stack = 1
        self._needs_obs = getattr(agent, "requires_observation", True) is not False
        self._record_transitions = getattr(agent, "learning_enabled", True) is not False
        if not self._needs_obs:
            self.observation = None
        self._needs_next_obs = getattr(agent, "requires_next_observation", True) is not False
        self._scalar_action = getattr(agent, "accepts_scalar_action", False) is True
        self._observation_buffer = None
        self._decision_frames = None
        self._direct_input = None
        self._live_predictor = None
        self._current_window = None
        if isinstance(agent, MemoryFrameStack) and agent.get_memory_frame_stack_length() > 1:
            self._memory_frame_stack = agent.get_memory_frame_stack_length()
        if getattr(agent, "reuse_observation_frames", False) is True:
            self._decision_frames = self._new_decision_frames()
            if self._decision_frames is not None and self._memory_frame_stack == 1:
                frame = getattr(self._controller, "decision_input", None)
                if isinstance(frame, np.ndarray) and frame.shape == self.OBSERVATION_SPACE:
                    self._direct_input = frame
                    self._live_predictor = getattr(self._controller, "live_predictor", None)
        if self._memory_frame_stack > 1 and self._decision_frames is not None:
            self._current_window = self._decision_frames[0]
            self.observation = None
        elif self._memory_frame_stack > 1:
            # Replay consumers retain their own copy of every full observation.
            self._needs_next_obs = True
            self._observation_buffer = deque(maxlen=self._memory_frame_stack)
            for _ in range(self._memory_frame_stack):
                self._observation_buffer.append(np.zeros(self.OBSERVATION_SPACE))

    def _new_decision_frames(self):
        """Only observations with a complete in-place writer support reuse."""
        return None

    def new_day(self) -> bool:
        """Update living stacks. Tile items handle the lifetime of casualties."""
        if self.days_since_death > 0:
            return True

        newborn_creatures = 0
        if (self.MAX_SPECIES_CNT > self.species_cnt > 1
                and self.current_hp > 0.75 * self.MAX_HP
                and self.current_food > 0.75 * self.MAX_FOOD_SUPPLY
                and self.world.rng.random() < self.CHANCE_OF_BIRTH * self.species_cnt):
            newborn_creatures = 1
        if newborn_creatures:
            self.species_cnt += newborn_creatures
            self.species_cnt_change += newborn_creatures
            self.births_since_action += newborn_creatures

        return False

    def make_actions(self):
        """
        Forces Creature to make actions while it has movement points or
        unless an action blocking further actions is made. Updates observations after an action is taken and
        feeds data into agent.learn()
        """

        if self.verbose > 0:
            print(f"creature {self} acts")

        # Another creature may have killed this stack earlier in the turn.
        if self._species_cnt < 1 or self.days_since_death > 0:
            return
        if self._agent is None:
            warnings.warn("a creature with no _agent was requested to make an action")
            return

        # A recurrent controller can be frozen even when the shared policy learns.
        record = self._record_transitions = getattr(self._agent, "learning_enabled", True) is not False
        observe = self._needs_obs
        live = self._live_predictor is not None and "predict" not in vars(self._controller)
        if not record and not self.verbose and (not observe or live):
            # Both modes can dispatch without building any transitions. Draw
            # random actions one at a time, interleaved with world events.
            controller = self._controller
            actions = self._action_mapping_tuple
            acted = False
            if observe:
                action_idx = self._predict_live()
            while True:
                if not observe:
                    action_idx = controller.predict(None)
                action, option = actions[action_idx]
                self.ate_food = False
                stop = action.make_action(option, acted)
                finished = stop or self.movement_points < 1e-4 or self._species_cnt < 1 or self.days_since_death > 0
                if observe:
                    if finished:
                        self.observation = None
                    else:
                        # The next frame includes the population change before reset.
                        action_idx = self._predict_live()
                self.species_cnt_change = self.births_since_action = 0
                if finished:
                    return
                acted = True
        need_final_frame = self._needs_next_obs and (record or self._memory_frame_stack > 1)
        # Other stacks and the daily environment update can change what we see.
        if observe:
            self._update_obs(refresh=True)
        has_done_action = False
        while True:
            old_obs = self.observation
            action_idx = self._controller.predict(old_obs)
            action, action_option_number = self._action_mapping_tuple[action_idx]
            if self.verbose > 0:
                print(f"action: {action.TYPE}, option number: ({action_option_number})")
            self.ate_food = False
            is_final_action = action.make_action(action_option_number, has_done_action)
            finished = (is_final_action or self.movement_points < 1e-4 or
                        self._species_cnt < 1 or self.days_since_death > 0)
            if observe and (not finished or need_final_frame):
                self._update_obs()
            elif observe or record:
                # Defer the next frame until the environment and other stacks have acted.
                self.observation = None
                if record:
                    self._obs_metadata_dict = self._outcome()
            if record:
                learning_action = action_idx if self._scalar_action else np.array((action_idx,))
                self._agent.learn(old_obs, self.observation, learning_action, self._obs_metadata_dict)
                # A custom learning callback can also end a stack's turn.
                finished = finished or self._species_cnt < 1 or self.days_since_death > 0
            self.species_cnt_change = 0
            self.births_since_action = 0
            if finished:
                return
            has_done_action = True

    def apply_damage(self, damage: float):
        if self._species_cnt <= 0 or self.days_since_death > 0:
            return
        self.current_hp -= damage
        if self.current_hp < 0.001:
            if damage < 1:
                if self.world.rng.random() < damage:
                    dead_cnt = 1
                else:
                    dead_cnt = 0
            else:
                dead_cnt = min(self.species_cnt, self.world.rng.randint(1, round(damage)))
            self.species_cnt_change -= dead_cnt
            self.species_cnt -= dead_cnt
            if dead_cnt > 0:
                self.tile.add_dead_creature(dead_cnt, self)
            if self.species_cnt < 1:
                self.species_cnt = 0
                self.world.remove_creature(self)
                self.days_since_death = 1
                if self.verbose > 0:
                    print(f"the creature died {self}")

    def apply_heal(self, hp_restored: float):
        self.current_hp = min(self.MAX_HP, self.current_hp + hp_restored)

    def consume_food(self, food_consumed, enable_heal=False):
        self.current_food -= food_consumed
        if self.current_food < 0:
            self.apply_damage(abs(self.current_food))
            self.current_food = 0.0
        elif enable_heal:
            self.apply_heal(food_consumed)

    def _init_actions(self):
        actions = []
        for action_type in self.AVAILABLE_ACTIONS:
            action = action_type(self)
            actions.extend((action, option) for option in range(action.ACTION_SPACE_SIZE))
        self._action_mapping_tuple = tuple(actions)

    def get_current_obs(self) -> np.ndarray:
        """
        Function to get current unprocessed observations of the creature. Must be implemented for all creatures.
        Also can update metadata for agent.
        :return: numpy 1D array containing current observations
        """

        raise NotImplementedError

    def _outcome(self):
        return {
            "species_cnt": self.species_cnt,
            "species_cnt_change": self.species_cnt_change,
            "births": self.births_since_action,
            "ate_food": self.ate_food,
            "dead": self.days_since_death > 0,
        }

    def _update_obs(self, *, refresh=False) -> None:
        """Record one observation and its outcome independently of frame stacking."""
        if self._direct_input is not None and not self._record_transitions:
            self.observation = self.get_current_obs(self._direct_input)
            return
        if self._decision_frames is not None:
            first, second = self._decision_frames
            # Keep old_obs intact until learn returns, including multi-action turns.
            if self._current_window is None:
                self.observation = self.get_current_obs(second if self.observation is first else first)
            else:
                width = self.OBSERVATION_SPACE[0]
                # A deferred frame advances history once. A refresh of a frame
                # already built at spawn or after an action only replaces its tail.
                if not refresh or self.observation is None:
                    target = second if self._current_window is first else first
                    target[:-width] = self._current_window[width:]
                    self._current_window = target
                self.get_current_obs(self._current_window[-width:])
                self.observation = self._current_window
            # A pre-decision refresh only feeds predict(). The outcome is
            # recorded after the action, when learn() can consume it.
            if self._record_transitions and not refresh:
                self._obs_metadata_dict = self._outcome()
            return
        # Custom frame builders can add metadata. Never mutate a previous transition.
        self._obs_metadata_dict = {}
        frame = self.get_current_obs()
        if self._record_transitions and not refresh:
            self._obs_metadata_dict.update(self._outcome())
        if self._memory_frame_stack == 1:
            self.observation = frame
        else:
            if refresh:
                self._observation_buffer[-1] = frame
            else:
                self._observation_buffer.append(frame)
            self.observation = np.concatenate(self._observation_buffer)
