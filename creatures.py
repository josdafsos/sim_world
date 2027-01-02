"""Built-in animal species and their shared observation layout."""

import numpy as np

import vegetation
import world_properties
from base_creatures import Creature, get_movement_difficulty_walk_swim
from creature_actions import Eat, EatAround, Move, Sleep, Split


class Animal(Creature):
    get_movement_difficulty = staticmethod(get_movement_difficulty_walk_swim)

    def has_food(self, tile):
        """Plant diets use the tile index. Other diets can override this rule."""
        return any(group in self.CONSUMABLE_FOOD_TYPES for group in tile.vegetation_groups)

    def _new_decision_frames(self):
        if type(self).get_current_obs is Animal.get_current_obs and self.VISION_DISTANCE == 1:
            if self._memory_frame_stack > 1:
                size = self._memory_frame_stack * self.OBSERVATION_SPACE[0]
                return np.zeros(size), np.zeros(size)
            return np.empty(42), np.empty(42)
        return None

    def _movement_frame(self, cost):
        """Build the terrain column on a cache miss."""
        world, tile = self.world, self.tile
        if (world.movement_frame is not None and self.VISION_DISTANCE == 1
                and cost is get_movement_difficulty_walk_swim):
            # Only cached terrain columns stay private. Public observations
            # outside a turn and days with more than 64 rows own their storage.
            frame = None
            cache = world.movement_cache
            if cache is not None and len(cache) < 64:
                if world._movement_rows is None:
                    world._movement_rows = tuple(np.zeros((64, 42)))
                frame = world._movement_rows[len(cache)]
            return world.movement_frame(world.height_mat, world.water_relative_height,
                                        world.moisture_level_mat, tile.in_map_position,
                                        tile.water.MOISTURE_LEVEL_TO_RISE_HEIGHT * 0.3, frame)
        tiles = tile.get_surrounding_tile(self.VISION_DISTANCE)
        frame = np.zeros(6 + 4 * len(tiles))
        for index, target in zip(range(7, len(frame), 4), tiles):
            frame[index] = cost(tile, target)
        return frame

    def _predict_live(self):
        """Use the fused controller only for the standard live grid and diet."""
        world = self.world
        grid = world.observation_grid
        meat = type(self).has_food is Wolf.has_food
        if (grid is None or world.movement_frame is None or self.VISION_DISTANCE != 1
                or self.get_movement_difficulty is not get_movement_difficulty_walk_swim
                or type(self).get_current_obs is not Animal.get_current_obs
                or "get_current_obs" in vars(self)
                or not (meat or (type(self).has_food is Animal.has_food
                                 and self.CONSUMABLE_FOOD_TYPES == (vegetation.Grass.GROUP,)))):
            self._update_obs(refresh=True)
            return self._controller.predict(self.observation)
        cache = world.movement_cache
        movement = cache.get(self.tile) if cache is not None else None
        if movement is None:
            movement = self._movement_frame(get_movement_difficulty_walk_swim)
            if cache is not None:
                world.cache_movement(self.tile, movement)
        self.observation = self._direct_input
        return self._live_predictor(self, movement, grid.cells, int(meat), self._controller.action_space)

    def get_current_obs(self, out=None):
        """Return an independent frame unless a decision buffer is supplied."""
        if out is not None:
            if self.VISION_DISTANCE != 1:
                out = None
            elif out.shape != (42,):
                raise ValueError("A radius-one observation needs a 42-element buffer")
        world = self.world
        cost = self.get_movement_difficulty
        # A custom rule may depend on live features. Only the standard row
        # is stable between decisions and can be shared with Move.
        cache = world.movement_cache if cost is get_movement_difficulty_walk_swim else None
        if cache is None:
            movement = self._movement_frame(cost)
            obs = movement if out is None else out
        else:
            key = self.tile if self.VISION_DISTANCE == 1 else (self.tile, self.VISION_DISTANCE)
            movement = cache.get(key)
            if movement is None:
                movement = self._movement_frame(cost)
                world.cache_movement(key, movement)
            obs = movement.copy() if out is None else out
        # A cow normally searches for just one plant group. Resolve its diet
        # once per frame, preserving custom diets and other species' food rules.
        diet = self.CONSUMABLE_FOOD_TYPES
        group = diet[0] if type(self).has_food is Animal.has_food and len(diet) == 1 else None
        grid = world.observation_grid
        if grid is not None and self.VISION_DISTANCE == 1 and world.movement_frame is not None:
            meat = type(self).has_food is Wolf.has_food
            if meat or group == vegetation.Grass.GROUP:
                grid.fill(obs, movement, self, meat)
                return obs
        if obs is not movement:
            obs[:] = movement
        obs[:6] = (self.CREATURE_NORMALIZED_ID, self.current_hp / self.MAX_HP,
                   self.current_food / self.MAX_FOOD_SUPPLY,
                   self.movement_points / self.MAX_MOVEMENT_POINTS,
                   self.species_cnt / self.MAX_SPECIES_CNT, self.species_cnt_change)
        food = self.has_food
        tiles = self.tile.get_surrounding_tile(self.VISION_DISTANCE)
        for index, tile in zip(range(6, len(obs), 4), tiles):
            edible = group in tile.vegetation_groups if group is not None else food(tile)
            if edible:
                obs[index] = 1.0
            other = tile.occupant
            if other is not None:
                obs[index + 2] = other.CREATURE_NORMALIZED_ID
                obs[index + 3] = other.species_cnt / other.MAX_SPECIES_CNT
        return obs


class Cow(Animal):
    TYPE = "cow"
    MAX_HP = 10.0
    MAX_MOVEMENT_POINTS = 10.0
    MAX_FOOD_SUPPLY = 10.0
    CONSUMABLE_FOOD_TYPES = (vegetation.Grass.GROUP,)  # "fruit", "meat", "rotten meat"
    MAX_SPECIES_CNT = 10  # species amount the tile cannot overreach this value
    CREATURE_ID = world_properties.COW_ID  # Zero 0 reserved for no creature. Used by agents to distinguish between different species.
    CREATURE_NORMALIZED_ID = np.tanh(CREATURE_ID)  # Normalization for NN training
    VISION_DISTANCE = 1  # defines how far the creature can see
    DAYS_TO_BODY_BE_ROTTEN = 25  # body disappears after this number of days
    CHANCE_OF_BIRTH = 0.01  # 0.005  # on new day if the creature is in good condition there is chance to increase
    # population per each existing creature in stack
    IS_AFFECTING_ROADS = True  # defines if the creature can make a road by frequent walking on a tile
    SINGLE_CREATURE_STRENGTH = 0.5  # defines how much damage a creature per unit does during attack

    AVAILABLE_ACTIONS = (Eat,
                         Sleep,
                         Move,
                         Split, )
    OBSERVATION_SPACE = (42,)  # 106 for radius 2
    ACTION_SPACE = 'auto'

    def __init__(self, agent,
                 self_tile=None,
                 texture: str | tuple[int, int, int] = "cow_t.png",
                 verbose: int = 0,
                 creature_to_copy=None,
                 *args, **kwargs):

        super().__init__(agent,
                         self_tile,
                         texture,
                         verbose,
                         creature_to_copy)


class Wolf(Animal):
    TYPE = "wolf"
    MAX_HP: float = 10.0
    MAX_MOVEMENT_POINTS: float = 12.0
    MAX_FOOD_SUPPLY: float = 15.0
    CONSUMABLE_FOOD_TYPES = (world_properties.MEAT,)  # "fruit", "meat", "rotten meat"
    MAX_SPECIES_CNT: int = 10  # species amount the tile cannot overreach this value
    CREATURE_ID: int = world_properties.WOLF_ID  # Zero 0 reserved for no creature. Used by agents to distinguish between different species.
    CREATURE_NORMALIZED_ID: float = np.tanh(CREATURE_ID)  # Normalization for NN training
    VISION_DISTANCE: int = 1  # defines how far the creature can see
    CHANCE_OF_BIRTH = 0.020  # on new day if the creature is in good condition there is chance to increase
    # population per each existing creature in stack
    SINGLE_CREATURE_STRENGTH: float = 5.2  # defines how much damage a creature per unit does during attack

    AVAILABLE_ACTIONS = (EatAround,
                         Sleep,
                         Move,
                         Split, )
    OBSERVATION_SPACE: tuple[int,] = (42,)  # 106 for radius 2
    ACTION_SPACE = 'auto'

    def __init__(self, agent,
                 self_tile=None,
                 texture: str | tuple[int, int, int] = "wolf_t.png",
                 verbose: int = 0,
                 creature_to_copy=None,
                 *args, **kwargs):

        super().__init__(agent,
                         self_tile,
                         texture,
                         verbose,
                         creature_to_copy)

    def has_food(self, tile):
        return tile.has_meat()
