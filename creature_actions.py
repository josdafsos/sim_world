"""Actions available to creature controllers."""

from base_creatures import get_movement_difficulty_walk_swim
from simulation.grid import INNER
from simulation.movement import MIN_WALK_SWIM_COST


def action_attack(attacking_creature, other_creature):
    own_attack = attacking_creature.species_cnt * attacking_creature.SINGLE_CREATURE_STRENGTH
    other_attack = other_creature.species_cnt * other_creature.SINGLE_CREATURE_STRENGTH
    min_damage = 0.1  # for some reason an attack can deal a negative damage, idk why
    own_attack = max(min_damage, own_attack)
    other_attack = max(min_damage, other_attack)

    attacking_creature.apply_damage(other_attack)
    other_creature.apply_damage(own_attack)
    if attacking_creature.verbose > 0:
        print(
            f"Creature {attacking_creature}, cnt={attacking_creature.species_cnt} attacks \n {other_creature}, cnt={other_creature.species_cnt} "
            f"corresponding damage {own_attack} and {other_attack}")

    attacking_creature.consume_food(0.5)
    other_creature.consume_food(0.25)
    attacking_creature.movement_points -= 1.0


class Action:
    ACTION_SPACE_SIZE: int = -1  # size of input action set. Example, a walking creature can move to nearby tiles, 8 directions
    # (options) in total; a creature can go to sleep (only one option)
    TYPE: str = "base action"  # name of the action class

    def __init__(self, creature):
        self.creature = creature

    def make_action(self, action_number: int, has_done_actions: bool, **kwargs) -> bool:
        """
        The action must return True if that is the last action on its turn, for example if it sleeps.
        Otherwise, returns False
        :param action_number: integer to specify the exact action (such as direction of action)
        :param has_done_actions: must be True if the creature has done an action previously during same turn
        :return: bool: is last action?
        """
        raise NotImplementedError


class Sleep(Action):
    ACTION_SPACE_SIZE = 1
    TYPE = "sleep"

    def make_action(self, action_number, has_done_actions, **kwargs) -> bool:
        if has_done_actions:
            self.creature.consume_food(0.005, enable_heal=False)  # small penalty for making restricted action
            return True  # do not let an agent retry forever without spending movement
        self.creature.consume_food(0.05, enable_heal=True)
        self.creature.movement_points = self.creature.MAX_MOVEMENT_POINTS
        return True


class Eat(Action):
    """ Eat from the tile that a creature is standing on"""

    ACTION_SPACE_SIZE = 1
    TYPE = "eat"

    def make_action(self, action_number, has_done_actions, **kwargs) -> bool:

        creature = self.creature
        creature.movement_points -= 1.0
        has_eaten_food = creature.tile.eat_from_tile(creature.CONSUMABLE_FOOD_TYPES)
        creature.ate_food = has_eaten_food

        if creature.verbose > 0:
            print(f"eating at the current tile, success = {has_eaten_food}")
        if has_eaten_food:
            creature.current_food = min(creature.current_food + 5.0, creature.MAX_FOOD_SUPPLY)
        else:
            creature.consume_food(0.05)

        return False


class EatAround(Action):
    """same as eat, but also allows to eat from surrounding tiles without movement to them"""
    ACTION_SPACE_SIZE = 9
    TYPE = "eat_around"
    TILE_POS_ACTION_MAPPING = INNER[:4] + ((0, 0),) + INNER[4:]
    # Eating uses row-major action numbers, observations put the center first.
    _TILE_INDICES = (1, 2, 3, 4, 0, 5, 6, 7, 8)

    def make_action(self, action_number, has_done_actions, **kwargs) -> bool:

        creature = self.creature
        relative_tile_pos = self.TILE_POS_ACTION_MAPPING[action_number]
        if relative_tile_pos == (0, 0):
            creature.movement_points -= 1.0
        else:
            creature.movement_points -= 2.0
        if self.TILE_POS_ACTION_MAPPING is EatAround.TILE_POS_ACTION_MAPPING:
            tile_to_eat = creature.tile.surround_tiles_dict["01"][self._TILE_INDICES[action_number]]
        else:
            tile_to_eat = creature.world.get_tile_by_index(creature.tile.in_map_position, relative_tile_pos)
        has_eaten_food = tile_to_eat.eat_from_tile(creature.CONSUMABLE_FOOD_TYPES)
        creature.ate_food = has_eaten_food

        if creature.verbose > 0:
            print(f"eating around at {relative_tile_pos}, success = {has_eaten_food}")
        if has_eaten_food:
            creature.current_food = min(creature.current_food + 5.0, creature.MAX_FOOD_SUPPLY)
        else:
            creature.consume_food(0.05)
        return False


class Move(Action):
    ACTION_SPACE_SIZE = 8
    TYPE = "move"
    TILE_POS_ACTION_MAPPING = INNER
    # Six self features, then four per tile, with the center before INNER.
    _COST_INDICES = tuple(11 + 4 * i for i in range(len(INNER)))
    _MIN_POINTS = MIN_WALK_SWIM_COST * 0.5

    def make_action(self, action_number, has_done_actions, **kwargs) -> bool:
        """
        The action must return True if that is the last action on its turn, for example if it sleeps.
        Otherwise, returns False
        :return: bool: is last action?
        """
        creature = self.creature
        if creature.verbose > 0:
            print(f"moving to {self.TILE_POS_ACTION_MAPPING[action_number]}")
        source = creature.tile
        cost = creature.get_movement_difficulty
        if self.TILE_POS_ACTION_MAPPING is INNER:
            new_tile = source.surround_tiles_dict["1"][action_number]
            if creature.movement_points < self._MIN_POINTS and cost is get_movement_difficulty_walk_swim:
                creature.consume_food(0.01)
                return True
            cache = source.world.movement_cache
            row = cache.get(source) if cache and cost is get_movement_difficulty_walk_swim else None
        else:
            offset = self.TILE_POS_ACTION_MAPPING[action_number]
            new_tile = creature.world.get_tile_by_index(source.in_map_position, offset)
            row = None
        if row is None:
            required_movement = cost(source, new_tile)
        else:
            required_movement = float(row[self._COST_INDICES[action_number]])
        if creature.movement_points < required_movement * 0.5:  # attempt to make illegal move
            creature.consume_food(0.01)  # small penalty
            return True

        other_creature = creature.world.try_move_creature(creature, new_tile)
        if other_creature is None:
            remaining = creature.movement_points - required_movement
            creature.movement_points = remaining if remaining > 0.0 else 0.0
            creature.consume_food(required_movement / 20.0)
        elif other_creature.CREATURE_ID == creature.CREATURE_ID:
            capacity = other_creature.MAX_SPECIES_CNT - other_creature.species_cnt
            if other_creature is creature or capacity <= 0:
                creature.consume_food(0.005)
                creature.movement_points -= 0.1
                return False

            transferred = min(creature.species_cnt, capacity)
            other_creature.species_cnt += transferred
            creature.species_cnt -= transferred
            if creature.species_cnt == 0:
                # The source stack ends, but no individuals died.
                creature.movement_points = 0.0
                creature.world.remove_creature(creature)
                return True
            creature.consume_food(0.05)
            creature.movement_points -= 0.5
        else:
            action_attack(creature, other_creature)

        return False


class Split(Action):
    ACTION_SPACE_SIZE = 8
    TYPE = "split"
    TILE_POS_ACTION_MAPPING = INNER

    def make_action(self, action_number, has_done_actions, **kwargs) -> bool:
        """ If tile is empty splits half of the creature on the new tile. Otherwise attacks ANY creature on the tile"""

        creature = self.creature
        if self.TILE_POS_ACTION_MAPPING is INNER:
            new_tile = creature.tile.surround_tiles_dict["1"][action_number]
        else:
            offset = self.TILE_POS_ACTION_MAPPING[action_number]
            new_tile = creature.world.get_tile_by_index(creature.tile.in_map_position, offset)
        other_creature = creature.world.get_creature_on_tile(new_tile)
        if other_creature is None:
            creature.consume_food(0.05)
            # Starvation can reduce the stack, so read its size after the penalty.
            count = creature._species_cnt
            if count > 1:
                creature.movement_points -= 1.0

                new_creature = type(creature)(creature._agent, texture=creature.texture,
                                              verbose=creature.verbose, creature_to_copy=creature)

                remaining_species_cnt = count // 2
                new_creature.species_cnt = count - remaining_species_cnt
                creature.species_cnt = remaining_species_cnt
                creature.world.add_creature(new_creature, new_tile.in_map_position)
            else:
                creature.movement_points -= 0.1
        elif other_creature is creature:
            return True
        else:
            action_attack(creature, other_creature)  # attack already consumes food and movement

        return False
