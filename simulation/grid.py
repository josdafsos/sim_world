"""Tile state and wrapped neighborhoods in deterministic row-major order."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from operator import itemgetter
from typing import TYPE_CHECKING

import tile_items
import vegetation
import world_properties
from simulation.hydrology import Water
from tile_items import TileItem

if TYPE_CHECKING:
    from base_creatures import Creature
    from simulation.world import World


def _ring(radius):
    return tuple((dy, dx) for dy in range(-radius, radius + 1)
                 for dx in range(-radius, radius + 1) if max(abs(dy), abs(dx)) == radius)


INNER, OUTER = _ring(1), _ring(2)


@lru_cache(maxsize=4)
def _neighborhoods(rows, cols):
    """Cache only indices and selectors. No world, tile or random state is shared."""
    plan = []
    for y in range(rows):
        for x in range(cols):
            inner = tuple(((y + dy) % rows) * cols + (x + dx) % cols for dy, dx in INNER)
            outer = tuple(((y + dy) % rows) * cols + (x + dx) % cols for dy, dx in OUTER)
            # Consistent generation sees only previously constructed neighbors.
            previous = tuple(i for i in inner if i < len(plan))
            plan.append(((y, x), previous, itemgetter(*inner), itemgetter(*outer)))
    return tuple(plan)


# Each process keeps only starting data, never tiles, policies or live RNGs.
_initial_grids = OrderedDict()
_GRID_LIMIT = 8


def _initial_key(world, seed):
    rules = world_properties.world_generation_properties["generation probabilities"]
    soil = world_properties.soil_types
    return (seed, tuple(world.map_size), world.map_generation_method, type(world.rng),
            tuple(map(tuple, rules)), tuple((k, v["nutritional value"], v["water absorption"])
                                           for k, v in soil.items()),
            Water.MIN_SOURCE_OUTPUT, Water.MAX_SOURCE_OUTPUT,
            vegetation.Grass.MAX_CNT, vegetation.Grass.MIN_NEW_PLANT_SIZE)


def build_grid(world):
    rows, cols = world.map_size
    # Training workers build the same shape repeatedly. Bound the retained
    # topology for large worlds, which can have millions of tiles.
    if rows * cols <= 4096:
        plan = _neighborhoods(rows, cols)
        flat = []
        method = world.map_generation_method
        consistent = method == "consistent_random"
        initial_seed = world._initial_grid_seed
        key = _initial_key(world, initial_seed) if initial_seed is not None else None
        cached = _initial_grids.pop(key, None) if key is not None else None
        if cached is None:
            for pos, previous, _, _ in plan:
                neighbors = [flat[i] for i in previous] if consistent else ()
                flat.append(Tile(world, neighbors, pos, method))
            if key is not None:
                cached = (tuple(tile._initial_state() for tile in flat),
                          world.rng.getstate(), world.numpy_rng.get_state())
        else:
            cells, rng_state, numpy_state = cached
            flat = [Tile(world, (), spec[0], method, initial=cell) for spec, cell in zip(plan, cells)]
            world.rng.setstate(rng_state)
            world.numpy_rng.set_state(numpy_state)
        if key is not None:
            _initial_grids[key] = cached
            if len(_initial_grids) > _GRID_LIMIT:
                _initial_grids.popitem(last=False)
        for tile, (_, _, inner, outer) in zip(flat, plan):
            tile._set_surrounding_tiles(inner(flat), outer(flat))
        return tuple(tuple(flat[i:i + cols]) for i in range(0, len(flat), cols))

    return _build_uncached_grid(world)


def _build_uncached_grid(world):
    rows, cols = world.map_size
    grid = [[None] * cols for _ in range(rows)]
    for y in range(rows):
        for x in range(cols):
            neighbors = []
            if world.map_generation_method == "consistent_random":
                for dy, dx in INNER:
                    other = grid[(y + dy) % rows][(x + dx) % cols]
                    if other is not None:
                        neighbors.append(other)
            grid[y][x] = Tile(world, neighbors, (y, x), world.map_generation_method)

    for y, row in enumerate(grid):
        for x, tile in enumerate(row):
            inner = tuple(grid[(y + dy) % rows][(x + dx) % cols] for dy, dx in INNER)
            outer = tuple(grid[(y + dy) % rows][(x + dx) % cols] for dy, dx in OUTER)
            tile._set_surrounding_tiles(inner, outer)
    return tuple(map(tuple, grid))


class Tile:
    """One cell. The occupant points to a live stack, never a body or an unregistered copy."""

    __slots__ = (
        "world", "in_map_position", "surround_tiles_dict", "_occupant", "vegetation_dict", "vegetation_groups",
        "all_items_dict", "passive_items_dict", "_height_level", "water", "content_dict",
        "_highest_content_type", "flat_index", "_plants", "modifiers", "texture",
    )

    def __init__(self,
                 world: World,
                 neighbors,
                 in_map_position: tuple[int, int],
                 generation_method: str, *, initial=None):
        """
        Generates random tile
        :param world: owning world
        :param neighbors: initialized neighbors in generation order
        :param in_map_position: tuple of (row, column) indexes in the world
        :param generation_method: a method to create a new world.
        String, following options are available:
        random - (default) fully random world,
        consistent_random - random world with gradual changes in height and tile content
        """

        self.world = world
        self.modifiers: list = []
        self.in_map_position: tuple[int, int] = in_map_position  # (row, col) indexes of the tile in the world
        self.flat_index = in_map_position[0] * world.map_size[1] + in_map_position[1]
        self._plants = world.plants
        self.vegetation_dict = {}
        self.vegetation_groups = ()
        self._occupant = None
        self.all_items_dict = {}
        self.passive_items_dict = {}
        self.texture = None
        if initial is not None:
            self._restore_initial(initial)
            return

        height = world.rng.random()
        parts = {kind: world.rng.random() for kind in world_properties.soil_types}
        dominant = sorted(parts, key=parts.get, reverse=True)[:2]
        total = sum(parts[kind] for kind in dominant)
        self.content_dict = {kind: parts[kind] / total for kind in dominant}

        if generation_method == "consistent_random" and neighbors:
            total_height = 0.0
            total = 1.0
            for tile in neighbors:
                total_height += tile.height_level
                for kind, value in tile.content_dict.items():
                    self.content_dict[kind] = self.content_dict.get(kind, 0) + value
                    total += value
            for kind in self.content_dict:
                self.content_dict[kind] /= total
            height = world.numpy_rng.normal(total_height / len(neighbors), 0.25)

        self.height_level = min(1.0, max(0.0, height))
        self._update_nutrition()
        self.water = Water(self)
        for kind, chance in world_properties.world_generation_properties["generation probabilities"]:
            if world.rng.random() >= chance:
                continue
            if kind == "water source":
                intensity = max(world.rng.random() * Water.MAX_SOURCE_OUTPUT, Water.MIN_SOURCE_OUTPUT)
                self.water.add_water_source(intensity)
                self.modifiers.append([kind, intensity])
            elif kind == "grass":
                vegetation.Grass(self)

        self.water.update_absorbtion_coeff()
        self._set_tile_texture_by_soil()

    def _initial_state(self):
        grass = self.vegetation_dict.get(vegetation.Grass.TYPE)
        return (self.height_level, self.content_dict.copy(), self.highest_content_type,
                self.nutrition, self.water.absorption_coeff, tuple(map(tuple, self.modifiers)),
                None if grass is None else (grass.texture, grass.size, grass.count))

    def _restore_initial(self, initial):
        """Create fresh mutable objects without replaying terrain generation."""
        height, content, dominant, nutrition, absorption, modifiers, grass = initial
        self.height_level = height
        self.content_dict = content.copy()
        self.highest_content_type = dominant
        self.texture = world_properties.soil_types[dominant]["color"]
        self.nutrition = nutrition
        self.water = Water(self)
        self.water.absorption_coeff = absorption
        self.world.update_absorbtion_coeff(self.in_map_position, absorption)
        for kind, intensity in modifiers:
            self.water.add_water_source(intensity)
            self.modifiers.append([kind, intensity])
        if grass is not None:
            texture, size, count = grass
            self._plants.install_grass(self, texture)
            self._plants.size[self.flat_index] = size
            self._plants.count[self.flat_index] = count

    @property
    def height_level(self):
        return self._height_level

    @height_level.setter
    def height_level(self, height):
        self._height_level = height
        self.world.update_tile_height(self.in_map_position, height)

    def _set_tile_texture_by_soil(self) -> None:
        """
        Updates tile texture based on soil content. Does nothing if custom texture is applied
        Also updates self.highest_content_type variable
        :return:
        """

        self.highest_content_type = max(self.content_dict, key=self.content_dict.get)

        if isinstance(self.texture, str):  # if custom texture is applied doing nothing
            # TODO texture must be updated according to the corresponding texture, if it not custom
            return
        self.texture = world_properties.soil_types[self.highest_content_type]["color"]

    @property
    def highest_content_type(self):
        return self._highest_content_type

    @highest_content_type.setter
    def highest_content_type(self, value):
        self._highest_content_type = value
        self._plants.sand[self.flat_index] = value == "sand"

    @property
    def nutrition(self):
        return float(self._plants.nutrition[self.flat_index])

    @nutrition.setter
    def nutrition(self, value):
        self._plants.nutrition[self.flat_index] = value

    def _update_nutrition(self):
        """
        Computes nutrition of the soil based on soils in the tile, updates corresponding variable
        :return: None
        """
        self.nutrition = sum(
            fraction * world_properties.soil_types[soil]["nutritional value"]
            for soil, fraction in self.content_dict.items()
        )

    @property
    def occupant(self):
        return self._occupant

    @occupant.setter
    def occupant(self, stack):
        self._occupant = stack
        grid = self.world.observation_grid
        if grid is not None:
            pos = self.in_map_position
            grid.species[pos] = stack.CREATURE_NORMALIZED_ID if stack is not None else 0
            grid.population[pos] = stack.species_cnt / stack.MAX_SPECIES_CNT if stack is not None else 0

    def refresh_vegetation(self):
        """Publish changes once, when a plant enters or leaves the tile."""
        self._plants.refresh(self)
        plants = self.vegetation_dict
        self.publish_vegetation(tuple(p.GROUP for p in plants.values()) if plants else ())

    def publish_vegetation(self, groups):
        self.vegetation_groups = groups
        if self._plants is not self.world.plants:  # retained tile from before a reset
            return
        grid = self.world.observation_grid
        if grid is not None:
            grid.grass[self.in_map_position] = vegetation.Grass.GROUP in self.vegetation_groups
        self.world.update_vegetation_presence(self.in_map_position, float(bool(groups)))

    def has_vegetation(self, vegetation_list: tuple[str, ...]):
        """
        Searches for vegetation.TYPE, returns true if any from the input tuple is presented.
        See also has_vegetation_group method
        :param vegetation_list:
        :return:
        """
        has_vegetation = False
        existing_plant_key = None
        for plant in vegetation_list:
            if plant in self.vegetation_dict:
                has_vegetation = True
                existing_plant_key = plant
                break
        return has_vegetation, existing_plant_key

    def has_vegetation_group(self, vegetation_group_list: tuple[str, ...]):
        """
        Searches for vegetation.GROUP, returns true if any from the input tuple is presented
        See also has_vegetation method
        :param vegetation_group_list:
        :return:
        """
        for kind, plant in self.vegetation_dict.items():
            if plant.GROUP in vegetation_group_list:
                return True, kind
        return False, None

    def consume_vegetation(self, vegetation_options) -> bool:
        has_vegetation, plant_key = self.has_vegetation_group(vegetation_options)
        if not has_vegetation:
            return False

        del self.vegetation_dict[plant_key]
        self.refresh_vegetation()
        return True

    def has_meat(self) -> bool:
        """ Returns True if a dead body is present on the tile, returns False otherwise"""
        return tile_items.DeadBody.TYPE in self.all_items_dict

    def eat_from_tile(self, edible_options: tuple) -> bool:
        """
        Eats a food the list, meat consumption is in priority
        :param edible_options: tuple of all things a creature can eat
        :return: True if there was food and it was consumed. Otherwise returns False.
        The return will be replaced with float consumed food nutrition value in future
        """

        # meat consumption case
        if world_properties.MEAT in edible_options and self.has_meat():
            self.all_items_dict[tile_items.DeadBody.TYPE].erase_dead_creature(1)
            return True

        # vegetation consumption
        return self.consume_vegetation(edible_options)

    def change_height_and_content(self,
                                  height_difference: float,
                                  added_soil_type: str | None = None,
                                  same_material_change_coeff: float = 1.0) -> None:
        """
        Modify height of the tile by a given value. Height will be maintained in [0, 1] range
        Soil can be added, proportional to the height difference
        :param height_difference: Value to change the height (positive or negative)
        :param added_soil_type: if not None this content will be added to the tile in proportion with height
        :param same_material_change_coeff [0, 1] scale the change of height proportional to content of the replacing material
        1 - height will not be changed at all if the tile is single material, 0 - material will be change anyway;
        otherwise in-between linear interpolation
        :return:
        """

        same_material_change_coeff = min(1, max(0, same_material_change_coeff))
        desired_soil_relative_content_ratio = 0.0
        if added_soil_type is not None:
            # Mix in new soil while keeping all fractions normalized, even when
            # erosion removes the last trace of one of the other soil types.
            added_value = abs(height_difference)
            self.content_dict[added_soil_type] = self.content_dict.get(added_soil_type, 0.0) + added_value
            reduction = added_value / len(self.content_dict)
            for key in list(self.content_dict):
                if key != added_soil_type:
                    self.content_dict[key] -= reduction
                    if self.content_dict[key] < 1e-6:
                        del self.content_dict[key]
            total = sum(self.content_dict.values())
            for key in self.content_dict:
                self.content_dict[key] /= total
            desired_soil_relative_content_ratio = self.content_dict[added_soil_type]

        total_height_change = height_difference * (1 - desired_soil_relative_content_ratio * same_material_change_coeff)
        self.height_level = max(0, min(1, self.height_level + total_height_change))

        self._update_nutrition()
        self._set_tile_texture_by_soil()

        self.water.update_absorbtion_coeff()

    def _set_surrounding_tiles(self, inner, outer):
        self.surround_tiles_dict = {
            "1": inner, "2": outer, "01": (self,) + inner,
            "12": inner + outer, "012": (self,) + inner + outer,
        }

    def get_surrounding_tile(self, tile_range: int | str):
        """
        :param tile_range:  if str: ["01"] - self tile + 1 radius, or ["2"] only tiles in radius of 2 (not in 1 or 0),
        if int is given returns all the tiles in a given radius + smaller radiuses, including self
        :return: 1D list of Tile instances around the tile.
        """
        if isinstance(tile_range, int):
            # yes, it is hardcoded for now
            radius_tuple = ("01", "012")
            return self.surround_tiles_dict[radius_tuple[tile_range-1]]
        return self.surround_tiles_dict[tile_range]

    def add_dead_creature(self, bodies_cnt: int, creature: Creature) -> None:
        """
                Adds a new dead body to the tile, that will be considered as meet
                :param bodies_cnt: number of new bodies
                :param creature: Creature to be used for drawing dead body
        """
        if tile_items.DeadBody.TYPE in self.all_items_dict:
            self.all_items_dict[tile_items.DeadBody.TYPE].add_dead_creature(bodies_cnt, creature)
        else:
            self._add_item(tile_items.DeadBody(self, bodies_cnt, creature))

    def _add_item(self, item: TileItem) -> None:
        """
        Adds the given item to self and, in case item is active, to the world.
        If item of the same type already exists on the tile, then the item will be re-recorded
        """
        if item.HAS_PASSIVE:
            self.passive_items_dict[item.TYPE] = item
        self.all_items_dict[item.TYPE] = item
        if item.TYPE == tile_items.DeadBody.TYPE and self.world.observation_grid is not None:
            self.world.observation_grid.meat[self.in_map_position] = True
        self.world.add_active_item(item)

    def delete_item(self, item: TileItem) -> None:
        """
        Deletes the given item from self and, in case item is active, from the world
        """
        if item.HAS_PASSIVE:
            del self.passive_items_dict[item.TYPE]
        del self.all_items_dict[item.TYPE]
        if item.TYPE == tile_items.DeadBody.TYPE and self.world.observation_grid is not None:
            self.world.observation_grid.meat[self.in_map_position] = False
        if item.HAS_PREPARE_STEP or item.HAS_STEP:
            self.world.delete_active_item(item)
