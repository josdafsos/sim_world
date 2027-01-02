"""Plant life cycle and deterministic, batched daily growth."""

from functools import lru_cache
from operator import attrgetter

import numpy as np

from simulation.random_stream import has_native_stream


def _scatter_python(draw, probability, tiles, land):
    """Draw lazily because landing a seed may advance the same random stream."""
    for tile in tiles:
        if draw() < probability:
            land(tile)


try:
    from simulation._seed_trials import scatter as _scatter
except ModuleNotFoundError:
    _scatter = _scatter_python

try:
    from simulation._seed_trials import scatter_many as _scatter_many
except ImportError:  # Python-only workers and older native builds
    _scatter_many = None

try:
    from simulation._seed_trials import scatter_grid as _scatter_grid
except ImportError:
    _scatter_grid = None

try:
    from simulation._seed_trials import scatter_indices as _scatter_indices
except ImportError:
    _scatter_indices = None

try:
    from simulation._seed_trials import scatter_install as _scatter_cached
except ImportError:
    _scatter_cached = None


EMPTY, GRASS, CACTUS, CUSTOM = range(4)
GROWTH_BATCH = 4096


class PlantGrid:
    """World-owned, row-major fields for the mutually exclusive grass and cactus."""

    def __init__(self, shape):
        length = shape[0] * shape[1]
        self.kind = np.zeros(length, dtype=np.uint8)
        self.sand = np.zeros(length, dtype=np.bool_)
        self.size = np.zeros(length)
        self.count = np.zeros(length, dtype=np.int32)
        self.moisture = np.zeros(length)
        self.nutrition = np.zeros(length)
        # A Python list lets cyclic GC traverse plant -> tile -> world links.
        self.handles = [None] * length
        self.growth_draws = None
        self.growth_deaths = None
        self.growth_blocks = None
        self.growth_active = None
        self.custom_tiles = 0

    def refresh(self, tile):
        """Bind the tile's live plant, detaching old handles before slot reuse."""
        i = tile.flat_index
        plants = tile.vegetation_dict
        current = next(iter(plants.values())) if len(plants) == 1 else None
        if type(current) is Grass:
            kind = GRASS
        elif type(current) is Cactus:
            kind = CACTUS
        else:
            kind = CUSTOM if plants else EMPTY
            current = None

        old = self.handles[i]
        if old is not current:
            if old is not None:
                old._size, old._count, old._moisture = old.size, old.count, old.moisture_buffer_value
                old._grid = None
            if current is None:
                self.size[i] = self.count[i] = self.moisture[i] = 0
            else:
                self.size[i], self.count[i], self.moisture[i] = current._size, current._count, current._moisture
                current._grid = self
                current._size = current._count = current._moisture = None
            self.handles[i] = current
        self.custom_tiles += int(kind == CUSTOM) - int(self.kind[i] == CUSTOM)
        self.kind[i] = kind

    def install_grass(self, tile, texture):
        """A successful landing on an empty tile has no prior handle to detach."""
        i = tile.flat_index
        plant = Grass.__new__(Grass)
        plant.tile, plant.texture, plant._grid = tile, texture, self
        plant._size = plant._count = plant._moisture = None
        tile.vegetation_dict[Grass.TYPE] = plant
        self.handles[i] = plant
        self.kind[i] = GRASS
        self.size[i] = -1
        self.count[i] = self.moisture[i] = 0
        tile.publish_vegetation((Grass.GROUP,))


class Vegetation:
    """
    Base vegetation class, any vegetation class must inherit it.
    """
    __slots__ = ("tile", "texture", "_grid", "_size", "_count", "_moisture")

    MAX_CNT: int = 1  # maximum number of certain vegetation_dict type per tile
    MAX_LENGTH: float = 1.0  # visual length of vegetation_dict as ration of tile width
    MIN_NEW_PLANT_SIZE: float = 0.05  # plant dies if its size below this value
    MIN_PLANT_SIZE = 0.1  # minimum size of a newly created plant
    MIN_MOISTURE_REQUIRED: float = 0.05  # if surrounding tile don't provide enough moisture, plants will fade
    MOISTURE_SEARCH_RADIUS: int = 2  # defines the radius of the surrounding tile to compute moisture for the plant
    RANDOM_DECAY_PROBABILITY: float = 0.005  # probability that a plant will fade a bit
    PLANTING_PROBABILITY_COEFF: float = 0.2  # Affects how frequently the plant will spread its seeds.
    # Original 0.2, but lower might be more realistic at a big matp
    MASS: float = 1.0  # mass of a single plant (assumed in kg, kinda). Used in interactions with vegetation. # TODO implement

    TYPE = "base class"  # type is a unique identifier of a class
    GROUP = "base class group"  # group is an identifier of a collection of vegetation types, such as
    # various types of grass or trees

    def __init__(self,
                 self_tile,
                 must_be_planted: bool = True,
                 texture: str | tuple[int, int, int] = (255, 255, 255)):
        """
        Places vegetation on the corresponding Tile if that is possible.
        After initialization, interact with vegetation only via corresponding tile instance.
        :param self_tile: Tile on which vegetation instance is spawned
        :param must_be_planted: do not use it, it is an internal parameter for correct initialization
        :param texture: string, name of a texture file. Default None - rendered with primitives if implemented.
        """

        if self._check_same_group_exist(self_tile):  # block growing of vegetation of the same group in a tile
            self.texture = None  # some of the attributes are attempted to be access by child class
            # and thus they must be initialized even on failure to make a new plant on a tile
            return
        self.tile = self_tile
        # Constructors can be temporary planting requests. Only the object
        # actually installed on the tile is allowed to write the shared slot.
        self._grid = None
        self._size, self._count, self._moisture = -1, 0, 0.0
        self.texture = texture

        if must_be_planted:
            self.plant(self.tile)

    @property
    def rng(self):
        return self.tile.world.rng

    @property
    def size(self):
        if self._grid is None:
            return self._size
        value = float(self._grid.size[self.tile.flat_index])
        # The original growth cap is the integer 1 in saved world snapshots.
        return 1 if value == 1 else value

    @size.setter
    def size(self, value):
        if self._grid is None:
            self._size = value
        else:
            self._grid.size[self.tile.flat_index] = value

    @property
    def count(self):
        if self._grid is None:
            return self._count
        return int(self._grid.count[self.tile.flat_index])

    @count.setter
    def count(self, value):
        if self._grid is None:
            self._count = value
        else:
            self._grid.count[self.tile.flat_index] = value

    @property
    def moisture_buffer_value(self):
        if self._grid is None:
            return self._moisture
        return float(self._grid.moisture[self.tile.flat_index])

    @moisture_buffer_value.setter
    def moisture_buffer_value(self, value):
        if self._grid is None:
            self._moisture = value
        else:
            self._grid.moisture[self.tile.flat_index] = value

    def _evolve(self) -> None:
        """
        Plant can evolve into another one if certain conditions are met.
        The function is called at the end of vegetation step function
        """
        pass

    def _check_same_group_exist(self, tile) -> bool:
        """
        Function checks if a vegetation of the same GROUP as self exists on a given tile
        :param tile: tile to verify
        :return: True if a plant of the same group already exists on a tile, otherwise returns False
        """
        for plant in tile.vegetation_dict.values():
            if plant.GROUP == self.GROUP and plant.TYPE != self.TYPE:
                return True
        return False

    def plant(self, tile, growing_power=-1.0) -> None:
        """
        Function to create a new plant on a tile
        :param tile: Tile to plant a plant
        :param growing_power:
        """
        plants = tile.vegetation_dict
        if type(self) is Grass and not plants and tile._plants.kind[tile.flat_index] == EMPTY:
            tile._plants.install_grass(tile, self.texture)
        target = plants.get(self.TYPE)
        if target is None:
            if self._check_same_group_exist(tile):
                return
            target = self.__class__(tile, texture=self.texture, must_be_planted=False)
            plants[self.TYPE] = target
            tile.refresh_vegetation()
        # Built-in targets already have a numeric slot. Avoid repeated property
        # lookups for each successful landing, including landings on full tiles.
        grid = target._grid
        rng = self.rng
        if grid is not None:
            i = tile.flat_index
            if grid.size[i] < 0:
                grid.size[i] = self.MIN_NEW_PLANT_SIZE + rng.random() * 0.5
        elif target.size < 0:
            target.size = self.MIN_NEW_PLANT_SIZE + rng.random() * 0.5
        # A full target still consumes the original population draw.
        if growing_power < 0:
            added = 1 + rng.randint(1, self.MAX_CNT)
        else:
            added = 1 + int(rng.random() * 0.1 * growing_power)
        if grid is not None:
            count = int(grid.count[i])
            if count != self.MAX_CNT:
                grid.count[i] = min(self.MAX_CNT, count + added)
        else:
            target.count = min(self.MAX_CNT, target.count + added)

    def _delete_plant(self):
        """
        Deletion of the plant instance from corresponding tile
        """
        if self.tile.vegetation_dict.get(self.TYPE) is self:
            del self.tile.vegetation_dict[self.TYPE]
            self.tile.refresh_vegetation()

    def clear_dead_plants(self):
        # removing plants with size less than minimal required for life
        if self.size < self.MIN_PLANT_SIZE:
            self.count -= self.rng.randint(1, 3)
            if self.count > 0:
                self.size = self.MIN_PLANT_SIZE
            else:
                self._delete_plant()

    def _compute_plant_growth(self):
        """
        Function to compute growth/decay of plant on a tile during simulation step.
        Can be redefined to obtain other plant growing behaviour.
        """

        depth = self.tile.world.water_relative_height[self.tile.in_map_position]
        self._grow(self.moisture_buffer_value, depth > 1e-4, self.rng.random)

    def _grow(self, moisture, flooded, draw):
        # Both scalar updates and batched growth use the same draw order.
        if flooded:
            self.size *= 1 - 0.05 - draw() * 0.2
        elif moisture < self.MIN_MOISTURE_REQUIRED or draw() < self.RANDOM_DECAY_PROBABILITY:
            self.size *= 1 - 0.01 - draw() * 0.05 - 0.01 * (1 - self.tile.nutrition)
        else:
            self.size *= 1 + 0.01 + draw() * 0.1 * self.tile.nutrition
        if self.size > 1:
            self.size = 1

    def prepare_step_vegetation(self, moisture=None):
        if moisture is None:
            # Individual updates and species with a custom search radius.
            water = self.tile.world.moisture_level_mat
            row, col = self.tile.in_map_position
            radius = self.MOISTURE_SEARCH_RADIUS
            offsets = np.arange(-radius, radius + 1)
            index = np.ix_((row + offsets) % water.shape[0], (col + offsets) % water.shape[1])
            moisture = np.sum(water[index])
        self.moisture_buffer_value = moisture
        self._compute_plant_growth()
        self.clear_dead_plants()

    def step_vegetation(self):
        growth_power = self.size * self.count
        tiles = self.tile.surround_tiles_dict["012"]
        probability = float(self.PLANTING_PROBABILITY_COEFF * growth_power / (self.MAX_CNT * len(tiles)))
        _scatter(self.rng.random, probability, tiles, self._land_seed)
        self._evolve()

    def _land_seed(self, tile):
        if tile.world.water_relative_height[tile.in_map_position] < 1e-5:
            self.plant(tile)


class Cactus(Vegetation):
    # TODO add effect of damaging anyone who try to eat it or to pass by

    MAX_LENGTH = 0.8
    MAX_CNT = 3
    MASS = 20
    TYPE = "cactus"
    GROUP = "grass"
    MAX_MOISTURE_REQUIRED: float = 1e-3  # cactus starts to die if there is too much moisture around
    PLANTING_PROBABILITY_COEFF = 0.025

    def __init__(self, self_tile, texture="cactus_t.png", **kwargs):
        super().__init__(self_tile,
                         texture=texture,  # texture="cow_t.png",
                         **kwargs,
                         )
        if not isinstance(self.texture, tuple):
            self.MAX_LENGTH = 2  # scaling size if texture exists

    def _has_neighbouring_cactus(self) -> bool:
        """
        :return: True if in a radius of one another cactus is presented
        """
        kind = self.TYPE
        for tile in self.tile.surround_tiles_dict["1"]:
            if kind in tile.vegetation_dict:
                return True
        return False

    def _grow(self, moisture, flooded, draw):
        if flooded:
            self.size *= 1 - 0.05 - draw() * 0.2
        elif moisture > self.MAX_MOISTURE_REQUIRED or draw() < self.RANDOM_DECAY_PROBABILITY:
            self.size *= 1 - 0.01 - draw() * 0.05
        elif self._has_neighbouring_cactus():
            # Check live neighbors only when they can affect the outcome.
            self.size *= 1 - 0.0005 - draw() * 0.0005
        else:
            self.size *= 1 + 0.001 + draw() * 0.005
        if self.size > 1:
            self.size = 1

    def plant(self, tile, growing_power=-1.0) -> None:
        """
        Cactus cannot be planted on anything but sand
        """
        if tile.highest_content_type != "sand" or self._has_neighbouring_cactus():
            return
        super().plant(tile, growing_power)


class Grass(Vegetation):
    __slots__ = ()
    MAX_LENGTH = 0.3
    MAX_CNT = 10
    MASS = 10
    TYPE = "grass"
    GROUP = "grass"
    EVOLUTION_MOISTURE = 1e-3
    EVOLUTION_CHANCE = 0.05

    def __init__(self, self_tile, texture=(0, 120, 0), **kwargs):
        super().__init__(self_tile,
                         texture=texture,  # texture="cow_t.png",
                         **kwargs
                         )

    def _evolve(self) -> None:
        """
        Grass can evolve into: cactus
        """

        if self.moisture_buffer_value < self.EVOLUTION_MOISTURE:
            self._evolve_dry()

    def _evolve_dry(self):
        if self.tile.highest_content_type == 'sand' and self.rng.random() < self.EVOLUTION_CHANCE:
            self._become_cactus()

    def _become_cactus(self):
        self._delete_plant()
        Cactus(self.tile)


@lru_cache(maxsize=4)
def _seed_destinations(shape):
    """Share only topology across workers' successive worlds of the same shape."""
    from simulation.grid import INNER, OUTER

    cells = np.arange(shape[0] * shape[1], dtype=np.int32).reshape(shape)
    positions = np.empty((cells.size, 25), dtype=np.int32)
    for j, (dy, dx) in enumerate(((0, 0),) + INNER + OUTER):
        positions[:, j] = np.roll(cells, (-dy, -dx), axis=(0, 1)).ravel()
    positions.flags.writeable = False
    return positions


@lru_cache(maxsize=4)
def _moisture_indices(shape, radius):
    """Only the wrapped positions are shared. Moisture changes every day."""
    cells = np.arange(shape[0] * shape[1], dtype=np.intp).reshape(shape)
    padded = np.pad(cells, radius, mode="wrap")
    width = 2 * radius + 1
    windows = np.lib.stride_tricks.sliding_window_view(padded, (width, width))
    indices = windows.reshape(cells.size, width * width)
    indices.flags.writeable = False
    return indices


class _GridSources(list):
    """Row-major survivors from a grid containing only standard plants."""


def prepare_growth(world, *, numeric=False, reuse=False):
    """Gather wrapped windows and retain surviving seed sources in row-major order."""
    grid = world.plants
    # The daily loop consumes its seed sources before the next growth scan.
    # Separate calls may retain the returned sources indefinitely.
    if reuse and world.active_indices is not None:
        if grid.growth_active is None:
            grid.growth_active = np.empty(world.vegetation_presence_map.size, dtype=np.intp)
        active = world.active_indices(world.vegetation_presence_map, grid.growth_active)
    else:
        active = np.flatnonzero(world.vegetation_presence_map)
    sources = []
    if not active.size:
        return sources
    radius = Vegetation.MOISTURE_SEARCH_RADIUS
    width = 2 * radius + 1
    moisture = world.moisture_level_mat
    batch_types = tuple(cls for cls in (Grass, Cactus) if cls.MOISTURE_SEARCH_RADIUS == radius)
    use_kernel = world.growth_kernel is not None and not grid.custom_tiles and len(batch_types) == 2
    indexed = (numeric and use_kernel and _scatter_indices is not None
               and world.seed_indices is not None)
    fused = use_kernel and radius == 2 and moisture.dtype == np.float64
    # Bound cached indices to 2 MiB per shape on 64-bit workers. Larger maps
    # use a padded view and gather only the current batch of occupied cells.
    if fused:
        lookup = None
    elif moisture.size * width * width <= 262144:
        lookup = _moisture_indices(moisture.shape, radius)
        water = moisture.ravel()
    else:
        lookup = None
        padded = np.pad(moisture, radius, mode="wrap")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (width, width))
    depth = world.water_relative_height.ravel()
    tiles = world.flat_tiles
    grass_type, cactus_type = Grass.TYPE, Cactus.TYPE
    if use_kernel:
        if not indexed:
            sources = _GridSources()
        draw = grid.handles[active[0]].rng.random
    else:
        draw = None
    # Each batch holds at most 800 KiB of 5x5 values and as many indices.
    for start in range(0, active.size, GROWTH_BATCH):
        indices = active[start:start + GROWTH_BATCH]
        if fused:
            samples = moisture
        elif lookup is not None:
            samples = np.sum(water[lookup[indices]], axis=1)
        else:
            rows, cols = np.divmod(indices, world.map_size[1])
            values = windows[rows, cols].reshape(indices.size, width * width)
            samples = np.sum(values, axis=1)
        if use_kernel:
            world.growth_kernel(grid, indices, samples, depth, world.map_size, draw)
            if not indexed:
                sources.extend(filter(None, map(grid.handles.__getitem__, indices.tolist())))
            continue
        flooded = (depth[indices] > 1e-4).tolist()
        for index, total, under_water in zip(indices.tolist(), samples.tolist(), flooded):
            plants = tiles[index].vegetation_dict
            # A single built-in plant needs no dictionary snapshot.
            plant = plants.get(grass_type)
            if plant is None:
                plant = plants.get(cactus_type)
            if len(plants) == 1 and type(plant) in batch_types:
                if draw is None:
                    draw = plant.rng.random
                plant.moisture_buffer_value = total
                plant._grow(total, under_water, draw)
                if plant.size < plant.MIN_PLANT_SIZE:
                    plant.clear_dead_plants()
                    if plant.count <= 0:
                        continue
                sources.append(plant)
                continue
            # Clearing dead plants can change this dictionary during growth.
            for plant in tuple(plants.values()):
                if plant.TYPE in plants:
                    plant.prepare_step_vegetation(total if plant.MOISTURE_SEARCH_RADIUS == radius else None)
                    if plants.get(plant.TYPE) is plant:
                        sources.append(plant)
    return world.seed_indices(active, grid.kind) if indexed else sources


_standard_step = Vegetation.step_vegetation
_grass_evolve = Grass._evolve
_grass_evolve_dry = Grass._evolve_dry
_grass_land = Grass._land_seed
_grass_plant = Grass.plant
_cactus_evolve = Cactus._evolve
_slot = attrgetter("tile.flat_index")


def _land_at(plant, offset):
    plant._land_seed(plant.tile.surround_tiles_dict["012"][offset])


def _install_at(plant, offset):
    """The native loop has checked depth and occupancy and will draw size and count."""
    tile = plant.tile.surround_tiles_dict["012"][offset]
    tile._plants.install_grass(tile, plant.texture)


def _seed_parameters(plant):
    """Fetch live values just before sampling. Subclasses own their rules."""
    if type(plant) is not Grass and type(plant) is not Cactus:
        plant.step_vegetation()
        return None
    return (plant.PLANTING_PROBABILITY_COEFF, plant.size, plant.count, plant.MAX_CNT,
            plant.tile.surround_tiles_dict["012"], plant._land_seed, plant._evolve)


def spread_seeds(world, sources=None):
    """Only tiles populated at the start of this phase can spread today."""
    if sources is not None:
        indexed = isinstance(sources, np.ndarray)
        if indexed and not sources.size:
            return
        standard = (Grass.step_vegetation is _standard_step and Cactus.step_vegetation is _standard_step
                    and Grass._evolve is _grass_evolve and Cactus._evolve is _cactus_evolve)
        if indexed and not (standard and Grass._evolve_dry is _grass_evolve_dry):
            sources = _GridSources(map(world.plants.handles.__getitem__, sources.tolist()))
            indexed = False
        if standard and (indexed or (isinstance(sources, _GridSources) and sources and _scatter_grid is not None)):
            grid = world.plants
            first = grid.handles[sources[0]] if indexed else sources[0]
            rules = (len(first.tile.surround_tiles_dict["012"]),
                     (Grass.PLANTING_PROBABILITY_COEFF, Grass.MAX_CNT),
                     (Cactus.PLANTING_PROBABILITY_COEFF, Cactus.MAX_CNT), Grass.EVOLUTION_MOISTURE)
            if indexed:
                draw = first.rng.random
                depth = world.water_relative_height
                # Bound the topology cache to 6.25 MiB per shape. Callbacks
                # retain full control for custom planting rules and RNGs.
                if (_scatter_cached is not None and len(grid.handles) <= 65536
                        and Grass._land_seed is _grass_land and Grass.plant is _grass_plant
                        and type(Grass.MAX_CNT) is int and 0 < Grass.MAX_CNT <= 0x7fffffff
                        and depth.dtype == np.float64 and depth.flags.c_contiguous
                        and has_native_stream(world.rng, draw)):
                    _scatter_cached(sources, draw, grid.handles, GRASS, _land_at, Grass._become_cactus,
                                    rules, grid.size, grid.count, grid.moisture, grid.kind, grid.sand,
                                    (_seed_destinations(tuple(world.map_size)), depth, Grass.EVOLUTION_CHANCE),
                                    (_install_at, EMPTY, Grass.MIN_NEW_PLANT_SIZE))
                    return
                _scatter_indices(sources, draw, grid.handles, GRASS, _land_at, Grass._evolve_dry,
                                 rules, grid.size, grid.count, grid.moisture, grid.kind, grid.sand)
                return
            _scatter_grid(sources, sources[0].rng.random, _slot, Grass, _land_at, Grass._evolve_dry,
                          rules, grid.size, grid.count, grid.moisture)
            return
        if (_scatter_many is not None and isinstance(sources, list) and sources
                and type(sources[0]) in (Grass, Cactus) and Grass.step_vegetation is _standard_step
                and Cactus.step_vegetation is _standard_step):
            _scatter_many(sources, sources[0].rng.random, _seed_parameters)
            return
        for plant in sources:
            plant.step_vegetation()
        return
    # Standalone spread or an item changed the plant population after growth.
    for index in np.flatnonzero(world.vegetation_presence_map).tolist():
        plants = world.flat_tiles[index].vegetation_dict
        for plant in tuple(plants.values()):
            plant.step_vegetation()
