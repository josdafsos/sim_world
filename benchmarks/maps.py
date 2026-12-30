"""Frozen, creature-free maps. Only the explicit export command generates fixtures."""

import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from terrain import Terrain
from vegetation import Cactus, Grass
from .paths import new_result


SIZES = (100, 50, 30)
MAPS = Path(__file__).with_name("maps")
PLANTS = {plant.TYPE: plant for plant in (Grass, Cactus)}


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def tiles(world):
    """Capture tile state in row-major order, preserving soil and plant order."""
    return [
        [tile.height_level, tile.content_dict, tile.water.source_intensity,
         tile.water.moisture_level, tile.water.relative_height,
         [[p.TYPE, p.count, p.size, p.moisture_buffer_value] for p in tile.vegetation_dict.values()]]
        for row in world.terrain_map for tile in row
    ]


def export_maps(directory):
    """Write a new fixture set. Refuse to replace an existing directory."""
    directory.mkdir(parents=True)
    manifest = {}
    for size in SIZES:
        seed = 1200 + size
        world = Terrain((size, size), generation_method="consistent_random", seed=seed,
                        enable_visualization=False, reset_on_dead_world=False)
        # Allow water to spread and plants to mature before freezing the map.
        world.multiple_steps(80)
        cells = random.Random(seed).sample(range(size * size), 10)
        data = encode({
            "version": 1, "size": size, "day": world.total_steps,
            "run_seed": 1000 + size, "cows_per_stack": 5,
            "starts": [divmod(cell, size) for cell in cells],
            "tiles": tiles(world),
        })
        stats = {
            "sources": int(np.count_nonzero(world.water_source_mat)),
            "wet_tiles": int(np.count_nonzero(world.moisture_level_mat)),
            "flooded_tiles": int(np.count_nonzero(world.water_relative_height)),
            "vegetated_tiles": int(np.count_nonzero(world.vegetation_presence_map)),
        }
        if not all(stats.values()):
            raise ValueError(f"Missing water or vegetation on the {size} map")
        manifest[str(size)] = {"sha256": hashlib.sha256(data).hexdigest(), **stats}
        (directory / f"{size}.json.gz").write_bytes(gzip.compress(data, mtime=0))
        print(size, stats, flush=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def read_map(size, directory=MAPS):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    data = gzip.decompress((directory / f"{size}.json.gz").read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest[str(size)]["sha256"]:
        raise ValueError(f"Benchmark map {size} has changed. Restore the original fixture.")
    snapshot = json.loads(data)
    if snapshot["version"] != 1 or snapshot["size"] != size or len(snapshot["tiles"]) != size * size:
        raise ValueError(f"Unsupported benchmark map {size}")
    return snapshot, digest


def restore_world(snapshot):
    """Use Terrain to build neighbor caches, then replace all generated map state."""
    size = snapshot["size"]
    world = Terrain((size, size), enable_visualization=False, reset_on_dead_world=False,
                    seed=snapshot["run_seed"])
    world.total_steps = snapshot["day"]
    world.vegetation_presence_map.fill(0)
    for i, record in enumerate(snapshot["tiles"]):
        pos = divmod(i, size)
        tile = world.get_tile_by_index(pos)
        height, soil, source, moisture, depth, plants = record
        tile.height_level = world.height_mat[pos] = height
        tile.content_dict = soil.copy()
        tile._update_nutrition()
        tile._set_tile_texture_by_soil()
        tile.water.update_absorbtion_coeff()
        tile.modifiers = [["water source", source]] if source else []
        world.water_source_mat[pos] = source
        world.moisture_level_mat[pos] = moisture
        world.water_relative_height[pos] = depth
        tile.vegetation_dict.clear()
        for kind, count, plant_size, buffer in plants:
            plant = PLANTS[kind](tile, must_be_planted=False)
            plant.count, plant.size, plant.moisture_buffer_value = count, plant_size, buffer
            tile.vegetation_dict[kind] = plant
        tile.refresh_vegetation()
    return world


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=new_result, help="New fixture directory (default parent: benchmarks/results/)")
    export_maps(parser.parse_args().directory)
