"""Versioned JSON-compatible frames. No references to live model objects."""

from tile_items import DeadBody


VERSION = 1


def _tile_state(tile):
    body = tile.all_items_dict.get(DeadBody.TYPE)
    stack = tile.occupant
    return {
        "height": float(tile.height_level),
        "soil": tile.highest_content_type,
        "texture": tile.texture,
        "moisture": float(tile.water.moisture_level),
        "depth": float(tile.water.relative_height),
        "source": float(tile.water.source_intensity),
        "bodies": body.dead_cnt if body else 0,
        "body_species": body.species if body else None,
        "plants": [
            {"type": plant.TYPE, "count": plant.count, "size": float(plant.size),
             "length": plant.MAX_LENGTH, "texture": plant.texture}
            for plant in tile.vegetation_dict.values()
        ],
        "occupant": None if stack is None else {
            "type": stack.TYPE, "count": stack.species_cnt, "texture": stack.texture,
            "health": float(stack.current_hp / stack.MAX_HP),
            "food": float(stack.current_food / stack.MAX_FOOD_SUPPLY),
        },
    }


def capture(world, bounds=None):
    """Read a whole frame or a half-open (row, column, end_row, end_column) region."""
    rows, cols = world.map_size
    top, left, bottom, right = bounds if bounds is not None else (0, 0, rows, cols)
    if not (0 <= top <= bottom <= rows and 0 <= left <= right <= cols):
        raise ValueError("Frame bounds lie outside the world")
    return {
        "version": VERSION,
        "size": [rows, cols],
        "day": world.total_steps,
        "hour": world.current_time_hours,
        "origin": [top, left],
        "tiles": [[_tile_state(tile) for tile in row[left:right]]
                  for row in world.terrain_map[top:bottom]],
    }
