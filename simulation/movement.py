"""Numeric movement rules shared by actions and observation builders."""

MIN_WALK_SWIM_COST = 1.5  # Dry downhill, before the two nonnegative terrain penalties.


def terrain_penalty(depth, moisture, cell, wet_threshold):
    if depth[cell] > 1e-5:
        return 2
    return 1 if moisture[cell] > wet_threshold else 0


def slope_cost(origin, destination):
    return MIN_WALK_SWIM_COST if origin > destination else 3.0


def walk_swim_cost(height, depth, moisture, source, target, wet_threshold):
    return (slope_cost(height[source], height[target])
            + terrain_penalty(depth, moisture, source, wet_threshold)
            + terrain_penalty(depth, moisture, target, wet_threshold))
