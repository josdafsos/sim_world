"""Numeric movement rules shared by actions and observation builders."""


def walk_swim_cost(height, depth, moisture, source, target, wet_threshold):
    cost = 2.0
    for cell in (source, target):
        if depth[cell] > 1e-5:
            cost += 2.0
        elif moisture[cell] > wet_threshold:
            cost += 1.0
    return cost - 0.5 if height[source] > height[target] else cost + 1.0
