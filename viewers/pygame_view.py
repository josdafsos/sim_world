"""A local Pygame camera that can also display decoded remote frames."""

import math
import random
from functools import lru_cache

import pygame

from graphics import graphics
from simulation.snapshot import VERSION, capture


# Sunlight multiplier and ambient light at the left and right edges.
_LIGHTING = (
    ("Morning",   (255, 242, 211), (38, 23, 9), (6, 8, 13)),
    ("Afternoon", (255, 255, 255), (0, 0, 0),   (0, 0, 0)),
    ("Evening",   (222, 164, 151), (13, 6, 25), (49, 16, 5)),
    ("Night",     (102, 127, 175), (4, 9, 25),  (8, 15, 33)),
)


def day_phase(hour):
    # Hour 24 lasts until the daily environment update resets the clock.
    return min(int(hour // 6), 3)


@lru_cache(maxsize=256)
def _sprite(name, width, height):
    image = graphics.get_texture(name)
    if isinstance(image, tuple):
        return image
    return pygame.transform.scale(image, (width, height))


@lru_cache(maxsize=256)
def _scatter(seed):
    # Cosmetic offsets are stable across frames, zoom levels and processes.
    rng = random.Random(seed)
    return tuple((rng.random(), rng.random(), rng.random()) for _ in range(24))


class PygameView:
    def __init__(self, screen, size):
        if not pygame.font.get_init():
            pygame.font.init()
        self.screen = screen
        self.size = tuple(size)
        self.x = self.y = 0.0
        self.width = 20.0
        self.fonts = (pygame.font.Font(None, 30), pygame.font.Font(None, 48))
        self.clock_font = pygame.font.Font(None, 21)
        self._clock_key = None
        self._light = None
        self._gradient = None

    def fit(self):
        rows, cols = self.size
        self.x = self.y = 0.0
        self.width = 0.98 * min(self.screen.get_width() / cols, self.screen.get_height() / rows)

    def move(self, direction):
        step = 0.5 * self.width
        if direction == "left":
            self.x += step
        elif direction == "right":
            self.x -= step
        elif direction == "up":
            self.y += step
        elif direction == "down":
            self.y -= step
        elif direction == "zoom in":
            self.width = min(1024, self.width * 1.05)
        elif direction == "zoom out":
            self.width = max(0.5, self.width * 0.95)
        elif direction != "update":
            raise ValueError(f"Unknown camera direction {direction}")

    def bounds(self):
        rows, cols = self.size
        # Include the partially visible strip displaced by terrain height.
        top = min(rows, max(0, math.floor(-self.y / self.width)))
        left = min(cols, max(0, math.floor(-self.x / self.width)))
        bottom = math.ceil((self.screen.get_height() - self.y) / self.width) + 2
        right = math.ceil((self.screen.get_width() - self.x) / self.width) + 1
        return top, left, min(rows, max(top, bottom)), min(cols, max(left, right))

    def draw_world(self, world):
        self.draw(capture(world, self.bounds()), autoplay=getattr(world, "autoplay", False))

    def draw(self, frame, *, autoplay=False):
        if frame["version"] != VERSION or tuple(frame["size"]) != self.size:
            raise ValueError("Incompatible world frame")
        row0, col0 = frame["origin"]
        top, left, bottom, right = self.bounds()
        detailed = (bottom - top) * (right - left) < 3000
        stacks = []
        w = self.width
        for row, tiles in enumerate(frame["tiles"], row0):
            if not top <= row < bottom:
                continue
            for col, tile in enumerate(tiles, col0):
                if not left <= col < right:
                    continue
                x = self.x + (col - 0.65 * tile["height"]) * w
                y = self.y + (row - 0.375 * tile["height"]) * w
                seed = (row * 73 + col * 37) % 256
                self._tile(tile, x, y, seed, frame["day"], detailed)
                if tile["occupant"]:
                    stacks.append((tile["occupant"], x, y))
        for stack, x, y in stacks:
            self._stack(stack, x, y)
        phase = day_phase(frame["hour"])
        self._light_scene(phase, autoplay)
        for stack, x, y in stacks:
            self._stack_status(stack, x, y)
        self._draw_clock(frame["day"] + 1, phase)

    def _light_scene(self, phase, autoplay):
        target = _LIGHTING[phase][1:]
        # Fast autoplay can cross several days between frames. Ease the tint
        # to avoid flashing, while paused and remote frames render exactly.
        if autoplay and self._light is not None and self._light != target:
            target = tuple(
                tuple(b + int(0.8 * (a - b)) for a, b in zip(old, new))
                for old, new in zip(self._light, target)
            )
        size = self.screen.get_size()
        if self._gradient is None or self._gradient.get_size() != size:
            self._gradient = pygame.Surface(size)
            self._light = None
        if self._light != target:
            self._light = target
            strip = pygame.Surface((2, 1))
            strip.set_at((0, 0), target[1])
            strip.set_at((1, 0), target[2])
            pygame.transform.smoothscale(strip, size, self._gradient)
        if target != _LIGHTING[1][1:]:
            self.screen.fill(target[0], special_flags=pygame.BLEND_RGB_MULT)
            self.screen.blit(self._gradient, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def _draw_clock(self, day, phase):
        if self._clock_key != (day, phase):
            self._clock_key = day, phase
            text = self.clock_font.render(f"Day {day}   {_LIGHTING[phase][0]}", True, (249, 250, 255))
            panel = pygame.Surface((text.get_width() + 46, 32), pygame.SRCALPHA)
            pygame.draw.rect(panel, (12, 21, 37, 220), panel.get_rect(), border_radius=9)
            panel.blit(text, (35, 17 - text.get_height() // 2))
            color = ((255, 202, 111), (255, 226, 96), (255, 144, 99), (184, 216, 255))[phase]
            if phase == 3:
                pygame.draw.circle(panel, color, (17, 16), 8)
                pygame.draw.circle(panel, (12, 21, 37, 220), (21, 13), 7)
                pygame.draw.circle(panel, color, (24, 10), 1)
            elif phase == 1:
                pygame.draw.circle(panel, color, (17, 16), 5)
                for i in range(8):
                    ray = pygame.Vector2(1, 0).rotate(i * 45)
                    pygame.draw.line(panel, color, (17, 16) + ray * 7, (17, 16) + ray * 10, 2)
            else:
                pygame.draw.circle(panel, color, (17, 18), 7, draw_top_left=True, draw_top_right=True)
                pygame.draw.line(panel, color, (7, 19), (27, 19), 2)
                pygame.draw.line(panel, color, (12, 23), (22, 23))
            self._clock = panel
        if self.screen.get_width() >= self._clock.get_width() + 16:
            self.screen.blit(self._clock, (self.screen.get_width() - self._clock.get_width() - 8, 8))

    def _tile(self, tile, x, y, seed, day, detailed):
        w = self.width
        pygame.draw.rect(self.screen, tile["texture"], (x, y, math.ceil(w), math.ceil(w)))
        if tile["depth"] > 0.0001:
            depth = tile["depth"] * w
            pygame.draw.rect(self.screen, (40, 40, 255),
                             (x - 0.65 * depth, y - 0.375 * depth, math.ceil(w), math.ceil(w)))
        elif detailed:
            if tile["source"] > 1e-4:
                pygame.draw.circle(self.screen, (0, 0, 200), (x + w / 2, y + w / 2),
                                   w * 10 * tile["source"])
            if tile["moisture"] > 0.0001:
                count = int(tile["moisture"] * 25) + 3
                for dx, dy, _ in _scatter((seed + day) % 256)[:count]:
                    pygame.draw.line(self.screen, (0, 0, 255), (x + dx*w, y + dy*w),
                                     (x + min(dx + 0.2 + count * 0.02, 1)*w, y + dy*w),
                                     1 + count // 5)
        if tile["bodies"]:
            pygame.draw.rect(self.screen, (30, 30, 30), (x, y, w / 2, w / 2))
        for plant in tile["plants"]:
            cactus = plant["type"] == "cactus"
            for dx, dy, scale in _scatter(seed)[:plant["count"]]:
                px = x + w * (0.3 * dx if cactus else dx)
                py = y + w * (0.5 + 0.3 * dy if cactus else 0.05 + 0.9 * dy)
                h = max(1, int(w * plant["length"] * plant["size"] * (0.3 + scale * 0.7)))
                image = plant["texture"]
                if isinstance(image, str):
                    image = _sprite(image, max(1, h // 2) if cactus else h, h)
                if isinstance(image, pygame.Surface):
                    self.screen.blit(image, (px, py - h))
                else:
                    pygame.draw.line(self.screen, image, (px, py), (px, py - h), 3)

    def _stack(self, stack, x, y):
        w = self.width
        texture = stack["texture"]
        if isinstance(texture, str):
            side = max(1, int(w))
            texture = _sprite(texture, side, side)
        if isinstance(texture, pygame.Surface):
            self.screen.blit(texture, (x - 0.1*w, y - 0.1*w))
        else:
            pygame.draw.rect(self.screen, texture, (x + 0.05*w, y + 0.05*w, w, 1.8*w))

    def _stack_status(self, stack, x, y):
        w = self.width
        if stack["health"] < 1:
            start = (x + 0.05*w, y + 0.8*w)
            pygame.draw.line(self.screen, (0, 0, 0), start, (x + 0.65*w, start[1]), 6)
            pygame.draw.line(self.screen, (255, 0, 0), start,
                             (start[0] + max(0, stack["health"]) * 0.6*w, start[1]), 4)
        label = self.fonts[w >= 30].render(str(stack["count"]), True, (255, 255, 255))
        self.screen.blit(label, (x + 0.6*w, y + 0.45*w))
