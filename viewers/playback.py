"""Mouse controls and step scheduling for the interactive Pygame viewer."""

import pygame


SPEEDS = (
    ("Slowest", 2000),
    ("Slow medium", 1500),
    ("Medium", 1000),
    ("Fast", 500),
    ("Fastest", 0),
)


class PlaybackControls:
    def __init__(self, screen):
        self.selected = len(SPEEDS) - 1
        self.hovered = None
        self._next_step = None
        self._panel = None
        # Four chevron buttons and a compact infinity button.
        widths = (28, 29, 36, 43, 34)
        toggle_width, gap = 28, 6
        width = toggle_width + gap + sum(widths) + 8
        # Leave space for the day indicator on narrow screens.
        top = 8 if screen.get_width() >= width + 140 else 46
        self.bounds = pygame.Rect(screen.get_width() - width - 8, top, width, 32)
        self.toggle_button = pygame.Rect(self.bounds.left + 4, top + 4, toggle_width, 24)
        self.buttons = []
        left = self.toggle_button.right + gap
        for width in widths:
            self.buttons.append(pygame.Rect(left, top + 4, width, self.bounds.height - 8))
            left += width

    def handle_event(self, event) -> bool:
        """Return True when the viewer should toggle its autoplay state."""
        if event.type == pygame.WINDOWLEAVE:
            self.hovered = None
            self._panel = None
            return False
        click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
        if not click and event.type != pygame.MOUSEMOTION:
            return False
        hit = next((rect for rect in (self.toggle_button, *self.buttons) if rect.collidepoint(event.pos)), None)
        if hit != self.hovered:
            self.hovered = hit
            self._panel = None
        if not click or hit is None:
            return False
        if hit is self.toggle_button:
            self._next_step = None
            return True
        if hit != self.buttons[self.selected]:
            self.selected = self.buttons.index(hit)
            self._next_step = None
            self._panel = None
        return False

    def should_step(self, now_ms, playing):
        """Pace simulation steps independently of rendering and input polling."""
        if not playing:
            self._next_step = None
            return False
        interval = SPEEDS[self.selected][1]
        if not interval:
            return True
        if self._next_step is None:
            self._next_step = now_ms + interval
        if now_ms < self._next_step:
            return False
        # Preserve the cadence across small frame delays, skip missed ticks after stalls.
        self._next_step += interval
        if self._next_step <= now_ms:
            self._next_step = now_ms + interval
        return True

    def draw(self, screen, *, playing=False):
        if self._panel is None or self._panel_playing != playing:
            panel = pygame.Surface(self.bounds.size, pygame.SRCALPHA)
            pygame.draw.rect(panel, (12, 21, 37, 235), panel.get_rect(), border_radius=10)
            toggle = self.toggle_button.move(-self.bounds.x, -self.bounds.y)
            if self.hovered is self.toggle_button:
                pygame.draw.rect(panel, (48, 65, 87), toggle, border_radius=7)
            x, y = toggle.center
            white = (247, 250, 255)
            if playing:
                for dx in (-5, 2):
                    pygame.draw.rect(panel, white, (x + dx, y - 6, 3, 12), border_radius=1)
            else:
                pygame.draw.polygon(panel, white, [(x - 4, y - 6), (x + 6, y), (x - 4, y + 6)])
            pygame.draw.line(panel, (79, 94, 115), (toggle.right + 3, y - 8), (toggle.right + 3, y + 8))
            for i, button in enumerate(self.buttons):
                rect = button.move(-self.bounds.x, -self.bounds.y)
                active = i == self.selected
                if active or button is self.hovered:
                    fill = (116, 231, 198) if active else (48, 65, 87)
                    pygame.draw.rect(panel, fill, rect, border_radius=7)
                ink = (9, 39, 43) if active else white
                if SPEEDS[i][1] == 0:
                    # Draw the two loops directly so the icon works with any font.
                    x, y = rect.center
                    for side in (-1, 1):
                        points = [(x + side * dx, y + dy) for dx, dy in
                                  ((0, 0), (4, -4), (7, -4), (9, -2), (9, 2), (7, 4), (4, 4))]
                        pygame.draw.lines(panel, ink, True, points, 2)
                    continue
                x = rect.centerx - (7 * i + 6) // 2
                y = rect.centery
                for _ in range(i + 1):
                    pygame.draw.lines(panel, ink, False, [(x, y - 5), (x + 5, y), (x, y + 5)], 2)
                    x += 7
            self._panel = panel
            self._panel_playing = playing
        screen.blit(self._panel, self.bounds)
