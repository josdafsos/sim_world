"""Exercise the Pygame controls with a simulated clock."""

from unittest import TestCase
from unittest.mock import Mock, patch

import pygame

import main
from viewers.playback import PlaybackControls


class PlaybackTests(TestCase):
    def setUp(self):
        pygame.font.init()
        self.screen = pygame.Surface((600, 600))
        self.controls = PlaybackControls(self.screen)

    def click(self, index, button=1):
        return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button,
                                  pos=self.controls.buttons[index].center)

    def test_select_each_speed_and_check_deadlines(self):
        controls = self.controls
        self.assertEqual(controls.selected, 4)
        self.assertTrue(controls.should_step(0, True))
        for index, interval in enumerate((2000, 1500, 1000, 500)):
            with self.subTest(interval=interval):
                controls.handle_event(self.click(index))
                self.assertEqual(controls.selected, index)
                self.assertFalse(controls.should_step(0, True))
                self.assertFalse(controls.should_step(interval - 1, True))
                self.assertTrue(controls.should_step(interval, True))
                self.assertFalse(controls.should_step(2 * interval - 1, True))
                self.assertTrue(controls.should_step(2 * interval, True))
        controls.handle_event(self.click(4))
        self.assertTrue(controls.should_step(1000, True))
        self.assertTrue(controls.should_step(1000, True))
        self.assertFalse(controls.should_step(1000, False))

    def test_pause_resume_and_speed_change_do_not_replay_missed_ticks(self):
        controls = self.controls
        controls.handle_event(self.click(0))
        self.assertFalse(controls.should_step(0, True))
        controls.handle_event(self.click(3))
        self.assertFalse(controls.should_step(300, True))
        self.assertTrue(controls.should_step(800, True))
        self.assertFalse(controls.should_step(900, False))
        self.assertFalse(controls.should_step(9000, True))
        self.assertTrue(controls.should_step(9500, True))
        self.assertTrue(controls.should_step(17500, True))
        self.assertFalse(controls.should_step(17501, True))

    def test_selection_highlights_the_clicked_button_and_ignores_other_clicks(self):
        controls = self.controls
        self.assertEqual(controls.bounds.topright, (592, 8))
        controls.draw(self.screen)
        point = controls.buttons[1].move(6, 6).topleft
        before = self.screen.get_at(point)
        controls.handle_event(self.click(1))
        controls.handle_event(self.click(2, button=3))
        controls.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, 5)))
        controls.draw(self.screen)
        self.assertEqual(controls.selected, 1)
        self.assertNotEqual(before, self.screen.get_at(point))

    def test_toggle_reflects_playback_state_and_ignores_right_clicks(self):
        controls = self.controls
        toggle = controls.toggle_button
        self.assertLess(toggle.right, controls.buttons[0].left)
        self.assertFalse(controls.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=toggle.center)))
        icons = []
        for playing in (False, True, False):
            self.screen.fill("black")
            controls.draw(self.screen, playing=playing)
            icons.append(pygame.image.tostring(self.screen.subsurface(toggle), "RGB"))
        self.assertNotEqual(icons[0], icons[1])
        self.assertEqual(icons[0], icons[2])

    def run_events(self, schedule):
        world = Mock(screen=self.screen, autoplay=False, enable_visualization=True)
        frames = iter(schedule)
        now = 0
        steps = []
        world.step.side_effect = lambda: steps.append(now)

        def poll():
            nonlocal now
            now, events = next(frames, (now, [pygame.event.Event(pygame.QUIT)]))
            return events

        with (patch("pygame.event.get", side_effect=poll), patch("builtins.print"),
              patch("pygame.time.get_ticks", side_effect=lambda: now),
              patch("pygame.time.Clock"), patch("pygame.display.flip")):
            main.run(world)
        return steps

    def test_mouse_only_play_pause_and_resume_preserves_speed(self):
        toggle = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=self.controls.toggle_button.center)
        steps = self.run_events([
            (0, [self.click(3), toggle]), (500, []), (1000, [toggle]),
            (4000, []), (5000, [toggle]), (5499, []), (5500, []),
            (5600, [self.click(4)]), (5601, []), (5602, [toggle]),
        ])
        self.assertEqual(steps, [500, 5500, 5600, 5601])

    def test_keyboard_play_and_mouse_pause_share_state(self):
        play = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p)
        pause = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=self.controls.toggle_button.center)
        steps = self.run_events([(0, [self.click(2), play]), (999, []), (1000, []),
                                 (1001, [self.click(4)]), (1002, [pause]), (1003, [])])
        self.assertEqual(steps, [1000, 1001])
