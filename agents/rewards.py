"""Reward windows shared by interactive training and the NEAT coordinator."""

import csv
from collections import deque
from pathlib import Path


DEFAULT_REWARD_WINDOW = 1000
HEADER = ("steps", "average_reward")


def read_rewards(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = csv.reader(file)
        if next(rows, None) != list(HEADER):
            raise ValueError(f"Expected {','.join(HEADER)} in {path}")
        for steps, reward in rows:
            yield int(steps), float(reward)


class RewardLog:
    """One writer per CSV. Only a complete, non-overlapping window emits a row."""

    def __init__(self, path, window=DEFAULT_REWARD_WINDOW, *, steps=0, state=None):
        if not isinstance(window, int) or window < 1:
            raise ValueError("reward_window must be a positive integer")
        self.path = Path(path)
        self.window = window
        self.steps = steps
        self.count = 0
        self.total = 0.0
        if state:
            self.steps = state["steps"]
            if window == state["window"]:
                self.count = state["count"]
                self.total = state["total"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size:
            # A DQN can log more often than it saves its weights.
            rows = deque(read_rewards(self.path), maxlen=1)
            last = rows[0][0] if rows else 0
            if last > self.steps:
                self.steps, self.count, self.total = last, 0, 0.0
        else:
            with self.path.open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(HEADER)

    def state(self):
        return dict(steps=self.steps, window=self.window, count=self.count, total=self.total)

    def add(self, reward):
        self.total += float(reward)
        self.count += 1
        self.steps += 1
        if self.count == self.window:
            self._write([self._finish_window()])

    def extend(self, rewards):
        """Merge a worker's ordered reward array with at most one file open."""
        rows = []
        offset = 0
        while offset < len(rewards):
            size = min(self.window - self.count, len(rewards) - offset)
            self.total += sum(rewards[offset:offset + size])
            self.steps += size
            self.count += size
            offset += size
            if self.count == self.window:
                rows.append(self._finish_window())
        if rows:
            self._write(rows)

    def _finish_window(self):
        row = self.steps, self.total / self.window
        self.count = 0
        self.total = 0.0
        return row

    def _write(self, rows):
        with self.path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows(rows)
