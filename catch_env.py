import numpy as np
import gymnasium as gym
from gymnasium import spaces


class CitrusCatchEnv(gym.Env):
    """Move a basket left/right to catch good oranges and dodge rotten ones."""

    def __init__(self, width=9, max_drops=30, seed=None):
        super().__init__()
        self.W, self.H, self.max_drops = width, 10, max_drops
        self.action_space = spaces.Discrete(3)  # 0 left, 1 stay, 2 right
        self.observation_space = spaces.Box(0.0, 1.0, shape=(4,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def _new_drop(self):
        self.fx = int(self.rng.integers(0, self.W))
        self.fy = 0
        self.good = bool(self.rng.random() < 0.7)

    def _obs(self):
        return np.array(
            [self.px / (self.W - 1), self.fx / (self.W - 1), self.fy / (self.H - 1), float(self.good)],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.px = self.W // 2
        self.drops = 0
        self._new_drop()
        return self._obs(), {}

    def step(self, action):
        self.px = int(np.clip(self.px + (int(action) - 1), 0, self.W - 1))
        self.fy += 1
        reward = 0.0
        if self.fy >= self.H - 1:
            caught = self.fx == self.px
            if self.good:
                reward = 1.0 if caught else -0.5
            else:
                reward = -1.0 if caught else 0.0
            self.drops += 1
            self._new_drop()
        terminated = self.drops >= self.max_drops
        return self._obs(), reward, terminated, False, {}