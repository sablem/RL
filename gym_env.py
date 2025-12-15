"""
Gymnasium wrapper for the GridWorld environment.

Requires `gymnasium` to be installed to run `run_gym_demo.py`.
"""
from typing import Optional, Tuple

import numpy as np

import grid_env as ge

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    gym = None
    spaces = None


class GymGridEnv(gym.Env if gym is not None else object):
    metadata = {"render_modes": ["human"]}

    def __init__(self, height=5, width=5, start=(0,0), goal=(4,4), obstacles=None):
        self.env = ge.GridWorld(height=height, width=width, start=start, goal=goal, obstacles=obstacles)
        self.observation_space = spaces.Discrete(self.env.n_states) if spaces is not None else None
        self.action_space = spaces.Discrete(4) if spaces is not None else None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            np.random.seed(seed)
        obs = self.env.reset()
        return obs, {}

    def step(self, action: int):
        obs, reward, done, info = self.env.step(action)
        # gymnasium signature: obs, reward, terminated, truncated, info
        terminated = done
        truncated = False
        return obs, reward, terminated, truncated, info

    def render(self):
        self.env.render()

    def close(self):
        pass


if __name__ == '__main__':
    if gym is None:
        print("gymnasium not installed. Install with: pip install gymnasium")
    else:
        env = GymGridEnv(height=5, width=5, start=(0,0), goal=(4,4), obstacles=[(1,1),(2,2)])
        obs, _ = env.reset()
        done = False
        while not done:
            a = env.action_space.sample()
            obs, rew, term, trunc, info = env.step(a)
            env.render()
            done = term or trunc
