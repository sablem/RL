import math
import random
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt


class GridWorld:
    """Simple deterministic GridWorld with obstacles, agent, and a goal.

    State representation: flattened index (r * width + c).
    Actions: 0=up,1=right,2=down,3=left
    """

    ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self, height: int = 5, width: int = 5,
                 start: Tuple[int,int]=(0,0),
                 goal: Tuple[int,int]=(4,4),
                 obstacles: Optional[List[Tuple[int,int]]]=None,
                 step_reward: float = -1.0,
                 goal_reward: float = 10.0,
                 max_steps: int = 200):
        self.h = height
        self.w = width
        self.start = start
        self.goal = goal
        self.obstacles = set(obstacles or [])
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.max_steps = max_steps

        self.n_states = self.h * self.w

        self.reset()

    def state_to_idx(self, s: Tuple[int,int]) -> int:
        r,c = s
        return r * self.w + c

    def idx_to_state(self, idx: int) -> Tuple[int,int]:
        return divmod(idx, self.w)

    def in_bounds(self, s: Tuple[int,int]) -> bool:
        r,c = s
        return 0 <= r < self.h and 0 <= c < self.w

    def is_obstacle(self, s: Tuple[int,int]) -> bool:
        return s in self.obstacles

    def is_goal(self, s: Tuple[int,int]) -> bool:
        return s == self.goal

    def reset(self, start: Optional[Tuple[int,int]] = None, goal: Optional[Tuple[int,int]] = None):
        if start is not None:
            self.start = start
        if goal is not None:
            self.goal = goal
        self.agent_pos = self.start
        self.steps = 0
        return self.state_to_idx(self.agent_pos)

    def step_from_state(self, state_idx: int, action: int):
        s = self.idx_to_state(state_idx)
        dr,dc = GridWorld.ACTIONS[action]
        ns = (s[0] + dr, s[1] + dc)
        if not self.in_bounds(ns) or self.is_obstacle(ns):
            ns = s
        reward = self.goal_reward if ns == self.goal else self.step_reward
        done = ns == self.goal
        return self.state_to_idx(ns), reward, done

    def step(self, action: int):
        self.steps += 1
        ns_idx, reward, done = self.step_from_state(self.state_to_idx(self.agent_pos), action)
        self.agent_pos = self.idx_to_state(ns_idx)
        if self.steps >= self.max_steps:
            done = True
        return ns_idx, reward, done, {}

    def available_states(self):
        for r in range(self.h):
            for c in range(self.w):
                yield (r,c)

    def render(self, show_values: Optional[List[float]] = None, policy: Optional[List[int]] = None,
               path: Optional[List[int]] = None, title: Optional[str]=None, figsize=(6,6),
               animate: bool = False, interval: float = 0.4):
        """Render the grid. If `animate=True` and `path` is provided, animate the agent along the path.

        `interval` is the pause between frames in seconds.
        """
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(0, self.w)
        ax.set_ylim(0, self.h)
        ax.set_xticks([i for i in range(self.w+1)])
        ax.set_yticks([i for i in range(self.h+1)])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True)

        # Draw obstacles
        for (r,c) in self.obstacles:
            rect = plt.Rectangle((c, self.h - r - 1), 1, 1, color='dimgray')
            ax.add_patch(rect)

        # Draw goal
        gr,gc = self.goal
        rect = plt.Rectangle((gc, self.h - gr -1), 1, 1, color='green', alpha=0.6)
        ax.add_patch(rect)

        # Draw agent (we'll update this patch if animating)
        ar,ac = self.agent_pos
        agent_patch = plt.Circle((ac+0.5, self.h - ar - 0.5), 0.25, color='blue')
        ax.add_patch(agent_patch)

        # Show values
        if show_values is not None:
            for idx, v in enumerate(show_values):
                r,c = self.idx_to_state(idx)
                if (r,c) in self.obstacles:
                    continue
                ax.text(c+0.5, self.h - r - 0.5, f"{v:.2f}", ha='center', va='center', fontsize=10)

        # Show policy arrows
        if policy is not None:
            for s,a in enumerate(policy):
                r,c = self.idx_to_state(s)
                if (r,c) in self.obstacles or (r,c)==self.goal:
                    continue
                dx,dy = 0,0
                if a == 0:
                    dx,dy = 0, 0.3
                elif a == 1:
                    dx,dy = 0.3, 0
                elif a == 2:
                    dx,dy = 0, -0.3
                elif a == 3:
                    dx,dy = -0.3, 0
                ax.arrow(c+0.5-dx/2, self.h - r - 0.5-dy/2, dx, dy,
                         head_width=0.1, head_length=0.1, fc='k', ec='k')

        # Prepare path for static or animated drawing
        path_line = None
        if path and not animate:
            coords = [self.idx_to_state(s) for s in path]
            xs = [c+0.5 for (r,c) in coords]
            ys = [self.h - r - 0.5 for (r,c) in coords]
            ax.plot(xs, ys, marker='o', color='orange')

        if path and animate:
            coords = [self.idx_to_state(s) for s in path]
            xs = [c+0.5 for (r,c) in coords]
            ys = [self.h - r - 0.5 for (r,c) in coords]
            path_line, = ax.plot([], [], marker='o', color='orange')

        if title:
            ax.set_title(title)
        plt.gca().set_aspect('equal', adjustable='box')

        # If not animating, just show the static figure
        if not (path and animate):
            plt.show()
            return

        # Animated playback of the path using plt.pause
        plt.ion()
        fig.canvas.draw()
        drawn_xs = []
        drawn_ys = []
        for x, y in zip(xs, ys):
            drawn_xs.append(x)
            drawn_ys.append(y)
            # update agent position
            agent_patch.center = (x, y)
            # update path line
            path_line.set_data(drawn_xs, drawn_ys)
            fig.canvas.draw()
            plt.pause(interval)
        plt.ioff()
        plt.show()


if __name__ == '__main__':
    # Quick smoke demo
    env = GridWorld(height=5, width=6, start=(0,0), goal=(4,5), obstacles=[(1,1),(2,3)])
    env.render()
