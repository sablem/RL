from typing import List, Tuple
import math
import matplotlib.pyplot as plt

from grid_env import GridWorld


def value_iteration(env: GridWorld, gamma=0.9, theta=1e-4):
    n = env.n_states
    V = [0.0 for _ in range(n)]
    deltas = []
    it = 0
    while True:
        delta = 0.0
        for s in range(n):
            r,c = env.idx_to_state(s)
            if (r,c) in env.obstacles or (r,c) == env.goal:
                continue
            best = -1e9
            for a in range(4):
                ns, rew, done = env.step_from_state(s, a)
                val = rew + gamma * (0.0 if done else V[ns])
                if val > best:
                    best = val
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        deltas.append(delta)
        it += 1
        if delta < theta:
            break
        if it > 10000:
            break
    # derive policy
    policy = [0 for _ in range(n)]
    for s in range(n):
        r,c = env.idx_to_state(s)
        if (r,c) in env.obstacles or (r,c)==env.goal:
            continue
        best_a = 0
        best_v = -1e9
        for a in range(4):
            ns, rew, done = env.step_from_state(s, a)
            val = rew + gamma * (0.0 if done else V[ns])
            if val > best_v:
                best_v = val
                best_a = a
        policy[s] = best_a
    return V, policy, deltas


def policy_iteration(env: GridWorld, gamma=0.9, theta=1e-4):
    n = env.n_states
    policy = [0 for _ in range(n)]
    V = [0.0 for _ in range(n)]
    stable = False
    while not stable:
        # policy evaluation
        while True:
            delta = 0.0
            for s in range(n):
                r,c = env.idx_to_state(s)
                if (r,c) in env.obstacles or (r,c)==env.goal:
                    continue
                a = policy[s]
                ns, rew, done = env.step_from_state(s, a)
                new_v = rew + gamma * (0.0 if done else V[ns])
                delta = max(delta, abs(new_v - V[s]))
                V[s] = new_v
            if delta < theta:
                break
        # policy improvement
        stable = True
        for s in range(n):
            r,c = env.idx_to_state(s)
            if (r,c) in env.obstacles or (r,c)==env.goal:
                continue
            old_a = policy[s]
            best_a = old_a
            best_v = -1e9
            for a in range(4):
                ns, rew, done = env.step_from_state(s, a)
                val = rew + gamma * (0.0 if done else V[ns])
                if val > best_v:
                    best_v = val
                    best_a = a
            policy[s] = best_a
            if best_a != old_a:
                stable = False
    return V, policy


def simulate_policy(env: GridWorld, policy: List[int], render=True, max_steps=200, animate: bool = True):
    s = env.reset()
    path = [s]
    done = False
    steps = 0
    while not done and steps < max_steps:
        a = policy[s]
        s, r, done, _ = env.step(a)
        path.append(s)
        steps += 1
    if render:
        env.render(show_values=None, policy=policy, path=path, title=f"Policy run — steps {steps}", animate=animate)
    return path, steps


if __name__ == '__main__':
    env = GridWorld(height=5, width=5, start=(0,0), goal=(4,4), obstacles=[(1,1),(2,2)])
    V, policy, deltas = value_iteration(env, gamma=0.9)
    print("Value iteration converged in", len(deltas), "iterations")
    env.render(show_values=V, policy=policy, title="Values and Policy (Value Iteration)")
    path, steps = simulate_policy(env, policy, render=True, animate=True)
    print("Simulated steps:", steps)
