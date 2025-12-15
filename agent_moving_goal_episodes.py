import random
from grid_env import GridWorld
from agent_value_iteration import value_iteration, simulate_policy


def random_free_cell(env: GridWorld):
    choices = []
    for r in range(env.h):
        for c in range(env.w):
            if (r,c) in env.obstacles or (r,c) == env.start:
                continue
            choices.append((r,c))
    return random.choice(choices)


def run_episodes(num_episodes=5):
    env = GridWorld(height=5, width=5, start=(0,0), goal=(4,4), obstacles=[(1,1),(2,2)])
    for ep in range(num_episodes):
        new_goal = random_free_cell(env)
        env.reset(start=env.start, goal=new_goal)
        V, policy, _ = value_iteration(env, gamma=0.9)
        print(f"Episode {ep}: goal set to {new_goal}")
        env.render(show_values=V, policy=policy, title=f"Episode {ep} — goal {new_goal}", animate=True)
        path, steps = simulate_policy(env, policy, render=True, animate=True)
        print(f"Episode {ep} finished in {steps} steps")


if __name__ == '__main__':
    run_episodes(4)
