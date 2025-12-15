import random
from grid_env import GridWorld
from agent_value_iteration import value_iteration, simulate_policy


def run_episode_goal_moves(env: GridWorld, move_step: int = 5):
    # compute policy for initial goal
    V, policy, _ = value_iteration(env, gamma=0.9)
    s = env.reset()
    path = [s]
    done = False
    steps = 0
    while not done and steps < env.max_steps:
        if steps == move_step:
            # move goal to a new random free cell and recompute policy
            choices = [(r,c) for r in range(env.h) for c in range(env.w)
                       if (r,c) not in env.obstacles and (r,c) != env.agent_pos]
            new_goal = random.choice(choices)
            env.goal = new_goal
            print(f"Goal moved at step {steps} to {new_goal}. Recomputing policy...")
            V, policy, _ = value_iteration(env, gamma=0.9)
        a = policy[s]
        s, r, done, _ = env.step(a)
        path.append(s)
        steps += 1
    env.render(show_values=V, policy=policy, path=path, title=f"Goal moved at step {move_step}", animate=True)
    return path, steps


if __name__ == '__main__':
    env = GridWorld(height=5, width=5, start=(0,0), goal=(4,4), obstacles=[(1,1),(2,2)])
    path, steps = run_episode_goal_moves(env, move_step=6)
    print("Episode finished in", steps, "steps")
