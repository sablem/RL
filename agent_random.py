import random
from grid_env import GridWorld


def run_random_episode(env: GridWorld, max_steps=200, render=True):
    s = env.reset()
    path = [s]
    done = False
    steps = 0
    while not done and steps < max_steps:
        a = random.randrange(4)
        s, r, done, _ = env.step(a)
        path.append(s)
        steps += 1
    if render:
        env.render(path=path, title=f"Random agent — steps {steps}", animate=True)
    return path, steps


if __name__ == '__main__':
    env = GridWorld(height=5, width=5, start=(0,0), goal=(4,4), obstacles=[(1,1),(2,2)])
    # Run several episodes, show one
    for ep in range(3):
        path, steps = run_random_episode(env, render=(ep==0))
        print(f"Episode {ep} ended in {steps} steps")
