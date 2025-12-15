try:
    import gymnasium as gym
except Exception:
    gym = None

from gym_env import GymGridEnv


def demo_random_agent():
    if gym is None:
        print("Install gymnasium: pip install gymnasium")
        return
    env = GymGridEnv(height=5, width=5, start=(0,0), goal=(4,4), obstacles=[(1,1),(2,2)])
    obs, _ = env.reset()
    done = False
    steps = 0
    while not done and steps < 50:
        a = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(a)
        env.render()
        done = term or trunc
        steps += 1
    print("Demo finished in steps", steps)


if __name__ == '__main__':
    demo_random_agent()
