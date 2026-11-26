import numpy as np
from stable_baselines3.common.env_checker import check_env
from catch_env import CitrusCatchEnv

env = CitrusCatchEnv()
check_env(env)

scores = []
for ep in range(100):
    obs, _ = env.reset(seed=ep)
    done, total = False, 0.0
    while not done:
        obs, r, done, _, _ = env.step(env.action_space.sample())
        total += r
    scores.append(total)

print("Random agent mean score:", round(np.mean(scores), 2), "| std:", round(np.std(scores), 2))