import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from catch_env import CitrusCatchEnv

env = Monitor(CitrusCatchEnv(seed=0))
eval_env = Monitor(CitrusCatchEnv(seed=123))

# evaluates every 5000 steps and keeps the best checkpoint
cb = EvalCallback(eval_env, best_model_save_path="models", log_path="logs",
                  eval_freq=5000, n_eval_episodes=20, deterministic=True, verbose=0)

model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1024,
            batch_size=64, gamma=0.95, seed=0, verbose=1)
model.learn(total_timesteps=200_000, callback=cb)
model.save("models/final_model")

# compare best checkpoint vs final model on fresh seeds
best = PPO.load("models/best_model")
for name, m in [("Best checkpoint", best), ("Final model", model)]:
    mean, std = evaluate_policy(m, Monitor(CitrusCatchEnv(seed=999)),
                                n_eval_episodes=100, deterministic=True)
    print(f"{name}: {mean:.2f} +/- {std:.2f}")

# learning curve with the random baseline
d = np.load("logs/evaluations.npz")
plt.plot(d["timesteps"], d["results"].mean(axis=1), label="PPO")
plt.axhline(-7.83, color="red", linestyle="--", label="Random agent (-7.83)")
plt.xlabel("Timesteps")
plt.ylabel("Mean eval score")
plt.title("PPO learning curve")
plt.legend()
plt.savefig("learning_curve.png", dpi=150)