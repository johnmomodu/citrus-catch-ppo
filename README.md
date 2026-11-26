# 🍊 Citrus Catch: Teaching an AI Agent with PPO

A custom reinforcement learning environment where an agent moves a basket to catch good oranges and dodge rotten ones. Built with Gymnasium and trained with Proximal Policy Optimization (PPO) from Stable-Baselines3.

![Learning curve](learning_curve.png)

## Results
| Agent | Mean score (100 episodes) |
|---|---|
| Random baseline | -7.83 ± 2.47 |
| PPO (trained) | **19.89 ± 3.13** |

The best possible score is about 21 per episode (30 drops, 70% good oranges). PPO's best checkpoint and its final model scored the same, so training was stable.

## The environment
- **Observations (4):** basket position, falling fruit x and y, and whether the fruit is good or rotten
- **Actions (3):** move left, stay, move right
- **Rewards:** +1 for catching a good orange, -0.5 for missing one, -1 for catching a rotten one
- **Episode:** 30 drops, deterministic with a fixed seed for reproducibility

## How it was trained
1. Built the custom Gymnasium environment and validated it with `check_env`
2. Measured a random-agent baseline over 100 episodes
3. Trained PPO (MLP policy) for 200,000 timesteps, evaluating every 5,000 steps
4. Saved the best checkpoint and compared it with the final model on unseen seeds

## Run it
```bash
git clone https://github.com/johnmomodu/citrus-catch-ppo
cd citrus-catch-ppo
pip install -r requirements.txt
python train.py          # train and plot the learning curve
python watch.py random   # watch the random agent
python watch.py ppo      # watch the trained agent
```

## Tech stack
Python, Gymnasium, Stable-Baselines3, PyTorch, Pygame, Matplotlib

## Author
John Momodu · [LinkedIn](your-linkedin-url)