import sys, time
import pygame
from stable_baselines3 import PPO
from catch_env import CitrusCatchEnv

mode = sys.argv[1] if len(sys.argv) > 1 else "ppo"
env = CitrusCatchEnv(seed=7)
model = PPO.load("models/best_model") if mode == "ppo" else None

CELL = 50
pygame.init()
screen = pygame.display.set_mode((env.W * CELL, env.H * CELL + 60))
pygame.display.set_caption(f"Citrus Catch - {mode.upper()} agent")
font = pygame.font.SysFont(None, 32)
clock = pygame.time.Clock()

obs, _ = env.reset(seed=7)
done, total, running = False, 0.0, True
while running and not done:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            running = False
    action = model.predict(obs, deterministic=True)[0] if model else env.action_space.sample()
    obs, r, done, _, _ = env.step(action)
    total += r
    screen.fill((245, 245, 235))
    color = (255, 140, 0) if env.good else (110, 70, 30)  # orange = good, brown = rotten
    pygame.draw.circle(screen, color, (env.fx * CELL + CELL // 2, min(env.fy, env.H - 1) * CELL + CELL // 2), 18)
    pygame.draw.rect(screen, (40, 100, 200), (env.px * CELL + 5, (env.H - 1) * CELL + 25, CELL - 10, 20))
    screen.blit(font.render(f"{mode.upper()}  score: {total:.1f}", True, (0, 0, 0)), (10, env.H * CELL + 15))
    pygame.display.flip()
    clock.tick(12)

time.sleep(2)
pygame.quit()