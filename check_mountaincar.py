import gymnasium as gym
import numpy as np

env = gym.make('MountainCar-v0')

print(f"State dim: {env.observation_space.shape[0]}")
print(f"Action space: {env.action_space} (0=left, 1=nothing, 2=right)")
print(f"Observation space: {env.observation_space}")
print(f"Max episode steps: {env.spec.max_episode_steps}")
print(f"Reward: -1 per step until goal (position >= 0.5)")

# Test random policy
state, _ = env.reset()
print(f"\nInitial state: position={state[0]:.3f}, velocity={state[1]:.3f}")

total_reward = 0
max_pos = state[0]
for i in range(200):
    action = env.action_space.sample()
    state, reward, terminated, truncated, _ = env.step(action)
    total_reward += reward
    max_pos = max(max_pos, state[0])

    if terminated:
        print(f"SUCCESS! Reached goal at step {i}")
        print(f"Final position: {state[0]:.3f}, velocity: {state[1]:.3f}")
        break
    elif truncated:
        print(f"Truncated at step {i}")
        print(f"Final position: {state[0]:.3f}, velocity: {state[1]:.3f}")
        print(f"Max position reached: {max_pos:.3f} (goal is 0.5)")
        break

print(f"Total reward: {total_reward}")
print(f"\nGoal: Reach position >= 0.5")
print(f"Reward: -1 per step (encourages finishing quickly)")
print(f"Max steps: 200")
