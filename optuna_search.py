"""
Optuna hyperparameter search for MountainCar-v0 baseline agent.

Goal: Find hyperparameters that reliably solve MountainCar (reward > -110).
"""

import optuna
import torch
import gymnasium as gym
from train import train, evaluate
from models import BaselineController
import numpy as np
import sys
import io


def objective(trial):
    """
    Optuna objective function.

    Returns:
        Best evaluation reward (higher is better, goal is > -110)
    """
    # Hyperparameters to search
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    n_epochs = trial.suggest_int("n_epochs", 5, 30)
    n_steps_per_iter = trial.suggest_categorical("n_steps_per_iter", [128, 256, 512])
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    c1 = trial.suggest_float("c1", 0.25, 1.0)  # value loss weight
    c2 = trial.suggest_float("c2", 0.0, 0.2)  # entropy coefficient
    gamma = trial.suggest_float("gamma", 0.95, 0.999)
    lambda_ = trial.suggest_float("lambda_", 0.9, 0.99)
    epsilon = trial.suggest_float("epsilon", 0.1, 0.3)  # PPO clip

    # Fixed parameters
    env_name = "MountainCar-v0"
    n_iterations = 300  # enough to see if it's working
    eval_frequency = 10
    n_eval_episodes = 5
    seed = 42

    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create environment
    env = gym.make(env_name)
    eval_env = gym.make(env_name)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Create agent
    agent = BaselineController(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=[128, 64],
        lr=lr,
    )

    device = torch.device("cpu")
    agent.to(device)

    try:
        # Suppress print output during training
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()

        # Track best reward during training
        best_reward = -200.0

        # Simple training loop with evaluation tracking
        for iteration in range(n_iterations):
            # Collect rollouts
            from train import collect_rollouts
            rollouts = collect_rollouts(
                agent, env, n_steps_per_iter, history_len=20, device=device
            )

            # Compute advantages
            from train import compute_gae
            advantages, returns = compute_gae(
                rollouts["rewards"],
                rollouts["values"],
                rollouts["dones"],
                gamma=gamma,
                lambda_=lambda_,
            )

            # Update policy
            from train import update_policy
            update_policy(
                agent,
                rollouts,
                advantages,
                returns,
                n_epochs=n_epochs,
                batch_size=batch_size,
                epsilon=epsilon,
                c1=c1,
                c2=c2,
                c3=0.0,  # no auxiliary loss for baseline
                device=device,
            )

            # Evaluate periodically
            if (iteration + 1) % eval_frequency == 0:
                eval_metrics = evaluate(
                    agent, eval_env, n_episodes=n_eval_episodes, device=device
                )
                eval_reward = eval_metrics["mean_reward"]
                if eval_reward > best_reward:
                    best_reward = eval_reward

                # Report for pruning
                trial.report(best_reward, iteration)
                if trial.should_prune():
                    sys.stdout = old_stdout
                    env.close()
                    eval_env.close()
                    raise optuna.TrialPruned()

        # Restore stdout
        sys.stdout = old_stdout

        env.close()
        eval_env.close()

        return best_reward

    except optuna.TrialPruned:
        raise
    except Exception as e:
        sys.stdout = old_stdout
        print(f"Trial failed with error: {e}")
        import traceback
        traceback.print_exc()
        env.close()
        eval_env.close()
        return -200.0  # worst possible score


if __name__ == "__main__":
    # Create study
    study = optuna.create_study(
        study_name="mountaincar_baseline",
        direction="maximize",  # maximize reward
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=50,
            interval_steps=10,
        ),
    )

    print("=" * 60)
    print("Optuna Hyperparameter Search for MountainCar-v0 Baseline")
    print("=" * 60)
    print(f"Goal: Find hyperparameters that solve MountainCar (reward > -110)")
    print(f"Search space:")
    print(f"  - Learning rate: 1e-4 to 5e-3 (log scale)")
    print(f"  - PPO epochs: 5 to 30")
    print(f"  - Rollout size: [128, 256, 512]")
    print(f"  - Batch size: [32, 64, 128]")
    print(f"  - Value loss weight (c1): 0.25 to 1.0")
    print(f"  - Entropy coefficient (c2): 0.0 to 0.2")
    print(f"  - Gamma: 0.95 to 0.999")
    print(f"  - GAE lambda: 0.9 to 0.99")
    print(f"  - PPO clip (epsilon): 0.1 to 0.3")
    print()
    print(f"Each trial trains for 300 iterations")
    print(f"Pruning enabled to stop unpromising trials early")
    print("=" * 60)
    print()

    # Run optimization
    study.optimize(
        objective,
        n_trials=50,  # test 50 different hyperparameter combinations
        timeout=None,
        show_progress_bar=True,
    )

    # Print results
    print()
    print("=" * 60)
    print("Optimization Complete!")
    print("=" * 60)
    print(f"Best reward: {study.best_value:.2f}")
    print(f"Best hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    print()

    # Save study results
    import pandas as pd
    df = study.trials_dataframe()
    df.to_csv("optuna_results.csv", index=False)
    print("Results saved to optuna_results.csv")
    print()

    # Print top 5 trials
    print("Top 5 trials:")
    top_trials = sorted(study.trials, key=lambda t: t.value if t.value else -200, reverse=True)[:5]
    for i, trial in enumerate(top_trials, 1):
        print(f"{i}. Trial {trial.number}: Reward = {trial.value:.2f}")
        print(f"   Params: {trial.params}")
    print()
    print("=" * 60)
