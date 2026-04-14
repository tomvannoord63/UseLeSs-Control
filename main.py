import argparse
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import wandb

from models import BaselineController, HierarchicalPPOAgent, LSTMBaselineAgent
from train import evaluate, pretrain_planner, train
from utils import ContinuousRecall, RunningNormalize, make_memory_unbiased, make_minigrid, make_repeat_first


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_agent(args, state_dim: int, action_dim: int, continuous=False,
              action_low=None, action_high=None):
    """Create agent based on config."""
    if args.agent_type == "hierarchical":
        agent = HierarchicalPPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            latent_dim=args.latent_dim,
            planner_hidden=args.planner_hidden,
            controller_hidden=args.controller_hidden,
            K=args.K,
            history_len=args.history_len,
            lr=args.lr,
            continuous=continuous,
            action_low=action_low,
            action_high=action_high,
        )
        print(f"Created Hierarchical Agent (K={args.K})")
    elif args.agent_type == "baseline":
        agent = BaselineController(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=args.controller_hidden,
            lr=args.lr,
            continuous=continuous,
            action_low=action_low,
            action_high=action_high,
        )
        print("Created Baseline Controller")
    elif args.agent_type == "lstm-baseline":
        agent = LSTMBaselineAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=args.planner_hidden,
            history_len=args.history_len,
            lr=args.lr,
            continuous=continuous,
            action_low=action_low,
            action_high=action_high,
        )
        print(f"Created LSTM Baseline Agent (always-on LSTM, hidden={args.planner_hidden})")
    else:
        raise ValueError(f"Unknown agent type: {args.agent_type}")

    # Count parameters
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"Total parameters: {n_params:,}")

    return agent


def main(args):
    # Set seed
    set_seed(args.seed)

    # Device
    if args.cuda and torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.mps and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Create environments
    if args.env == "RepeatFirst":
        env = make_repeat_first("Easy")
        eval_env = make_repeat_first("Easy")
    elif args.env == "RepeatFirstMedium":
        env = make_repeat_first("Medium")
        eval_env = make_repeat_first("Medium")
    elif args.env == "ContinuousRecall":
        env = ContinuousRecall()
        eval_env = ContinuousRecall()
    elif args.env.startswith("PendulumPO"):
        from popgym.envs.position_only_pendulum import (
            PositionOnlyPendulumEasy, PositionOnlyPendulumMedium, PositionOnlyPendulumHard,
        )
        difficulty = args.env.replace("PendulumPO", "") or "Easy"
        cls = {"Easy": PositionOnlyPendulumEasy, "Medium": PositionOnlyPendulumMedium,
               "Hard": PositionOnlyPendulumHard}[difficulty]
        env = cls()
        eval_env = cls()
    elif args.env.startswith("PendulumNoisyPO"):
        from popgym.envs.noisy_position_only_pendulum import (
            NoisyPositionOnlyPendulumEasy, NoisyPositionOnlyPendulumMedium, NoisyPositionOnlyPendulumHard,
        )
        difficulty = args.env.replace("PendulumNoisyPO", "") or "Easy"
        cls = {"Easy": NoisyPositionOnlyPendulumEasy, "Medium": NoisyPositionOnlyPendulumMedium,
               "Hard": NoisyPositionOnlyPendulumHard}[difficulty]
        env = cls()
        eval_env = cls()
    elif args.env.startswith("MiniGrid-Memory") and args.fixed_start:
        env = make_memory_unbiased(args.env)
        eval_env = make_memory_unbiased(args.env)
    elif args.env.startswith("MiniGrid-"):
        env = make_minigrid(args.env)
        eval_env = make_minigrid(args.env)
    else:
        env = gym.make(args.env)
        eval_env = gym.make(args.env)

    # Wrap continuous environments with observation/reward normalization
    if isinstance(env.action_space, gym.spaces.Box):
        env = RunningNormalize(env)
        eval_env = RunningNormalize(eval_env)
        print("Applied RunningNormalize (obs + reward normalization)")

    # Get dimensions
    state_dim = env.observation_space.shape[0]
    if isinstance(env.action_space, gym.spaces.Discrete):
        action_dim = env.action_space.n
        continuous = False
        action_low = None
        action_high = None
        print(f"Environment: {args.env} (discrete)")
    elif isinstance(env.action_space, gym.spaces.Box):
        action_dim = env.action_space.shape[0]
        continuous = True
        action_low = torch.FloatTensor(env.action_space.low)
        action_high = torch.FloatTensor(env.action_space.high)
        print(f"Environment: {args.env} (continuous, action_dim={action_dim})")
    else:
        raise ValueError(f"Unsupported action space: {type(env.action_space)}")
    print(f"State dim: {state_dim}, Action dim: {action_dim}")

    # Auto-adjust entropy coefficient for continuous actions (Gaussian entropy is much larger)
    if continuous and args.c2 == 0.01:
        args.c2 = 0.001
        print(f"Auto-adjusted c2={args.c2} for continuous actions")

    # Create agent
    agent = get_agent(args, state_dim, action_dim, continuous=continuous,
                      action_low=action_low, action_high=action_high)
    agent = agent.to(device)

    # Enable carry-hidden mode if requested (hierarchical only)
    if args.carry_hidden and hasattr(agent, "carry_hidden"):
        agent.carry_hidden = True
        print(f"Carry-hidden mode enabled: LSTM state persists across K-step calls")

    # Initialize wandb
    if args.wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config=vars(args),
            tags=[args.agent_type, args.env],
        )

    # Train or evaluate
    if args.mode == "train":
        # Phase 1: Pre-train planner if requested (Exp 17)
        if args.pretrain and args.agent_type == "hierarchical":
            pretrain_planner(
                agent=agent,
                env=env,
                n_episodes=200,
                n_epochs=50,
                batch_size=256,
                history_len=args.history_len,
                device=device,
            )
            # Phase 2 uses c3=0 (planner is frozen, aux loss is irrelevant)
            args.c3 = 0.0

        print(f"\n{'='*60}")
        print("Starting training...")
        print(f"{'='*60}\n")

        train(
            agent=agent,
            env=env,
            eval_env=eval_env,
            n_iterations=args.n_iterations,
            n_steps_per_iter=args.n_steps_per_iter,
            n_epochs=args.n_epochs,
            batch_size=args.batch_size,
            gamma=args.gamma,
            lambda_=args.lambda_,
            epsilon=args.epsilon,
            c1=args.c1,
            c2=args.c2,
            c3=args.c3,
            c4=args.c4,
            history_len=args.history_len,
            eval_frequency=args.eval_frequency,
            n_eval_episodes=args.n_eval_episodes,
            device=device,
            log_wandb=args.wandb,
            save_frequency=args.save_frequency,
            save_path=args.save_path,
        )

    elif args.mode == "eval":
        print(f"\n{'='*60}")
        print("Evaluating model...")
        print(f"{'='*60}\n")

        # Load checkpoint
        if args.checkpoint:
            print(f"Loading checkpoint from {args.checkpoint}")
            agent.load_state_dict(torch.load(args.checkpoint, map_location=device))
        else:
            print("Warning: No checkpoint provided, using random weights")

        # Evaluate
        metrics = evaluate(
            agent=agent,
            env=eval_env,
            n_episodes=args.n_eval_episodes,
            history_len=args.history_len,
            device=device,
            render=args.render,
        )

        print(f"\nEvaluation Results:")
        print(
            f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}"
        )
        print(
            f"  Mean Length: {metrics['mean_length']:.1f} ± {metrics['std_length']:.1f}"
        )
        print(f"  Min Reward: {metrics['min_reward']:.2f}")
        print(f"  Max Reward: {metrics['max_reward']:.2f}")

    # Close environments
    env.close()
    eval_env.close()

    if args.wandb:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser(description="Hierarchical PPO for CartPole")

    # General
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "eval"],
        help="Mode: train or eval",
    )
    parser.add_argument(
        "--env", type=str, default="CartPole-v1", help="Gymnasium environment"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA if available")
    parser.add_argument("--mps", action="store_true", help="Use MPS (Apple Silicon) if available")
    parser.add_argument(
        "--fixed-start",
        action="store_true",
        help="MiniGrid Memory only: force agent to start at junction (eliminates MLP shortcut)",
    )

    # Agent
    parser.add_argument(
        "--agent-type",
        type=str,
        default="hierarchical",
        choices=["hierarchical", "baseline", "lstm-baseline"],
        help="Agent type",
    )
    parser.add_argument(
        "--K", type=int, default=10, help="Planner update frequency (hierarchical only)"
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=64,
        help="Latent dimension (hierarchical only)",
    )
    parser.add_argument(
        "--planner-hidden",
        type=int,
        default=128,
        help="Planner hidden size (hierarchical only)",
    )
    parser.add_argument(
        "--controller-hidden",
        type=int,
        nargs="+",
        default=[128, 64],
        help="Controller hidden sizes",
    )
    parser.add_argument(
        "--history-len",
        type=int,
        default=20,
        help="State history length (hierarchical only)",
    )

    # Training
    parser.add_argument(
        "--n-iterations", type=int, default=None, help="Number of training iterations (default: 150 in agent-mode, 1000 otherwise)"
    )
    parser.add_argument(
        "--n-steps-per-iter", type=int, default=2048, help="Steps per iteration"
    )
    parser.add_argument(
        "--n-epochs", type=int, default=10, help="PPO epochs per iteration"
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")

    # PPO hyperparameters
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument(
        "--lambda", type=float, default=0.95, dest="lambda_", help="GAE lambda"
    )
    parser.add_argument("--epsilon", type=float, default=0.2, help="PPO clip parameter")
    parser.add_argument("--c1", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--c2", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument(
        "--c3",
        type=float,
        default=0.1,
        help="Auxiliary loss coefficient (hierarchical only)",
    )
    parser.add_argument(
        "--c4",
        type=float,
        default=0.0,
        help="Curvature regularization coefficient (hierarchical only, 0=disabled)",
    )

    # Evaluation
    parser.add_argument(
        "--eval-frequency", type=int, default=None, help="Evaluate every N iterations (default: 25 in agent-mode, 10 otherwise)"
    )
    parser.add_argument(
        "--n-eval-episodes", type=int, default=None, help="Number of evaluation episodes (default: 20 in agent-mode, 10 otherwise)"
    )
    parser.add_argument(
        "--render", action="store_true", help="Render during evaluation"
    )

    # Logging and saving
    parser.add_argument(
        "--save-path", type=str, default="checkpoints", help="Path to save checkpoints"
    )
    parser.add_argument(
        "--save-frequency",
        type=int,
        default=100,
        help="Save checkpoint every N iterations",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint for evaluation"
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Use Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb-project", type=str, default="hierarchical-ppo", help="W&B project name"
    )
    parser.add_argument("--run-name", type=str, default=None, help="W&B run name")
    parser.add_argument(
        "--agent-mode",
        action="store_true",
        help="Short budget for autonomous research loop (150 iters, 20 eval eps, no checkpoints)",
    )
    parser.add_argument(
        "--pretrain",
        action="store_true",
        help="Pre-train planner on random rollouts before RL (Exp 17: Phase 1 supervised, Phase 2 frozen RL)",
    )
    parser.add_argument(
        "--carry-hidden",
        action="store_true",
        help="Carry LSTM hidden state across K-step planner calls (enables long-horizon memory without large history_len)",
    )

    args = parser.parse_args()

    # Apply mode-aware defaults: None means the user didn't pass the flag explicitly.
    # agent-mode gets a short budget; normal mode gets full training defaults.
    if args.agent_mode:
        if args.n_iterations is None:
            args.n_iterations = 150
        if args.n_eval_episodes is None:
            args.n_eval_episodes = 20
        if args.eval_frequency is None:
            args.eval_frequency = 25
        args.save_frequency = 999999  # always disabled in agent mode
    else:
        if args.n_iterations is None:
            args.n_iterations = 1000
        if args.n_eval_episodes is None:
            args.n_eval_episodes = 10
        if args.eval_frequency is None:
            args.eval_frequency = 10

    # Generate run name if not provided
    if args.run_name is None:
        if args.agent_type == "hierarchical":
            args.run_name = f"{args.agent_type}_K{args.K}_seed{args.seed}"
        else:
            args.run_name = f"{args.agent_type}_seed{args.seed}"

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
