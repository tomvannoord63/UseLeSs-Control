import time
from collections import deque
from typing import Dict, List, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import wandb


def collect_rollouts(
    agent, env, n_steps: int, history_len: int = 20, device: str = "cpu"
) -> Dict[str, np.ndarray]:
    """
    Collect rollouts from the environment.

    Args:
        agent: HierarchicalPPOAgent or BaselineController
        env: gymnasium environment
        n_steps: number of steps to collect
        history_len: length of state history for planner
        device: torch device

    Returns:
        rollouts: dict containing all trajectory data
    """

    states = []
    actions = []
    log_probs = []
    rewards = []
    dones = []
    values = []
    state_histories = []
    plan_update_masks = []
    plan_latents = []
    episode_ids = []
    timesteps = []
    hidden_states = []  # stored LSTM hidden states for carry_hidden mode

    state, _ = env.reset()
    state_history = deque(maxlen=history_len)
    state_history.append(state)

    agent.reset()

    episode_rewards = []
    current_episode_reward = 0
    current_episode_id = 0
    current_timestep = 0

    carry_hidden = getattr(agent, "carry_hidden", False)

    for step in range(n_steps):
        # Track if plan updates this step (only for hierarchical agent)
        if hasattr(agent, "time_since_plan"):
            plan_updated = agent.time_since_plan >= agent.K
        else:
            plan_updated = False

        # Snapshot hidden state BEFORE act() (for carry_hidden gradient recomputation)
        if carry_hidden and plan_updated:
            pre_hidden = (
                agent.hidden_state[0].detach().cpu().clone(),
                agent.hidden_state[1].detach().cpu().clone(),
            ) if agent.hidden_state is not None else None
        else:
            pre_hidden = None

        # Prepare tensors, padding history to history_len if not yet full
        state_tensor = torch.FloatTensor(state).to(device)
        history_list = list(state_history)
        if len(history_list) < history_len:
            history_list = [history_list[0]] * (history_len - len(history_list)) + history_list
        history_tensor = torch.FloatTensor(np.array(history_list)).to(device)

        # Get action
        with torch.no_grad():
            action, log_prob, _ = agent.act(state_tensor, history_tensor)
            if hasattr(agent, "lstm") and not hasattr(agent, "planner"):
                value = agent.get_value(state_tensor.unsqueeze(0), history_tensor.unsqueeze(0))
            else:
                value = agent.get_value(state_tensor.unsqueeze(0))

        # Store plan latent if hierarchical
        if hasattr(agent, "plan_latent") and agent.plan_latent is not None:
            plan_latents.append(agent.plan_latent.cpu().numpy().squeeze())
        else:
            plan_latents.append(np.zeros(64))  # Dummy for baseline

        # Store hidden state snapshot for carry_hidden gradient recomputation
        hidden_states.append(pre_hidden)

        # Step environment
        action_np = action.cpu().numpy() if action.dim() > 0 else action.item()
        next_state, reward, terminated, truncated, _ = env.step(action_np)
        done = terminated or truncated

        # Store transition
        states.append(state)
        actions.append(action_np)
        log_probs.append(log_prob.item())
        rewards.append(reward)
        dones.append(done)
        values.append(value.item())
        state_histories.append(np.array(history_list))
        plan_update_masks.append(plan_updated)
        episode_ids.append(current_episode_id)
        timesteps.append(current_timestep)

        current_episode_reward += reward
        current_timestep += 1

        # Update state
        state = next_state
        state_history.append(state)

        if done:
            episode_rewards.append(current_episode_reward)
            current_episode_reward = 0
            current_episode_id += 1
            current_timestep = 0

            state, _ = env.reset()
            state_history.clear()
            state_history.append(state)
            agent.reset()

    # Convert to numpy arrays
    rollouts = {
        "states": np.array(states),
        "actions": np.array(actions),
        "log_probs": np.array(log_probs),
        "rewards": np.array(rewards),
        "dones": np.array(dones),
        "values": np.array(values),
        "state_histories": np.array(state_histories),
        "plan_update_masks": np.array(plan_update_masks),
        "plan_latents": np.array(plan_latents),
        "episode_ids": np.array(episode_ids),
        "timesteps": np.array(timesteps),
        "episode_rewards": episode_rewards,
        "hidden_states": hidden_states,  # list of (h, c) tuples or None per step
    }

    return rollouts


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lambda_: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Generalized Advantage Estimation.

    Args:
        rewards: [T] array of rewards
        values: [T] array of value estimates
        dones: [T] array of done flags
        gamma: discount factor
        lambda_: GAE lambda parameter

    Returns:
        advantages: [T] array of advantages
        returns: [T] array of returns (for value function training)
    """
    advantages = np.zeros_like(rewards)
    last_advantage = 0
    last_value = 0

    for t in reversed(range(len(rewards))):
        if dones[t]:
            last_advantage = 0
            last_value = 0

        delta = rewards[t] + gamma * last_value * (1 - dones[t]) - values[t]
        advantages[t] = last_advantage = (
            delta + gamma * lambda_ * (1 - dones[t]) * last_advantage
        )
        last_value = values[t]

    returns = advantages + values

    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return advantages, returns


def update_policy(
    agent,
    rollouts: Dict[str, np.ndarray],
    advantages: np.ndarray,
    returns: np.ndarray,
    n_epochs: int = 10,
    batch_size: int = 64,
    epsilon: float = 0.2,
    c1: float = 0.5,
    c2: float = 0.01,
    c3: float = 0.1,
    c4: float = 0.1,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Update policy using PPO.

    Args:
        agent: HierarchicalPPOAgent or BaselineController
        rollouts: dict of trajectory data
        advantages: [n_steps] advantages
        returns: [n_steps] returns
        n_epochs: number of update epochs
        batch_size: mini-batch size
        epsilon: PPO clipping parameter
        c1: value loss coefficient
        c2: entropy coefficient
        c3: auxiliary loss coefficient (hierarchical only)
        c4: curvature regularization coefficient (hierarchical only)
        device: torch device

    Returns:
        avg_losses: dict of average losses over all epochs
    """

    n_samples = len(rollouts["states"])
    is_hierarchical = hasattr(agent, "planner")
    is_lstm_baseline = hasattr(agent, "lstm") and not is_hierarchical

    epoch_losses = {
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "total_loss": [],
    }

    if is_hierarchical:
        epoch_losses["future_pred_loss"] = []
        epoch_losses["curv_loss"] = []
        epoch_losses["n_plan_updates"] = []

    for epoch in range(n_epochs):
        # Shuffle data
        indices = np.random.permutation(n_samples)

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_indices = indices[start:end]

            # Prepare batch tensors
            batch_states = torch.FloatTensor(rollouts["states"][batch_indices]).to(
                device
            )
            actions_arr = rollouts["actions"]
            if actions_arr.ndim > 1:
                batch_actions = torch.FloatTensor(actions_arr[batch_indices]).to(device)
            else:
                batch_actions = torch.LongTensor(actions_arr[batch_indices]).to(device)
            batch_old_log_probs = torch.FloatTensor(
                rollouts["log_probs"][batch_indices]
            ).to(device)
            batch_advantages = torch.FloatTensor(advantages[batch_indices]).to(device)
            batch_returns = torch.FloatTensor(returns[batch_indices]).to(device)

            if is_hierarchical:
                batch_histories = torch.FloatTensor(
                    rollouts["state_histories"][batch_indices]
                ).to(device)
                batch_plan_masks = torch.BoolTensor(
                    rollouts["plan_update_masks"][batch_indices]
                ).to(device)
                batch_plan_latents = torch.FloatTensor(
                    rollouts["plan_latents"][batch_indices]
                ).to(device)
                batch_episode_ids = rollouts["episode_ids"][batch_indices]
                batch_timesteps = rollouts["timesteps"][batch_indices]

                # Gather stored hidden states for this batch (carry_hidden mode)
                batch_hidden_states = None
                if agent.carry_hidden and "hidden_states" in rollouts:
                    batch_hidden_states = [rollouts["hidden_states"][i] for i in batch_indices]

                # Compute loss
                loss, info = agent.compute_loss(
                    batch_states,
                    batch_actions,
                    batch_old_log_probs,
                    batch_advantages,
                    batch_returns,
                    batch_histories,
                    batch_plan_masks,
                    batch_plan_latents,
                    batch_episode_ids,
                    batch_timesteps,
                    epsilon=epsilon,
                    c1=c1,
                    c2=c2,
                    c3=c3,
                    c4=c4,
                    stored_hidden_states=batch_hidden_states,
                )
            elif is_lstm_baseline:
                batch_histories = torch.FloatTensor(
                    rollouts["state_histories"][batch_indices]
                ).to(device)
                loss, info = agent.compute_loss(
                    batch_states,
                    batch_actions,
                    batch_old_log_probs,
                    batch_advantages,
                    batch_returns,
                    state_histories=batch_histories,
                    epsilon=epsilon,
                    c1=c1,
                    c2=c2,
                )
            else:
                # Memoryless baseline controller
                loss, info = agent.compute_loss(
                    batch_states,
                    batch_actions,
                    batch_old_log_probs,
                    batch_advantages,
                    batch_returns,
                    epsilon=epsilon,
                    c1=c1,
                    c2=c2,
                )

            # Backward pass
            agent.optimizer.zero_grad()
            loss.backward()
            # Skip update if NaN/Inf gradients — prevents parameter corruption
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in agent.parameters()):
                continue
            nn.utils.clip_grad_norm_(agent.parameters(), max_norm=0.5)
            agent.optimizer.step()

            # Log
            for key, value in info.items():
                if key in epoch_losses:
                    epoch_losses[key].append(value)

    # Average losses
    avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}

    return avg_losses


def evaluate(
    agent,
    env,
    n_episodes: int = 10,
    history_len: int = 20,
    device: str = "cpu",
    render: bool = False,
) -> Dict[str, float]:
    """
    Evaluate agent performance.

    Args:
        agent: trained agent
        env: environment
        n_episodes: number of episodes to evaluate
        history_len: state history length
        device: torch device
        render: whether to render episodes

    Returns:
        metrics: dict of evaluation metrics
    """

    episode_rewards = []
    episode_lengths = []

    for episode in range(n_episodes):
        state, _ = env.reset()
        state_history = deque(maxlen=history_len)
        state_history.append(state)
        agent.reset()

        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            state_tensor = torch.FloatTensor(state).to(device)
            history_list = list(state_history)
            if len(history_list) < history_len:
                history_list = [history_list[0]] * (history_len - len(history_list)) + history_list
            history_tensor = torch.FloatTensor(np.array(history_list)).to(device)

            with torch.no_grad():
                action, _, _ = agent.act(
                    state_tensor, history_tensor, deterministic=True
                )

            action_np = action.cpu().numpy() if action.dim() > 0 else action.item()
            state, reward, terminated, truncated, _ = env.step(action_np)
            done = terminated or truncated

            state_history.append(state)
            episode_reward += reward
            episode_length += 1

            if render:
                env.render()

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

    metrics = {
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_length": np.mean(episode_lengths),
        "std_length": np.std(episode_lengths),
        "min_reward": np.min(episode_rewards),
        "max_reward": np.max(episode_rewards),
    }

    return metrics


def pretrain_planner(
    agent,
    env,
    n_episodes: int = 200,
    n_epochs: int = 50,
    batch_size: int = 256,
    history_len: int = 60,
    lr: float = 1e-3,
    device: str = "cpu",
) -> float:
    """Phase 1 of Exp 17: pre-train planner to encode the first observation.

    Collects random-policy rollouts, then trains planner + future_predictor
    to predict the first observation from the plan_latent at every timestep.
    This gives the LSTM a supervised signal to identify and retain the most
    temporally-persistent feature — bypassing sparse PPO credit assignment.

    After pre-training, freezes planner + future_predictor parameters and
    rebuilds the agent's optimizer to exclude them.

    Returns:
        Final pre-training loss.
    """
    import torch.nn.functional as F

    print(f"\n{'='*60}")
    print("Phase 1: Pre-training planner on random rollouts")
    print(f"{'='*60}")
    print(f"  Episodes: {n_episodes}, Epochs: {n_epochs}, History len: {history_len}")

    # Collect random rollouts
    all_histories = []
    all_first_obs = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        first_obs = state.copy()
        history = deque(maxlen=history_len)
        history.append(state)

        done = False
        while not done:
            action = env.action_space.sample()
            next_state, _, terminated, truncated, _ = env.step(action)
            history.append(next_state)
            state = next_state
            done = terminated or truncated

            # Build padded history (same scheme as collect_rollouts)
            hist_list = list(history)
            if len(hist_list) < history_len:
                hist_list = [hist_list[0]] * (history_len - len(hist_list)) + hist_list

            all_histories.append(np.array(hist_list))
            all_first_obs.append(first_obs)

    histories = torch.FloatTensor(np.array(all_histories)).to(device)
    targets = torch.FloatTensor(np.array(all_first_obs)).to(device)

    n_samples = len(histories)
    print(f"  Collected {n_samples} samples from {n_episodes} episodes")

    # Only optimise planner + future_predictor
    pretrain_params = (
        list(agent.planner.parameters()) + list(agent.future_predictor.parameters())
    )
    optimizer = torch.optim.Adam(pretrain_params, lr=lr)

    avg_loss = 0.0
    for epoch in range(n_epochs):
        perm = torch.randperm(n_samples, device="cpu")
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n_samples, batch_size):
            batch_idx = perm[i : i + batch_size]
            batch_hist = histories[batch_idx]
            batch_target = targets[batch_idx]

            plan_latent, _ = agent.planner(batch_hist)
            predicted = agent.future_predictor(plan_latent)
            loss = F.mse_loss(predicted, batch_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"  Epoch {epoch:3d}/{n_epochs}: loss = {avg_loss:.6f}")

    # Freeze planner + future_predictor
    for param in pretrain_params:
        param.requires_grad = False

    trainable = [p for p in agent.parameters() if p.requires_grad]
    agent.optimizer = torch.optim.Adam(
        trainable, lr=agent.optimizer.defaults["lr"]
    )

    n_frozen = sum(p.numel() for p in pretrain_params)
    n_trainable = sum(p.numel() for p in trainable)
    print(f"\n  Planner frozen: {n_frozen:,} params")
    print(f"  Trainable (controller + value_head): {n_trainable:,} params")
    print(f"  Phase 1 complete. Final loss: {avg_loss:.6f}\n")

    return avg_loss


def train(
    agent,
    env,
    eval_env,
    n_iterations: int = 1000,
    n_steps_per_iter: int = 2048,
    n_epochs: int = 10,
    batch_size: int = 64,
    gamma: float = 0.99,
    lambda_: float = 0.95,
    epsilon: float = 0.2,
    c1: float = 0.5,
    c2: float = 0.01,
    c3: float = 0.1,
    c4: float = 0.1,
    history_len: int = 20,
    eval_frequency: int = 10,
    n_eval_episodes: int = 10,
    device: str = "cpu",
    log_wandb: bool = False,
    save_frequency: int = 100,
    save_path: str = "checkpoints",
):
    """
    Main training loop.

    Args:
        agent: agent to train
        env: training environment
        eval_env: evaluation environment
        n_iterations: number of training iterations
        n_steps_per_iter: steps to collect per iteration
        n_epochs: PPO epochs per iteration
        batch_size: mini-batch size
        gamma: discount factor
        lambda_: GAE lambda
        epsilon: PPO clip parameter
        c1: value loss coefficient
        c2: entropy coefficient
        c3: auxiliary loss coefficient
        history_len: state history length
        eval_frequency: evaluate every N iterations
        n_eval_episodes: number of evaluation episodes
        device: torch device
        log_wandb: whether to log to wandb
        save_frequency: save checkpoint every N iterations
        save_path: path to save checkpoints
    """

    import os

    os.makedirs(save_path, exist_ok=True)

    best_reward = -float("inf")
    start_time = time.time()

    for iteration in range(n_iterations):
        iter_start = time.time()

        # Collect rollouts
        rollouts = collect_rollouts(
            agent, env, n_steps_per_iter, history_len=history_len, device=device
        )

        # Compute advantages
        advantages, returns = compute_gae(
            rollouts["rewards"],
            rollouts["values"],
            rollouts["dones"],
            gamma=gamma,
            lambda_=lambda_,
        )

        # Update policy
        losses = update_policy(
            agent,
            rollouts,
            advantages,
            returns,
            n_epochs=n_epochs,
            batch_size=batch_size,
            epsilon=epsilon,
            c1=c1,
            c2=c2,
            c3=c3,
            c4=c4,
            device=device,
        )

        # Compute rollout statistics
        n_episodes = len(rollouts["episode_rewards"])
        mean_episode_reward = (
            np.mean(rollouts["episode_rewards"]) if n_episodes > 0 else 0.0
        )

        iter_time = time.time() - iter_start

        # Logging
        if iteration % eval_frequency == 0:
            eval_metrics = evaluate(
                agent,
                eval_env,
                n_episodes=n_eval_episodes,
                history_len=history_len,
                device=device,
            )

            elapsed_time = time.time() - start_time

            print(f"\n{'='*60}")
            print(f"Iteration {iteration}/{n_iterations}")
            print(f"Time: {elapsed_time:.1f}s (iter: {iter_time:.2f}s)")
            print(f"{'='*60}")
            print(f"Training:")
            print(f"  Episodes: {n_episodes}")
            print(f"  Mean Reward: {mean_episode_reward:.2f}")
            print(f"Evaluation:")
            print(
                f"  Mean Reward: {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}"
            )
            print(f"  Mean Length: {eval_metrics['mean_length']:.1f}")
            print(
                f"  Range: [{eval_metrics['min_reward']:.1f}, {eval_metrics['max_reward']:.1f}]"
            )
            print(f"Losses:")
            for key, value in losses.items():
                print(f"  {key}: {value:.4f}")

            # Save best model
            if eval_metrics["mean_reward"] > best_reward:
                best_reward = eval_metrics["mean_reward"]
                torch.save(agent.state_dict(), f"{save_path}/best_model.pt")
                print(f"  🌟 New best model saved! Reward: {best_reward:.2f}")

            # Log to wandb
            if log_wandb:
                log_dict = {
                    "iteration": iteration,
                    "train/mean_episode_reward": mean_episode_reward,
                    "train/n_episodes": n_episodes,
                    "eval/mean_reward": eval_metrics["mean_reward"],
                    "eval/std_reward": eval_metrics["std_reward"],
                    "eval/mean_length": eval_metrics["mean_length"],
                    "time/iteration": iter_time,
                    "time/elapsed": elapsed_time,
                }
                log_dict.update({f"loss/{k}": v for k, v in losses.items()})
                wandb.log(log_dict)

        # Save checkpoint
        if iteration % save_frequency == 0 and iteration > 0:
            torch.save(
                {
                    "iteration": iteration,
                    "agent_state_dict": agent.state_dict(),
                    "optimizer_state_dict": agent.optimizer.state_dict(),
                    "best_reward": best_reward,
                },
                f"{save_path}/checkpoint_{iteration}.pt",
            )

    # Save final model
    torch.save(agent.state_dict(), f"{save_path}/final_model.pt")
    print(f"\n{'='*60}")
    print(f"Training complete! Best reward: {best_reward:.2f}")
    print(f"{'='*60}\n")
    # Machine-parseable result for the autonomous research loop
    print(f"AGENT_RESULT: {best_reward:.2f}")


if __name__ == "__main__":
    # Quick test of training components
    from models import HierarchicalPPOAgent

    print("Testing training components...")

    # Create environment and agent
    env = gym.make("CartPole-v1")
    agent = HierarchicalPPOAgent(state_dim=4, action_dim=2, K=10, history_len=20)

    print("\n1. Testing rollout collection...")
    rollouts = collect_rollouts(agent, env, n_steps=100, history_len=20)
    print(f"   Collected {len(rollouts['states'])} steps")
    print(
        f"   Shapes: states={rollouts['states'].shape}, actions={rollouts['actions'].shape}"
    )
    print(f"   Episodes: {len(rollouts['episode_rewards'])}")

    print("\n2. Testing GAE computation...")
    advantages, returns = compute_gae(
        rollouts["rewards"], rollouts["values"], rollouts["dones"]
    )
    print(f"   Advantages shape: {advantages.shape}")
    print(f"   Returns shape: {returns.shape}")
    print(f"   Advantage mean: {advantages.mean():.4f}, std: {advantages.std():.4f}")

    print("\n3. Testing policy update...")
    losses = update_policy(
        agent, rollouts, advantages, returns, n_epochs=2, batch_size=32
    )
    print(f"   Losses: {losses}")

    print("\n4. Testing evaluation...")
    metrics = evaluate(agent, env, n_episodes=3, history_len=20)
    print(f"   Eval metrics: {metrics}")

    print("\n✅ All training components working!")
