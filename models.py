from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


class TanhNormal:
    """Squashed Gaussian distribution: Normal + tanh rescaled to [low, high]."""

    def __init__(self, mean, log_std, action_low, action_high):
        self.normal = Normal(mean, log_std.exp())
        self.action_low = action_low
        self.action_high = action_high

    def _squash(self, x):
        """tanh then rescale from [-1, 1] to [low, high]."""
        t = torch.tanh(x)
        return self.action_low + (t + 1) * 0.5 * (self.action_high - self.action_low)

    def _unsquash(self, action):
        """Invert rescaling + tanh to get pre-squash value."""
        t = (action - self.action_low) / (self.action_high - self.action_low) * 2 - 1
        return torch.atanh(t.clamp(-0.999, 0.999))

    def sample(self):
        x = self.normal.rsample()
        return self._squash(x)

    @property
    def mean_action(self):
        return self._squash(self.normal.mean)

    def log_prob(self, action):
        x = self._unsquash(action)
        lp = self.normal.log_prob(x)
        # Jacobian correction for tanh squashing and rescaling
        lp -= torch.log(1 - torch.tanh(x).pow(2) + 1e-6)
        lp -= torch.log((self.action_high - self.action_low) * 0.5 + 1e-6)
        # Clamp to prevent extreme log-probs from blowing up the PPO ratio
        return lp.sum(dim=-1).clamp(min=-20.0)  # sum across action dims

    def entropy(self):
        # Approximate: use Normal entropy (exact is intractable with tanh)
        return self.normal.entropy().sum(dim=-1)


def make_dist(raw_output, continuous, action_low=None, action_high=None):
    """Create action distribution from network output."""
    if not continuous:
        return Categorical(logits=raw_output)
    mean, log_std = raw_output.chunk(2, dim=-1)
    # Clamp for numerical stability; replace any NaN with 0
    mean = torch.nan_to_num(mean, nan=0.0)
    log_std = torch.nan_to_num(log_std, nan=0.0).clamp(-5, 2)
    return TanhNormal(mean, log_std, action_low, action_high)


class SlowPlanner(nn.Module):
    """
    LSTM-based planner that processes state history to produce plan embeddings.
    Operates at low frequency (e.g., every K timesteps).
    """

    def __init__(self, state_dim=4, hidden_dim=128, latent_dim=64, num_layers=2):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.lstm = nn.LSTM(
            input_size=state_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        self.to_latent = nn.Sequential(nn.Linear(hidden_dim, latent_dim), nn.ReLU())

    def forward(self, state_history, hidden_state=None):
        """
        Args:
            state_history: [batch_size, seq_len, state_dim]
            hidden_state: optional (h, c) tuple to initialise LSTM from
        Returns:
            plan_latent: [batch_size, latent_dim]
            hidden_state: (h, c) tuple — LSTM hidden state after processing
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(state_history, hidden_state)

        # Use final hidden state
        final_hidden = hidden[-1]  # [batch_size, hidden_dim]

        # Project to latent space
        plan_latent = self.to_latent(final_hidden)

        return plan_latent, (hidden, cell)


class FastController(nn.Module):
    """
    MLP-based controller that takes current state + plan latent
    and outputs action distribution.
    Operates at high frequency (every timestep).
    """

    def __init__(self, state_dim=4, latent_dim=64, action_dim=2, hidden_dims=[128, 64], continuous=False):
        super().__init__()
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.continuous = continuous

        # Gate: state determines how much of the plan to use
        # Forces the controller to explicitly modulate plan influence
        # rather than learning to zero-weight plan dimensions passively
        self.plan_gate = nn.Linear(state_dim, latent_dim)

        # Build network
        layers = []
        input_dim = state_dim + latent_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        output_dim = 2 * action_dim if continuous else action_dim
        layers.append(nn.Linear(input_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, state, plan_latent):
        """
        Args:
            state: [batch_size, state_dim]
            plan_latent: [batch_size, latent_dim]
        Returns:
            action_logits: [batch_size, action_dim]
        """
        gate = torch.sigmoid(self.plan_gate(state))
        x = torch.cat([state, gate * plan_latent], dim=-1)
        action_logits = self.net(x)
        return action_logits


class HierarchicalPPOAgent(nn.Module):
    """
    Complete hierarchical PPO agent combining slow planner and fast controller.
    """

    def __init__(
        self,
        state_dim=4,
        action_dim=2,
        latent_dim=64,
        planner_hidden=128,
        controller_hidden=[128, 64],
        K=10,
        history_len=20,
        lr=3e-4,
        continuous=False,
        action_low=None,
        action_high=None,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.K = K  # Planner update frequency
        self.history_len = history_len
        self.carry_hidden = False  # toggled via --carry-hidden flag
        self.continuous = continuous

        if continuous and action_low is not None:
            self.register_buffer("action_low", action_low)
            self.register_buffer("action_high", action_high)
        else:
            self.action_low = None
            self.action_high = None

        # Components
        self.planner = SlowPlanner(state_dim, planner_hidden, latent_dim)
        self.controller = FastController(
            state_dim, latent_dim, action_dim, controller_hidden, continuous=continuous
        )

        # Value function (shared planner, separate head)
        self.value_head = nn.Sequential(
            nn.Linear(state_dim + latent_dim, 128), nn.ReLU(), nn.Linear(128, 1)
        )

        # Auxiliary future predictor
        self.future_predictor = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, state_dim)
        )

        # Optimizer
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        # Internal state for rollouts
        self.plan_latent = None
        self.time_since_plan = K  # Force update on first call

    def reset(self):
        """Reset internal state (call at episode start)."""
        self.plan_latent = None
        self.time_since_plan = self.K
        self.hidden_state = None  # LSTM (h, c) carried across K-step calls
        self.recent_obs = []      # observations since last plan update

    def act(self, state, state_history, deterministic=False):
        """
        Select action given current state and history.

        Args:
            state: [batch_size, state_dim] or [state_dim]
            state_history: [batch_size, history_len, state_dim] or [history_len, state_dim]
            deterministic: if True, select argmax action

        Returns:
            action: selected action(s)
            log_prob: log probability of action
            entropy: entropy of action distribution
        """
        # Handle single state case
        single_state = False
        if state.dim() == 1:
            state = state.unsqueeze(0)
            state_history = state_history.unsqueeze(0)
            single_state = True

        # Update plan if needed
        if self.time_since_plan >= self.K:
            if self.carry_hidden and self.hidden_state is not None:
                # Feed only recent observations through LSTM, continuing from saved hidden state
                recent = torch.FloatTensor(np.array(self.recent_obs)).unsqueeze(0).to(state.device) if self.recent_obs else state_history
                self.plan_latent, self.hidden_state = self.planner(recent, self.hidden_state)
            else:
                # Default: process full history window from scratch
                self.plan_latent, self.hidden_state = self.planner(state_history)
            self.time_since_plan = 0
            self.recent_obs = []  # reset after plan update

        # Get action distribution
        raw_output = self.controller(state, self.plan_latent)
        dist = make_dist(raw_output, self.continuous, self.action_low, self.action_high)

        if deterministic:
            action = dist.mean_action if self.continuous else raw_output.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        self.time_since_plan += 1

        # Track observations for next carry-hidden plan update
        if self.carry_hidden:
            self.recent_obs.append(state.squeeze(0).cpu().numpy())

        # Handle single state case
        if single_state:
            action = action.squeeze(0)
            log_prob = log_prob.squeeze(0)
            entropy = entropy.squeeze(0)

        return action, log_prob, entropy

    def get_value(self, state, plan_latent=None):
        """
        Compute value function.

        Args:
            state: [batch_size, state_dim]
            plan_latent: [batch_size, latent_dim] or None (use cached)

        Returns:
            value: [batch_size, 1] or [batch_size]
        """
        if plan_latent is None:
            plan_latent = self.plan_latent

        x = torch.cat([state, plan_latent], dim=-1)
        value = self.value_head(x).squeeze(-1)
        return value

    def compute_loss(
        self,
        states,
        actions,
        old_log_probs,
        advantages,
        returns,
        state_histories,
        plan_update_masks,
        stored_plan_latents,
        episode_ids,
        timesteps,
        epsilon=0.2,
        c1=0.5,
        c2=0.04,  # increased from 0.01 to prevent policy collapse via overconfidence
        c3=0.1,
        c4=0.0,   # curvature regularization — disabled by default (Exp 16: harmful on memory tasks)
        stored_hidden_states=None,  # list of (h, c) tuples or None; used with carry_hidden
    ):
        """
        Compute PPO loss with auxiliary losses.

        Args:
            states: [batch_size, state_dim]
            actions: [batch_size]
            old_log_probs: [batch_size]
            advantages: [batch_size]
            returns: [batch_size]
            state_histories: [batch_size, history_len, state_dim]
            plan_update_masks: [batch_size] boolean array
            stored_plan_latents: [batch_size, latent_dim]
            episode_ids: [batch_size] episode ID for each sample
            timesteps: [batch_size] timestep within episode for each sample
            epsilon: PPO clipping parameter
            c1: value loss coefficient
            c2: entropy coefficient
            c3: auxiliary loss coefficient

        Returns:
            total_loss: scalar loss
            info: dict of loss components
        """
        batch_size = len(states)

        # Start with stored plan latents
        plan_latents = stored_plan_latents.clone()

        # Recompute plans for samples where plan was updated
        # This ensures gradients flow through planner
        update_indices = torch.where(plan_update_masks)[0]
        if len(update_indices) > 0:
            if stored_hidden_states is not None and self.carry_hidden:
                # carry_hidden mode: recompute each plan from its stored hidden state
                # and the recent observations (stored in state_histories for these samples).
                # Fall back to full history for episode starts (hidden_state is None).
                fallback_indices = []
                for i, idx in enumerate(update_indices):
                    idx_val = idx.item()
                    hs = stored_hidden_states[idx_val]
                    if hs is None:
                        fallback_indices.append(idx)
                        continue
                    h_stored, c_stored = hs
                    h_t = h_stored.to(states.device)
                    c_t = c_stored.to(states.device)
                    hist = state_histories[idx : idx + 1]  # [1, seq_len, state_dim]
                    plan, _ = self.planner(hist, (h_t, c_t))
                    plan_latents[idx] = plan.squeeze(0)
                if fallback_indices:
                    fb = torch.stack(fallback_indices)
                    plans, _ = self.planner(state_histories[fb])
                    plan_latents[fb] = plans
            else:
                # Default: recompute from full history window
                updated_plans, _ = self.planner(state_histories[update_indices])
                plan_latents[update_indices] = updated_plans

        # Get action distribution (batched)
        raw_output = self.controller(states, plan_latents)
        dist = make_dist(raw_output, self.continuous, self.action_low, self.action_high)

        new_log_probs = dist.log_prob(actions)
        entropies = dist.entropy()

        # Value function
        values = self.get_value(states, plan_latents)

        # PPO policy loss (clipped)
        ratio = torch.exp((new_log_probs - old_log_probs).clamp(-10, 10))
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # Value loss
        value_loss = F.mse_loss(values, returns)

        # Entropy bonus
        entropy_loss = -entropies.mean()

        # Auxiliary loss: future state prediction
        # Only compute for samples where plan was updated AND the future state
        # (K steps ahead) is in the same episode and present in this batch
        future_pred_loss = torch.tensor(0.0, device=states.device)
        n_future_preds = 0

        # Build a lookup table: (episode_id, timestep) -> batch_index
        state_lookup = {}
        for batch_idx in range(batch_size):
            key = (episode_ids[batch_idx], timesteps[batch_idx])
            state_lookup[key] = batch_idx

        for idx in update_indices:
            # Look for the state K steps ahead in the same episode
            future_key = (episode_ids[idx], timesteps[idx] + self.K)
            if future_key in state_lookup:
                future_idx = state_lookup[future_key]
                pred_future = self.future_predictor(plan_latents[idx : idx + 1])
                target_future = states[future_idx : future_idx + 1]
                future_pred_loss += F.mse_loss(pred_future, target_future)
                n_future_preds += 1

        if n_future_preds > 0:
            future_pred_loss /= n_future_preds

        # Curvature regularization (Exp 16 — Wang et al. 2026 "Temporal Straightening")
        # L_curv = 1 - cosine_sim(v_t, v_{t+1})
        # where v_t = plan[t+K] - plan[t] is the latent "velocity" vector.
        # Straight trajectories: consecutive velocities align (cos_sim=1, loss=0).
        # Curved trajectories: velocities diverge (cos_sim<1, loss>0).
        # For K-step hierarchy specifically: straight trajectories mean a stale plan
        # is a principled linear interpolation of where the latent "should" be.
        #
        # Requires three consecutive plan updates in the same episode (t, t+K, t+2K).
        curv_loss = torch.tensor(0.0, device=states.device)
        n_curv = 0

        # Build lookup: (episode_id, timestep) -> batch_index, for plan-update steps only
        plan_update_lookup = {}
        for idx in update_indices:
            key = (episode_ids[idx], timesteps[idx])
            plan_update_lookup[key] = idx

        for idx in update_indices:
            ep = episode_ids[idx]
            t = timesteps[idx]
            key_next = (ep, t + self.K)
            key_next2 = (ep, t + 2 * self.K)
            if key_next in plan_update_lookup and key_next2 in plan_update_lookup:
                z0 = plan_latents[idx]
                z1 = plan_latents[plan_update_lookup[key_next]]
                z2 = plan_latents[plan_update_lookup[key_next2]]
                v01 = z1 - z0   # latent velocity from t to t+K
                v12 = z2 - z1   # latent velocity from t+K to t+2K
                cos_sim = F.cosine_similarity(v01.unsqueeze(0), v12.unsqueeze(0))
                curv_loss = curv_loss + (1.0 - cos_sim).mean()
                n_curv += 1

        if n_curv > 0:
            curv_loss = curv_loss / n_curv

        # Total loss
        total_loss = (
            policy_loss
            + c1 * value_loss
            + c2 * entropy_loss
            + c3 * future_pred_loss
            + c4 * curv_loss
        )

        # Info dict for logging
        info = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropies.mean().item(),
            "future_pred_loss": future_pred_loss.item(),
            "curv_loss": curv_loss.item(),
            "total_loss": total_loss.item(),
            "ratio_mean": ratio.mean().item(),
            "ratio_std": ratio.std().item(),
            "advantage_mean": advantages.mean().item(),
            "n_plan_updates": len(update_indices),
        }

        return total_loss, info


class BaselineController(nn.Module):
    """
    Baseline: Simple MLP controller without hierarchy.
    For ablation studies.
    """

    def __init__(self, state_dim=4, action_dim=2, hidden_dims=[128, 64], lr=3e-4,
                 continuous=False, action_low=None, action_high=None):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.continuous = continuous

        if continuous and action_low is not None:
            self.register_buffer("action_low", action_low)
            self.register_buffer("action_high", action_high)
        else:
            self.action_low = None
            self.action_high = None

        # Policy network
        layers = []
        input_dim = state_dim
        output_dim = 2 * action_dim if continuous else action_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, output_dim))

        self.policy_net = nn.Sequential(*layers)

        # Value network
        value_layers = []
        input_dim = state_dim
        for hidden_dim in hidden_dims:
            value_layers.append(nn.Linear(input_dim, hidden_dim))
            value_layers.append(nn.ReLU())
            input_dim = hidden_dim
        value_layers.append(nn.Linear(input_dim, 1))

        self.value_net = nn.Sequential(*value_layers)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def reset(self):
        """For compatibility with hierarchical agent."""
        pass

    def act(self, state, state_history=None, deterministic=False):
        """Select action (ignores history)."""
        if state.dim() == 1:
            state = state.unsqueeze(0)
            single = True
        else:
            single = False

        raw_output = self.policy_net(state)
        dist = make_dist(raw_output, self.continuous, self.action_low, self.action_high)

        if deterministic:
            action = dist.mean_action if self.continuous else raw_output.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        if single:
            action = action.squeeze(0)
            log_prob = log_prob.squeeze(0)
            entropy = entropy.squeeze(0)

        return action, log_prob, entropy

    def get_value(self, state, plan_latent=None):
        """Compute value (ignores plan_latent)."""
        value = self.value_net(state).squeeze(-1)
        return value

    def compute_loss(
        self,
        states,
        actions,
        old_log_probs,
        advantages,
        returns,
        epsilon=0.2,
        c1=0.5,
        c2=0.01,
    ):
        """Standard PPO loss."""
        raw_output = self.policy_net(states)
        dist = make_dist(raw_output, self.continuous, self.action_low, self.action_high)

        new_log_probs = dist.log_prob(actions)
        entropies = dist.entropy()

        values = self.get_value(states)

        # PPO losses
        ratio = torch.exp((new_log_probs - old_log_probs).clamp(-10, 10))
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        value_loss = F.mse_loss(values, returns)
        entropy_loss = -entropies.mean()

        total_loss = policy_loss + c1 * value_loss + c2 * entropy_loss

        info = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropies.mean().item(),
            "total_loss": total_loss.item(),
        }

        return total_loss, info


class LSTMBaselineAgent(nn.Module):
    """
    Full-LSTM baseline: LSTM runs every timestep, directly outputting action logits.

    Same parameter budget as HierarchicalPPOAgent (~243k) but no frequency separation —
    the LSTM processes the state history on every single step.

    Used to answer: does the hierarchical model achieve similar task performance
    at K× lower LSTM inference cost? If yes, temporal hierarchy is validated as a
    computationally efficient alternative to always-on recurrence.

    Architecture:
        LSTM(state_dim → hidden_dim) → policy head(hidden_dim → action_dim)
                                      → value head(hidden_dim → 1)
    """

    def __init__(
        self,
        state_dim=4,
        action_dim=2,
        hidden_dim=128,
        history_len=20,
        lr=3e-4,
        continuous=False,
        action_low=None,
        action_high=None,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.history_len = history_len
        self.continuous = continuous

        if continuous and action_low is not None:
            self.register_buffer("action_low", action_low)
            self.register_buffer("action_high", action_high)
        else:
            self.action_low = None
            self.action_high = None

        self.lstm = nn.LSTM(
            input_size=state_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
        )
        policy_output_dim = 2 * action_dim if continuous else action_dim
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, policy_output_dim)
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def reset(self):
        pass  # no cached state — history passed in each call

    def _encode(self, state_history):
        """Run LSTM over history, return final hidden state."""
        _, (hidden, _) = self.lstm(state_history)
        return hidden[-1]  # [batch, hidden_dim]

    def act(self, state, state_history, deterministic=False):
        single = state.dim() == 1
        if single:
            state = state.unsqueeze(0)
            state_history = state_history.unsqueeze(0)

        h = self._encode(state_history)
        raw_output = self.policy_head(h)
        dist = make_dist(raw_output, self.continuous, self.action_low, self.action_high)
        if deterministic:
            action = dist.mean_action if self.continuous else raw_output.argmax(dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        if single:
            action = action.squeeze(0)
            log_prob = log_prob.squeeze(0)
            entropy = entropy.squeeze(0)

        return action, log_prob, entropy

    def get_value(self, state, state_history=None, plan_latent=None):
        # state_history required; plan_latent ignored (signature compat)
        if state_history is None:
            raise ValueError("LSTMBaselineAgent.get_value requires state_history")
        h = self._encode(state_history)
        return self.value_head(h).squeeze(-1)

    def compute_loss(
        self,
        states,
        actions,
        old_log_probs,
        advantages,
        returns,
        state_histories,
        epsilon=0.2,
        c1=0.5,
        c2=0.04,
        # extra kwargs swallowed for interface compatibility with hierarchical agent
        **kwargs,
    ):
        h = self._encode(state_histories)
        raw_output = self.policy_head(h)
        dist = make_dist(raw_output, self.continuous, self.action_low, self.action_high)

        new_log_probs = dist.log_prob(actions)
        entropies = dist.entropy()
        values = self.value_head(h).squeeze(-1)

        ratio = torch.exp((new_log_probs - old_log_probs).clamp(-10, 10))
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = F.mse_loss(values, returns)
        entropy_loss = -entropies.mean()

        total_loss = policy_loss + c1 * value_loss + c2 * entropy_loss

        info = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropies.mean().item(),
            "total_loss": total_loss.item(),
        }
        return total_loss, info


if __name__ == "__main__":
    # Test the models
    print("Testing SlowPlanner...")
    planner = SlowPlanner(state_dim=4, hidden_dim=128, latent_dim=64)
    history = torch.randn(2, 20, 4)  # batch_size=2, seq_len=20, state_dim=4
    plan, hidden_state = planner(history)
    print(f"Plan shape: {plan.shape}")  # Should be [2, 64]
    print(f"Hidden state shapes: h={hidden_state[0].shape}, c={hidden_state[1].shape}")

    print("\nTesting FastController...")
    controller = FastController(state_dim=4, latent_dim=64, action_dim=2)
    state = torch.randn(2, 4)
    action_logits = controller(state, plan)
    print(f"Action logits shape: {action_logits.shape}")  # Should be [2, 2]

    print("\nTesting HierarchicalPPOAgent...")
    agent = HierarchicalPPOAgent(state_dim=4, action_dim=2, K=10)
    agent.reset()

    state = torch.randn(4)
    history = torch.randn(20, 4)
    action, log_prob, entropy = agent.act(state, history)
    print(f"Action: `{action}, Log prob: {log_prob}, Entropy: {entropy}")

    value = agent.get_value(state.unsqueeze(0))
    print(f"Value: {value}")

    print("\nAll model tests passed!")
