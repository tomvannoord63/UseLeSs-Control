import gymnasium as gym
import minigrid  # registers MiniGrid envs with gymnasium
import numpy as np


class MiniGridFlatObs(gym.ObservationWrapper):
    """
    Flattens MiniGrid's dict observation into a 1D float32 vector.

    MiniGrid returns:
        image:     (7, 7, 3) uint8  — egocentric view (object, colour, state per cell)
        direction: int [0-3]        — which way the agent faces
        mission:   str              — ignored (not useful for RL without language model)

    Output: flat vector of length 7*7*3 + 4 = 151
        - image pixels normalised to [0, 1]
        - direction one-hot encoded (4 dims)

    Usage:
        env = MiniGridFlatObs(gym.make("MiniGrid-DoorKey-6x6-v0"))
        state_dim = env.observation_space.shape[0]  # 151
    """

    # MiniGrid image values: object type 0-10, colour 0-5, state 0-2
    # Normalise by 10 (max object type) to keep all values in [0, 1]
    _IMG_SCALE = 10.0

    def __init__(self, env: gym.Env):
        super().__init__(env)
        img_dim = int(np.prod(env.observation_space["image"].shape))  # 7*7*3 = 147
        flat_dim = img_dim + 4  # + one-hot direction
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(flat_dim,), dtype=np.float32
        )

    def observation(self, obs: dict) -> np.ndarray:
        img = obs["image"].flatten().astype(np.float32) / self._IMG_SCALE
        direction = np.zeros(4, dtype=np.float32)
        direction[int(obs["direction"])] = 1.0
        return np.concatenate([img, direction])


class MemoryFixedStartWrapper(gym.Wrapper):
    """Forces the agent to start at the hallway junction in MiniGrid Memory envs.

    The default env places the agent at a random x position (line 129 in memory.py),
    sometimes in the start room where the hint object is directly visible in the
    egocentric view. A memoryless MLP exploits this: it acts on the hint at t=0
    before the hint leaves the field of view, achieving ~0.70 success without any
    recurrent memory.

    This wrapper forces the agent to start one step before the junction (far end of
    the hallway), where it can see both split-arm objects but NOT the start room hint.
    Any correct policy must:
      1. Navigate left to the start room (~hallway_end steps)
      2. Observe and memorise the hint object
      3. Navigate right to the split and choose the matching arm

    A memoryless MLP provably cannot exceed 0.5 from this starting position.
    Apply BELOW MiniGridFlatObs:
        env = MiniGridFlatObs(MemoryFixedStartWrapper(gym.make("MiniGrid-MemoryS13-v0")))
    """

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        inner = self.env.unwrapped
        # hallway_end = width - 3 (see memory.py _gen_grid), place agent one step before it
        hallway_end = inner.width - 3
        inner.agent_pos = np.array([hallway_end - 1, inner.height // 2])
        inner.agent_dir = 0  # facing right (east), towards the split
        obs = inner.gen_obs()
        return obs, info


def make_minigrid(env_id: str, **kwargs) -> gym.Env:
    """Convenience factory: wrap any MiniGrid env for use with the existing pipeline."""
    return MiniGridFlatObs(gym.make(env_id, **kwargs))


class DiscreteOneHot(gym.ObservationWrapper):
    """Converts a Discrete(n) observation to a one-hot float32 vector of length n.

    POPGym tasks like RepeatFirst use Discrete observations; our pipeline expects
    a 1D Box. This wrapper makes them compatible with zero other changes.

    Usage:
        env = DiscreteOneHot(gym.make("popgym-RepeatFirstEasy-v0"))
        state_dim = env.observation_space.shape[0]  # == n_tokens
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, gym.spaces.Discrete), (
            f"DiscreteOneHot requires Discrete obs, got {type(env.observation_space)}"
        )
        n = env.observation_space.n
        self.n = n
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(int(n),), dtype=np.float32
        )

    def observation(self, obs) -> np.ndarray:
        one_hot = np.zeros(self.n, dtype=np.float32)
        one_hot[int(obs)] = 1.0
        return one_hot


def make_repeat_first(difficulty: str = "Easy") -> gym.Env:
    """RepeatFirst POPGym env with one-hot observation encoding.

    Agent observes a random token at t=0; must repeat that token at every
    subsequent step. Current-step token is irrelevant — pure memory task.
    Reward: +0.020 if action == first_token, -0.020 otherwise.
    Chance baseline (memoryless MLP): ~-0.50/episode (1/n_tokens accuracy).
    Perfect memory (LSTM): ~+1.0/episode.

    Args:
        difficulty: "Easy" | "Medium" | "Hard"
    """
    from popgym.envs import RepeatFirstEasy, RepeatFirstMedium, RepeatFirstHard
    cls = {"Easy": RepeatFirstEasy, "Medium": RepeatFirstMedium, "Hard": RepeatFirstHard}[difficulty]
    return DiscreteOneHot(cls())


class RunningNormalize(gym.Wrapper):
    """Running observation normalization and optional reward scaling.

    Tracks a running mean/variance of observations and normalizes them to
    approximately zero mean, unit variance. Applied identically to all agents
    so comparisons remain fair.

    For rewards, applies a running variance estimate to scale rewards to
    roughly unit variance (no mean subtraction — preserves sign/incentive).

    Standard practice for continuous-action PPO (Andrychowicz et al. 2021,
    "What Matters In On-Policy Reinforcement Learning?").
    """

    def __init__(self, env: gym.Env, norm_obs=True, norm_reward=True,
                 clip_obs=10.0, clip_reward=10.0, gamma=0.99, epsilon=1e-8):
        super().__init__(env)
        self.norm_obs = norm_obs
        self.norm_reward = norm_reward
        self.clip_obs = clip_obs
        self.clip_reward = clip_reward
        self.epsilon = epsilon

        # Observation running stats
        obs_shape = env.observation_space.shape
        self.obs_mean = np.zeros(obs_shape, dtype=np.float64)
        self.obs_var = np.ones(obs_shape, dtype=np.float64)
        self.obs_count = 0

        # Reward running stats (scalar)
        self.ret = 0.0  # discounted return estimate
        self.gamma = gamma
        self.rew_var = 1.0
        self.rew_count = 0

    def _update_obs_stats(self, obs):
        self.obs_count += 1
        if self.obs_count == 1:
            self.obs_mean = obs.astype(np.float64)
            self.obs_var = np.zeros_like(self.obs_mean)
        else:
            delta = obs - self.obs_mean
            self.obs_mean += delta / self.obs_count
            delta2 = obs - self.obs_mean
            self.obs_var += (delta * delta2 - self.obs_var) / self.obs_count

    def _update_rew_stats(self, reward):
        self.ret = self.ret * self.gamma + reward
        self.rew_count += 1
        if self.rew_count == 1:
            self.rew_var = self.ret ** 2
        else:
            delta = self.ret ** 2 - self.rew_var
            self.rew_var += delta / self.rew_count

    def _normalize_obs(self, obs):
        if not self.norm_obs or self.obs_count < 2:
            return obs
        std = np.sqrt(self.obs_var + self.epsilon)
        return np.clip((obs - self.obs_mean) / std, -self.clip_obs, self.clip_obs).astype(np.float32)

    def _normalize_reward(self, reward):
        if not self.norm_reward or self.rew_count < 2:
            return reward
        std = np.sqrt(self.rew_var + self.epsilon)
        return np.clip(reward / std, -self.clip_reward, self.clip_reward)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.ret = 0.0
        self._update_obs_stats(obs)
        return self._normalize_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._update_obs_stats(obs)
        self._update_rew_stats(reward)
        if terminated or truncated:
            self.ret = 0.0
        return self._normalize_obs(obs), self._normalize_reward(reward), terminated, truncated, info


def make_memory_unbiased(env_id: str = "MiniGrid-MemoryS13-v0", **kwargs) -> gym.Env:
    """Memory env with fixed start position, eliminating the memoryless-MLP shortcut.

    Forces the agent to start at the junction end of the hallway rather than a
    random position (which sometimes places it in the start room with the hint
    immediately visible). With this wrapper, MLP baseline should plateau near 0.5.
    """
    return MiniGridFlatObs(MemoryFixedStartWrapper(gym.make(env_id, **kwargs)))
