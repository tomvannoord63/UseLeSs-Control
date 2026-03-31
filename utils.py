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


def make_minigrid(env_id: str, **kwargs) -> gym.Env:
    """Convenience factory: wrap any MiniGrid env for use with the existing pipeline."""
    return MiniGridFlatObs(gym.make(env_id, **kwargs))
