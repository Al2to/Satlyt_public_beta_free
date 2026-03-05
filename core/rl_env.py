"""
Phase 3: Gymnasium-compatible RL environment for multi-hop satellite routing.

The environment simulates stepping through a satellite constellation tick-by-tick.
At each step, the agent selects the next-hop node from a set of visible candidates.
An episode terminates when the destination is reached or the hop cap is exceeded.

Reward design:
    +1.0   reaching the destination
    +0.3   per hop that makes progress (closer to dst)
    -0.5   per hop that does NOT make progress
    -1.0   timeout (hop cap exceeded)
    -0.1   per-hop cost penalising latency
"""

import numpy as np
import pandas as pd
import logging
from typing import Optional, Dict, Any, Tuple, List

logger = logging.getLogger(__name__)

try:
    import gymnasium as gym
    from gymnasium import spaces
    HAS_GYM = True
except ImportError:
    try:
        import gym
        from gym import spaces
        HAS_GYM = True
    except ImportError:
        HAS_GYM = False
        logger.warning("gymnasium/gym not installed. RL environment unavailable.")

# ---------------------------------------------------------------------------
# Constants / reward shaping
# ---------------------------------------------------------------------------

REWARD_DESTINATION_REACHED = 1.0
REWARD_PROGRESS_HOP = 0.3
REWARD_NO_PROGRESS_HOP = -0.5
REWARD_TIMEOUT = -1.0
REWARD_PER_HOP_COST = -0.1


class SatelliteRoutingEnv:
    """
    RL environment for multi-hop satellite routing.

    Observation space:
        A 1-D float vector encoding the current node's features,
        the destination-relative features, and optionally the
        GNN embedding of the current node.

    Action space:
        Discrete(max_candidates). The agent picks index i from the
        list of available candidates at the current node.
        Invalid actions (index >= num_candidates) are clipped.
    """

    def __init__(
        self,
        episode_df: pd.DataFrame,
        episode: int,
        tick_idx: int,
        src: str,
        dst: str,
        hop_cap: int = 6,
        max_candidates: int = 20,
        node_feature_cols: Optional[List[str]] = None,
        feature_scaler=None,
    ):
        """
        Args:
            episode_df: Full episode DataFrame.
            episode: Episode index.
            tick_idx: Tick to operate on.
            src: Source satellite name.
            dst: Destination satellite name.
            hop_cap: Maximum hops allowed.
            max_candidates: Max # of candidates (pads/truncates).
            node_feature_cols: Columns used for per-candidate feature vector.
        """
        self.episode_df = episode_df
        self.episode = episode
        self.tick_idx = tick_idx
        self.src_start = src
        self.dst = dst
        self.hop_cap = hop_cap
        self.max_candidates = max_candidates
        self.node_feature_cols = node_feature_cols or [
            "cand_to_dst_km", "delta_dst_km",
            "cand_cpu_load", "cand_compute_queue",
            "snr_dB", "delay_s",
        ]

        # Pre-filter tick data
        self.tick_df = episode_df[
            (episode_df["episode"] == episode) & (episode_df["tick_idx"] == tick_idx)
        ].copy()

        obs_dim = len(self.node_feature_cols) + 2  # +2 for distance-to-dst, hop_count
        self.observation_space_shape = (obs_dim,)
        self.action_space_n = max_candidates
        self.feature_scaler = feature_scaler  # Optional FeatureScaler for normalization

        # State
        self.current_node: str = src
        self.hop_count: int = 0
        self.visited: List[str] = []
        self.done: bool = False
        self.path: List[str] = []

    # ------------------------------------------------------------------
    # Gym-like API
    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.current_node = self.src_start
        self.hop_count = 0
        self.visited = [self.src_start]
        self.done = False
        self.path = [self.src_start]
        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Take action (select next-hop candidate by index).

        Returns:
            obs, reward, done, info
        """
        if self.done:
            return self._get_obs(), 0.0, True, {"reason": "already_done"}

        candidates = self._get_candidates()
        if len(candidates) == 0:
            self.done = True
            return self._get_obs(), REWARD_TIMEOUT, True, {"reason": "no_candidates"}

        # Clip action to valid range
        action = min(action, len(candidates) - 1)
        chosen = candidates.iloc[action]
        next_node = chosen["candidate"]

        # Calculate progress
        self_to_dst = chosen.get("self_to_dst_km", 0.0)
        cand_to_dst = chosen.get("cand_to_dst_km", 0.0)
        made_progress = cand_to_dst < self_to_dst

        # Move
        self.current_node = next_node
        self.hop_count += 1
        self.visited.append(next_node)
        self.path.append(next_node)

        # Check termination
        if next_node == self.dst:
            self.done = True
            reward = REWARD_DESTINATION_REACHED + REWARD_PER_HOP_COST
            return self._get_obs(), reward, True, {"reason": "destination_reached", "hops": self.hop_count}

        if self.hop_count >= self.hop_cap:
            self.done = True
            return self._get_obs(), REWARD_TIMEOUT, True, {"reason": "hop_cap", "hops": self.hop_count}

        # Intermediate reward
        reward = (REWARD_PROGRESS_HOP if made_progress else REWARD_NO_PROGRESS_HOP) + REWARD_PER_HOP_COST
        return self._get_obs(), reward, False, {"hops": self.hop_count, "progress": made_progress}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_candidates(self) -> pd.DataFrame:
        """Return candidates reachable from the current node at this tick."""
        cands = self.tick_df[self.tick_df["src"] == self.current_node].copy()
        # Optionally filter out already-visited nodes to prevent loops
        cands = cands[~cands["candidate"].isin(self.visited)]
        return cands.head(self.max_candidates).reset_index(drop=True)

    def _get_obs(self) -> np.ndarray:
        """Build observation vector for current state."""
        candidates = self._get_candidates()

        if len(candidates) == 0:
            return np.zeros(self.observation_space_shape, dtype=np.float32)

        # Use the first candidate row's self-features as proxy for current node
        row = candidates.iloc[0]
        obs_parts = []

        for col in self.node_feature_cols:
            obs_parts.append(float(row.get(col, 0.0)))

        # Append normalised hop count and distance-to-dst
        obs_parts.append(self.hop_count / max(self.hop_cap, 1))
        obs_parts.append(float(row.get("self_to_dst_km", 0.0)) / 10000.0)

        obs = np.array(obs_parts, dtype=np.float32)

        # Normalize if scaler available (Fix #6)
        if self.feature_scaler is not None:
            try:
                obs[:len(self.node_feature_cols)] = self.feature_scaler.transform_array(
                    obs[:len(self.node_feature_cols)], self.node_feature_cols
                )
            except Exception:
                pass  # Graceful fallback to raw values

        return obs

    def get_candidate_features(self) -> np.ndarray:
        """
        Return a (max_candidates, feat_dim) array of candidate features.
        Padded with zeros if fewer candidates exist.
        """
        candidates = self._get_candidates()
        feat_dim = len(self.node_feature_cols)
        result = np.zeros((self.max_candidates, feat_dim), dtype=np.float32)

        for i, (_, row) in enumerate(candidates.iterrows()):
            if i >= self.max_candidates:
                break
            for j, col in enumerate(self.node_feature_cols):
                result[i, j] = float(row.get(col, 0.0))

        return result

    @property
    def num_candidates(self) -> int:
        """Number of valid candidates at the current node."""
        return len(self._get_candidates())
