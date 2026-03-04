"""
Phase 3: Actor-Critic RL agent for learned multi-hop satellite routing.

Implements a simple Actor-Critic (A2C-style) agent that learns to select
next-hop satellites using policy gradients. The actor outputs a probability
distribution over candidates, and the critic estimates state value.

This agent is designed to work with the SatelliteRoutingEnv from rl_env.py
and optionally with GNN node embeddings from gnn_encoder.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import logging
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from collections import deque

logger = logging.getLogger(__name__)


class ActorCritic(nn.Module):
    """
    Actor-Critic network for satellite routing.

    Actor: Maps (state, candidate_features) -> action probabilities
    Critic: Maps state -> scalar value estimate

    Architecture:
        Shared encoder -> Actor head (softmax over candidates)
                       -> Critic head (scalar value)
    """

    def __init__(
        self,
        state_dim: int = 8,
        candidate_feat_dim: int = 6,
        max_candidates: int = 20,
        hidden_dim: int = 128,
        gnn_embed_dim: int = 0,
    ):
        """
        Args:
            state_dim: Dimension of state observation vector.
            candidate_feat_dim: Dimension of per-candidate feature vector.
            max_candidates: Maximum number of candidates.
            hidden_dim: Hidden layer width.
            gnn_embed_dim: If > 0, expect GNN embeddings concatenated to state.
        """
        super().__init__()
        self.max_candidates = max_candidates

        total_state_dim = state_dim + gnn_embed_dim

        # Shared state encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(total_state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        # Candidate scorer: scores each candidate given encoded state
        self.candidate_scorer = nn.Sequential(
            nn.Linear(hidden_dim // 2 + candidate_feat_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Critic head
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        candidate_features: torch.Tensor,
        num_valid: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            state: (state_dim,) or (batch, state_dim) state observation
            candidate_features: (max_candidates, candidate_feat_dim) features
            num_valid: Number of actually valid candidates (rest are padding)

        Returns:
            action_probs: (max_candidates,) softmax probabilities
            value: scalar state value estimate
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)

        # Encode state
        state_enc = self.state_encoder(state)  # (1, hidden_dim//2)

        # Score each candidate
        state_expanded = state_enc.expand(self.max_candidates, -1)  # (max_cand, hidden_dim//2)
        combined = torch.cat([state_expanded, candidate_features], dim=-1)
        scores = self.candidate_scorer(combined).squeeze(-1)  # (max_candidates,)

        # Mask invalid candidates
        mask = torch.full((self.max_candidates,), float("-inf"))
        mask[:num_valid] = 0.0
        masked_scores = scores + mask

        action_probs = F.softmax(masked_scores, dim=-1)

        # Critic value
        value = self.critic_head(state_enc).squeeze()

        return action_probs, value


class RLRoutingAgent:
    """
    Training wrapper for the Actor-Critic agent.

    Collects trajectories from the SatelliteRoutingEnv and updates
    the policy using REINFORCE with baseline (advantage actor-critic).
    """

    def __init__(
        self,
        state_dim: int = 8,
        candidate_feat_dim: int = 6,
        max_candidates: int = 20,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        gnn_embed_dim: int = 0,
    ):
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_candidates = max_candidates

        self.network = ActorCritic(
            state_dim=state_dim,
            candidate_feat_dim=candidate_feat_dim,
            max_candidates=max_candidates,
            hidden_dim=hidden_dim,
            gnn_embed_dim=gnn_embed_dim,
        )
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

        # Episode buffer
        self.log_probs: List[torch.Tensor] = []
        self.values: List[torch.Tensor] = []
        self.rewards: List[float] = []
        self.entropies: List[torch.Tensor] = []

        # Tracking
        self.episode_rewards = deque(maxlen=100)
        self.training_step = 0

    def select_action(
        self, state: np.ndarray, candidate_features: np.ndarray, num_valid: int
    ) -> int:
        """
        Select action using current policy.

        Args:
            state: Observation from environment.
            candidate_features: (max_candidates, feat_dim) array.
            num_valid: Number of valid candidates.

        Returns:
            Selected action index.
        """
        state_t = torch.tensor(state, dtype=torch.float32)
        cand_t = torch.tensor(candidate_features, dtype=torch.float32)

        action_probs, value = self.network(state_t, cand_t, num_valid)

        # Sample action
        dist = torch.distributions.Categorical(action_probs)
        action = dist.sample()

        self.log_probs.append(dist.log_prob(action))
        self.values.append(value)
        self.entropies.append(dist.entropy())

        return action.item()

    def store_reward(self, reward: float) -> None:
        """Store reward for the current step."""
        self.rewards.append(reward)

    def update(self) -> Dict[str, float]:
        """
        Perform policy update using collected trajectory.

        Returns:
            Dictionary with loss components for logging.
        """
        if len(self.rewards) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # Compute returns
        returns = []
        R = 0.0
        for r in reversed(self.rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        returns = torch.tensor(returns, dtype=torch.float32)

        # Normalize returns
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Compute losses
        policy_loss = 0.0
        value_loss = 0.0
        entropy_sum = 0.0

        for log_prob, value, ret, entropy in zip(
            self.log_probs, self.values, returns, self.entropies
        ):
            advantage = ret - value.detach()
            policy_loss -= log_prob * advantage
            value_loss += F.mse_loss(value, ret)
            entropy_sum += entropy

        total_loss = (
            policy_loss
            + self.value_coef * value_loss
            - self.entropy_coef * entropy_sum
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
        self.optimizer.step()

        self.training_step += 1
        ep_reward = sum(self.rewards)
        self.episode_rewards.append(ep_reward)

        # Clear buffers
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.entropies.clear()

        return {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "entropy": float(entropy_sum),
            "episode_reward": ep_reward,
            "avg_reward_100": float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0,
        }

    def save(self, path: Path) -> None:
        """Save agent state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "training_step": self.training_step,
        }, path)
        logger.info(f"RL agent saved to {path} (step {self.training_step})")

    @classmethod
    def load(cls, path: Path, **kwargs) -> "RLRoutingAgent":
        """Load agent from checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        agent = cls(**kwargs)
        agent.network.load_state_dict(checkpoint["network"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.training_step = checkpoint.get("training_step", 0)
        logger.info(f"RL agent loaded from {path} (step {agent.training_step})")
        return agent


def train_rl_agent(
    agent: RLRoutingAgent,
    episode_df,
    episodes: List[int],
    ticks: List[int],
    pairs: List[Tuple[str, str]],
    hop_cap: int = 6,
    num_episodes: int = 1000,
    log_interval: int = 50,
) -> List[Dict[str, float]]:
    """
    Training loop: run the agent through random routing scenarios.

    Args:
        agent: The RL agent to train.
        episode_df: Full dataset DataFrame.
        episodes: List of episode indices to sample from.
        ticks: List of tick indices to sample from.
        pairs: List of (src, dst) pairs to sample from.
        hop_cap: Maximum hops.
        num_episodes: Number of training episodes.
        log_interval: How often to log progress.

    Returns:
        List of per-episode training metrics.
    """
    from .rl_env import SatelliteRoutingEnv

    history = []

    for ep_idx in range(num_episodes):
        # Sample a random scenario
        episode = int(np.random.choice(episodes))
        tick = int(np.random.choice(ticks))
        src, dst = pairs[np.random.randint(len(pairs))]

        env = SatelliteRoutingEnv(
            episode_df=episode_df,
            episode=episode,
            tick_idx=tick,
            src=src,
            dst=dst,
            hop_cap=hop_cap,
            max_candidates=agent.max_candidates,
        )

        obs = env.reset()
        done = False

        while not done:
            cand_feats = env.get_candidate_features()
            n_valid = env.num_candidates

            if n_valid == 0:
                break

            action = agent.select_action(obs, cand_feats, n_valid)
            obs, reward, done, info = env.step(action)
            agent.store_reward(reward)

        metrics = agent.update()
        metrics["hops"] = env.hop_count
        metrics["reached_dst"] = env.current_node == dst
        history.append(metrics)

        if (ep_idx + 1) % log_interval == 0:
            avg_rew = np.mean([h["episode_reward"] for h in history[-log_interval:]])
            reach_rate = np.mean([h["reached_dst"] for h in history[-log_interval:]])
            logger.info(
                f"[RL Train] Episode {ep_idx+1}/{num_episodes} | "
                f"Avg Reward: {avg_rew:.3f} | Reach Rate: {reach_rate:.1%}"
            )

    return history
