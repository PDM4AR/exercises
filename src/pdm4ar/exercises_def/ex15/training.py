"""The given environment loop: epsilon-greedy behaviour, epsilon decay, and greedy evaluation on CliffWalking."""

from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import numpy as np

from pdm4ar.exercises.ex15.agent import TabularAgent
from pdm4ar.exercises.ex15.structures import Step

ENV_NAME = "CliffWalking-v1"
N_ROWS, N_COLS = 4, 12
START = 36
GOAL = 47
OPTIMAL_RETURN = -13.0
"""The shortest path along the cliff edge takes 13 steps at -1 each."""


@dataclass(frozen=True)
class TrainConfig:
    episodes: int = 300
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.97
    epsilon_min: float = 0.01
    gamma: float = 0.99
    learning_rate: float = 0.5
    max_episode_steps: int = 200
    seed: int = 0


def make_env(max_episode_steps: int) -> gym.Env:
    return gym.make(ENV_NAME, max_episode_steps=max_episode_steps)


def epsilon_greedy(agent: TabularAgent, state: int, epsilon: float, rng: np.random.Generator) -> int:
    """With probability epsilon a uniformly random action (the greedy one included), otherwise the greedy one."""
    if rng.random() < epsilon:
        return int(rng.integers(agent.table.shape[1]))
    return agent.greedy_action(state)


def train(agent: TabularAgent, cfg: TrainConfig) -> list[float]:
    """Train ``agent`` in place and return the undiscounted return of every episode."""
    env = make_env(cfg.max_episode_steps)
    rng = np.random.default_rng(cfg.seed)
    epsilon = cfg.epsilon_start
    returns: list[float] = []
    for episode in range(cfg.episodes):
        agent.epsilon = epsilon
        state, _ = env.reset(seed=cfg.seed if episode == 0 else None)
        action = epsilon_greedy(agent, state, epsilon, rng)
        steps: list[Step] = []
        episode_return, done = 0.0, False
        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_action = epsilon_greedy(agent, next_state, epsilon, rng)
            if hasattr(agent, "update"):  # TD agents learn after every step
                agent.update(state, action, float(reward), next_state, next_action, terminated)
            steps.append(Step(state=state, action=action, reward=float(reward)))
            episode_return += float(reward)
            state, action = next_state, next_action
            done = terminated or truncated
        if hasattr(agent, "update_episode"):  # Monte Carlo learns after the whole episode
            agent.update_episode(steps)
        returns.append(episode_return)
        epsilon = max(cfg.epsilon_min, epsilon * cfg.epsilon_decay)
    env.close()
    return returns


@dataclass(frozen=True)
class GreedyRollout:
    path: list[int]
    """States visited, starting at START"""
    greedy_return: float
    reached_goal: bool


def greedy_rollout(agent: TabularAgent, max_steps: int = 100, seed: Optional[int] = 0) -> GreedyRollout:
    """Follow the greedy policy of ``agent.table`` from the start, without exploration."""
    env = make_env(max_steps)
    state, _ = env.reset(seed=seed)
    path, total, done, terminated = [int(state)], 0.0, False, False
    while not done:
        state, reward, terminated, truncated, _ = env.step(agent.greedy_action(state))
        path.append(int(state))
        total += float(reward)
        done = terminated or truncated
    env.close()
    return GreedyRollout(path=path, greedy_return=total, reached_goal=bool(terminated))
