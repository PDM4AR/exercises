from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from pdm4ar.exercises.ex15.structures import Step


class TabularAgent(ABC):
    """A Q-table with one row per state and one column per action.

    The training loop (given, in ``exercises_def/ex15/training.py``) picks actions epsilon-greedily
    from ``self.table`` and calls your update. It also keeps ``self.epsilon`` up to date: it is
    the exploration rate of the behaviour policy at the moment of the update.
    """

    def __init__(self, n_states: int, n_actions: int, gamma: float, learning_rate: float):
        self.table = np.zeros((n_states, n_actions))
        """Q(s, a): row ``s``, column ``a``"""
        self.gamma = gamma
        """Discount factor"""
        self.learning_rate = learning_rate
        """Step size alpha"""
        self.epsilon = 1.0
        """Current exploration rate of the epsilon-greedy behaviour policy"""

    def greedy_action(self, state: int) -> int:
        return int(np.argmax(self.table[state]))


class TDAgent(TabularAgent):
    @abstractmethod
    def update(
        self, state: int, action: int, reward: float, next_state: int, next_action: int, terminated: bool
    ) -> None:
        """Update ``self.table`` in place after one step.

        ``next_action`` is the action the agent will take in ``next_state`` (already chosen
        epsilon-greedily by the training loop). When ``terminated`` is True, ``next_state`` is
        terminal: there is no future to bootstrap from.
        """
        pass


class QLearning(TDAgent):
    def update(
        self, state: int, action: int, reward: float, next_state: int, next_action: int, terminated: bool
    ) -> None:
        # todo implement here
        pass


class Sarsa(TDAgent):
    def update(
        self, state: int, action: int, reward: float, next_state: int, next_action: int, terminated: bool
    ) -> None:
        # todo implement here
        pass


class ExpectedSarsa(TDAgent):
    def update(
        self, state: int, action: int, reward: float, next_state: int, next_action: int, terminated: bool
    ) -> None:
        # todo implement here (the expectation is over the epsilon-greedy policy with self.epsilon)
        pass


class MonteCarlo(TabularAgent):
    def update_episode(self, episode: Sequence[Step]) -> None:
        """Every-visit Monte Carlo with a constant step size: after a whole episode, move each visited
        Q(s, a) towards the return that followed that visit, with step size ``self.learning_rate``.

        ``episode[t]`` holds the state, action and reward of step ``t``.
        """
        # todo implement here
        pass
