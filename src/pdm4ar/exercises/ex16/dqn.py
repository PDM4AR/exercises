"""Part 1: deep Q-learning (Mnih et al. 2015; double DQN: van Hasselt et al. 2016)."""

import torch
from torch import nn


def greedy_actions(model: nn.Module, states: torch.Tensor) -> torch.Tensor:
    """Greedy action of each state.

    ``model(states)`` maps a ``(B, state_dim)`` batch to ``(B, n_actions)`` action values.
    Return a ``(B,)`` tensor of action indices (dtype ``torch.long``).
    """
    # todo implement here
    pass


def q_values_taken(model: nn.Module, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """``Q(s_i, a_i)`` of each pair in the batch, as a ``(B,)`` tensor that gradients can flow through.

    ``actions`` is a ``(B,)`` tensor of action indices.
    """
    # todo implement here
    pass


def dqn_targets(
    target_model: nn.Module,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """DQN regression targets, a ``(B,)`` tensor: the reward plus the discounted best value of the next
    state according to ``target_model``. A terminated transition has no next value.

    ``rewards`` and ``terminated`` are ``(B,)``; ``terminated`` holds 0.0 or 1.0.
    The targets are constants for the regression: no gradient may flow through them.
    """
    # todo implement here
    pass


def double_dqn_targets(
    model: nn.Module,
    target_model: nn.Module,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Double DQN targets: as ``dqn_targets``, but the next action is chosen by ``model`` and
    evaluated by ``target_model``."""
    # todo implement here
    pass


def soft_update(target_model: nn.Module, model: nn.Module, tau: float) -> None:
    """Move every parameter of ``target_model`` towards ``model`` in place:
    ``target <- tau * model + (1 - tau) * target``. ``model`` must not change."""
    # todo implement here
    pass
