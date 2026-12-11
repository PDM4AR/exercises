"""Part 3: deep deterministic policy gradient (Lillicrap et al. 2016).

``actor(states)`` maps ``(B, state_dim)`` to ``(B, action_dim)`` actions.
``critic(states, actions)`` maps them to ``(B, 1)`` action values.
"""

import torch
from torch import nn


def ddpg_critic_targets(
    target_actor: nn.Module,
    target_critic: nn.Module,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Critic regression targets, a ``(B,)`` tensor: the reward plus the discounted value, according to
    the target critic, of the target actor's action in the next state. A terminated transition has no
    next value. No gradient may flow through the targets."""
    # todo implement here
    pass


def ddpg_actor_loss(actor: nn.Module, critic: nn.Module, states: torch.Tensor) -> torch.Tensor:
    """Scalar loss whose gradient with respect to the actor's parameters is minus the deterministic
    policy gradient, averaged over the batch."""
    # todo implement here
    pass
