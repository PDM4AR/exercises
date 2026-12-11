"""Part 4: COPDAC-GQ, compatible off-policy deterministic actor-critic with gradient Q-learning
(Silver et al. 2014, "Deterministic Policy Gradient Algorithms", Section 4.3, Eqs. 23-27).

The actor is a network ``mu_theta(s)`` with ``n`` parameters and ``m`` action components; ``theta`` is
the vector of all its parameters (``torch.nn.utils.parameters_to_vector``). The critic is linear:

    Q(s, a) = (a - mu(s))^T J(s) w  +  v^T phi(s)

where ``J(s)`` is the ``(m, n)`` Jacobian of ``mu_theta(s)`` with respect to ``theta``, ``phi(s)`` are
given state features and ``u`` holds the weights of the gradient correction.
"""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CopdacWeights:
    w: torch.Tensor
    """(n,) weights of the advantage part of the critic"""
    v: torch.Tensor
    """(k,) weights of the state-value baseline"""
    u: torch.Tensor
    """(n,) weights of the gradient correction"""


@dataclass(frozen=True)
class CopdacStepSizes:
    alpha_theta: float
    alpha_w: float
    alpha_v: float
    alpha_u: float


def actor_jacobian(actor: nn.Module, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``mu``, the actor's ``(m,)`` action in the ``(state_dim,)`` state, and ``J``, its ``(m, n)``
    Jacobian: row ``i`` is the gradient of ``mu_i`` with respect to all actor parameters, flattened in the
    order of ``actor.parameters()``. Neither may carry gradients, and the actor must not change."""
    # todo implement here
    pass


def compatible_features(J: torch.Tensor, action: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """The ``(n,)`` compatible features ``phi(s, a)`` of the advantage, shifted by the actor's action
    (Silver et al. 2014, p. 5)."""
    # todo implement here
    pass


def copdac_gq_update(
    theta: torch.Tensor,
    weights: CopdacWeights,
    J: torch.Tensor,
    mu: torch.Tensor,
    action: torch.Tensor,
    reward: float,
    phi_s: torch.Tensor,
    phi_next_s: torch.Tensor,
    gamma: float,
    alphas: CopdacStepSizes,
) -> tuple[torch.Tensor, CopdacWeights, float]:
    """One COPDAC-GQ step after the transition ``(s, action, reward, s')``.

    ``phi_s`` and ``phi_next_s`` are the state features of ``s`` and ``s'`` (all zeros if ``s'`` is
    terminal). Return the new ``theta``, the new critic weights and the TD error ``delta``. All updates
    are simultaneous: each uses the values from before the step. Do not modify the inputs.
    """
    # todo implement here
    pass
