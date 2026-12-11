"""Part 2: REINFORCE (Williams 1992)."""

import torch


def returns_to_go(rewards: torch.Tensor, gamma: float) -> torch.Tensor:
    """Discounted return from every step of one episode to its end.

    ``rewards`` is the ``(T,)`` tensor of rewards ``r_0, ..., r_{T-1}``; return a ``(T,)`` tensor whose
    entry ``t`` is ``r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...``.
    """
    # todo implement here
    pass


def reinforce_loss(log_probs: torch.Tensor, returns: torch.Tensor, baseline: float = 0.0) -> torch.Tensor:
    """Scalar loss whose gradient is minus the REINFORCE estimate of the policy gradient, averaged over
    the ``N`` steps of the batch.

    ``log_probs`` is ``(N,)``: ``log pi(a_t | s_t)`` of the actions taken, with gradients to the policy.
    ``returns`` is ``(N,)``: the return that followed each action. ``baseline`` is subtracted from the
    returns. Gradients must flow to the policy through ``log_probs`` only.
    """
    # todo implement here
    pass
