from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    """One step of an episode: in ``state`` the agent took ``action`` and received ``reward``."""

    state: int
    action: int
    reward: float
