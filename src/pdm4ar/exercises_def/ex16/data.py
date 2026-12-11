"""Test inputs for ex16, built from fixed numpy seeds, and the expected results stored in ``data/``."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from pdm4ar.exercises_def import ExIn

DATA_DIR = Path(__file__).parent / "data"
EXPECTED = DATA_DIR / "expected_results.npz"

STATE_DIM, N_ACTIONS, ACTION_DIM, HIDDEN, BATCH = 4, 3, 2, 16, 8
GAMMA, TAU = 0.9, 0.1

PARTS = {
    "dqn": ("greedy_actions", "q_values_taken", "dqn_targets", "double_dqn_targets", "soft_update"),
    "reinforce": ("returns_to_go", "reinforce_loss", "reinforce_loss_baseline"),
    "ddpg": ("ddpg_critic_targets", "ddpg_actor_loss"),
    "copdac": ("actor_jacobian", "compatible_features", "copdac_gq_update"),
}
N_COPDAC = 10
"""Number of actor parameters in the compatible-features and update tests"""


class Critic(nn.Module):
    def __init__(self, rng: np.random.Generator):
        super().__init__()
        self.net = _mlp(STATE_DIM + ACTION_DIM, 1, rng)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([states, actions], dim=1))


def _mlp(n_in: int, n_out: int, rng: np.random.Generator, out_act: Optional[nn.Module] = None) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_out)]
    if out_act is not None:
        layers.append(out_act)
    net = nn.Sequential(*layers)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.as_tensor(rng.normal(0.0, 0.5, size=tuple(p.shape)), dtype=torch.float32))
    return net


def q_network(rng: np.random.Generator) -> nn.Module:
    return _mlp(STATE_DIM, N_ACTIONS, rng)


def actor_network(rng: np.random.Generator) -> nn.Module:
    return _mlp(STATE_DIM, ACTION_DIM, rng, nn.Tanh())


def critic_network(rng: np.random.Generator) -> nn.Module:
    return Critic(rng)


def tensor(rng_values: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(rng_values), dtype=torch.float32)


@dataclass
class TestEx16(ExIn):
    part: str
    function: str
    seed: int

    def str_id(self) -> str:
        return f"{self.part}-{self.function}-{self.seed}"

    def key(self) -> str:
        return self.str_id()


def build_inputs(case: TestEx16) -> dict:
    """Everything the tested function is called with. Built fresh for every call, so a function that
    modifies its inputs cannot affect another test."""
    rng = np.random.default_rng(10_000 + 100 * list(PARTS).index(case.part) + case.seed)
    inputs: dict = {
        "states": tensor(rng.normal(size=(BATCH, STATE_DIM))),
        "next_states": tensor(rng.normal(size=(BATCH, STATE_DIM))),
        "rewards": tensor(np.round(rng.normal(-1.0, 2.0, size=BATCH), 2)),
        "terminated": tensor(rng.random(BATCH) < 0.3),
        "actions": torch.as_tensor(rng.integers(N_ACTIONS, size=BATCH), dtype=torch.long),
        "gamma": GAMMA,
        "tau": TAU,
    }
    if case.part == "dqn":
        inputs["model"] = q_network(rng)
        inputs["target_model"] = q_network(rng)
    elif case.part == "reinforce":
        n = int(rng.integers(5, 15))
        inputs["episode_rewards"] = tensor(np.round(rng.normal(-1.0, 2.0, size=n), 2))
        inputs["log_probs"] = tensor(-rng.random(n) * 3).requires_grad_(True)
        inputs["returns"] = tensor(rng.normal(-5.0, 4.0, size=n)).requires_grad_(True)
        inputs["baseline"] = float(np.round(rng.normal(-3.0, 1.0), 2))
    elif case.part == "ddpg":
        inputs["actor"] = actor_network(rng)
        inputs["critic"] = critic_network(rng)
        inputs["target_actor"] = actor_network(rng)
        inputs["target_critic"] = critic_network(rng)
    elif case.part == "copdac":
        inputs["actor"] = actor_network(rng)
        state, next_state = rng.normal(size=STATE_DIM), rng.normal(size=STATE_DIM)
        inputs["state"] = tensor(state)
        inputs["action"] = tensor(rng.uniform(-1, 1, size=ACTION_DIM))
        inputs["mu"] = tensor(rng.uniform(-1, 1, size=ACTION_DIM))
        inputs["J"] = tensor(rng.normal(size=(ACTION_DIM, N_COPDAC)))
        inputs["theta"] = tensor(rng.normal(size=N_COPDAC))
        inputs["w"] = tensor(rng.normal(0.0, 0.5, size=N_COPDAC))
        inputs["v"] = tensor(rng.normal(0.0, 0.5, size=STATE_DIM + 1))
        inputs["u"] = tensor(rng.normal(0.0, 0.5, size=N_COPDAC))
        inputs["reward"] = float(np.round(rng.normal(-1.0, 2.0), 2))
        inputs["phi_s"] = tensor(np.append(state, 1.0))
        # the second seed ends in a terminal state, whose features are zero
        inputs["phi_next_s"] = tensor(np.zeros(STATE_DIM + 1) if case.seed % 2 else np.append(next_state, 1.0))
        inputs["alphas"] = (0.05, 0.1, 0.2, 0.3)
    return inputs


def get_test_cases(seeds: tuple[int, ...] = (0, 1)) -> list[TestEx16]:
    return [TestEx16(part, fn, seed) for part, fns in PARTS.items() for fn in fns for seed in seeds]


def get_expected_results(cases: list[TestEx16]) -> list[Optional[dict[str, np.ndarray]]]:
    if not EXPECTED.exists():
        return [None for _ in cases]
    out: list[Optional[dict[str, np.ndarray]]] = []
    with np.load(EXPECTED) as data:
        for c in cases:
            prefix = c.key() + "/"
            entry = {k[len(prefix) :]: data[k] for k in data.files if k.startswith(prefix)}
            out.append(entry or None)
    return out
