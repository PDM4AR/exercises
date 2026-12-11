"""Test inputs for ex15, built from fixed seeds, and the expected results stored in ``data/``."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Type

import numpy as np

from pdm4ar.exercises.ex15.agent import ExpectedSarsa, MonteCarlo, QLearning, Sarsa, TabularAgent
from pdm4ar.exercises.ex15.structures import Step
from pdm4ar.exercises_def import ExIn

DATA_DIR = Path(__file__).parent / "data"
EXPECTED_UPDATES = DATA_DIR / "expected_updates.npz"

TD_AGENTS: tuple[Type[TabularAgent], ...] = (QLearning, Sarsa, ExpectedSarsa)
ALL_AGENTS: tuple[Type[TabularAgent], ...] = (*TD_AGENTS, MonteCarlo)


@dataclass(frozen=True)
class Transition:
    state: int
    action: int
    reward: float
    next_state: int
    next_action: int
    terminated: bool


@dataclass
class TestUpdateEx15(ExIn):
    """Apply the agent's update to a fixed sequence of transitions (TD) or episodes (Monte Carlo)."""

    agent_cls: Type[TabularAgent]
    initial_table: np.ndarray
    gamma: float
    learning_rate: float
    epsilon: float
    transitions: Optional[list[Transition]] = None
    episodes: Optional[list[list[Step]]] = None
    test_id: int = 0

    def str_id(self) -> str:
        return f"update-{self.agent_cls.__name__}-{self.test_id}"

    def key(self) -> str:
        return self.str_id()


def _td_case(agent_cls: Type[TabularAgent], test_id: int) -> TestUpdateEx15:
    rng = np.random.default_rng(1000 + 10 * test_id + TD_AGENTS.index(agent_cls))
    n_states, n_actions = 6, 4
    transitions = [
        Transition(
            state=int(rng.integers(n_states)),
            action=int(rng.integers(n_actions)),
            reward=float(np.round(rng.normal(-1.0, 2.0), 2)),
            next_state=int(rng.integers(n_states)),
            next_action=int(rng.integers(n_actions)),
            terminated=bool(rng.random() < 0.2),
        )
        for _ in range(25)
    ]
    return TestUpdateEx15(
        agent_cls=agent_cls,
        initial_table=np.round(rng.normal(0.0, 3.0, size=(n_states, n_actions)), 2),
        gamma=0.9,
        learning_rate=0.4,
        epsilon=0.3,
        transitions=transitions,
        test_id=test_id,
    )


def _mc_case(test_id: int) -> TestUpdateEx15:
    rng = np.random.default_rng(2000 + test_id)
    n_states, n_actions = 5, 3
    episodes = [
        [
            Step(
                state=int(rng.integers(n_states)),
                action=int(rng.integers(n_actions)),
                reward=float(np.round(rng.normal(-1.0, 2.0), 2)),
            )
            for _ in range(int(rng.integers(1, 12)))
        ]
        for _ in range(4)
    ]
    return TestUpdateEx15(
        agent_cls=MonteCarlo,
        initial_table=np.round(rng.normal(0.0, 3.0, size=(n_states, n_actions)), 2),
        gamma=0.9,
        learning_rate=0.2,
        epsilon=0.3,
        episodes=episodes,
        test_id=test_id,
    )


def get_update_test_cases(n_per_agent: int = 2, first_id: int = 0) -> list[TestUpdateEx15]:
    ids = range(first_id, first_id + n_per_agent)
    cases = [_td_case(agent_cls, i) for agent_cls in TD_AGENTS for i in ids]
    cases += [_mc_case(i) for i in ids]
    return cases


def build_agent(case: TestUpdateEx15) -> TabularAgent:
    n_states, n_actions = case.initial_table.shape
    agent = case.agent_cls(n_states, n_actions, case.gamma, case.learning_rate)
    agent.table = case.initial_table.copy()
    agent.epsilon = case.epsilon
    return agent


def apply_updates(agent: TabularAgent, case: TestUpdateEx15) -> np.ndarray:
    """Feed the case's data to the agent's update method and return the resulting table."""
    if case.transitions is not None:
        for tr in case.transitions:
            agent.update(tr.state, tr.action, tr.reward, tr.next_state, tr.next_action, tr.terminated)
    if case.episodes is not None:
        for episode in case.episodes:
            agent.update_episode(episode)
    return np.asarray(agent.table, dtype=float)


def get_expected_updates(cases: list[TestUpdateEx15]) -> list[Optional[np.ndarray]]:
    if not EXPECTED_UPDATES.exists():
        return [None for _ in cases]
    with np.load(EXPECTED_UPDATES) as data:
        return [data[c.key()] if c.key() in data.files else None for c in cases]


@dataclass
class TestLearningEx15(ExIn):
    """Train the agent on CliffWalking with the given loop, then follow its greedy policy."""

    agent_cls: Type[TabularAgent]
    seed: int = 0

    def str_id(self) -> str:
        return f"learn-{self.agent_cls.__name__}-seed{self.seed}"


def get_learning_test_cases(seeds: tuple[int, ...] = (0,)) -> list[TestLearningEx15]:
    return [TestLearningEx15(agent_cls=agent_cls, seed=seed) for agent_cls in ALL_AGENTS for seed in seeds]
