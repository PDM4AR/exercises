from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union, cast

import numpy as np
from matplotlib import pyplot as plt
from reprep import MIME_PDF, Report
from zuper_commons.text import remove_escapes

from pdm4ar.exercises.ex15.agent import MonteCarlo
from pdm4ar.exercises_def import Exercise
from pdm4ar.exercises_def.ex15.data import (
    TestLearningEx15,
    TestUpdateEx15,
    apply_updates,
    build_agent,
    get_expected_updates,
    get_learning_test_cases,
    get_update_test_cases,
)
from pdm4ar.exercises_def.ex15.training import (
    GOAL,
    N_COLS,
    N_ROWS,
    OPTIMAL_RETURN,
    START,
    TrainConfig,
    greedy_rollout,
    train,
)
from pdm4ar.exercises_def.structures import PerformanceResults

TRAIN_CONFIGS = {
    # a return cut off by the time limit undercounts the cost of what follows, so Monte Carlo gets a
    # longer limit; its returns are noisier than TD targets, so it gets a smaller step size
    MonteCarlo: TrainConfig(episodes=500, epsilon_decay=0.99, learning_rate=0.05, max_episode_steps=1000),
}


@dataclass(frozen=True)
class Ex15UpdatePerformance(PerformanceResults):
    update_accuracy: float
    """Fraction of the Q-table entries the updates change that end within 1e-6 of the expected values"""


@dataclass(frozen=True)
class Ex15LearningPerformance(PerformanceResults):
    goal_reached: float
    """1 if the greedy policy reaches the goal, else 0"""
    greedy_return: float
    """Undiscounted return of the greedy policy (the optimum is -13)"""


@dataclass(frozen=True)
class Ex15PerformanceResult(PerformanceResults):
    update_accuracy: float
    goal_rate: float
    avg_greedy_return: float


def ex15_evaluation(
    ex_in: Union[TestUpdateEx15, TestLearningEx15], ex_out: Optional[np.ndarray] = None
) -> tuple[PerformanceResults, Report]:
    if isinstance(ex_in, TestUpdateEx15):
        return _evaluate_update(ex_in, ex_out)
    if isinstance(ex_in, TestLearningEx15):
        return _evaluate_learning(ex_in)
    raise ValueError(f"Unknown test type: {type(ex_in)}")


def _evaluate_update(ex_in: TestUpdateEx15, expected: Optional[np.ndarray]) -> tuple[PerformanceResults, Report]:
    r = Report(f"Ex15-{ex_in.str_id()}")
    table = apply_updates(build_agent(ex_in), ex_in)
    accuracy = 0.0
    msg = f"Q-table after the updates:\n{np.array2string(table, precision=3)}\n"
    if expected is not None:
        # score only the entries the updates should change, so doing nothing earns nothing
        changed = ~np.isclose(expected, ex_in.initial_table, atol=1e-9)
        accuracy = float(np.mean(np.isclose(table, expected, atol=1e-6)[changed])) if changed.any() else 1.0
        msg += f"Expected:\n{np.array2string(expected, precision=3)}\n"
        msg += f"update_accuracy: {accuracy:.3f}\n"
    r.text(ex_in.str_id(), text=remove_escapes(msg))
    return Ex15UpdatePerformance(update_accuracy=accuracy), r


def _evaluate_learning(ex_in: TestLearningEx15) -> tuple[PerformanceResults, Report]:
    cfg = TRAIN_CONFIGS.get(ex_in.agent_cls, TrainConfig())
    cfg = TrainConfig(**{**cfg.__dict__, "seed": ex_in.seed})
    agent = ex_in.agent_cls(N_ROWS * N_COLS, 4, cfg.gamma, cfg.learning_rate)
    returns = train(agent, cfg)
    rollout = greedy_rollout(agent)

    r = Report(f"Ex15-{ex_in.str_id()}")
    rfig = r.figure(cols=2)
    _plot_returns(rfig, returns, ex_in.str_id())
    _plot_greedy_path(rfig, agent.table, rollout.path, ex_in.str_id())
    msg = (
        f"goal reached by the greedy policy: {rollout.reached_goal}\n"
        f"greedy return: {rollout.greedy_return:.0f} (optimal {OPTIMAL_RETURN:.0f})\n"
        f"mean return of the last 20 training episodes: {np.mean(returns[-20:]):.1f}\n"
    )
    r.text(ex_in.str_id(), text=remove_escapes(msg))
    perf = Ex15LearningPerformance(goal_reached=float(rollout.reached_goal), greedy_return=rollout.greedy_return)
    return perf, r


def _plot_returns(rfig, returns: list[float], name: str, window: int = 20) -> None:
    with rfig.plot(nid=f"{name}-returns", mime=MIME_PDF, figsize=None) as _:
        ax = plt.gca()
        ax.plot(returns, lw=0.8, alpha=0.5, label="episode return")
        if len(returns) >= window:
            avg = np.convolve(returns, np.ones(window) / window, mode="valid")
            ax.plot(np.arange(window - 1, len(returns)), avg, lw=1.5, label=f"moving average ({window})")
        ax.axhline(OPTIMAL_RETURN, color="k", ls="--", lw=0.8, label="optimal")
        ax.set_ylim(max(min(returns), -250), 0)
        ax.set_xlabel("episode")
        ax.set_ylabel("return")
        ax.legend(fontsize=7)


def _plot_greedy_path(rfig, table: np.ndarray, path: list[int], name: str) -> None:
    with rfig.plot(nid=f"{name}-policy", mime=MIME_PDF, figsize=None) as _:
        ax = plt.gca()
        values = table.max(axis=1).reshape(N_ROWS, N_COLS)
        ax.imshow(values, cmap="viridis")
        for col in range(1, N_COLS - 1):
            ax.add_patch(plt.Rectangle((col - 0.5, N_ROWS - 1.5), 1, 1, color="k"))
        arrows = {0: (0, -0.3), 1: (0.3, 0), 2: (0, 0.3), 3: (-0.3, 0)}  # up, right, down, left
        for s in range(N_ROWS * N_COLS):
            row, col = divmod(s, N_COLS)
            if row == N_ROWS - 1 and 0 < col < N_COLS - 1 or s == GOAL:
                continue
            dx, dy = arrows[int(np.argmax(table[s]))]
            ax.arrow(col - dx / 2, row - dy / 2, dx, dy, head_width=0.15, color="w", length_includes_head=True)
        rows, cols = np.divmod(np.array(path), N_COLS)
        ax.plot(cols, rows, color="tab:red", lw=2)
        for s, label in ((START, "S"), (GOAL, "G")):
            row, col = divmod(s, N_COLS)
            ax.text(col, row, label, ha="center", va="center", color="tab:red", weight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("greedy policy, max_a Q and greedy path", fontsize=8)


def ex15_perf_aggregator(perf: Sequence[PerformanceResults]) -> Ex15PerformanceResult:
    updates = [p for p in perf if isinstance(p, Ex15UpdatePerformance)]
    learning = [p for p in perf if isinstance(p, Ex15LearningPerformance)]
    return Ex15PerformanceResult(
        update_accuracy=round(float(np.mean([p.update_accuracy for p in updates])), 3) if updates else 0.0,
        goal_rate=round(float(np.mean([p.goal_reached for p in learning])), 3) if learning else 0.0,
        avg_greedy_return=round(float(np.mean([p.greedy_return for p in learning])), 3) if learning else 0.0,
    )


def get_exercise15() -> Exercise:
    update_cases = get_update_test_cases()
    learning_cases = get_learning_test_cases()
    test_values: list[Any] = [*update_cases, *learning_cases]
    expected: list[Any] = [*get_expected_updates(update_cases), *[None for _ in learning_cases]]
    return Exercise[Any, Any](
        desc="Tabular reinforcement learning: Q-learning, SARSA, Expected SARSA and Monte Carlo on CliffWalking",
        evaluation_fun=ex15_evaluation,
        perf_aggregator=cast(Any, ex15_perf_aggregator),
        test_values=test_values,
        expected_results=expected,
    )
