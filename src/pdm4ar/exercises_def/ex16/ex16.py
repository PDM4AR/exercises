import traceback
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Optional, Sequence, cast

import numpy as np
import torch
from reprep import Report
from torch import nn
from zuper_commons.text import remove_escapes

from pdm4ar.exercises.ex16 import copdac, ddpg, dqn, reinforce
from pdm4ar.exercises.ex16.copdac import CopdacStepSizes, CopdacWeights
from pdm4ar.exercises_def import Exercise
from pdm4ar.exercises_def.ex16.data import (
    ACTION_DIM,
    BATCH,
    PARTS,
    TestEx16,
    build_inputs,
    get_expected_results,
    get_test_cases,
)
from pdm4ar.exercises_def.structures import PerformanceResults

ATOL, RTOL = 1e-5, 1e-4


def _flat_params(model: nn.Module) -> np.ndarray:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy().copy()


def _flat_grads(model: nn.Module) -> np.ndarray:
    return torch.cat(
        [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in model.parameters()]
    ).numpy()


def _np(x: Any) -> np.ndarray:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"expected a torch.Tensor, got {type(x).__name__}")
    return x.detach().numpy().copy()


def run_case(
    case: TestEx16, dqn_mod: ModuleType, reinforce_mod: ModuleType, ddpg_mod: ModuleType, copdac_mod: ModuleType
):
    """Call the tested function. Return its outputs (compared with the expected ones) and the checks that do
    not need expected values (shapes, where gradients flow)."""
    x = build_inputs(case)
    out: dict[str, np.ndarray] = {}
    checks: dict[str, bool] = {}
    fn = case.function

    if fn == "greedy_actions":
        a = dqn_mod.greedy_actions(x["model"], x["states"])
        out["value"] = _np(a)
        checks["shape (B,)"] = tuple(a.shape) == (BATCH,)
        checks["integer action indices"] = a.dtype == torch.long
    elif fn == "q_values_taken":
        q = dqn_mod.q_values_taken(x["model"], x["states"], x["actions"])
        out["value"] = _np(q)
        checks["shape (B,)"] = tuple(q.shape) == (BATCH,)
        checks["gradients reach the model"] = q.requires_grad
        if q.requires_grad:
            q.sum().backward()
        out["grad"] = _flat_grads(x["model"])
    elif fn in ("dqn_targets", "double_dqn_targets"):
        args = (x["target_model"], x["rewards"], x["next_states"], x["terminated"], x["gamma"])
        y = dqn_mod.dqn_targets(*args) if fn == "dqn_targets" else dqn_mod.double_dqn_targets(x["model"], *args)
        out["value"] = _np(y)
        checks["shape (B,)"] = tuple(y.shape) == (BATCH,)
        checks["no gradient through the targets"] = not y.requires_grad
    elif fn == "soft_update":
        before = _flat_params(x["model"])
        dqn_mod.soft_update(x["target_model"], x["model"], x["tau"])
        out["value"] = _flat_params(x["target_model"])
        checks["model unchanged"] = np.array_equal(before, _flat_params(x["model"]))
    elif fn == "returns_to_go":
        g = reinforce_mod.returns_to_go(x["episode_rewards"], x["gamma"])
        out["value"] = _np(g)
        checks["shape (T,)"] = tuple(g.shape) == tuple(x["episode_rewards"].shape)
    elif fn in ("reinforce_loss", "reinforce_loss_baseline"):
        baseline = x["baseline"] if fn == "reinforce_loss_baseline" else 0.0
        loss = reinforce_mod.reinforce_loss(x["log_probs"], x["returns"], baseline)
        out["value"] = _np(loss).reshape(1)
        checks["scalar"] = loss.dim() == 0
        if loss.requires_grad:
            loss.backward()
        lp_grad, ret_grad = x["log_probs"].grad, x["returns"].grad
        out["grad"] = (lp_grad if lp_grad is not None else torch.zeros_like(x["log_probs"])).numpy().copy()
        checks["no gradient through the returns"] = ret_grad is None or not bool(ret_grad.abs().sum() > 0)
    elif fn == "ddpg_critic_targets":
        y = ddpg_mod.ddpg_critic_targets(
            x["target_actor"], x["target_critic"], x["rewards"], x["next_states"], x["terminated"], x["gamma"]
        )
        out["value"] = _np(y)
        checks["shape (B,)"] = tuple(y.shape) == (BATCH,)
        checks["no gradient through the targets"] = not y.requires_grad
    elif fn == "ddpg_actor_loss":
        loss = ddpg_mod.ddpg_actor_loss(x["actor"], x["critic"], x["states"])
        out["value"] = _np(loss).reshape(1)
        checks["scalar"] = loss.dim() == 0
        if loss.requires_grad:
            loss.backward()
        out["grad"] = _flat_grads(x["actor"])
        checks["gradients reach the actor"] = bool(np.abs(out["grad"]).sum() > 0)
    elif fn == "actor_jacobian":
        before = _flat_params(x["actor"])
        mu, J = copdac_mod.actor_jacobian(x["actor"], x["state"])
        out["value"], out["jacobian"] = _np(mu), _np(J)
        n = before.size
        checks["shapes (m,) and (m, n)"] = tuple(mu.shape) == (ACTION_DIM,) and tuple(J.shape) == (ACTION_DIM, n)
        checks["no gradients attached"] = not mu.requires_grad and not J.requires_grad
        checks["actor unchanged"] = np.array_equal(before, _flat_params(x["actor"]))
    elif fn == "compatible_features":
        phi = copdac_mod.compatible_features(x["J"], x["action"], x["mu"])
        out["value"] = _np(phi)
        checks["shape (n,)"] = tuple(phi.shape) == (x["J"].shape[1],)
    elif fn == "copdac_gq_update":
        names = ("theta", "w", "v", "u", "J", "mu", "action", "phi_s", "phi_next_s")
        originals = {k: x[k].clone() for k in names}
        theta, weights, delta = copdac_mod.copdac_gq_update(
            x["theta"],
            CopdacWeights(w=x["w"], v=x["v"], u=x["u"]),
            x["J"],
            x["mu"],
            x["action"],
            x["reward"],
            x["phi_s"],
            x["phi_next_s"],
            x["gamma"],
            CopdacStepSizes(*x["alphas"]),
        )
        out["value"] = np.concatenate([_np(theta), _np(weights.w), _np(weights.v), _np(weights.u)])
        out["td_error"] = np.asarray([float(delta)])
        checks["inputs unchanged"] = all(torch.equal(originals[k], x[k]) for k in names)
    else:
        raise ValueError(f"Unknown function {fn}")
    return out, checks


@dataclass(frozen=True)
class Ex16CasePerformance(PerformanceResults):
    part: str
    passed: float


@dataclass(frozen=True)
class Ex16PerformanceResult(PerformanceResults):
    dqn_accuracy: float
    reinforce_accuracy: float
    ddpg_accuracy: float
    copdac_accuracy: float


def ex16_evaluation(ex_in: TestEx16, expected: Optional[dict[str, np.ndarray]] = None):
    r = Report(f"Ex16-{ex_in.str_id()}")
    try:
        out, checks = run_case(ex_in, dqn, reinforce, ddpg, copdac)
    except Exception as e:  # a crash fails this test case only, and still counts in the score
        msg = f"{type(e).__name__}: {e}\n{''.join(traceback.format_tb(e.__traceback__)[-2:])}"
        r.text(ex_in.str_id(), text=remove_escapes(msg))
        return Ex16CasePerformance(part=ex_in.part, passed=0.0), r

    lines = [f"{'ok  ' if ok else 'FAIL'} {name}" for name, ok in checks.items()]
    passed = all(checks.values())
    if expected is not None:
        for k, want in expected.items():
            got = out.get(k)
            ok = got is not None and got.shape == want.shape and np.allclose(got, want, atol=ATOL, rtol=RTOL)
            passed = passed and ok
            label = {"value": "value", "grad": "gradient", "jacobian": "Jacobian", "td_error": "TD error"}[k]
            lines.append(f"{'ok  ' if ok else 'FAIL'} {label} matches the expected one")
            if not ok:
                lines.append(f"     yours:    {np.array2string(np.asarray(got), precision=4, threshold=12)}")
                lines.append(f"     expected: {np.array2string(want, precision=4, threshold=12)}")
    else:
        passed = False
        lines.append("no expected result for this case")
    r.text(ex_in.str_id(), text=remove_escapes("\n".join(lines)))
    return Ex16CasePerformance(part=ex_in.part, passed=float(passed)), r


def ex16_perf_aggregator(perf: Sequence[PerformanceResults]) -> Ex16PerformanceResult:
    acc = {}
    for part in PARTS:
        results = [p.passed for p in perf if isinstance(p, Ex16CasePerformance) and p.part == part]
        acc[part] = round(float(np.mean(results)), 3) if results else 0.0
    return Ex16PerformanceResult(
        dqn_accuracy=acc["dqn"],
        reinforce_accuracy=acc["reinforce"],
        ddpg_accuracy=acc["ddpg"],
        copdac_accuracy=acc["copdac"],
    )


def get_exercise16() -> Exercise:
    cases = get_test_cases()
    return Exercise[Any, Any](
        desc="Deep reinforcement learning: DQN, REINFORCE, DDPG and COPDAC-GQ building blocks",
        evaluation_fun=ex16_evaluation,
        perf_aggregator=cast(Any, ex16_perf_aggregator),
        test_values=cases,
        expected_results=get_expected_results(cases),
    )
