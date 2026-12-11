# Deep Reinforcement Learning :computer:

| _Prerequisites_:    | [Preliminaries](00-preliminaries.md) | [Hello-world](01-helloworld.md) | [Tabular Reinforcement Learning](15-reinforcement_learning.md) |

In the tabular exercise every state had its own row in the Q-table. A robot's state is
continuous, so here the action values, and later the policy itself, are neural networks. Deep RL
algorithms are mostly ordinary supervised learning, plus a few lines that decide what the network
is trained towards and where gradients are allowed to flow. Those few lines are what you write in
this exercise, for four algorithm families:

1. **Deep Q-learning** (DQN and double DQN): a network $Q_\theta(s, a)$ regressed towards TD targets
   computed with a slowly moving copy of itself, the target network.
2. **REINFORCE**: a stochastic policy $\pi_\theta(a \mid s)$ improved along the policy gradient,
   estimated from whole episodes.
3. **DDPG**: a deterministic actor $\mu_\theta(s)$ for continuous actions, improved along the gradient
   of a learned critic $Q_\phi(s, a)$.
4. **COPDAC-GQ**: the deterministic actor-critic of Silver et al. (2014), whose linear critic is
   built from the actor's own gradient, so the policy gradient it gives is exact.

The networks, replay buffers and optimisers are given. You implement pure functions on
`torch` tensors, so every one of them can be tested on its own.

## Tasks

### Part 1: deep Q-learning (`exercises/ex16/dqn.py`)

```python
def greedy_actions(model, states) -> torch.Tensor: ...            # (B,) action indices
def q_values_taken(model, states, actions) -> torch.Tensor: ...   # (B,) Q(s_i, a_i)
def dqn_targets(target_model, rewards, next_states, terminated, gamma) -> torch.Tensor: ...
def double_dqn_targets(model, target_model, rewards, next_states, terminated, gamma) -> torch.Tensor: ...
def soft_update(target_model, model, tau) -> None: ...
```

- The DQN target of a transition is $r + \gamma \max_{a'} Q_{\bar\theta}(s', a')$, where
  $Q_{\bar\theta}$ is the target network, and just $r$ if the transition terminated
  (`terminated` holds 0.0 or 1.0).
- Double DQN chooses $a'$ with the online network $Q_\theta$ and evaluates it with
  $Q_{\bar\theta}$. This removes most of the maximisation bias of the plain target.
- Targets are constants of the regression. No gradient may flow through them.
- `soft_update` moves the target network a fraction $\tau$ of the way towards the online network,
  in place, and leaves the online network unchanged.

### Part 2: REINFORCE (`exercises/ex16/reinforce.py`)

```python
def returns_to_go(rewards, gamma) -> torch.Tensor: ...
def reinforce_loss(log_probs, returns, baseline=0.0) -> torch.Tensor: ...
```

- `returns_to_go` gives, for every step $t$ of one episode, $G_t = \sum_{k \ge t} \gamma^{k-t} r_k$.
- `reinforce_loss` is a scalar that an optimiser *minimises*, so its gradient must be minus the
  REINFORCE estimate $\frac{1}{N}\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,(G_t - b)$.
  Gradients flow to the policy through `log_probs` only, never through the returns.

### Part 3: DDPG (`exercises/ex16/ddpg.py`)

```python
def ddpg_critic_targets(target_actor, target_critic, rewards, next_states, terminated, gamma) -> torch.Tensor: ...
def ddpg_actor_loss(actor, critic, states) -> torch.Tensor: ...
```

- The critic target is $r + \gamma\, Q_{\bar\phi}(s', \mu_{\bar\theta}(s'))$, with both target
  networks, and just $r$ if the transition terminated. No gradient flows through it.
- The actor loss is a scalar whose gradient with respect to the actor's parameters is minus the
  deterministic policy gradient, averaged over the batch: the actor moves its actions in the
  direction that increases the critic's value.

### Part 4: COPDAC-GQ (`exercises/ex16/copdac.py`)

```python
def actor_jacobian(actor, state) -> tuple[torch.Tensor, torch.Tensor]: ...   # mu (m,), J (m, n)
def compatible_features(J, action, mu) -> torch.Tensor: ...                   # (n,)
def copdac_gq_update(theta, weights, J, mu, action, reward, phi_s, phi_next_s, gamma, alphas): ...
```

This is the compatible off-policy deterministic actor-critic with gradient Q-learning of
[Silver et al. (2014)](https://proceedings.mlr.press/v32/silver14.html), Section 4.3. The actor
$\mu_\theta$ has $n$ parameters and $m$ action components, and $J(s)$ is the $m \times n$
Jacobian of $\mu_\theta(s)$ with respect to $\theta$. The critic is linear,

$$
Q^w(s, a) = \big(a - \mu_\theta(s)\big)^\top J(s)\, w + v^\top \phi(s),
$$

an advantage built on the *compatible features* $\phi(s, a) = J(s)^\top (a - \mu_\theta(s))$
plus a baseline on given state features $\phi(s)$. With this critic the deterministic policy
gradient is exactly $J(s)^\top J(s)\, w$.

- `actor_jacobian` returns $\mu_\theta(s)$ and $J(s)$, one row per action component, with the
  parameters flattened in the order of `actor.parameters()`.
- `copdac_gq_update` performs one step of Eqs. 23–27 of the paper: the TD error $\delta$, the actor
  update along $J^\top J w$, the critic updates of $w$ and $v$, and the gradient-correction
  weights $u$. At $s'$ the compatible features vanish (the actor takes its own action there), so
  $Q^w(s', \mu_\theta(s')) = v^\top \phi(s')$, and the second term of Eq. 25 is zero. The updates are
  simultaneous: each one uses the values from before the step.

## Test cases and performance criteria

Every function is tested on small fixed networks and batches. A test case passes when your
output matches the expected one and the gradient checks hold: gradients reach the network where
they should (`q_values_taken`, the losses) and nowhere else (the targets, the returns in the
REINFORCE loss). For the losses, the gradient itself is also compared. `dqn_accuracy`,
`reinforce_accuracy`, `ddpg_accuracy` and `copdac_accuracy` are the fractions of passed test
cases of each part.

The report in `out/16/` lists, for each test case, which checks passed, and for a wrong value
both yours and the expected one.

## Run the exercise

```shell
python src/pdm4ar/main.py -e 16
```
