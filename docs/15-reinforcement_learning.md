# Tabular Reinforcement Learning :computer:

| _Prerequisites_:    | [Preliminaries](00-preliminaries.md) | [Hello-world](01-helloworld.md) | [Dynamic Programming](04-dynamicprogramming.md) |

In the dynamic programming exercise you knew the transition probabilities and the rewards, and
you computed the optimal policy offline. In this exercise the agent knows neither. It can only
act in the world, observe what happens, and improve its estimates of the action values
$Q(s, a)$ from those samples. You will implement four classic ways of doing so: Q-learning,
SARSA, Expected SARSA and Monte Carlo control.

## The world: cliff walking

The environment is `CliffWalking-v1` from [Gymnasium](https://gymnasium.farama.org/environments/toy_text/cliff_walking/),
a 4x12 grid. The agent starts in the bottom-left corner and must reach the bottom-right corner.
The cells in between, along the bottom row, are a cliff.

- States are the integers `row * 12 + col`, from 0 (top left) to 47; the start is 36 and the
  goal is 47.
- Actions are `0` up, `1` right, `2` down, `3` left. Moving into a wall leaves the agent in place.
- Every step costs `-1`. Stepping into the cliff costs `-100` and sends the agent back to the
  start, without ending the episode. Reaching the goal ends it.

The shortest path runs along the cliff edge and takes 13 steps, so the best possible return is
`-13`.

## Tasks

Implement the missing methods in `exercises/ex15/agent.py`. The Q-table is `self.table`, a
`(n_states, n_actions)` array. Update it in place.

```python
class TDAgent(TabularAgent):
    def update(self, state, action, reward, next_state, next_action, terminated) -> None: ...

class QLearning(TDAgent): ...
class Sarsa(TDAgent): ...
class ExpectedSarsa(TDAgent): ...

class MonteCarlo(TabularAgent):
    def update_episode(self, episode: Sequence[Step]) -> None: ...
```

- **Q-learning**, **SARSA** and **Expected SARSA** are updated after every step, with step size
  `self.learning_rate` and discount `self.gamma`. `next_action` is the action the agent will
  actually take next. Use it where your algorithm needs it, and ignore it where it does not.
  Expected SARSA takes the expectation over the epsilon-greedy policy with the current
  `self.epsilon`: with probability epsilon a uniformly random action, otherwise the greedy one.
- When `terminated` is `True`, `next_state` is terminal and has no future value.
- **Monte Carlo** is updated once per episode, with every-visit Monte Carlo and the same
  constant step size: each visit's discounted return, the rewards from that step to the end of
  the episode, moves `Q(s, a)` towards it. A constant step size, rather than the sample average,
  forgets the returns of the early, almost random episodes.

You do not write the environment loop. `exercises_def/ex15/training.py` chooses actions
epsilon-greedily from your table, decays epsilon after each episode and calls your update.
Read it to see exactly when your methods are called.

## Test cases and performance criteria

There are two kinds of test case.

- **Update tests** feed a fixed sequence of transitions (or episodes, for Monte Carlo) to your
  update method, starting from a given table. The resulting table is compared to the expected
  one. `update_accuracy` is the fraction of the entries your updates should change that match.
- **Learning tests** train each agent on cliff walking with the given loop and a fixed seed, then
  follow its greedy policy from the start. `goal_rate` is the fraction of agents whose greedy
  policy reaches the goal, and `avg_greedy_return` is their mean return (at best `-13`).

After running the exercise you will find the report in `out/15/`. For each agent it shows the
learning curve and the greedy policy on the grid, with the path it takes. Compare the paths of
Q-learning and SARSA: one learns the path along the cliff, the other a safer one. Why?

## Run the exercise

```shell
python src/pdm4ar/main.py -e 15
```
