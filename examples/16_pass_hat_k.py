"""
Example 16: pass@k against pass^k, or "can it?" against "will it, every time?" (offline)

Run an agent on the same task several times and you get a row of passes and
fails. Two different questions can be asked of that row:

  - pass@k   did AT LEAST ONE of k tries pass?  ("can it solve this at all?")
  - pass^k   did ALL k tries pass?               ("will it work every time?")

pass@k fits when something picks the best of k: a human reviews several drafts,
or a test suite verifies each attempt and you retry until one passes. pass^k
fits when the agent acts once per user and nobody gets a retry: a support agent
that issues a refund, a booking agent that changes a flight. pass^k comes from
the tau-bench paper (Yao et al. 2024).

Both are estimated from n trials with c passes, by picturing k of the n trials
drawn without replacement:

  pass@k = 1 - C(n-c, k) / C(n, k)     (Chen et al. 2021, the Codex paper)
  pass^k =     C(c, k)   / C(n, k)     (Yao et al. 2024, tau-bench)

Part 1 shows two agents where pass@k and pass^k pick different winners.
Part 2 shows that pass^k falls as k grows for any per-trial rate below 1.
Part 3 checks, with a fixed seed, that the estimator recovers the true p**k.

Run it:

    python examples/16_pass_hat_k.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evals

K = 4  # Choose k before you look at results, like any other metric.
T, F = True, False

# --- Part 1: the same 4 tasks, run 8 times each, for two agents. ---
# These rows are written out by hand so you can count them yourself.
FLAKY = {
    "refund a duplicate charge": [T, T, T, T, T, T, T, T],
    "change a flight date":      [T, F, T, T, F, T, F, T],
    "cancel and rebook":         [F, T, T, F, F, T, F, T],
    "update a billing address":  [F, F, T, F, T, F, F, T],
}
STEADY = {
    "refund a duplicate charge": [T, T, T, T, T, T, T, T],
    "change a flight date":      [T, T, T, T, T, T, T, T],
    "cancel and rebook":         [T, T, T, T, T, T, T, T],
    "update a billing address":  [F, F, F, F, F, F, F, F],
}


def show(name: str, agent: dict[str, list[bool]]) -> None:
    print(f"\n{name}")
    print(f"  {'task':<27} {'passes':>7} {'pass@1':>7} {f'pass@{K}':>7} {f'pass^{K}':>7}")
    for task, trials in agent.items():
        n, c = len(trials), sum(trials)
        print(
            f"  {task:<27} {f'{c}/{n}':>7} {c / n:>7.0%} "
            f"{evals.pass_at_k_estimate(n, c, K):>7.0%} "
            f"{evals.pass_hat_k_estimate(n, c, K):>7.0%}"
        )
    rows = list(agent.values())
    print(
        f"  {'mean over tasks':<27} {'':>7} {evals.mean_pass_hat_k(rows, 1):>7.0%} "
        f"{evals.mean_pass_at_k(rows, K):>7.0%} {evals.mean_pass_hat_k(rows, K):>7.0%}"
    )


print("Part 1: two agents, 4 tasks, 8 independent trials per task")
show("Flaky agent", FLAKY)
show("Steady agent", STEADY)

flaky_at, steady_at = evals.mean_pass_at_k(list(FLAKY.values()), K), evals.mean_pass_at_k(list(STEADY.values()), K)
flaky_hat, steady_hat = evals.mean_pass_hat_k(list(FLAKY.values()), K), evals.mean_pass_hat_k(list(STEADY.values()), K)
print(
    f"\npass@{K} prefers the flaky agent ({flaky_at:.0%} vs {steady_at:.0%}). "
    f"pass^{K} prefers the steady one ({flaky_hat:.0%} vs {steady_hat:.0%})."
)
print(
    f"Look at 'change a flight date' for the flaky agent: pass@{K} is 100%, so it can do\n"
    f"the task. pass^{K} is 7%: four customers in a row rarely all get it done."
)
print(
    "Neither metric is wrong. They answer different questions. The steady agent also\n"
    "has a cost: it never updates a billing address. But a failure that happens every\n"
    "time is easy to find and route to a human. A failure on 5 runs in 8 is not."
)

# --- Part 2: pass^k = p**k when trials are independent. ---
print("\nPart 2: with per-trial success rate p and independent trials, pass^k = p**k")
ks = [1, 2, 4, 8, 16]
print(f"  {'p':>5}  " + "".join(f"{f'pass^{k}':>9}" for k in ks))
for p in [1.0, 0.99, 0.95, 0.90, 0.70]:
    print(f"  {p:>5.2f}  " + "".join(f"{p**k:>9.1%}" for k in ks))
print(
    "  Only p = 1.00 holds steady. Every other row falls toward zero as k grows.\n"
    f"  pass@k = 1 - (1-p)**k moves the other way: at p = 0.70, pass@4 is already "
    f"{1 - 0.3**4:.1%}."
)

# --- Part 3: the estimator recovers p**k from finite trials. ---
SEED, TASKS, N, P = 16, 200, 10, 0.90
rng = random.Random(SEED)
simulated = [[rng.random() < P for _ in range(N)] for _ in range(TASKS)]
print(
    f"\nPart 3: {TASKS} simulated tasks, {N} trials each, true p = {P} (seed {SEED})"
)
print(f"  {'k':>3} {'estimated pass^k':>18} {'true p**k':>10}")
for k in [1, 2, 4, 8]:
    print(f"  {k:>3} {evals.mean_pass_hat_k(simulated, k):>18.1%} {P**k:>10.1%}")
print(
    "  The estimate tracks p**k but is not exact, because the trials are a sample.\n"
    "  To compare two agents on pass^k for a release, treat each task's pass^k as the\n"
    "  per-case outcome and run the paired decision from example 14."
)
