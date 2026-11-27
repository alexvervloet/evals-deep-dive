"""
evals/metrics.py: turn raw results into numbers you can act on.

Scorers tell you about one output. Metrics aggregate across the whole dataset
into the numbers you actually report and compare:

  - pass_rate / accuracy: the headline "how often is it right?"
  - precision / recall / F1: for classification, where *which kind* of error
    matters (a spam filter that flags everything has perfect recall, awful
    precision).
  - pass@k: for tasks you sample several times, did at least one of k tries pass?
  - pass^k ("pass hat k"): did ALL k tries pass? The reliability question for an
    agent that acts once per user, where every run has to work.
  - mean_std / confidence_interval: because LLM outputs vary run to run, a single
    number is a point estimate; you want the spread.
  - compare: a first fixed-horizon, independent-sample approximation to whether
    run B differs from run A. ``decision.py`` handles paired case outcomes,
    practical thresholds, power, multiplicity, and repeated looks.

All pure math, no API calls. This module is offline.
"""

import math
from statistics import mean, stdev


def pass_rate(scores) -> float:
    """Fraction that passed. Accepts a list of Score objects or of bools."""
    bools = [s.passed if hasattr(s, "passed") else bool(s) for s in scores]
    return sum(bools) / len(bools) if bools else 0.0


def _paired(predicted: list, expected: list, caller: str) -> None:
    """Refuse mismatched lengths instead of quietly scoring the overlap.

    `zip` truncates to the shorter list, which is the wrong default for a metric:
    a run that dropped predictions (an API error, a filtered row, a parse failure)
    would score *higher*, because the cases it lost stop counting. Four correct
    predictions against eight expected labels reads as 100%.

    A missing prediction is a result, not a gap. Decide what it means, and it is
    almost always a wrong answer, then pass a full-length list.
    """
    if len(predicted) != len(expected):
        raise ValueError(
            f"{caller}() got {len(predicted)} predictions for {len(expected)} expected "
            f"labels. Missing predictions are wrong answers, not absent cases: fill "
            f"them in (with None, or a sentinel that matches nothing) so they count."
        )


def accuracy(predicted: list, expected: list) -> float:
    """Fraction of predictions exactly equal to the expected label."""
    _paired(predicted, expected, "accuracy")
    return sum(p == e for p, e in zip(predicted, expected)) / len(expected) if expected else 0.0


def precision_recall_f1(predicted: list, expected: list, positive_label) -> dict:
    """Precision, recall, and F1 for one label (one-vs-rest).

    precision = of the ones we *called* positive, how many were? (penalizes false
    alarms). recall = of the *actually* positive ones, how many did we catch?
    (penalizes misses). F1 is their harmonic mean: one number balancing both.
    """
    _paired(predicted, expected, "precision_recall_f1")
    tp = sum(p == positive_label and e == positive_label for p, e in zip(predicted, expected))
    fp = sum(p == positive_label and e != positive_label for p, e in zip(predicted, expected))
    fn = sum(p != positive_label and e == positive_label for p, e in zip(predicted, expected))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def pass_at_k(attempts_per_example: list[list[bool]], k: int) -> float:
    """pass@k: fraction of examples where at least one of the first k attempts
    passed. The metric for "give the model a few tries" tasks (e.g. code gen).

    `attempts_per_example[i]` is the list of pass/fail booleans for example i.
    This simple version looks only at the first k attempts and ignores the rest.
    When you ran n > k trials, ``mean_pass_at_k`` uses all of them (the Codex
    paper's estimator), which gives a steadier number from the same data."""
    if not attempts_per_example:
        return 0.0
    solved = sum(any(attempts[:k]) for attempts in attempts_per_example)
    return solved / len(attempts_per_example)


def _check_trials(n: int, c: int, k: int, caller: str) -> None:
    """Refuse inputs the estimators can't answer, instead of returning a guess."""
    if k < 1:
        raise ValueError(f"{caller}(): k must be at least 1, got {k}.")
    if n < 1:
        raise ValueError(f"{caller}(): need at least one trial, got n={n}.")
    if not 0 <= c <= n:
        raise ValueError(f"{caller}(): successes c={c} must be between 0 and n={n}.")
    if k > n:
        raise ValueError(
            f"{caller}(): k={k} is more than the n={n} trials you ran. These "
            f"estimators can't say anything about k tries from fewer than k. Run "
            f"at least k trials per task."
        )


def pass_at_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one task: chance at least one of k tries passes.

    You ran the task n times and c passed. Picture drawing k of those n trials
    without replacement. The k draws all fail with probability
    C(n-c, k) / C(n, k), so pass@k = 1 - C(n-c, k) / C(n, k).
    (Chen et al. 2021, the Codex paper.) Plugging the pass rate into
    1 - (1 - c/n)**k looks simpler but is biased."""
    _check_trials(n, c, k, "pass_at_k_estimate")
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased pass^k for one task: chance ALL k tries pass.

    Same picture as pass@k: draw k of your n trials without replacement. All k
    are passes with probability C(c, k) / C(n, k). (Yao et al. 2024, tau-bench.)
    If c < k, no draw of k can be all passes, so the estimate is exactly 0.
    If c == n, every draw is all passes, so it is exactly 1.

    With a true per-trial success rate p and independent trials, pass^k = p**k,
    which falls toward zero as k grows for any p below 1."""
    _check_trials(n, c, k, "pass_hat_k_estimate")
    return math.comb(c, k) / math.comb(n, k)


def _mean_over_tasks(trials_per_task: list[list[bool]], k: int, estimator, caller: str) -> float:
    if not trials_per_task:
        raise ValueError(f"{caller}(): no tasks given.")
    per_task = [estimator(len(t), sum(bool(x) for x in t), k) for t in trials_per_task]
    return sum(per_task) / len(per_task)


def mean_pass_at_k(trials_per_task: list[list[bool]], k: int) -> float:
    """pass@k averaged over tasks, using every trial of every task.

    `trials_per_task[i]` is the pass/fail list from repeated runs of task i.
    Every task needs at least k trials."""
    return _mean_over_tasks(trials_per_task, k, pass_at_k_estimate, "mean_pass_at_k")


def mean_pass_hat_k(trials_per_task: list[list[bool]], k: int) -> float:
    """pass^k averaged over tasks, using every trial of every task.

    This is the number tau-bench reports. Every task needs at least k trials,
    and the trials must be independent: rerunning with a fixed seed or a warm
    cache can make every trial identical, which hides the variance pass^k is
    meant to expose."""
    return _mean_over_tasks(trials_per_task, k, pass_hat_k_estimate, "mean_pass_hat_k")


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and (sample) standard deviation. std is 0 for a single value."""
    if not values:
        return 0.0, 0.0
    m = mean(values)
    s = stdev(values) if len(values) > 1 else 0.0
    return m, s


def confidence_interval(values: list[float], z: float = 1.96) -> tuple[float, float]:
    """An approximate confidence interval for the mean (default ~95%, z=1.96).

    interval = mean ± z * (std / sqrt(n)). Wider with fewer samples or more
    spread, which is exactly why running an eval once and trusting the number is
    risky. (Normal approximation; fine for teaching, use a t-distribution or
    bootstrap for small-n rigor.)"""
    if len(values) < 2:
        m = values[0] if values else 0.0
        return m, m
    m, s = mean_std(values)
    half = z * s / math.sqrt(len(values))
    return m - half, m + half


def compare(a_values: list[float], b_values: list[float], z: float = 1.96) -> dict:
    """Screen whether independent fixed-horizon samples B and A differ.

    Returns the means, the difference (B − A), the margin of error on that
    difference, and `likely_real`: True when the difference is larger than the
    margin (its normal-approximation interval excludes zero).

    This intentionally small first lesson treats the two lists as independent and
    spends one unadjusted error budget at one fixed horizon. It does not justify a
    release decision when both systems answered the same cases, when several
    metrics were inspected, or when results were checked repeatedly. Preserve
    per-case pairs and use ``paired_bootstrap`` plus a predeclared decision policy
    from :mod:`evals.decision` for those cases.
    """
    ma, sa = mean_std(a_values)
    mb, sb = mean_std(b_values)
    na, nb = len(a_values), len(b_values)
    se = math.sqrt((sa**2 / na if na else 0) + (sb**2 / nb if nb else 0))
    diff = mb - ma
    margin = z * se
    return {
        "mean_a": ma,
        "mean_b": mb,
        "diff": diff,
        "margin": margin,
        "likely_real": abs(diff) > margin and margin > 0,
    }
