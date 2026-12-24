"""Small, dependency-free statistics. Same methods as the thesis (Wilson, McNemar, kappa)."""
from math import comb, sqrt

Z95 = 1.959963984540054


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Returns (0, 1) when n is 0: we know nothing."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def agreement(a: list[bool], b: list[bool]) -> tuple[float, float]:
    """(share of equal verdicts, Cohen's kappa) for two graders."""
    if len(a) != len(b) or not a:
        raise ValueError("need two verdict lists of the same, non-zero length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, 1.0 if pe == 1 else (po - pe) / (1 - pe)
