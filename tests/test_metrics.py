"""Метрики сверяются с прямым определением: перебором пар и формулами «в лоб»."""

import itertools
import random

import pytest

from photoranker.eval.metrics import (
    binary_scores,
    macro_f1,
    pairwise_scores,
    preference_scores,
    weighted_kappa,
)


def brute_pairwise(ref: list[int], pred: list[int]) -> tuple[int, int, int]:
    pairs = list(itertools.combinations(range(len(ref)), 2))
    r = {(i, j) for i, j in pairs if ref[i] == ref[j]}
    p = {(i, j) for i, j in pairs if pred[i] == pred[j]}
    return len(r), len(p), len(r & p)


def test_pairwise_known_example() -> None:
    s = pairwise_scores([1, 1, 2, 2, 2], [1, 1, 1, 2, 2])
    assert (s.pairs_reference, s.pairs_predicted, s.pairs_common) == (4, 4, 2)
    assert s.f1 == pytest.approx(0.5)
    assert pairwise_scores([1, 2, 3], [7, 8, 9]).f1 == 1.0  # одиночки у обоих
    assert pairwise_scores([1, 1], [1, 2]).f1 == 0.0


def test_pairwise_matches_brute_force() -> None:
    rng = random.Random(4)
    for _ in range(200):
        n = rng.randint(1, 25)
        ref = [rng.randint(1, 6) for _ in range(n)]
        pred = [rng.randint(1, 6) for _ in range(n)]
        s = pairwise_scores(ref, pred)
        assert (s.pairs_reference, s.pairs_predicted, s.pairs_common) == brute_pairwise(ref, pred)
        assert s.f1 == pytest.approx(pairwise_scores(pred, ref).f1)  # симметрична


def brute_kappa(a: list[int], b: list[int], cats: list[int], quadratic: bool) -> float:
    n, k = len(a), len(cats)
    w = [
        [((i - j) / (k - 1)) ** 2 if quadratic else float(i != j) for j in range(k)]
        for i in range(k)
    ]
    obs = sum(w[cats.index(x)][cats.index(y)] for x, y in zip(a, b, strict=True)) / n
    pa = [a.count(c) / n for c in cats]
    pb = [b.count(c) / n for c in cats]
    exp = sum(w[i][j] * pa[i] * pb[j] for i in range(k) for j in range(k))
    return 1 - obs / exp


def test_binary_scores_and_kappa() -> None:
    s = binary_scores([True, False, True, False], [True, True, False, False])
    assert (s.true_positives, s.positives_reference, s.positives_predicted) == (1, 2, 2)
    assert s.f1 == pytest.approx(0.5) and s.kappa == pytest.approx(0.0)
    assert binary_scores([False] * 5, [False] * 5).f1 is None  # класс не встретился
    assert binary_scores([False] * 5, [False] * 5).kappa is None
    rng = random.Random(9)
    for _ in range(100):
        a = [rng.random() < 0.3 for _ in range(40)]
        b = [x if rng.random() < 0.8 else not x for x in a]
        if len(set(a)) == 2 or len(set(b)) == 2:
            expected = brute_kappa(
                [int(x) for x in a], [int(x) for x in b], [0, 1], quadratic=False
            )
            assert binary_scores(a, b).kappa == pytest.approx(expected)
    assert macro_f1([binary_scores([1, 0], [1, 0]), binary_scores([0, 0], [0, 0])]) == 1.0


def test_weighted_kappa_matches_definition() -> None:
    cats = [1, 2, 3, 4]
    assert weighted_kappa(cats, cats, cats) == pytest.approx(1.0)
    assert weighted_kappa([2, 2], [2, 2], cats) is None
    rng = random.Random(1)
    for _ in range(100):
        a = [rng.choice(cats) for _ in range(30)]
        b = [min(4, max(1, x + rng.choice([-1, 0, 0, 1]))) for x in a]
        assert weighted_kappa(a, b, cats) == pytest.approx(brute_kappa(a, b, cats, quadratic=True))


def test_preferences_match_definition() -> None:
    s = preference_scores([1, 1, 1, 2], [4, 3, 3, 4], [0.9, 0.5, 0.1, 0.3])
    # серия 1: пары (0,1) 4>3 и 0,9>0,5 — совпало; (0,2) 4>3 и 0,9>0,1 — совпало;
    # (1,2) равенство у эталона — не сравнимо; серия 2 из одного кадра пар не даёт.
    assert (s.pairs, s.decided_reference, s.decided_predicted, s.comparable, s.agreed) == (
        3,
        2,
        3,
        2,
        2,
    )
    rng = random.Random(2)
    for _ in range(100):
        n = rng.randint(2, 15)
        groups = [rng.randint(1, 3) for _ in range(n)]
        ref = [rng.randint(1, 4) for _ in range(n)]
        pred = [rng.randint(1, 4) for _ in range(n)]
        s = preference_scores(groups, ref, pred)
        pairs = [(i, j) for i, j in itertools.combinations(range(n), 2) if groups[i] == groups[j]]
        comp = [(i, j) for i, j in pairs if ref[i] != ref[j] and pred[i] != pred[j]]
        agree = sum((ref[i] > ref[j]) == (pred[i] > pred[j]) for i, j in comp)
        assert (s.pairs, s.comparable, s.agreed) == (len(pairs), len(comp), agree)
