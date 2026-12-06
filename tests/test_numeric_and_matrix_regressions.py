from fractions import Fraction
from math import comb, exp
from sys import get_int_max_str_digits

import pytest

from maths.binomial_distribution import binomial_distribution
from maths.continued_fraction import continued_fraction
from maths.number_of_digits import num_digits_fast, num_digits_faster
from matrix.largest_square_area_in_matrix import (
    largest_square_area_in_matrix_bottom_up_space_optimization,
    largest_square_area_in_matrix_top_down_approch_with_dp,
)


def test_space_optimized_square_preserves_next_row() -> None:
    matrix = [[1, 1, 1], [1, 1, 1], [1, 1, 0]]
    assert largest_square_area_in_matrix_bottom_up_space_optimization(3, 3, matrix) == 2


def test_memoized_square_caches_zero_cells() -> None:
    visits = 0

    class Zero(int):
        def __bool__(self) -> bool:
            nonlocal visits
            visits += 1
            return False

    rows, cols = 5, 6
    matrix: list[list[int]] = [[Zero() for _ in range(cols)] for _ in range(rows)]
    assert (
        largest_square_area_in_matrix_top_down_approch_with_dp(rows, cols, matrix) == 0
    )
    assert visits == rows * cols


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        (Fraction(2**53 + 3), [2**53 + 3]),
        (Fraction(10**400, 3), [10**400 // 3, 3]),
        (Fraction(-(10**400), 3), [-(10**400) // 3, 1, 2]),
    ],
)
def test_large_continued_fraction(number: Fraction, expected: list[int]) -> None:
    assert continued_fraction(number) == expected


@pytest.mark.parametrize("exponent", [1, 15, 16, 300])
def test_digit_count_around_powers_of_ten(exponent: int) -> None:
    power = 10**exponent
    assert num_digits_fast(power - 1) == exponent
    assert num_digits_fast(-power) == exponent + 1
    assert num_digits_fast(power + 1) == exponent + 1


def test_digit_count_beyond_decimal_conversion_limit() -> None:
    limit = get_int_max_str_digits()
    if not limit:
        pytest.skip("This interpreter has disabled the decimal conversion limit")
    assert num_digits_faster(-(10**limit)) == limit + 1


@pytest.mark.parametrize(("successes", "trials"), [(85, 171), (1000, 2000), (0, 1074)])
def test_fair_binomial_probability_extreme_values(successes: int, trials: int) -> None:
    expected = comb(trials, successes) / 2**trials
    assert binomial_distribution(successes, trials, 0.5) == pytest.approx(
        expected, rel=1e-11, abs=0.0
    )


def test_binomial_probability_with_tiny_success_probability() -> None:
    assert binomial_distribution(0, 10**17, 1e-17) == pytest.approx(exp(-1), rel=1e-14)
