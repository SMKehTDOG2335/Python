"""For more information about the Binomial Distribution -
https://en.wikipedia.org/wiki/Binomial_distribution"""

from math import comb, exp, fsum, log, log1p
from sys import float_info


def binomial_distribution(successes: int, trials: int, prob: float) -> float:
    """
    Return probability of k successes out of n tries, with p probability for one
    success

    Compute the coefficient exactly and use logarithms when the intermediate
    values would exceed the floating-point range.

    >>> binomial_distribution(3, 5, 0.7)
    0.30870000000000003
    >>> binomial_distribution (2, 4, 0.5)
    0.375
    """
    if successes > trials:
        raise ValueError("""successes must be lower or equal to trials""")
    if trials < 0 or successes < 0:
        raise ValueError("the function is defined for non-negative integers")
    if not isinstance(successes, int) or not isinstance(trials, int):
        raise ValueError("the function is defined for non-negative integers")
    if not 0 < prob < 1:
        raise ValueError("prob has to be in range of 1 - 0")
    failures = trials - successes
    coefficient = comb(trials, successes)
    failure_prob = 1 - prob
    log_failure_prob = log1p(-prob)
    # Avoid amplifying rounding in 1 - prob when raising it to a power.
    failure_factor = (
        failure_prob**failures
        if 1 - failure_prob == prob
        else exp(failures * log_failure_prob)
    )
    probability = prob**successes * failure_factor
    if probability >= float_info.min:
        try:
            return probability * coefficient
        except OverflowError:
            pass

    return exp(
        fsum((log(coefficient), successes * log(prob), failures * log_failure_prob))
    )


if __name__ == "__main__":
    from doctest import testmod

    testmod()
    print("Probability of 2 successes out of 4 trials")
    print("with probability of 0.75 is:", end=" ")
    print(binomial_distribution(2, 4, 0.75))
