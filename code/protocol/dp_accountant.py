"""
Hospital-level differential privacy for the released sum of clipped updates.

Mechanism per round: S = sum over hospitals of clip(delta_k, C) + N(0, sigma^2 C^2 I).
Neighbouring datasets differ by adding or removing one hospital, so the sum changes by at most C:
sensitivity C, noise multiplier sigma. Hospitals must use uniform weights and all report each round
(sampling rate 1, no subsampling amplification). T rounds compose.

Rényi DP of the Gaussian mechanism: eps_RDP(alpha) = alpha / (2 sigma^2) per round.
Composed over T rounds and converted with the standard bound eps = eps_RDP(alpha) + log(1/delta)/(alpha-1),
minimised over alpha > 1. Closed form:
    eps = T / (2 sigma^2) + sqrt(2 T log(1/delta)) / sigma
"""
import math


def epsilon_closed_form(sigma, T, delta):
    return T / (2 * sigma ** 2) + math.sqrt(2 * T * math.log(1 / delta)) / sigma


def epsilon_numeric(sigma, T, delta):
    best = float("inf")
    for k in range(1, 200001):
        alpha = 1 + k * 0.001
        eps = T * alpha / (2 * sigma ** 2) + math.log(1 / delta) / (alpha - 1)
        best = min(best, eps)
    return best


if __name__ == "__main__":
    T, delta = 100, 1e-5
    print(f"Rounds T = {T}, delta = {delta}")
    print("sigma   epsilon (closed form)   epsilon (numeric check)")
    for sigma in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
        c = epsilon_closed_form(sigma, T, delta)
        n = epsilon_numeric(sigma, T, delta)
        print(f"{sigma:>5}   {c:>12.2f}              {n:>12.2f}")
