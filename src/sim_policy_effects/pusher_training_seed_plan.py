"""Prospective paired-seed sensitivity analysis for Pusher training effects."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist, stdev

import mpmath


def required_pairs(sigma: float, effect: float, power: float, alpha: float = 0.05) -> int:
    """Large-sample two-sided paired-mean approximation."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return math.ceil((z * sigma / effect) ** 2)


def chi_square_quantile(probability: float, degrees_of_freedom: int) -> float:
    """Invert the chi-square CDF by bisection without SciPy."""
    shape = degrees_of_freedom / 2

    def cdf(value: float) -> float:
        return float(mpmath.gammainc(shape, 0, value / 2, regularized=True))

    low, high = 0.0, max(1.0, float(degrees_of_freedom))
    while cdf(high) < probability:
        high *= 2
    for _ in range(100):
        middle = (low + high) / 2
        if cdf(middle) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analysis = json.loads(args.analysis.read_text())
    effects = analysis["metrics"]["task_progress"]["training_effect_corrected_minus_stale"]["corrected"]["seed_effects"]
    sigma = stdev(effects)
    degrees_of_freedom = len(effects) - 1
    variance_upper = {
        str(confidence): math.sqrt(
            degrees_of_freedom
            * sigma**2
            / chi_square_quantile(1 - confidence, degrees_of_freedom)
        )
        for confidence in (0.8, 0.9, 0.95)
    }
    thresholds_mm = (2.5, 5.0, 7.5, 10.0)
    result = {
        "pilot_seed_effects_m": effects,
        "pilot_mean_effect_m": sum(effects) / len(effects),
        "pilot_paired_sd_m": sigma,
        "variance_degrees_of_freedom": degrees_of_freedom,
        "one_sided_upper_sigma_m": variance_upper,
        "method": "large-sample two-sided paired-mean normal approximation; alpha=0.05",
        "required_paired_seeds_using_pilot_sd": {
            str(mm): {
                "effect_m": mm / 1000,
                "power_0.8": required_pairs(sigma, mm / 1000, 0.8),
                "power_0.9": required_pairs(sigma, mm / 1000, 0.9),
            }
            for mm in thresholds_mm
        },
        "required_paired_seeds_using_80pct_upper_sigma": {
            str(mm): {
                "effect_m": mm / 1000,
                "power_0.8": required_pairs(variance_upper["0.8"], mm / 1000, 0.8),
                "power_0.9": required_pairs(variance_upper["0.8"], mm / 1000, 0.9),
            }
            for mm in thresholds_mm
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
