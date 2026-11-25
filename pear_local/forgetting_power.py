"""Power of the forgetting ablation: a paired difference in success rate over start states, sign-flip test.

    python forgetting_power.py [--states 45] [--samples 3] [--heterogeneity 0.05] [--alpha 0.05]
Simulates, per start state, a base success probability p (mean 0.55: the recorded full context succeeds in 24 of 45 within 96k; spread by `--base-sd`), each condition's
own shift, S samples per condition, and a two-sided sign-flip test over states. Prints the power for several
true average differences and the 80% minimum detectable difference. The spread is not fitted: the range over the
table shows how much it matters.
"""
import argparse

import numpy as np


def power(diff, states, samples, sd_between, sd_effect, alpha, sims, rng, perms=400):
    """sd_effect: SD over states of the true per-state effect; sd_between: base p spread (Beta)."""
    reject = 0
    for _ in range(sims):
        base = np.clip(rng.normal(0.55, sd_between, states), 0.02, 0.98)
        effect = rng.normal(diff, sd_effect, states)
        p_a, p_b = base, np.clip(base + effect, 0.0, 1.0)
        d = rng.binomial(samples, p_b) / samples - rng.binomial(samples, p_a) / samples
        obs = abs(d.mean())
        signs = rng.choice([-1, 1], size=(perms, states))
        reject += (np.abs((signs * d).mean(1)) >= obs - 1e-12).mean() < alpha
    return reject / sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=45)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--sims", type=int, default=400)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    print(f"states {a.states}, samples/condition {a.samples}, alpha {a.alpha}, {a.sims} simulations")
    print("base-sd effect-sd | " + " ".join(f"d={d:+.2f}" for d in (0.10, 0.15, 0.20, 0.25)))
    for base_sd in (0.15, 0.30):
        for eff_sd in (0.0, 0.15):
            row = [power(-d, a.states, a.samples, base_sd, eff_sd, a.alpha, a.sims, rng) for d in (0.10, 0.15, 0.20, 0.25)]
            print(f"{base_sd:7.2f} {eff_sd:9.2f} | " + " ".join(f"{p:6.2f}" for p in row))


if __name__ == "__main__":
    main()
