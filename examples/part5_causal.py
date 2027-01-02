"""Part 5, Section 5: would it have happened anyway?

    python examples/part5_causal.py        (about 10 seconds)

Everything here is simulated with a known answer, so that you can see whether an estimator
recovers it. The parameters are chosen near the published values for illustration.
"""

from __future__ import annotations

import numpy as np

from _common import heron, save, section, table
from evorec.causal import (
    ab_test,
    causal_share_from_shocks,
    decompose_gap,
    incremental_clicks,
    sample_size_two_proportions,
    simulate_shocks,
)


def holdout() -> tuple[list[dict], str]:
    """Half of the members get popular titles only. Compare what the dashboard and the test say."""
    log = heron(holdout_share=0.5)
    ev = log.events[log.events["type"] == "play"].drop_duplicates(["request_id", "item_id"])
    n = len(log.users)
    treated = ~log.users["holdout"].to_numpy(bool)
    done = ev["value"].to_numpy() >= 0.9 * log.items["minutes"].to_numpy()[ev["item_id"]]
    total = np.bincount(ev["user_id"], minlength=n).astype(float)
    home = np.bincount(ev["user_id"][ev["source"] == "home"], minlength=n).astype(float)
    finished = np.bincount(ev["user_id"], done, n)
    rows = []
    for name, y in (("plays per member", total), ("finished plays per member", finished)):
        a, b = y[treated], y[~treated]
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        d = a.mean() - b.mean()
        rows.append(
            {
                "outcome": name,
                "personalized": a.mean(),
                "popular titles only": b.mean(),
                "difference": d,
                "95% interval": f"{d - 1.96 * se:+.2f} to {d + 1.96 * se:+.2f}",
            }
        )
    credited = [home[treated].mean(), home[~treated].mean()]
    note = (
        f"A dashboard credits {credited[0]:.1f} plays per member to the personalized home page, and "
        f"{credited[1]:.1f} to a home page of popular titles. Personalization itself added "
        f"{rows[0]['difference']:.1f} plays per member."
    )
    return rows, note


def main() -> None:
    section("1. Attributed clicks versus caused clicks")
    caused, anyway = incremental_clicks(1000, 0.25)
    print(
        f"1,000 attributed clicks at a causal share of 25%: {caused:.0f} caused, {anyway:.0f} anyway"
    )

    section("2. Estimating the causal share from traffic shocks")
    truth, filtered, naive = [], [], []
    for seed in range(20):
        data = simulate_shocks(seed=seed)
        truth.append(data.causal_share)
        filtered.append(causal_share_from_shocks(data).causal_share)
        naive.append(causal_share_from_shocks(data, max_direct_change=None).causal_share)
    rows = [
        {"estimate": name, "mean over 20 logs": np.mean(v), "lowest": min(v), "highest": max(v)}
        for name, v in (
            ("truth", truth),
            ("shocks, direct traffic to the recommended product unchanged", filtered),
            ("shocks, no filter", naive),
        )
    ]
    text = table(rows)
    print(text)
    print("Without the filter, events that raise demand for both products count as causal.")

    section("3. Selection, exposure, and targeting")
    # Members differ in how much they want the title and in how much a nudge moves them.
    rng = np.random.default_rng(0)
    n = 400_000
    want = rng.normal(size=n)
    nudge = 0.5 * want + np.sqrt(1 - 0.25) * rng.normal(size=n)
    y0 = 0.02 * np.exp(0.55 * want - 0.55**2 / 2)
    y1 = y0 + 0.0040 * np.exp(1.2 * nudge - 1.2**2 / 2)
    targeted = (want + nudge + 0.8 * rng.normal(size=n)) > 2.0
    gap = decompose_gap(y0, y1, targeted)
    observed = y1[targeted].mean() - y0.mean()
    print(
        f"targeted members {targeted.mean():.1%}, observed gap {observed:.4f}, sum {gap.total:.4f}"
    )
    shares = [{"part": k, "share of the gap": v} for k, v in gap.shares().items()]
    print(table(shares))
    print("Zielnicki et al. (2025) report 51.3%, 6.8%, and 41.9% for Netflix.")

    section("4. How many members does the test need?")
    need = sample_size_two_proportions(0.040, 0.042)
    print(f"4.0% versus 4.2%, 80% power, 5% level: {need:,} members per group")
    r = ab_test(round(0.040 * 20_000 / 2), 10_000, round(0.042 * 20_000 / 2), 10_000)
    print(
        f"with 20,000 members in total: difference {r.difference:+.2%}, 95% interval "
        f"{r.ci[0]:+.2%} to {r.ci[1]:+.2%}, p = {r.p_value:.2f}"
    )
    r = ab_test(round(0.040 * need), need, round(0.042 * need), need)
    print(
        f"with {2 * need:,} members in total: difference {r.difference:+.2%}, 95% interval "
        f"{r.ci[0]:+.2%} to {r.ci[1]:+.2%}, p = {r.p_value:.3f}"
    )

    section("5. A holdout group without personalization")
    held, note = holdout()
    print(note + "\n")
    print(table(held, 2))
    print("The holdout still sees popular titles, so this is the value of personalization alone.")
    save(
        "part5_causal.md",
        "# Part 5: causal share of recommendation clicks, simulated logs\n\n"
        + text
        + "\n\n# Decomposition of the gap, simulated members\n\n"
        + table(shares)
        + "\n\n# Holdout without personalization, simulated log\n\n"
        + note
        + "\n\n"
        + table(held, 2),
    )


if __name__ == "__main__":
    main()
