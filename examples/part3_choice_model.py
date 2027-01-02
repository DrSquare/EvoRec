"""Part 3, Section 3: softmax retrieval is a logit model, with its strengths and its weakness.

python examples/part3_choice_model.py        (about 1 minute)
"""

from __future__ import annotations

import numpy as np

from _common import SMALL, save, section, table
from evorec.choice import fit_logit, logit_probabilities, sample_choice_sets


def duplicates(n_logs: int) -> str:
    """In-batch negatives with logQ, where popular titles occur many times in each batch."""
    n_items, batch, n_batches = 1000, 512, 12
    beta = np.array([1.0, 1.5])
    kept, masked = [], []
    for seed in range(n_logs):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n_items, 2))
        taste = rng.normal(size=batch * n_batches)
        u = np.outer(taste, x[:, 0]) * beta[0] + x[:, 1] * beta[1]
        chosen = (u + rng.gumbel(size=u.shape)).argmax(1)
        member = np.outer(rng.normal(size=20_000), x[:, 0]) * beta[0] + x[:, 1] * beta[1]
        q = logit_probabilities(member).mean(0)  # the true share of each title
        z, off, copy = [], [], []
        for i in np.array_split(np.arange(len(chosen)), n_batches):
            it = chosen[i]
            # Column 0 must hold the choice, so roll each row until its own title comes first.
            cols = (np.arange(batch)[None] + np.arange(batch)[:, None]) % batch
            sets = it[cols]
            wide = np.broadcast_to(x[sets, 1], sets.shape)
            z.append(np.stack([taste[i][:, None] * x[sets, 0], wide], -1))
            off.append(np.log(q[sets]))
            same = sets == it[:, None]
            same[:, 0] = False
            copy.append(same)
        z, off, copy = map(np.concatenate, (z, off, copy))
        kept.append(fit_logit(z, off).beta)
        masked.append(fit_logit(z, np.where(copy, np.inf, off)).beta)
    rows = [
        {"copies of the chosen title": name, "beta 1": np.mean(b, 0)[0], "beta 2": np.mean(b, 0)[1]}
        for name, b in (("kept", kept), ("masked", masked), ("truth", [beta]))
    ]
    return table(rows)


def main() -> None:
    section("1. McFadden's sampling result, on a catalog of 5,000 titles")
    rng = np.random.default_rng(0)
    n_items, n_choices = 5000, 1000 if SMALL else 8000
    beta = np.array([1.0, -0.5, 0.8])
    x = rng.normal(size=(n_items, 3))  # title attributes
    taste = rng.normal(size=(n_choices, 3))  # each choice comes from a different member
    # Utility: attributes times the member's own interests, plus a main effect of attribute 3.
    z = np.stack([taste[:, [0]] * x[:, 0], taste[:, [1]] * x[:, 1]], -1)
    z = np.concatenate([z, np.broadcast_to(x[:, 2], (n_choices, n_items))[..., None]], -1)
    chosen = (z @ beta + rng.gumbel(size=(n_choices, n_items))).argmax(1)

    # In-batch negatives arrive in proportion to popularity. Attribute 3 makes a title popular.
    popularity = np.exp(beta[2] * x[:, 2])
    popularity /= popularity.sum()
    uniform = np.full(n_items, 1 / n_items)
    rows = []
    for name, q, correct in (
        ("uniform, no correction needed", uniform, False),
        ("by popularity, no correction", popularity, False),
        ("by popularity, minus log q", popularity, True),
    ):
        sets = sample_choice_sets(chosen, q, 50, rng)
        fit = fit_logit(
            z[np.arange(n_choices)[:, None], sets], np.log(q[sets]) if correct else None
        )
        rows.append(
            {
                "negatives": name,
                **{f"beta {k + 1}": f"{fit.beta[k]:+.2f} ({fit.stderr[k]:.2f})" for k in range(3)},
            }
        )
    rows.append(
        {"negatives": "truth", **{f"beta {k + 1}": f"{b:+.2f}" for k, b in enumerate(beta)}}
    )
    text = table(rows)
    print(text)
    print(
        "\nWith 50 of 5,000 alternatives, the estimates are close to the truth when the sampling rule"
        "\nis accounted for. Without the correction, the effect that makes a title popular (beta 3)"
        "\nis lost. This is the logQ correction of a two-tower model, estimated the econometric way."
    )
    section("2. Repeated titles in a batch: keep them or mask them?")
    dup = duplicates(3 if SMALL else 10)
    print(dup)
    print(
        "With the logQ correction, every copy of a title is one draw, and the correction counts every"
        "\ndraw. Masking the copies removes draws that were already accounted for. The error is small."
    )
    save(
        "part3_choice_model.md",
        "# Part 3: logit estimates from sampled alternatives\n\n"
        + text
        + "\n\n## Repeated titles in a batch of 512, 1,000 titles\n\n"
        + dup,
    )

    section("3. The weakness: independence of irrelevant alternatives")
    titles = ["The Night Listener", "Just My Luck", "Superman Returns"]
    s = np.array([0.8, 0.5, 0.1])
    before = logit_probabilities(s, 0.5)
    after = logit_probabilities(np.append(s, 0.8), 0.5)
    print(
        table(
            [
                {"title": t, "before": b, "with a near-copy": a, "change": a / b - 1}
                for t, b, a in zip([*titles, "near-copy"], np.append(before, np.nan), after)
            ]
        )
    )
    print("Every title loses the same share, although the copy competes only with the original.")


if __name__ == "__main__":
    main()
