"""Part 2, Section 6: matrix factorization and factorization machines.

python examples/part2_matrix_factorization.py        (about 5 seconds)
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

from _common import section, table
from evorec import toy
from evorec.fm import fit_fm
from evorec.mf import fit_rating_mf, restarts


def main() -> None:
    r, toby = toy.RATINGS, toy.TOBY
    film = toy.FILMS.index("The Night Listener")
    blanks = [i for i in range(r.shape[1]) if np.isnan(r[toby, i])]

    section("1. Two hundred random starts (failure 3: the objective is not convex)")
    fits = restarts(r, range(200))
    best, worst = fits[0], fits[-1]
    n_best = sum(m.loss < best.loss + 1e-3 for m in fits)
    print(
        table(
            [
                {
                    "solution": name,
                    "starts": count,
                    "loss": m.loss,
                    **{toy.FILMS[i]: m.predict()[toby, i] for i in blanks},
                }
                for name, m, count in (("best", best, n_best), ("worst", worst, 200 - n_best))
            ],
            2,
        )
    )
    print(f"The second solution has a {worst.loss / best.loss - 1:.0%} higher loss.")

    section("2. How the prediction for Toby and The Night Listener is built")
    parts = [
        best.mu,
        best.user_bias[toby],
        best.item_bias[film],
        float(best.p[toby] @ best.q[film]),
    ]
    names = ["average rating", "Toby's bias", "title's bias", "interaction p . q"]
    for name, v in zip(names, parts):
        print(f"{name:20s}{v:+.2f}")
    print(f"{'prediction':20s}{sum(parts):+.2f}")

    section("3. Blanks are not zeros")
    zeros = fit_rating_mf(np.nan_to_num(r, nan=0.0))
    print(
        table(
            [
                {"blanks are": name, **{toy.FILMS[i]: m.predict()[toby, i] for i in blanks}}
                for name, m in (("unknown", best), ("zeros", zeros))
            ],
            2,
        )
    )
    print("With zeros, the model learns who rated what, and Toby's blanks are pulled to zero.")

    section("4. A factorization machine scores a combination that nobody has tried")
    # Liking depends on device, genre, and day. The cell (tablet, documentary, Sunday) is held out.
    devices, genres = ["tv", "tablet", "phone"], ["mystery", "documentary", "comedy", "kids"]
    days = ["Friday", "Saturday", "Sunday"]
    rng = np.random.default_rng(0)
    fields = [rng.normal(size=(len(f), 2)) for f in (devices, genres, days)]
    held = (devices.index("tablet"), genres.index("documentary"), days.index("Sunday"))
    x, y, truth = [], [], {}
    for d, g, s in itertools.product(range(3), range(4), range(3)):
        a, b, c = fields[0][d], fields[1][g], fields[2][s]
        truth[d, g, s] = float(a @ b + a @ c + b @ c)
        if (d, g, s) != held:
            for _ in range(30):
                x.append((d, 3 + g, 7 + s))
                y.append(truth[d, g, s] + rng.normal(0, 0.3))
    y = np.array(y)
    fm = fit_fm(torch.tensor(x), torch.tensor(y, dtype=torch.float32), n_features=10, n_factors=4)
    with torch.no_grad():
        predicted = float(fm(torch.tensor([[held[0], 3 + held[1], 7 + held[2]]]))[0])
    print(f"true value {truth[held]:+.2f}, factorization machine {predicted:+.2f}")
    print("A regression with a dummy for each three-way cell has no estimate for this cell at all.")
    print(f"For scale, the average training value is {y.mean():+.2f}.")


if __name__ == "__main__":
    main()
