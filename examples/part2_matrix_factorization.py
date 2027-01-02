"""Part 2, Section 6: matrix factorization and factorization machines.

python examples/part2_matrix_factorization.py        (about 20 seconds)
"""

from __future__ import annotations

import numpy as np
import torch

from _common import save, section, table
from evorec import toy
from evorec.fm import fit_fm, fit_pair_dummies
from evorec.mf import fit_rating_mf, restarts


def main() -> None:
    r, toby = toy.RATINGS, toy.TOBY
    film = toy.FILMS.index("The Night Listener")
    blanks = [i for i in range(r.shape[1]) if np.isnan(r[toby, i])]

    section("1. Two hundred random starts (failure 3: the objective is not convex)")
    fits = restarts(r, range(200))
    best, worst = fits[0], fits[-1]
    n_best = sum(m.loss < best.loss + 1e-3 for m in fits)
    starts = table(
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
    print(starts)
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
    blank = table(
        [
            {"blanks are": name, **{toy.FILMS[i]: m.predict()[toby, i] for i in blanks}}
            for name, m in (("unknown", best), ("zeros", zeros))
        ],
        2,
    )
    print(blank)
    print("With zeros, the model learns who rated what, and Toby's blanks are pulled to zero.")

    section("4. A factorization machine scores a pair that nobody has tried")
    # Minutes per session depend on device, genre, and one shared factor. Nobody has watched a
    # documentary on a tablet, but tablets and documentaries each appear with other partners.
    devices, genres = ["tv", "tablet", "phone"], ["mystery", "documentary", "comedy", "kids"]
    held = (devices.index("tablet"), genres.index("documentary"))
    truth, x, y = toy.fm_pair_example()
    reg = fit_pair_dummies(x, y, n_features=7)([[held[0], 3 + held[1]]])[0]
    fm = fit_fm(
        torch.tensor(x), torch.tensor(y - y.mean(), dtype=torch.float32), 7, n_factors=1, epochs=600
    )
    with torch.no_grad():
        predicted = float(fm(torch.tensor([[held[0], 3 + held[1]]]))[0]) + y.mean()
    print(f"minutes per session, tablet x documentary: true {truth[held]:.1f}")
    print(f"regression with one dummy per device-genre pair: {reg:.1f} (main effects only)")
    print(f"factorization machine, one factor:               {predicted:.1f}")
    print(
        "The regression has no data for the pair's own coefficient. The factorization machine"
        "\nbuilds it from the tablet and documentary vectors, which other pairs taught it."
    )
    pair = [
        {"tablet x documentary": name, "minutes per session": value}
        for name, value in (
            ("true average", truth[held]),
            ("regression with pair dummies", reg),
            ("factorization machine", predicted),
        )
    ]
    save(
        "part2_matrix_factorization.md",
        "# Part 2: matrix factorization on 26 ratings\n\n## Predictions for Toby from 200 starts\n\n"
        + starts
        + "\n\n## Blanks are unknown, not zero\n\n"
        + blank
        + "\n\n# A device and genre pair that nobody has tried\n\n"
        + table(pair, 1),
    )


if __name__ == "__main__":
    main()
