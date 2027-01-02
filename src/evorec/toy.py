"""The small examples that the articles compute by hand.

Ratings are adapted from the movie-critic data in Chapter 2 of Segaran (2007),
"Programming Collective Intelligence". Members are renamed and some ratings are removed.
Everything else here (Heron's volumes, the dot products, Toby's event log, his shopping history,
and the Semantic ID values) is invented for teaching.
"""

from __future__ import annotations

import numpy as np

_ = np.nan

MEMBERS = ["Michael", "Jay", "July", "Peter", "Stephen", "Toby"]
FILMS = [
    "Lady in the Water",
    "Snakes on a Plane",
    "Just My Luck",
    "Superman Returns",
    "You, Me and Dupree",
    "The Night Listener",
]

# Part 2, Figure 1. NaN means "unknown", never "disliked".
RATINGS = np.array(
    [
        [2.5, 3.5, 3.0, 3.5, 2.5, 3.0],  # Michael
        [_, 3.5, _, _, 3.5, 3.0],  # Jay
        [_, 3.5, 3.0, 4.0, 2.5, 4.5],  # July
        [3.0, 4.0, 2.0, 3.0, _, 3.0],  # Peter
        [3.0, 4.0, _, 5.0, _, 3.0],  # Stephen
        [_, 4.5, _, 4.0, 1.0, _],  # Toby
    ]
)
TOBY = MEMBERS.index("Toby")

# Part 3, Figure 4: dot products for Toby. The Night Listener is his pick from Part 2, Harbor Lights
# is new and has no plays, so its score comes from its synopsis, cast, and artwork.
TOBY_SCORES = {"The Night Listener": 0.8, "Harbor Lights": 0.5, "Just My Luck": 0.1}

# Part 3, Section 4: the logQ example. Each title's share of all plays, and the batch size.
PLAY_SHARE = {"hit": 0.01, "niche documentary": 1e-6}
BATCH = 4096

# Part 4, Figure 2. (day, hour, title, action, value). Minutes for plays, seconds for hovers.
TOBY_WEEK = [
    ("Tue", 20.0, "Mystery A", "trailer", 2.0),
    ("Tue", 20.1, "Mystery A", "play", 22.0),
    ("Wed", 21.0, "Mystery A", "play", 71.0),
    ("Fri", 21.0, "Docu B", "play", 48.0),
    ("Fri", 21.9, "Docu B", "thumbs_up", 1.0),
    ("Sat", 11.9, "Comedy C", "hover", 2.0),
    ("Sat", 12.0, "Mystery D", "play", 30.0),
]
# Runtimes chosen so that Mystery A is finished and Mystery D is not.
TOBY_RUNTIME = {"Mystery A": 95.0, "Docu B": 50.0, "Comedy C": 100.0, "Mystery D": 110.0}

# Part 4, Figure 4 (illustrative code values).
SEMANTIC_IDS = {"Mystery A": (5, 25, 78), "Mystery D": (5, 25, 55), "Docu B": (12, 3, 40)}

# Part 6, introduction: Toby shops for a hike. (product, action, days ago)
TOBY_SHOPPING = [
    ("rain jacket", "purchase", 120),
    ("backpack", "cart", 60),
    ("trail socks", "click", 40),
    ("first pair of boots", "click", 1),
    ("second pair of boots", "click", 1),
]
# Part 6, Figure 3: P(ID | Toby) and the popularity shares of the products that the ID covers.
BOOT_IDS = {(12, 47, 8): (0.30, (0.6, 0.3, 0.1)), (12, 63, 5): (0.10, (1.0,))}


def fm_pair_example(n_per_cell: int = 200, seed: int = 0):
    """Part 2, Section 6: minutes per session by device and genre, without tablet x documentary.

    Minutes = 30 + device effect + genre effect + 5 x (device factor x genre factor), plus noise
    with a standard deviation of 4. Returns the true table (devices x genres) and the training
    rows: active features (device 0-2, genre 3-6) and minutes.
    """
    rng = np.random.default_rng(seed)
    u, w = np.array([1.2, 0.9, -0.8]), np.array([0.6, 1.4, -0.5, -1.0])
    truth = 30 + np.array([0, 2, -3])[:, None] + np.array([1, -2, 0, -1])[None] + 5 * np.outer(u, w)
    x, y = [], []
    for d in range(3):
        for g in range(4):
            if (d, g) != (1, 1):
                x += [(d, 3 + g)] * n_per_cell
                y += (truth[d, g] + rng.normal(0, 4, n_per_cell)).tolist()
    return truth, np.array(x), np.array(y)


# Part 1, Section 4 and Figure 3: illustrative volumes of Heron's funnel. Eligibility removes
# titles that Toby may not see (licensing by country, maturity, policy), so it keeps fewer titles
# than the catalog has.
FUNNEL = {
    "catalog": 1_000_000,
    "eligibility": 900_000,
    "retrieval": 5_000,
    "ranking": 500,
    "final selection": 20,
}
