"""A small simulated marketplace for Part 6, the Shopify case study.

Heron is a video service with one copy of each title. Commerce differs in three ways that Part 6,
Section 1 describes, and this simulator builds in all three:

* The same product appears many times. A "concept" (e.g., one model of waterproof boots) is listed
  by one to several merchants, and the listings have nearly identical embeddings.
* Eligibility changes by request. Each merchant sells in its home market and maybe in others, so
  every market has its own valid catalog.
* Search and recommendation share the buyers and the products. A session starts with a query or
  without one, and both kinds end in clicks, carts, and purchases.

What drives behavior, so that you can judge which model should win and why:

* Taste: each buyer mixes a few categories and likes a few attributes (e.g., "waterproof").
* Order: the next category often follows the last one (boots, then socks), and 35% of sessions
  return to a product that the buyer touched before. A model trained on raw histories learns to
  repeat them.
* Content: a product's embedding comes from its category, type, and attributes, which a query can
  name. Concept popularity and listing quality are not in the embedding.

These are design choices. A model that wins on this log has shown that it can use these signals,
not that real buyers behave this way. The marketplace is not Shopify's, and nothing here is
calibrated to its data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORIES: dict[str, list[str]] = {
    "footwear": ["boots", "sneakers", "sandals", "socks"],
    "outdoor": ["backpack", "tent", "bottle", "headlamp"],
    "apparel": ["jacket", "hoodie", "shirt", "pants"],
    "kitchen": ["kettle", "knife", "pan", "mug"],
    "beauty": ["serum", "cleanser", "sunscreen", "balm"],
    "home": ["lamp", "blanket", "candle", "planter"],
}
# The category that a buyer often shops next, e.g., boots and then socks or a backpack.
NEXT_CATEGORY = {
    "footwear": "outdoor",
    "outdoor": "apparel",
    "apparel": "footwear",
    "kitchen": "home",
    "beauty": "home",
    "home": "kitchen",
}
ATTRIBUTES = (
    "waterproof leather black brown white blue green red wool cotton steel ceramic "
    "organic vegan compact large light heavy vintage modern travel kids premium budget"
).split()
CATEGORY_NAMES = list(CATEGORIES)
TYPE_NAMES = [t for c in CATEGORIES for t in CATEGORIES[c]]
MARKETS = ["CA", "US", "KR"]
ACTIONS = ["click", "cart", "purchase"]


@dataclass(frozen=True)
class MarketConfig:
    n_concepts: int = 900
    listings_per_concept: float = 1.6  # Poisson mean of extra listings, so 2.6 on average
    n_merchants: int = 150
    n_buyers: int = 2500
    days: int = 42
    sessions_per_day: float = 0.3
    repeat_share: float = 0.35  # sessions that return to a product touched before
    search_share: float = 0.5  # sessions that start with a query
    dim: int = 32
    seed: int = 0


@dataclass(frozen=True)
class MarketLog:
    """products: one row per listing. events: clicks, carts, purchases sorted by time.

    searches: one row per search session with its query words and the concept the buyer wanted.
    The concept and the true attributes are ground truth for checking, not model inputs.
    """

    config: MarketConfig
    products: pd.DataFrame
    embeddings: np.ndarray  # products x dim, the "in-house search model" of Part 6, Section 3
    sold_in: np.ndarray  # products x markets, bool
    buyers: pd.DataFrame
    events: pd.DataFrame
    searches: pd.DataFrame


def _unit(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    v = rng.normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def simulate_market(config: MarketConfig | None = None) -> MarketLog:
    cfg = config or MarketConfig()
    rng = np.random.default_rng(cfg.seed)
    n_cat, n_type, n_attr = len(CATEGORY_NAMES), len(TYPE_NAMES), len(ATTRIBUTES)

    # Concepts: category, type, two attributes, and a popularity that content does not reveal.
    c_type = rng.integers(0, n_type, cfg.n_concepts)
    c_cat = c_type // 4
    c_attr = np.array([rng.choice(n_attr, 2, replace=False) for _ in range(cfg.n_concepts)])
    c_pop = rng.lognormal(0.0, 1.0, cfg.n_concepts)
    cat_v, type_v = _unit(rng, n_cat, cfg.dim), _unit(rng, n_type, cfg.dim)
    attr_v = _unit(rng, n_attr, cfg.dim)
    c_emb = (
        2.0 * cat_v[c_cat]
        + 1.2 * type_v[c_type]
        + 0.6 * attr_v[c_attr].sum(1)
        + 0.3 * rng.normal(size=(cfg.n_concepts, cfg.dim)) / np.sqrt(cfg.dim)
    )

    # Merchants: a home market, sometimes more, and a quality that shows in ratings and sales.
    m_home = rng.integers(0, len(MARKETS), cfg.n_merchants)
    m_sells = rng.random((cfg.n_merchants, len(MARKETS))) < 0.3
    m_sells[np.arange(cfg.n_merchants), m_home] = True
    m_quality = rng.beta(2, 2, cfg.n_merchants)

    # Listings: each concept is listed by 1 + Poisson(mean) merchants, near-duplicates of it.
    n_list = 1 + rng.poisson(cfg.listings_per_concept, cfg.n_concepts)
    concept = np.repeat(np.arange(cfg.n_concepts), n_list)
    merchant = rng.integers(0, cfg.n_merchants, len(concept))
    quality = np.clip(0.6 * m_quality[merchant] + 0.4 * rng.beta(2, 2, len(concept)), 0, 1)
    emb = c_emb[concept] + 0.08 * rng.normal(size=(len(concept), cfg.dim)) / np.sqrt(cfg.dim)
    sold_in = m_sells[merchant]
    products = pd.DataFrame(
        {
            "concept": concept,
            "merchant": merchant,
            "category": c_cat[concept],
            "type": c_type[concept],
            "attr1": c_attr[concept, 0],
            "attr2": c_attr[concept, 1],
            "quality": quality,
        }
    )
    products["title"] = [
        f"{ATTRIBUTES[a]} {ATTRIBUTES[b]} {TYPE_NAMES[t]}"
        for a, b, t in zip(products["attr1"], products["attr2"], products["type"])
    ]

    # Buyers: a market, a taste over categories, and three liked attributes.
    b_market = rng.integers(0, len(MARKETS), cfg.n_buyers)
    b_taste = rng.dirichlet(np.full(n_cat, 0.4), cfg.n_buyers)
    b_likes = np.array([rng.choice(n_attr, 3, replace=False) for _ in range(cfg.n_buyers)])
    buyers = pd.DataFrame({"market": b_market})

    # Concepts available per market, and listing choice within a concept.
    by_concept = [np.flatnonzero(concept == c) for c in range(cfg.n_concepts)]
    rows, searches = [], []
    for b in range(cfg.n_buyers):
        mk, likes = b_market[b], set(b_likes[b].tolist())
        n_sessions = rng.poisson(cfg.sessions_per_day * cfg.days)
        times = np.sort(rng.uniform(0, cfg.days * 24, n_sessions))
        touched: list[int] = []
        last_cat = int(rng.choice(n_cat, p=b_taste[b]))
        for session, ts in enumerate(times):
            if touched and rng.random() < cfg.repeat_share:
                p = touched[int(rng.integers(0, len(touched)))]
                rows.append((b, ts, p, 0, -1, session))
                if rng.random() < 0.3:
                    rows.append((b, ts + 0.05, p, 2, -1, session))
                continue
            follow = rng.random() < 0.4
            cat = CATEGORY_NAMES.index(NEXT_CATEGORY[CATEGORY_NAMES[last_cat]]) if follow else None
            cat = int(rng.choice(n_cat, p=b_taste[b])) if cat is None else cat
            last_cat = cat
            pool = [c for c in np.flatnonzero(c_cat == cat) if sold_in[by_concept[c], mk].any()]
            match = np.array([len(likes & set(c_attr[c].tolist())) for c in pool])
            logit = np.log(c_pop[pool]) + 1.5 * match
            prob = np.exp(logit - logit.max())
            c = pool[int(rng.choice(len(pool), p=prob / prob.sum()))]
            qid = -1
            if rng.random() < cfg.search_share:
                words = [TYPE_NAMES[c_type[c]]]
                if rng.random() < 0.8:
                    words.insert(0, ATTRIBUTES[c_attr[c, int(rng.integers(0, 2))]])
                qid = len(searches)
                searches.append((b, ts, " ".join(words), c, session))
            # Clicks on the wanted concept and on substitutes of the same type.
            same = [
                x
                for x in np.flatnonzero(c_type == c_type[c])
                if x != c and sold_in[by_concept[x], mk].any()
            ]
            options = [c] + list(rng.choice(same, min(2, len(same)), replace=False))
            t = ts
            for k, cc in enumerate(options):
                if k > 0 and rng.random() < 0.5:
                    continue
                ok = by_concept[cc][sold_in[by_concept[cc], mk]]
                share = np.exp(2.0 * quality[ok])
                p = int(rng.choice(ok, p=share / share.sum()))
                t += 0.02
                rows.append((b, t, p, 0, qid, session))
                touched.append(p)
                if cc == c and rng.random() < 0.5:
                    t += 0.02
                    rows.append((b, t, p, 1, qid, session))
                    if rng.random() < 0.7:
                        t += 0.02
                        rows.append((b, t, p, 2, qid, session))

    events = pd.DataFrame(rows, columns=["buyer", "ts", "product", "action", "search", "session"])
    events = events.sort_values(["ts", "buyer"], kind="stable").reset_index(drop=True)
    searches = pd.DataFrame(searches, columns=["buyer", "ts", "query", "concept", "session"])
    return MarketLog(cfg, products, emb.astype(np.float32), sold_in, buyers, events, searches)


def judge_grade(log: MarketLog, query: str, products: np.ndarray) -> np.ndarray:
    """A rule-based stand-in for Shopify's LLM judge: grade 0 to 3 for a query and products.

    3: right type and every query attribute. 2: right type and some attributes, or right type for
    a query without attributes. 1: right type only, or right category. 0: otherwise.
    """
    words = query.split()
    t = TYPE_NAMES.index(words[-1])
    want = {ATTRIBUTES.index(w) for w in words[:-1]}
    p = log.products.iloc[np.asarray(products, int)]
    has = [{a, b} for a, b in zip(p["attr1"], p["attr2"])]
    same_type = p["type"].to_numpy() == t
    same_cat = p["category"].to_numpy() == t // 4
    covered = np.array([len(want & h) for h in has])
    grade = np.where(same_cat, 1, 0)
    grade = np.where(same_type & (covered > 0), 2, grade)
    grade = np.where(same_type & (covered == len(want)), 3 if want else 2, grade)
    return np.where(same_type & (covered == 0) & bool(want), 1, grade).astype(int)
